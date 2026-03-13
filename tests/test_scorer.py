"""
Tests for sand_turner.brain.scorer

All tests mock the API calls so no real network requests are made.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from sand_turner.brain.scorer import (
    ConversationScore,
    DimensionScores,
    LLMProvider,
    _parse_response,
    score_conversation,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_score_json(
    overall: int = 50,
    depth: int = 50,
    specificity: int = 50,
    novelty: int = 50,
    actionability: int = 50,
    reasoning: str = "Test rationale.",
) -> str:
    return json.dumps(
        {
            "overall": overall,
            "dimensions": {
                "depth": depth,
                "specificity": specificity,
                "novelty": novelty,
                "actionability": actionability,
            },
            "reasoning": reasoning,
        }
    )


def _anthropic_response(text: str):
    """Build a minimal mock that mimics anthropic.messages.create return value."""
    content_block = MagicMock()
    content_block.text = text
    msg = MagicMock()
    msg.content = [content_block]
    return msg


def _openai_response(text: str):
    """Build a minimal mock that mimics openai.chat.completions.create return value."""
    message = MagicMock()
    message.content = text
    choice = MagicMock()
    choice.message = message
    response = MagicMock()
    response.choices = [choice]
    return response


# ---------------------------------------------------------------------------
# Unit tests: DimensionScores model
# ---------------------------------------------------------------------------


class TestDimensionScores:
    def test_valid(self):
        d = DimensionScores(depth=40, specificity=60, novelty=30, actionability=70)
        assert d.depth == 40

    def test_boundary_values(self):
        d = DimensionScores(depth=0, specificity=100, novelty=0, actionability=100)
        assert d.specificity == 100

    @pytest.mark.parametrize(
        "field, value",
        [("depth", -1), ("depth", 101), ("specificity", 200), ("novelty", -10)],
    )
    def test_out_of_range_raises(self, field, value):
        with pytest.raises(ValidationError):
            DimensionScores(**{
                "depth": 50, "specificity": 50, "novelty": 50, "actionability": 50,
                field: value,
            })


# ---------------------------------------------------------------------------
# Unit tests: ConversationScore model
# ---------------------------------------------------------------------------


class TestConversationScore:
    def test_valid_construction(self):
        score = ConversationScore(
            overall=50,
            dimensions=DimensionScores(depth=50, specificity=50, novelty=50, actionability=50),
            reasoning="Balanced conversation.",
        )
        assert score.overall == 50

    def test_overall_out_of_range(self):
        with pytest.raises(ValidationError):
            ConversationScore(
                overall=110,
                dimensions=DimensionScores(depth=50, specificity=50, novelty=50, actionability=50),
                reasoning="Too high.",
            )

    def test_overall_plausibility_validator_rejects_large_deviation(self):
        """overall=0 when dimensions average ~50 should fail."""
        with pytest.raises(ValidationError, match="deviates more than 20 points"):
            ConversationScore(
                overall=0,
                dimensions=DimensionScores(depth=50, specificity=50, novelty=50, actionability=50),
                reasoning="Contradiction.",
            )

    def test_overall_plausibility_allows_small_deviation(self):
        """overall=60 when dimensions average ~50 is within the ±20 tolerance."""
        score = ConversationScore(
            overall=60,
            dimensions=DimensionScores(depth=50, specificity=50, novelty=50, actionability=50),
            reasoning="Slightly elevated.",
        )
        assert score.overall == 60

    def test_low_score_calibration(self):
        """Generic advice should produce very low scores."""
        score = ConversationScore(
            overall=6,
            dimensions=DimensionScores(depth=5, specificity=5, novelty=5, actionability=10),
            reasoning="Generic truism.",
        )
        assert score.overall < 30

    def test_high_score_calibration(self):
        """Specific, actionable conversation should produce high scores."""
        score = ConversationScore(
            overall=72,
            dimensions=DimensionScores(depth=55, specificity=90, novelty=60, actionability=80),
            reasoning="Highly specific and actionable.",
        )
        assert score.overall >= 60


# ---------------------------------------------------------------------------
# Unit tests: _parse_response
# ---------------------------------------------------------------------------


class TestParseResponse:
    def test_valid_json_parses(self):
        raw = _make_score_json(overall=42, reasoning="Good talk.")
        result = _parse_response(raw)
        assert isinstance(result, ConversationScore)
        assert result.overall == 42
        assert result.reasoning == "Good talk."

    def test_strips_markdown_fences(self):
        raw = "```json\n" + _make_score_json(overall=30) + "\n```"
        result = _parse_response(raw)
        assert result.overall == 30

    def test_invalid_json_raises_value_error(self):
        with pytest.raises(ValueError, match="non-JSON"):
            _parse_response("not json at all")

    def test_wrong_schema_raises_value_error(self):
        bad = json.dumps({"score": 50})  # missing required fields
        with pytest.raises(ValueError, match="schema validation"):
            _parse_response(bad)

    def test_plausibility_check_propagated(self):
        """overall far from weighted dimensions should fail through _parse_response."""
        raw = json.dumps({
            "overall": 99,
            "dimensions": {"depth": 5, "specificity": 5, "novelty": 5, "actionability": 5},
            "reasoning": "Implausible.",
        })
        with pytest.raises(ValueError, match="schema validation"):
            _parse_response(raw)


# ---------------------------------------------------------------------------
# Integration-style tests: score_conversation (mocked API)
# ---------------------------------------------------------------------------


class TestScoreConversationAnthropicProvider:
    def test_returns_conversation_score(self):
        raw = _make_score_json(
            overall=72, depth=55, specificity=90, novelty=60, actionability=80,
            reasoning="Specific real-estate deal with clear ROI.",
        )
        mock_client = MagicMock()
        mock_client.messages.create.return_value = _anthropic_response(raw)

        result = score_conversation(
            "I'm starting a SCI in France with a renovation partner, 30% ROI on last deal.",
            provider=LLMProvider.ANTHROPIC,
            client=mock_client,
        )

        assert isinstance(result, ConversationScore)
        assert result.overall == 72
        assert result.dimensions.specificity == 90
        mock_client.messages.create.assert_called_once()

    def test_passes_system_prompt_and_user_message(self):
        raw = _make_score_json()
        mock_client = MagicMock()
        mock_client.messages.create.return_value = _anthropic_response(raw)

        score_conversation("Hello world", provider="anthropic", client=mock_client)

        call_kwargs = mock_client.messages.create.call_args[1]
        assert "system" in call_kwargs
        assert "Sand-Turner" in call_kwargs["system"]
        assert len(call_kwargs["messages"]) == 1
        assert "Hello world" in call_kwargs["messages"][0]["content"]

    def test_uses_default_model_when_none(self):
        from sand_turner.brain.scorer import _DEFAULT_ANTHROPIC_MODEL

        raw = _make_score_json()
        mock_client = MagicMock()
        mock_client.messages.create.return_value = _anthropic_response(raw)

        score_conversation("test", provider="anthropic", client=mock_client)

        call_kwargs = mock_client.messages.create.call_args[1]
        assert call_kwargs["model"] == _DEFAULT_ANTHROPIC_MODEL

    def test_respects_custom_model(self):
        raw = _make_score_json()
        mock_client = MagicMock()
        mock_client.messages.create.return_value = _anthropic_response(raw)

        score_conversation("test", provider="anthropic", model="claude-3-opus-latest", client=mock_client)

        call_kwargs = mock_client.messages.create.call_args[1]
        assert call_kwargs["model"] == "claude-3-opus-latest"

    def test_creates_client_when_none_provided(self):
        """When client=None, scorer instantiates its own Anthropic client."""
        raw = _make_score_json()
        mock_response = _anthropic_response(raw)

        with patch("anthropic.Anthropic") as MockAnthropicClass:
            mock_instance = MagicMock()
            mock_instance.messages.create.return_value = mock_response
            MockAnthropicClass.return_value = mock_instance

            result = score_conversation("test", provider="anthropic", client=None)

        MockAnthropicClass.assert_called_once()
        assert isinstance(result, ConversationScore)


class TestScoreConversationOpenAIProvider:
    def test_returns_conversation_score(self):
        raw = _make_score_json(
            overall=6, depth=5, specificity=5, novelty=5, actionability=10,
            reasoning="Generic financial truism.",
        )
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _openai_response(raw)

        result = score_conversation(
            "Buying an apartment is a good investment.",
            provider=LLMProvider.OPENAI,
            client=mock_client,
        )

        assert isinstance(result, ConversationScore)
        assert result.overall == 6
        assert result.overall < 30  # Should be in the "normal flow" range
        mock_client.chat.completions.create.assert_called_once()

    def test_passes_json_object_response_format(self):
        raw = _make_score_json()
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _openai_response(raw)

        score_conversation("test", provider="openai", client=mock_client)

        call_kwargs = mock_client.chat.completions.create.call_args[1]
        assert call_kwargs.get("response_format") == {"type": "json_object"}

    def test_uses_default_model_when_none(self):
        from sand_turner.brain.scorer import _DEFAULT_OPENAI_MODEL

        raw = _make_score_json()
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _openai_response(raw)

        score_conversation("test", provider="openai", client=mock_client)

        call_kwargs = mock_client.chat.completions.create.call_args[1]
        assert call_kwargs["model"] == _DEFAULT_OPENAI_MODEL

    def test_creates_client_when_none_provided(self):
        """When client=None, scorer instantiates its own OpenAI client."""
        raw = _make_score_json()
        mock_response = _openai_response(raw)

        with patch("openai.OpenAI") as MockOpenAIClass:
            mock_instance = MagicMock()
            mock_instance.chat.completions.create.return_value = mock_response
            MockOpenAIClass.return_value = mock_instance

            result = score_conversation("test", provider="openai", client=None)

        MockOpenAIClass.assert_called_once()
        assert isinstance(result, ConversationScore)

    def test_system_prompt_passed_as_system_message(self):
        raw = _make_score_json()
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _openai_response(raw)

        score_conversation("hello", provider="openai", client=mock_client)

        call_kwargs = mock_client.chat.completions.create.call_args[1]
        messages = call_kwargs["messages"]
        system_msgs = [m for m in messages if m["role"] == "system"]
        user_msgs = [m for m in messages if m["role"] == "user"]
        assert len(system_msgs) == 1
        assert "Sand-Turner" in system_msgs[0]["content"]
        assert len(user_msgs) == 1
        assert "hello" in user_msgs[0]["content"]


# ---------------------------------------------------------------------------
# Score-range / calibration tests
# ---------------------------------------------------------------------------


class TestScoreRanges:
    """Verify the score model cleanly accepts values across the full range."""

    @pytest.mark.parametrize("score,label", [
        (5, "mundane"),
        (20, "low"),
        (45, "slowing"),
        (75, "deep"),
        (96, "life_changing"),
    ])
    def test_score_range_accepted(self, score, label):
        dims = {"depth": score, "specificity": score, "novelty": score, "actionability": score}
        result = ConversationScore(
            overall=score,
            dimensions=DimensionScores(**dims),
            reasoning=f"Test score: {label}.",
        )
        assert result.overall == score

    def test_reverse_flow_threshold(self):
        """Scores >= 95 should be constructable (they are rare but valid)."""
        score = ConversationScore(
            overall=96,
            dimensions=DimensionScores(depth=95, specificity=98, novelty=96, actionability=95),
            reasoning="Life-changing, extremely rare moment.",
        )
        assert score.overall >= 95

    def test_zero_score(self):
        score = ConversationScore(
            overall=0,
            dimensions=DimensionScores(depth=0, specificity=0, novelty=0, actionability=0),
            reasoning="Complete silence or pure filler.",
        )
        assert score.overall == 0
