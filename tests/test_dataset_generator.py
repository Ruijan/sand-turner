"""
Tests for sand_turner.brain.dataset_generator

All tests mock the API calls so no real network requests are made.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest

from sand_turner.brain.dataset_generator import (
    GeneratedSample,
    _DEFAULT_ANTHROPIC_GEN_MODEL,
    _DEFAULT_OPENAI_GEN_MODEL,
    _generate_anthropic,
    _generate_openai,
    generate_conversation,
    generate_dataset,
)
from sand_turner.brain.scorer import (
    ConversationScore,
    DimensionScores,
    LLMProvider,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _make_transcript(score_hint: str = "moderate") -> str:
    return (
        f"Alice: This is a {score_hint} level test conversation.\n"
        "Bob: I agree, it serves its purpose well.\n"
        "Alice: Absolutely — we should verify the plumbing works."
    )


def _make_score(overall: int = 50) -> ConversationScore:
    """Return a ConversationScore consistent with a given overall value."""
    # Keep dimensions close to overall to satisfy the plausibility validator
    d = max(0, min(100, overall))
    return ConversationScore(
        overall=overall,
        dimensions=DimensionScores(
            depth=d, specificity=d, novelty=d, actionability=d
        ),
        reasoning=f"Test score of {overall}.",
    )


def _anthropic_gen_response(text: str) -> MagicMock:
    """Minimal mock of anthropic messages.create return value."""
    content_block = MagicMock()
    content_block.text = text
    msg = MagicMock()
    msg.content = [content_block]
    return msg


def _openai_gen_response(text: str) -> MagicMock:
    """Minimal mock of openai chat.completions.create return value."""
    message = MagicMock()
    message.content = text
    choice = MagicMock()
    choice.message = message
    response = MagicMock()
    response.choices = [choice]
    return response


# ---------------------------------------------------------------------------
# Unit tests: _generate_anthropic
# ---------------------------------------------------------------------------


class TestGenerateAnthropic:
    def test_returns_transcript_text(self):
        expected = _make_transcript()
        mock_client = MagicMock()
        mock_client.messages.create.return_value = _anthropic_gen_response(expected)

        result = _generate_anthropic("prompt", model=None, client=mock_client)

        assert result == expected

    def test_uses_default_model_when_none(self):
        mock_client = MagicMock()
        mock_client.messages.create.return_value = _anthropic_gen_response("Alice: Hi.")

        _generate_anthropic("prompt", model=None, client=mock_client)

        call_kwargs = mock_client.messages.create.call_args[1]
        assert call_kwargs["model"] == _DEFAULT_ANTHROPIC_GEN_MODEL

    def test_respects_custom_model(self):
        mock_client = MagicMock()
        mock_client.messages.create.return_value = _anthropic_gen_response("Alice: Hi.")

        _generate_anthropic("prompt", model="claude-3-opus-latest", client=mock_client)

        call_kwargs = mock_client.messages.create.call_args[1]
        assert call_kwargs["model"] == "claude-3-opus-latest"

    def test_passes_system_prompt(self):
        mock_client = MagicMock()
        mock_client.messages.create.return_value = _anthropic_gen_response("Alice: Hi.")

        _generate_anthropic("some user msg", model=None, client=mock_client)

        call_kwargs = mock_client.messages.create.call_args[1]
        assert "system" in call_kwargs
        assert "Sand-Turner" in call_kwargs["system"]

    def test_creates_client_when_none(self):
        with patch("anthropic.Anthropic") as MockClass:
            mock_instance = MagicMock()
            mock_instance.messages.create.return_value = _anthropic_gen_response("Hi.")
            MockClass.return_value = mock_instance

            _generate_anthropic("prompt", model=None, client=None)

        MockClass.assert_called_once()


# ---------------------------------------------------------------------------
# Unit tests: _generate_openai
# ---------------------------------------------------------------------------


class TestGenerateOpenAI:
    def test_returns_transcript_text(self):
        expected = _make_transcript()
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _openai_gen_response(expected)

        result = _generate_openai("prompt", model=None, client=mock_client)

        assert result == expected

    def test_uses_default_model_when_none(self):
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _openai_gen_response("Alice: Hi.")

        _generate_openai("prompt", model=None, client=mock_client)

        call_kwargs = mock_client.chat.completions.create.call_args[1]
        assert call_kwargs["model"] == _DEFAULT_OPENAI_GEN_MODEL

    def test_respects_custom_model(self):
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _openai_gen_response("Alice: Hi.")

        _generate_openai("prompt", model="gpt-4o", client=mock_client)

        call_kwargs = mock_client.chat.completions.create.call_args[1]
        assert call_kwargs["model"] == "gpt-4o"

    def test_passes_system_and_user_messages(self):
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _openai_gen_response("Alice: Hi.")

        _generate_openai("my user message", model=None, client=mock_client)

        call_kwargs = mock_client.chat.completions.create.call_args[1]
        messages = call_kwargs["messages"]
        system_msgs = [m for m in messages if m["role"] == "system"]
        user_msgs = [m for m in messages if m["role"] == "user"]
        assert len(system_msgs) == 1
        assert "Sand-Turner" in system_msgs[0]["content"]
        assert len(user_msgs) == 1
        assert "my user message" in user_msgs[0]["content"]

    def test_creates_client_when_none(self):
        with patch("openai.OpenAI") as MockClass:
            mock_instance = MagicMock()
            mock_instance.chat.completions.create.return_value = _openai_gen_response("Hi.")
            MockClass.return_value = mock_instance

            _generate_openai("prompt", model=None, client=None)

        MockClass.assert_called_once()


# ---------------------------------------------------------------------------
# Unit tests: generate_conversation
# ---------------------------------------------------------------------------


class TestGenerateConversation:
    def _setup_anthropic_mocks(self, transcript: str, score: ConversationScore):
        """Return (gen_client, score_client) mocks for Anthropic."""
        gen_client = MagicMock()
        gen_client.messages.create.return_value = _anthropic_gen_response(transcript)

        score_client = MagicMock()
        score_client.messages.create.return_value = _anthropic_gen_response(
            json.dumps({
                "overall": score.overall,
                "dimensions": {
                    "depth": score.dimensions.depth,
                    "specificity": score.dimensions.specificity,
                    "novelty": score.dimensions.novelty,
                    "actionability": score.dimensions.actionability,
                },
                "reasoning": score.reasoning,
            })
        )
        return gen_client, score_client

    def test_returns_generated_sample(self):
        transcript = _make_transcript("deep")
        score = _make_score(70)
        gen_client, score_client = self._setup_anthropic_mocks(transcript, score)

        result = generate_conversation(
            target_score_range=(60, 90),
            domain="technology",
            provider=LLMProvider.ANTHROPIC,
            gen_client=gen_client,
            score_client=score_client,
        )

        assert isinstance(result, GeneratedSample)
        assert result.transcript == transcript
        assert result.domain == "technology"
        assert result.target_score_range == (60, 90)
        assert result.actual_score == 70
        assert result.provider == "anthropic"

    def test_dimensions_populated(self):
        score = _make_score(50)
        gen_client, score_client = self._setup_anthropic_mocks(_make_transcript(), score)

        result = generate_conversation(
            target_score_range=(30, 60),
            domain="philosophy",
            provider=LLMProvider.ANTHROPIC,
            gen_client=gen_client,
            score_client=score_client,
        )

        assert set(result.dimensions.keys()) == {"depth", "specificity", "novelty", "actionability"}
        assert all(isinstance(v, int) for v in result.dimensions.values())

    def test_generated_at_is_iso_timestamp(self):
        score = _make_score(20)
        gen_client, score_client = self._setup_anthropic_mocks(_make_transcript(), score)

        result = generate_conversation(
            target_score_range=(0, 30),
            domain="small talk",
            provider=LLMProvider.ANTHROPIC,
            gen_client=gen_client,
            score_client=score_client,
        )

        # Should parse without error
        from datetime import datetime
        dt = datetime.fromisoformat(result.generated_at)
        assert dt.tzinfo is not None  # timezone-aware

    def test_model_default_recorded(self):
        score = _make_score(50)
        gen_client, score_client = self._setup_anthropic_mocks(_make_transcript(), score)

        result = generate_conversation(
            target_score_range=(30, 60),
            domain="business",
            provider=LLMProvider.ANTHROPIC,
            model=None,
            gen_client=gen_client,
            score_client=score_client,
        )

        assert result.model == _DEFAULT_ANTHROPIC_GEN_MODEL

    def test_custom_model_recorded(self):
        score = _make_score(50)
        gen_client, score_client = self._setup_anthropic_mocks(_make_transcript(), score)

        result = generate_conversation(
            target_score_range=(30, 60),
            domain="business",
            provider=LLMProvider.ANTHROPIC,
            model="claude-3-opus-latest",
            gen_client=gen_client,
            score_client=score_client,
        )

        assert result.model == "claude-3-opus-latest"

    def test_openai_provider(self):
        transcript = _make_transcript("moderate")
        score = _make_score(40)

        gen_client = MagicMock()
        gen_client.chat.completions.create.return_value = _openai_gen_response(transcript)

        score_json = json.dumps({
            "overall": score.overall,
            "dimensions": {
                "depth": score.dimensions.depth,
                "specificity": score.dimensions.specificity,
                "novelty": score.dimensions.novelty,
                "actionability": score.dimensions.actionability,
            },
            "reasoning": score.reasoning,
        })
        score_client = MagicMock()
        score_client.chat.completions.create.return_value = _openai_gen_response(score_json)

        result = generate_conversation(
            target_score_range=(30, 60),
            domain="technology",
            provider=LLMProvider.OPENAI,
            gen_client=gen_client,
            score_client=score_client,
        )

        assert result.provider == "openai"
        assert result.actual_score == 40
        assert result.model == _DEFAULT_OPENAI_GEN_MODEL

    def test_string_provider_accepted(self):
        """String provider literals should be coerced to LLMProvider."""
        score = _make_score(50)
        gen_client, score_client = self._setup_anthropic_mocks(_make_transcript(), score)

        result = generate_conversation(
            target_score_range=(30, 60),
            domain="technology",
            provider="anthropic",
            gen_client=gen_client,
            score_client=score_client,
        )

        assert result.provider == "anthropic"

    def test_transcript_is_stripped(self):
        """Leading/trailing whitespace in the generated transcript is stripped."""
        raw_transcript = "  \n  Alice: Hi.\nBob: Hello.  \n  "
        score = _make_score(20)
        gen_client, score_client = self._setup_anthropic_mocks(raw_transcript, score)

        result = generate_conversation(
            target_score_range=(0, 30),
            domain="small talk",
            provider=LLMProvider.ANTHROPIC,
            gen_client=gen_client,
            score_client=score_client,
        )

        assert not result.transcript.startswith(" ")
        assert not result.transcript.endswith(" ")

    def test_user_message_contains_domain_and_score_range(self):
        """The generation prompt should include the domain and target range."""
        score = _make_score(25)
        gen_client, score_client = self._setup_anthropic_mocks(_make_transcript(), score)

        generate_conversation(
            target_score_range=(10, 30),
            domain="cooking",
            provider=LLMProvider.ANTHROPIC,
            gen_client=gen_client,
            score_client=score_client,
        )

        gen_call_kwargs = gen_client.messages.create.call_args[1]
        user_content = gen_call_kwargs["messages"][0]["content"]
        assert "cooking" in user_content
        assert "10" in user_content
        assert "30" in user_content


# ---------------------------------------------------------------------------
# Unit tests: generate_dataset
# ---------------------------------------------------------------------------


class TestGenerateDataset:
    def _make_anthropic_clients(self, score_overrides: list[int] | None = None):
        """
        Return patched gen/score clients.  score_overrides cycles through for
        each successive scoring call.
        """
        scores = score_overrides or [50]
        score_iter = iter(scores * 100)  # enough for any test

        transcript = _make_transcript()

        gen_client = MagicMock()
        gen_client.messages.create.return_value = _anthropic_gen_response(transcript)

        def make_score_response(*args, **kwargs):
            s = next(score_iter)
            return _anthropic_gen_response(json.dumps({
                "overall": s,
                "dimensions": {"depth": s, "specificity": s, "novelty": s, "actionability": s},
                "reasoning": f"Score {s}.",
            }))

        score_client = MagicMock()
        score_client.messages.create.side_effect = make_score_response

        return gen_client, score_client

    def test_creates_output_file(self):
        gen_client, score_client = self._make_anthropic_clients()
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = generate_dataset(
                n_samples=2,
                score_ranges=[(0, 30)],
                domains=["technology"],
                output_dir=tmpdir,
                provider=LLMProvider.ANTHROPIC,
                gen_client=gen_client,
                score_client=score_client,
            )
            assert out_path.exists()
            assert out_path.suffix == ".json"

    def test_output_file_has_correct_structure(self):
        gen_client, score_client = self._make_anthropic_clients([25])
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = generate_dataset(
                n_samples=3,
                score_ranges=[(0, 30)],
                domains=["philosophy"],
                output_dir=tmpdir,
                provider=LLMProvider.ANTHROPIC,
                gen_client=gen_client,
                score_client=score_client,
            )

            data = json.loads(out_path.read_text())

        assert "metadata" in data
        assert "samples" in data
        assert len(data["samples"]) == 3

    def test_metadata_fields(self):
        gen_client, score_client = self._make_anthropic_clients()
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = generate_dataset(
                n_samples=1,
                score_ranges=[(30, 60)],
                domains=["business"],
                output_dir=tmpdir,
                provider=LLMProvider.ANTHROPIC,
                model="claude-3-haiku-20240307",
                gen_client=gen_client,
                score_client=score_client,
            )
            data = json.loads(out_path.read_text())

        meta = data["metadata"]
        assert meta["provider"] == "anthropic"
        assert meta["model"] == "claude-3-haiku-20240307"
        assert meta["n_requested"] == 1
        assert meta["n_generated"] == 1
        assert meta["n_errors"] == 0
        assert meta["score_ranges"] == [[30, 60]]
        assert meta["domains"] == ["business"]

    def test_sample_fields(self):
        gen_client, score_client = self._make_anthropic_clients([45])
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = generate_dataset(
                n_samples=1,
                score_ranges=[(30, 60)],
                domains=["technology"],
                output_dir=tmpdir,
                provider=LLMProvider.ANTHROPIC,
                gen_client=gen_client,
                score_client=score_client,
            )
            data = json.loads(out_path.read_text())

        sample = data["samples"][0]
        assert "transcript" in sample
        assert "domain" in sample
        assert "target_score_range" in sample
        assert "actual_score" in sample
        assert "dimensions" in sample
        assert "reasoning" in sample
        assert "provider" in sample
        assert "model" in sample
        assert "generated_at" in sample

    def test_cycles_through_combinations(self):
        """Samples should cycle through (range, domain) combinations."""
        gen_client, score_client = self._make_anthropic_clients([20, 50, 75])
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = generate_dataset(
                n_samples=6,
                score_ranges=[(0, 30), (30, 60), (60, 90)],
                domains=["tech"],
                output_dir=tmpdir,
                provider=LLMProvider.ANTHROPIC,
                gen_client=gen_client,
                score_client=score_client,
            )
            data = json.loads(out_path.read_text())

        target_ranges = [tuple(s["target_score_range"]) for s in data["samples"]]
        # With 3 ranges and 1 domain, 6 samples should cycle twice
        assert target_ranges.count((0, 30)) == 2
        assert target_ranges.count((30, 60)) == 2
        assert target_ranges.count((60, 90)) == 2

    def test_multiple_domains_covered(self):
        gen_client, score_client = self._make_anthropic_clients([50])
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = generate_dataset(
                n_samples=4,
                score_ranges=[(30, 60)],
                domains=["tech", "philosophy", "business", "art"],
                output_dir=tmpdir,
                provider=LLMProvider.ANTHROPIC,
                gen_client=gen_client,
                score_client=score_client,
            )
            data = json.loads(out_path.read_text())

        domains_seen = {s["domain"] for s in data["samples"]}
        assert domains_seen == {"tech", "philosophy", "business", "art"}

    def test_creates_output_dir_if_missing(self):
        gen_client, score_client = self._make_anthropic_clients()
        with tempfile.TemporaryDirectory() as tmpdir:
            new_dir = Path(tmpdir) / "nested" / "output"
            assert not new_dir.exists()
            out_path = generate_dataset(
                n_samples=1,
                score_ranges=[(0, 30)],
                domains=["tech"],
                output_dir=new_dir,
                provider=LLMProvider.ANTHROPIC,
                gen_client=gen_client,
                score_client=score_client,
            )
            assert new_dir.exists()
            assert out_path.exists()

    def test_error_recovery_skips_failed_sample(self):
        """When a generation call fails, the sample is skipped, rest continues."""
        gen_client = MagicMock()
        score_client = MagicMock()

        transcript = _make_transcript()
        good_gen_response = _anthropic_gen_response(transcript)
        score_json = json.dumps({
            "overall": 50, "dimensions": {"depth": 50, "specificity": 50, "novelty": 50, "actionability": 50},
            "reasoning": "OK."
        })
        good_score_response = _anthropic_gen_response(score_json)

        # First call raises, then all subsequent succeed
        gen_client.messages.create.side_effect = [
            RuntimeError("API error"),
            RuntimeError("API error"),  # retry also fails
            good_gen_response,
            good_gen_response,
        ]
        score_client.messages.create.return_value = good_score_response

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = generate_dataset(
                n_samples=3,
                score_ranges=[(30, 60)],
                domains=["tech"],
                output_dir=tmpdir,
                provider=LLMProvider.ANTHROPIC,
                gen_client=gen_client,
                score_client=score_client,
                retry_on_error=True,
                retry_delay=0.0,
            )
            data = json.loads(out_path.read_text())

        assert data["metadata"]["n_errors"] == 1
        assert data["metadata"]["n_generated"] == 2
        assert len(data["samples"]) == 2

    def test_empty_score_ranges_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(ValueError, match="non-empty"):
                generate_dataset(
                    n_samples=1,
                    score_ranges=[],
                    domains=["tech"],
                    output_dir=tmpdir,
                )

    def test_empty_domains_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(ValueError, match="non-empty"):
                generate_dataset(
                    n_samples=1,
                    score_ranges=[(0, 30)],
                    domains=[],
                    output_dir=tmpdir,
                )

    def test_openai_provider_end_to_end(self):
        transcript = _make_transcript("moderate")
        score_val = 40
        score_json = json.dumps({
            "overall": score_val,
            "dimensions": {"depth": score_val, "specificity": score_val, "novelty": score_val, "actionability": score_val},
            "reasoning": "Moderate.",
        })

        gen_client = MagicMock()
        gen_client.chat.completions.create.return_value = _openai_gen_response(transcript)

        score_client = MagicMock()
        score_client.chat.completions.create.return_value = _openai_gen_response(score_json)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = generate_dataset(
                n_samples=2,
                score_ranges=[(30, 60)],
                domains=["business"],
                output_dir=tmpdir,
                provider=LLMProvider.OPENAI,
                gen_client=gen_client,
                score_client=score_client,
            )
            data = json.loads(out_path.read_text())

        assert data["metadata"]["provider"] == "openai"
        assert len(data["samples"]) == 2
        assert all(s["provider"] == "openai" for s in data["samples"])

    def test_filename_contains_provider(self):
        gen_client, score_client = self._make_anthropic_clients()
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = generate_dataset(
                n_samples=1,
                score_ranges=[(0, 30)],
                domains=["tech"],
                output_dir=tmpdir,
                provider=LLMProvider.ANTHROPIC,
                gen_client=gen_client,
                score_client=score_client,
            )
        assert "anthropic" in out_path.name

    def test_returns_absolute_path(self):
        gen_client, score_client = self._make_anthropic_clients()
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = generate_dataset(
                n_samples=1,
                score_ranges=[(0, 30)],
                domains=["tech"],
                output_dir=tmpdir,
                provider=LLMProvider.ANTHROPIC,
                gen_client=gen_client,
                score_client=score_client,
            )
        assert out_path.is_absolute()
