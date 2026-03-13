"""
Synthetic dataset generator for Sand-Turner brain training data.

Generates diverse conversations at controlled depth/score levels using an LLM,
then auto-labels them with the scorer to produce training data for the distilled
classifier (Task 6).

Usage example::

    from sand_turner.brain.dataset_generator import generate_dataset
    from sand_turner.brain.scorer import LLMProvider

    generate_dataset(
        n_samples=50,
        score_ranges=[(0, 30), (30, 60), (60, 95)],
        domains=["technology", "philosophy", "business"],
        output_dir="data/synthetic",
        provider=LLMProvider.ANTHROPIC,
    )
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from sand_turner.brain.scorer import (
    ConversationScore,
    LLMProvider,
    score_conversation,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

ScoreRange = tuple[int, int]  # (low_inclusive, high_inclusive)


@dataclass
class GeneratedSample:
    """A single synthetic conversation with its auto-assigned score."""

    transcript: str
    domain: str
    target_score_range: tuple[int, int]
    actual_score: int
    dimensions: dict[str, int]
    reasoning: str
    provider: str
    model: str | None
    generated_at: str  # ISO-8601 UTC timestamp


# ---------------------------------------------------------------------------
# Generation prompt
# ---------------------------------------------------------------------------

_GEN_SYSTEM_PROMPT = """\
You are a scriptwriter helping build a training dataset for an art installation \
called the Sand-Turner — a steampunk hourglass where ferromagnetic particles \
physically respond to conversation quality.

Your task: write a realistic, natural-sounding conversation between two or more \
people, set in a specific domain, whose interestingness score (0–100) falls \
within a specified target range.

The interestingness score is a weighted aggregate of four dimensions:
  depth=30%, specificity=25%, novelty=25%, actionability=20%.

Score ranges map to physical behavior:
  0–30  : mundane chat, clichés, small talk — particles flow normally
  30–60 : some engagement, moderate detail — particles slow down
  60–90 : deep, specific, insightful exchange — particles suspended
  95+   : life-changing moments, extremely rare — particles reverse

Calibration examples by target score:

TARGET 5–20 (mundane):
  Alice: "What do you do?"
  Bob: "I work in tech."
  Alice: "Oh cool, that must pay well."
  Bob: "It does, can't complain."

TARGET 25–45 (moderate):
  Alice: "Have you thought about switching to Python for the data pipeline?"
  Bob: "Maybe, it has good libraries. Though the team knows Java well."
  Alice: "True, there's a learning curve. Some teams do both."
  Bob: "We should probably weigh the migration cost first."

TARGET 65–80 (deep):
  Alice: "Our PostgreSQL index is causing 800ms query latency on the user \
activity table — 40 million rows, no partial index. I rewrote the query with \
a covering index and got it down to 12ms."
  Bob: "What's the write amplification? Covering indexes can hurt insert \
throughput significantly if the table has high write volume."
  Alice: "Inserts are ~5k/second. I benchmarked: writes went from 3ms to 4.2ms \
average — acceptable trade-off given we read 200x more than we write."

TARGET 90–100 (life-changing):
  Alice: "I resigned this morning. Ten years building someone else's vision — \
I need to go back to the craft. I already talked to a weaver in Oaxaca who'll \
take me on for six months starting April."
  Bob: "That's the most honest thing I've heard you say in years. What does \
your partner think?"
  Alice: "She's coming with me. We sold the car yesterday."

Rules:
  1. Write natural dialogue — people finishing each other's thoughts, slight \
tangents, realistic back-and-forth (6–20 turns typical).
  2. Format each turn as "Speaker Name: <text>" on its own line.
  3. Do NOT mention scores, the Sand-Turner, or scoring criteria in the \
conversation itself.
  4. Stay in the requested domain.
  5. Output ONLY the transcript — no preamble, no explanation.
"""

_GEN_USER_TEMPLATE = """\
Domain: {domain}
Target score range: {score_low}–{score_high}

Write a realistic conversation that fits this domain and will score in the \
target range."""


# ---------------------------------------------------------------------------
# Per-provider generation helpers (mirrors scorer pattern)
# ---------------------------------------------------------------------------

_DEFAULT_ANTHROPIC_GEN_MODEL = "claude-3-5-haiku-latest"
_DEFAULT_OPENAI_GEN_MODEL = "gpt-4o-mini"


def _generate_anthropic(user_message: str, *, model: str | None, client) -> str:
    """Ask Anthropic to write a conversation transcript."""
    import anthropic as anthropic_sdk

    if client is None:
        client = anthropic_sdk.Anthropic()

    resolved_model = model or _DEFAULT_ANTHROPIC_GEN_MODEL
    message = client.messages.create(
        model=resolved_model,
        max_tokens=1024,
        system=_GEN_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )
    return message.content[0].text


def _generate_openai(user_message: str, *, model: str | None, client) -> str:
    """Ask OpenAI to write a conversation transcript."""
    import openai as openai_sdk

    if client is None:
        client = openai_sdk.OpenAI()

    resolved_model = model or _DEFAULT_OPENAI_GEN_MODEL
    response = client.chat.completions.create(
        model=resolved_model,
        max_tokens=1024,
        messages=[
            {"role": "system", "content": _GEN_SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )
    return response.choices[0].message.content


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def generate_conversation(
    target_score_range: ScoreRange,
    domain: str,
    *,
    provider: LLMProvider | Literal["anthropic", "openai"] = LLMProvider.ANTHROPIC,
    model: str | None = None,
    gen_client=None,
    score_client=None,
) -> GeneratedSample:
    """Generate a single synthetic conversation and score it.

    Parameters
    ----------
    target_score_range:
        ``(low, high)`` tuple specifying the desired score band (0–100).
    domain:
        Topic/domain for the conversation (e.g. ``"technology"``,
        ``"personal growth"``, ``"philosophy"``).
    provider:
        LLM provider to use for both generation and scoring.
    model:
        Model name override.  ``None`` uses the provider default.
    gen_client:
        Pre-built API client for generation.  Created from env when ``None``.
    score_client:
        Pre-built API client for scoring.  Created from env when ``None``.

    Returns
    -------
    GeneratedSample
        The generated transcript with actual score and dimension breakdown.
    """
    provider = LLMProvider(provider)
    score_low, score_high = target_score_range

    user_message = _GEN_USER_TEMPLATE.format(
        domain=domain,
        score_low=score_low,
        score_high=score_high,
    )

    # --- Generate transcript ---
    if provider == LLMProvider.ANTHROPIC:
        transcript = _generate_anthropic(user_message, model=model, client=gen_client)
    else:
        transcript = _generate_openai(user_message, model=model, client=gen_client)

    transcript = transcript.strip()

    # --- Score the generated transcript ---
    score_result: ConversationScore = score_conversation(
        transcript,
        provider=provider,
        model=model,
        client=score_client,
    )

    resolved_model = (
        model
        or (
            _DEFAULT_ANTHROPIC_GEN_MODEL
            if provider == LLMProvider.ANTHROPIC
            else _DEFAULT_OPENAI_GEN_MODEL
        )
    )

    return GeneratedSample(
        transcript=transcript,
        domain=domain,
        target_score_range=target_score_range,
        actual_score=score_result.overall,
        dimensions={
            "depth": score_result.dimensions.depth,
            "specificity": score_result.dimensions.specificity,
            "novelty": score_result.dimensions.novelty,
            "actionability": score_result.dimensions.actionability,
        },
        reasoning=score_result.reasoning,
        provider=provider.value,
        model=resolved_model,
        generated_at=datetime.now(timezone.utc).isoformat(),
    )


def generate_dataset(
    n_samples: int,
    score_ranges: list[ScoreRange],
    domains: list[str],
    output_dir: str | Path = "data/synthetic",
    *,
    provider: LLMProvider | Literal["anthropic", "openai"] = LLMProvider.ANTHROPIC,
    model: str | None = None,
    gen_client=None,
    score_client=None,
    retry_on_error: bool = True,
    retry_delay: float = 2.0,
) -> Path:
    """Generate a synthetic dataset and save it as a JSON file.

    Samples are distributed evenly across all ``(score_range, domain)``
    combinations, cycling through them until ``n_samples`` are collected.

    Parameters
    ----------
    n_samples:
        Total number of conversations to generate.
    score_ranges:
        List of ``(low, high)`` target score bands to cover.
    domains:
        List of topic domains (e.g. ``["technology", "philosophy"]``).
    output_dir:
        Directory to write the JSON output file.  Created if absent.
    provider:
        LLM provider for both generation and scoring.
    model:
        Model name override.  ``None`` uses the provider default.
    gen_client:
        Pre-built client for generation.  Created from env when ``None``.
    score_client:
        Pre-built client for scoring.  Created from env when ``None``.
    retry_on_error:
        If ``True``, retry a sample once on API or validation error before
        logging a warning and skipping.
    retry_delay:
        Seconds to wait before a retry.

    Returns
    -------
    Path
        Absolute path to the written JSON file.
    """
    provider = LLMProvider(provider)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Build a cycling list of (range, domain) combinations
    combinations: list[tuple[ScoreRange, str]] = [
        (sr, dom) for sr in score_ranges for dom in domains
    ]
    if not combinations:
        raise ValueError("score_ranges and domains must both be non-empty.")

    samples: list[dict] = []
    errors = 0

    for i in range(n_samples):
        score_range, domain = combinations[i % len(combinations)]
        logger.info(
            "Generating sample %d/%d — range=%s domain=%s",
            i + 1,
            n_samples,
            score_range,
            domain,
        )

        sample = None
        for attempt in range(2 if retry_on_error else 1):
            try:
                sample = generate_conversation(
                    target_score_range=score_range,
                    domain=domain,
                    provider=provider,
                    model=model,
                    gen_client=gen_client,
                    score_client=score_client,
                )
                break
            except Exception as exc:
                if attempt == 0 and retry_on_error:
                    logger.warning(
                        "Sample %d failed (attempt 1): %s — retrying in %.1fs",
                        i + 1,
                        exc,
                        retry_delay,
                    )
                    time.sleep(retry_delay)
                else:
                    logger.error(
                        "Sample %d failed permanently: %s — skipping.",
                        i + 1,
                        exc,
                    )
                    errors += 1

        if sample is not None:
            samples.append(asdict(sample))

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    provider_str = provider.value
    filename = f"synthetic_{provider_str}_{timestamp}.json"
    out_file = output_path / filename

    metadata = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "provider": provider.value,
        "model": model,
        "n_requested": n_samples,
        "n_generated": len(samples),
        "n_errors": errors,
        "score_ranges": list(score_ranges),
        "domains": domains,
    }

    output = {"metadata": metadata, "samples": samples}

    out_file.write_text(json.dumps(output, indent=2, ensure_ascii=False))
    logger.info("Dataset saved to %s (%d samples)", out_file, len(samples))

    return out_file.resolve()
