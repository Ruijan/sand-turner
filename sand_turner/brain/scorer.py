"""
LLM-based conversation scorer for the Sand-Turner brain.

Scores conversation transcripts on 0-100 "interestingness" scale across
four dimensions: depth, specificity, novelty, and actionability.

The scorer is the gold-standard tier-2 slow path — it reads a conversation
window and produces a structured score that drives the ferromagnetic particles.

Score ranges map to physical behavior:
  0–30  : normal helical flow
  30–60 : rotation slows
  60–90 : particles suspended (deep conversation)
  95+   : reverse flow (life-changing moments, extremely rare)
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, model_validator


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


class DimensionScores(BaseModel):
    """Per-dimension breakdown of the interestingness score (each 0–100)."""

    depth: int = Field(
        ...,
        ge=0,
        le=100,
        description=(
            "How deeply the topic is explored: abstract vs. first-principles reasoning, "
            "multi-level analysis, acknowledgment of complexity and trade-offs."
        ),
    )
    specificity: int = Field(
        ...,
        ge=0,
        le=100,
        description=(
            "Concreteness of details: real numbers, names, dates, personal context, "
            "domain-specific vocabulary — not vague generalisations."
        ),
    )
    novelty: int = Field(
        ...,
        ge=0,
        le=100,
        description=(
            "Freshness of the idea or framing: counter-intuitive angles, "
            "original connections, non-obvious insights rather than received wisdom."
        ),
    )
    actionability: int = Field(
        ...,
        ge=0,
        le=100,
        description=(
            "Practical utility: clear next steps, decision criteria, "
            "or plans that could immediately be acted upon."
        ),
    )


class ConversationScore(BaseModel):
    """Full scoring result returned by the scorer."""

    overall: int = Field(
        ...,
        ge=0,
        le=100,
        description="Weighted aggregate interestingness score (0=mundane, 100=life-changing).",
    )
    dimensions: DimensionScores
    reasoning: str = Field(
        ...,
        description="One-sentence rationale for the overall score.",
    )

    @model_validator(mode="after")
    def overall_is_plausible(self) -> ConversationScore:
        """Soft sanity check: overall should be roughly in line with the dimension average."""
        d = self.dimensions
        weights = {"depth": 0.30, "specificity": 0.25, "novelty": 0.25, "actionability": 0.20}
        weighted = (
            d.depth * weights["depth"]
            + d.specificity * weights["specificity"]
            + d.novelty * weights["novelty"]
            + d.actionability * weights["actionability"]
        )
        # Allow up to 20 points of deviation (scorer may legitimately up/down-weight)
        if abs(self.overall - weighted) > 20:
            raise ValueError(
                f"overall={self.overall} deviates more than 20 points from "
                f"weighted dimension average={weighted:.1f}. "
                "Check model output for hallucination."
            )
        return self


# ---------------------------------------------------------------------------
# Scoring prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are the scoring engine for an art installation called the Sand-Turner — \
a steampunk hourglass where ferromagnetic particles physically respond to \
conversation quality in real time.

Your task: given a conversation transcript, output a JSON object that scores \
how *interesting* the conversation is.  "Interesting" does NOT mean \
intellectually prestigious — it means:
  • The participants are genuinely engaged with specifics, not trading clichés.
  • Real information, experience, or insight is being exchanged.
  • The conversation could plausibly change someone's thinking or actions.

Score dimensions (each 0–100):

  depth          — Are ideas explored beyond the surface?  First-principles \
reasoning, trade-offs, underlying mechanisms, or multi-level analysis score \
high.  Simple statements of opinion score low.

  specificity    — Are there concrete details?  Real numbers, names, dates, \
personal situations, domain jargon used correctly all score high.  Vague \
generalisations ("it's complicated", "depends on the situation") score low.

  novelty        — Is the framing or insight non-obvious?  Counter-intuitive \
angles, original connections, and well-earned contrarian views score high.  \
Received wisdom and common knowledge score low.

  actionability  — Could someone act on this tomorrow?  Clear next steps, \
decision criteria, or plans score high.  Pure theorising with no practical \
grounding scores low.

Overall score (0–100) is a weighted aggregate with some editorial judgment:
  depth=30%, specificity=25%, novelty=25%, actionability=20%.
  You may adjust ±10 points based on overall conversational energy.

Calibration examples:
  "Buying an apartment is a good investment."
    → depth=5, specificity=5, novelty=5, actionability=10, overall=6
      reasoning: "Generic financial truism with no supporting detail or plan."

  "I'm starting a SCI in France with a renovation partner; our last deal \
returned 30% in 18 months and we're targeting a similar profile."
    → depth=55, specificity=90, novelty=60, actionability=80, overall=72
      reasoning: "Specific deal parameters and active next step make this \
highly actionable and concrete."

  "The nature of consciousness might be a category error — we keep asking \
what it *is* rather than what it *does*, and that might dissolve the hard \
problem entirely."
    → depth=90, specificity=40, novelty=85, actionability=20, overall=65
      reasoning: "Novel philosophical reframe with good depth but low \
practical traction."

  "I just decided to quit my job, move to Oaxaca, and spend two years \
studying natural dye techniques with local weavers — I've already arranged \
a six-month apprenticeship starting in April."
    → depth=60, specificity=95, novelty=80, actionability=100, overall=84
      reasoning: "Life-altering, highly specific, fully actionable decision \
with immediate concrete plan."

Output ONLY valid JSON — no markdown, no explanation outside the JSON.
Schema:
{
  "overall": <int 0–100>,
  "dimensions": {
    "depth": <int 0–100>,
    "specificity": <int 0–100>,
    "novelty": <int 0–100>,
    "actionability": <int 0–100>
  },
  "reasoning": "<one sentence>"
}
"""

_USER_TEMPLATE = """\
Score the following conversation transcript:

--- TRANSCRIPT START ---
{transcript}
--- TRANSCRIPT END ---

Output only the JSON score object."""


# ---------------------------------------------------------------------------
# Client enum & scorer
# ---------------------------------------------------------------------------


class LLMProvider(str, Enum):
    ANTHROPIC = "anthropic"
    OPENAI = "openai"


def score_conversation(
    transcript: str,
    *,
    provider: LLMProvider | Literal["anthropic", "openai"] = LLMProvider.ANTHROPIC,
    model: str | None = None,
    client=None,
) -> ConversationScore:
    """Score a conversation transcript and return a structured ConversationScore.

    Parameters
    ----------
    transcript:
        The full conversation text to score.  Can be raw speaker-turn text or
        a pre-formatted string — the model is robust to both.
    provider:
        Which LLM API to use: ``"anthropic"`` (default) or ``"openai"``.
    model:
        Model name to use.  Defaults to ``claude-3-5-haiku-latest`` (Anthropic)
        or ``gpt-4o-mini`` (OpenAI) when ``None``.
    client:
        Pre-built API client.  If ``None``, a new client is instantiated from
        the environment (``ANTHROPIC_API_KEY`` / ``OPENAI_API_KEY``).

    Returns
    -------
    ConversationScore
        Structured score with overall (0–100), per-dimension breakdown, and
        a one-sentence reasoning string.

    Raises
    ------
    ValueError
        If the LLM response cannot be parsed or fails validation.
    """
    provider = LLMProvider(provider)
    user_message = _USER_TEMPLATE.format(transcript=transcript)

    if provider == LLMProvider.ANTHROPIC:
        raw_json = _call_anthropic(user_message, model=model, client=client)
    else:
        raw_json = _call_openai(user_message, model=model, client=client)

    return _parse_response(raw_json)


# ---------------------------------------------------------------------------
# Provider-specific call helpers
# ---------------------------------------------------------------------------

_DEFAULT_ANTHROPIC_MODEL = "claude-3-5-haiku-latest"
_DEFAULT_OPENAI_MODEL = "gpt-4o-mini"


def _call_anthropic(user_message: str, *, model: str | None, client) -> str:
    """Call the Anthropic API and return the raw text response."""
    import anthropic as anthropic_sdk

    if client is None:
        client = anthropic_sdk.Anthropic()

    resolved_model = model or _DEFAULT_ANTHROPIC_MODEL

    message = client.messages.create(
        model=resolved_model,
        max_tokens=512,
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )
    # Extract text from the first content block
    return message.content[0].text


def _call_openai(user_message: str, *, model: str | None, client) -> str:
    """Call the OpenAI API and return the raw text response."""
    import openai as openai_sdk

    if client is None:
        client = openai_sdk.OpenAI()

    resolved_model = model or _DEFAULT_OPENAI_MODEL

    response = client.chat.completions.create(
        model=resolved_model,
        max_tokens=512,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        response_format={"type": "json_object"},
    )
    return response.choices[0].message.content


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------


def _parse_response(raw: str) -> ConversationScore:
    """Parse raw JSON text from the LLM into a validated ConversationScore."""
    import json

    raw = raw.strip()

    # Strip accidental markdown fences if the model wraps output anyway
    if raw.startswith("```"):
        lines = raw.splitlines()
        raw = "\n".join(
            line for line in lines if not line.startswith("```")
        ).strip()

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM returned non-JSON output: {raw!r}") from exc

    try:
        return ConversationScore.model_validate(data)
    except Exception as exc:
        raise ValueError(f"LLM output failed schema validation: {exc}\nRaw: {raw!r}") from exc
