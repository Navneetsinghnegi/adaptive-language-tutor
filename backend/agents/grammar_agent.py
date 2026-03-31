"""
Grammar Agent

Uses an LLM to detect and categorise grammar errors in the learner's transcript.

Design: We send the transcript + language context to Claude/GPT-4o and ask for
structured JSON output. Using a structured output prompt is more reliable than
regex parsing and handles edge cases like code-switching and learner-specific
dialect better than rule-based tools alone.

Error types are mapped to canonical pattern names that the difficulty model uses
to build the drill queue — so the grammar agent output directly drives the
curriculum.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import structlog
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from config import get_settings
from models.schemas import GrammarResult

logger = structlog.get_logger(__name__)
settings = get_settings()


# Canonical error pattern names — kept stable across model versions
# Maps human-readable types to DB pattern_type values
GRAMMAR_PATTERN_TYPES = {
    "ser_estar_confusion": "Confusing ser/estar (permanent vs temporary)",
    "subjunctive_avoidance": "Avoiding the subjunctive mood",
    "preterite_imperfect": "Confusing preterite and imperfect past tenses",
    "gender_agreement": "Incorrect noun-adjective gender agreement",
    "article_omission": "Omitting required articles (el/la/un/una)",
    "verb_conjugation": "Incorrect verb conjugation for person/number",
    "word_order": "Non-target word order (SVO violations)",
    "preposition_error": "Wrong preposition choice (por/para, en/a)",
    "tense_sequence": "Incorrect tense sequence in compound sentences",
    "noun_plural": "Incorrect plural formation",
    # French-specific
    "ne_pas_omission": "Omitting ne in negation (informal register crossover)",
    "liaison_error": "Missing or wrong liaison",
    # German-specific
    "case_error": "Wrong case (nominative/accusative/dative/genitive)",
    "separable_verb": "Incorrect placement of separable verb prefix",
    "adjective_declension": "Wrong adjective ending",
    # Generic fallback
    "other": "Other grammar error",
}


SYSTEM_PROMPT_TEMPLATE = """You are an expert {language_name} language teacher analysing a language learner's speech transcript.

The learner's CEFR level is {cefr_level}. Their native language is {native_language}.

Your task: identify grammar errors in the transcript and categorise each one.

Return ONLY a JSON object with this exact structure:
{{
  "overall_score": <float 0.0–1.0, where 1.0 = grammatically perfect>,
  "errors": [
    {{
      "type": "<one of the canonical pattern types listed below>",
      "original": "<the erroneous phrase as spoken>",
      "corrected": "<the grammatically correct version>",
      "explanation": "<one sentence explaining the rule>"
    }}
  ],
  "error_patterns": ["<list of unique canonical pattern type strings found>"],
  "feedback": "<one encouraging sentence summarising the main issue to work on>"
}}

Canonical pattern types: {pattern_types}

Important:
- Be calibrated to the CEFR level — errors that are typical for {cefr_level} should score ~0.7, not 0.3.
- If the transcript is mostly correct, return an empty errors array and score ≥ 0.85.
- Never penalise informal register choices that are grammatically valid.
- The feedback field must be in English (it is shown to the teacher dashboard).
"""

LANGUAGE_NAMES: dict[str, str] = {
    "es": "Spanish", "fr": "French", "de": "German",
    "it": "Italian", "pt": "Portuguese", "ja": "Japanese",
    "zh": "Mandarin Chinese", "ko": "Korean",
}


@dataclass
class GrammarAgentResult:
    result: GrammarResult
    new_patterns: list[str] = field(default_factory=list)  # pattern_types not seen before


def _build_llm():
    """Build the LLM client based on configured provider."""
    if settings.llm_provider == "anthropic":
        return ChatAnthropic(
            model=settings.llm_model,
            temperature=0.1,  # Low temp for structured grammar analysis
            api_key=settings.anthropic_api_key.get_secret_value(),
        )
    return ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.1,
        api_key=settings.openai_api_key.get_secret_value(),
    )


async def run_grammar_agent(
    transcript: str,
    target_language: str,
    cefr_level: str,
    native_language: str = "en",
    known_patterns: list[str] | None = None,
) -> GrammarAgentResult:
    """
    Main entry point called by the LangGraph graph node.

    Args:
        transcript: The learner's speech, transcribed by Whisper
        target_language: ISO 639-1 code of the language being learnt
        cefr_level: Current learner level (A1–C2)
        native_language: Learner's L1 (helps LLM predict transfer errors)
        known_patterns: Existing error patterns from learner profile (for context)

    Returns:
        GrammarAgentResult with structured errors and pattern updates
    """
    logger.info(
        "grammar_agent.start",
        transcript_length=len(transcript),
        language=target_language,
        cefr=cefr_level,
    )

    language_name = LANGUAGE_NAMES.get(target_language, target_language.upper())
    pattern_list = ", ".join(GRAMMAR_PATTERN_TYPES.keys())

    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
        language_name=language_name,
        cefr_level=cefr_level,
        native_language=LANGUAGE_NAMES.get(native_language, native_language),
        pattern_types=pattern_list,
    )

    user_message = f'Transcript to analyse:\n"""\n{transcript}\n"""'
    if known_patterns:
        user_message += f"\n\nNote: this learner has previously shown errors in: {', '.join(known_patterns[:5])}"

    llm = _build_llm()

    try:
        response = await llm.ainvoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_message),
            ]
        )

        raw = response.content.strip()

        # Strip markdown code fences if the model adds them
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]

        parsed = json.loads(raw)

        result = GrammarResult(
            overall_score=float(parsed.get("overall_score", 0.7)),
            errors=parsed.get("errors", []),
            error_patterns=parsed.get("error_patterns", []),
            feedback=parsed.get("feedback", "Good effort! Keep practising."),
        )

        # Identify truly new patterns (not seen before in learner profile)
        existing = set(known_patterns or [])
        new_patterns = [p for p in result.error_patterns if p not in existing]

        logger.info(
            "grammar_agent.complete",
            overall_score=result.overall_score,
            error_count=len(result.errors),
            new_patterns=new_patterns,
        )

        return GrammarAgentResult(result=result, new_patterns=new_patterns)

    except (json.JSONDecodeError, KeyError, ValueError) as exc:
        logger.error("grammar_agent.parse_error", error=str(exc), raw_response=raw[:200])
        # Graceful fallback — don't crash the session on a single parse failure
        fallback = GrammarResult(
            overall_score=0.7,
            errors=[],
            error_patterns=[],
            feedback="Keep practising your grammar — you're making progress!",
        )
        return GrammarAgentResult(result=fallback)
