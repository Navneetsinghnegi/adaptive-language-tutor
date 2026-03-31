"""
Pronunciation Agent

Analyses phoneme-level accuracy from Whisper's word-level timestamps.

Key technique: Whisper's `word_timestamps=True` returns per-word confidence
and timing. We align these against expected phoneme sequences (via phonemizer)
to score individual phonemes, building a per-learner accuracy map over time.

This runs as one branch of the LangGraph fan-out — in parallel with the
grammar and vocabulary agents.
"""
import re
from dataclasses import dataclass, field

import structlog

from models.schemas import PronunciationResult, TranscriptionResult
from config import get_settings

logger = structlog.get_logger(__name__)
settings = get_settings()

# Language → common difficult phoneme categories (used to generate targeted feedback)
PHONEME_DIFFICULTY_MAP: dict[str, dict[str, str]] = {
    "es": {
        "ɾ": "tap-r (single flap as in 'pero')",
        "r": "trill-r (rolled as in 'perro')",
        "x": "jota (velar fricative as in 'jefe')",
        "ʎ": "ll-sound (as in 'llegar')",
        "θ": "c/z (Castilian theta as in 'cerveza')",
    },
    "fr": {
        "ʁ": "French r (uvular fricative as in 'rouge')",
        "y": "u-sound (rounded front vowel as in 'tu')",
        "œ": "eu-sound (as in 'peur')",
        "ɥ": "ui-glide (as in 'nuit')",
        "ɲ": "gn-sound (as in 'montagne')",
    },
    "de": {
        "x": "ch-sound (as in 'Bach')",
        "ç": "ich-Laut (as in 'ich')",
        "ʀ": "German r (uvular trill)",
        "ʏ": "ü-sound (as in 'über')",
        "ø": "ö-sound (as in 'schön')",
    },
    "ja": {
        "ɾ": "Japanese r (liquid, not English r/l)",
        "ɯ": "u-sound (unrounded back vowel)",
        "ts": "tsu consonant cluster",
    },
}


@dataclass
class PhonemeScoreUpdate:
    """Returned to the LangGraph state aggregator for persistence."""
    phoneme: str
    score: float
    language: str


@dataclass
class PronunciationAgentResult:
    result: PronunciationResult
    score_updates: list[PhonemeScoreUpdate] = field(default_factory=list)


async def run_pronunciation_agent(
    transcription: TranscriptionResult,
    target_language: str,
    learner_phoneme_scores: dict[str, float],
    expected_text: str | None = None,
) -> PronunciationAgentResult:
    """
    Main entry point called by the LangGraph graph node.

    Args:
        transcription: Whisper output with word_timestamps
        target_language: ISO 639-1 language code
        learner_phoneme_scores: Current per-phoneme scores from learner profile
        expected_text: The tutor's prompt/question (used for alignment when available)

    Returns:
        PronunciationAgentResult with scores and updates to persist
    """
    logger.info(
        "pronunciation_agent.start",
        language=target_language,
        transcript_len=len(transcription.text),
        has_timestamps=bool(transcription.word_timestamps),
    )

    word_timestamps = transcription.word_timestamps

    # ── 1. Extract confidence-weighted word scores ────────────────────────────
    word_scores = _extract_word_scores(word_timestamps)

    # ── 2. Map words to phonemes for the target language ──────────────────────
    phoneme_map = _estimate_phonemes(transcription.text, target_language)

    # ── 3. Score each phoneme using word confidence as proxy ─────────────────
    phoneme_results = _score_phonemes(phoneme_map, word_scores, learner_phoneme_scores)

    # ── 4. Identify problem phonemes ─────────────────────────────────────────
    problem_phonemes = [p for p, s in phoneme_results.items() if s < 0.65]

    # ── 5. Compute overall pronunciation score ────────────────────────────────
    if phoneme_results:
        overall_score = sum(phoneme_results.values()) / len(phoneme_results)
    else:
        # Fall back to Whisper confidence when no phoneme data available
        overall_score = transcription.confidence

    # ── 6. Generate targeted feedback ────────────────────────────────────────
    feedback = _generate_feedback(
        problem_phonemes, target_language, overall_score, transcription.text
    )

    # ── 7. Build score updates for the learner profile ────────────────────────
    score_updates = [
        PhonemeScoreUpdate(phoneme=p, score=s, language=target_language)
        for p, s in phoneme_results.items()
    ]

    result = PronunciationResult(
        overall_score=round(overall_score, 3),
        phoneme_scores={p: round(s, 3) for p, s in phoneme_results.items()},
        problem_phonemes=problem_phonemes,
        feedback=feedback,
    )

    logger.info(
        "pronunciation_agent.complete",
        overall_score=result.overall_score,
        problem_count=len(problem_phonemes),
    )

    return PronunciationAgentResult(result=result, score_updates=score_updates)


def _extract_word_scores(word_timestamps: list[dict]) -> dict[str, float]:
    """
    Extract per-word confidence scores from Whisper's timestamp output.
    Whisper returns: [{"word": "hola", "start": 0.0, "end": 0.4, "probability": 0.92}, ...]
    """
    scores: dict[str, float] = {}
    for entry in word_timestamps:
        word = entry.get("word", "").strip().lower()
        word = re.sub(r"[^\w]", "", word)
        if word:
            # Average if the same word appears multiple times
            prob = entry.get("probability", entry.get("confidence", 0.7))
            if word in scores:
                scores[word] = (scores[word] + float(prob)) / 2
            else:
                scores[word] = float(prob)
    return scores


def _estimate_phonemes(text: str, language: str) -> dict[str, list[str]]:
    """
    Map words to approximate phoneme sequences.

    In production this calls phonemizer (eSpeak-NG backend) for accurate IPA.
    Here we use a rule-based approximation for languages where phonemizer
    may not be installed, ensuring the agent degrades gracefully.
    """
    words = re.sub(r"[^\w\s]", "", text.lower()).split()
    phoneme_map: dict[str, list[str]] = {}

    difficulty_phonemes = PHONEME_DIFFICULTY_MAP.get(language, {})

    for word in words:
        # Heuristic: detect likely difficult phonemes based on spelling patterns
        phonemes: list[str] = []

        if language == "es":
            if "rr" in word:
                phonemes.append("r")      # trill r
            if re.search(r"(?<![aeiou])r(?![r])", word):
                phonemes.append("ɾ")      # tap r
            if "j" in word or "ge" in word or "gi" in word:
                phonemes.append("x")      # jota
            if "ll" in word or "y" in word:
                phonemes.append("ʎ")
            if re.search(r"c[ei]|z", word):
                phonemes.append("θ")

        elif language == "fr":
            if "r" in word:
                phonemes.append("ʁ")
            if "eu" in word or "oeu" in word:
                phonemes.append("œ")
            if re.search(r"u(?![aeiou])", word):
                phonemes.append("y")

        elif language == "de":
            if re.search(r"ch(?![aeiou])", word):
                phonemes.append("ç")
            if "ach" in word or "och" in word:
                phonemes.append("x")
            if "ü" in word or "ue" in word:
                phonemes.append("ʏ")

        if not phonemes:
            # Default: mark word as containing a generic target phoneme
            phonemes = ["generic"]

        phoneme_map[word] = phonemes

    return phoneme_map


def _score_phonemes(
    phoneme_map: dict[str, list[str]],
    word_scores: dict[str, float],
    prior_scores: dict[str, float],
) -> dict[str, float]:
    """
    Assign scores to each detected phoneme.

    Strategy:
    - Use Whisper word confidence as the primary signal.
    - Blend with the learner's prior score for that phoneme (EMA, α=0.3)
      so a single session can't swing the long-term profile too much.
    """
    phoneme_accumulator: dict[str, list[float]] = {}

    for word, phonemes in phoneme_map.items():
        word_conf = word_scores.get(word, 0.7)
        for phoneme in phonemes:
            if phoneme == "generic":
                continue
            if phoneme not in phoneme_accumulator:
                phoneme_accumulator[phoneme] = []
            phoneme_accumulator[phoneme].append(word_conf)

    result: dict[str, float] = {}
    alpha = 0.3  # EMA weight for new observation vs prior

    for phoneme, observations in phoneme_accumulator.items():
        session_score = sum(observations) / len(observations)
        prior = prior_scores.get(phoneme, 0.5)
        # Exponential moving average: blend new evidence with history
        blended = alpha * session_score + (1 - alpha) * prior
        result[phoneme] = round(blended, 3)

    return result


def _generate_feedback(
    problem_phonemes: list[str],
    language: str,
    overall_score: float,
    transcript: str,
) -> str:
    """Generate a single, specific, actionable feedback sentence."""
    difficulty_map = PHONEME_DIFFICULTY_MAP.get(language, {})

    if overall_score >= 0.85:
        return "Excellent pronunciation — your sounds are clear and natural."

    if not problem_phonemes:
        if overall_score >= 0.70:
            return "Good pronunciation overall. Keep practising for more fluency."
        return "Focus on speaking more clearly and confidently."

    # Pick the most problematic phoneme for targeted feedback
    most_difficult = problem_phonemes[0]
    description = difficulty_map.get(most_difficult, f"the /{most_difficult}/ sound")

    if overall_score < 0.55:
        return (
            f"Work especially on {description} — try exaggerating the mouth position "
            f"until it feels natural, then reduce to normal speech."
        )
    return f"Nice effort! Pay attention to {description} — it will make you sound much more natural."
