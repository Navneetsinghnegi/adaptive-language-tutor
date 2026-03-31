"""
Vocabulary Agent

Tracks which words the learner uses, avoids, and masters across sessions.

Key features:
1. Extracts lemmas from the transcript (normalises verb conjugations etc.)
2. Scores against the tutor's expected vocabulary for this turn
3. Updates the known-words set using a 3-correct-uses threshold
4. Applies SM-2 spaced repetition scheduling to words that need review
5. Identifies "avoided" words — target vocabulary the learner consistently skips

The avoided-word detection is a differentiator: most tutors only reward
correct usage; this system also notices what you're NOT saying and brings
those words back proactively.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import structlog

from config import get_settings
from models.schemas import VocabularyResult

logger = structlog.get_logger(__name__)
settings = get_settings()


# ── SM-2 Spaced Repetition ────────────────────────────────────────────────────

def sm2_next_review(
    easiness_factor: float,
    interval_days: int,
    quality: int,  # 0–5 rating: 5 = perfect, 3 = correct but hesitant, 0 = blackout
) -> tuple[float, int, datetime]:
    """
    SM-2 algorithm: returns (new_ef, new_interval_days, next_review_date).

    quality mapping:
      5 = used correctly, unprompted
      4 = used correctly when prompted
      3 = used correctly after correction
      2 = recalled with difficulty
      1 = barely recalled
      0 = not used / wrong
    """
    if quality >= 3:
        if interval_days <= 1:
            new_interval = 1
        elif interval_days == 1:
            new_interval = 6
        else:
            new_interval = round(interval_days * easiness_factor)
    else:
        new_interval = 1  # Reset on failure

    # Update easiness factor (EF stays between 1.3 and 2.5)
    new_ef = easiness_factor + (0.1 - (5 - quality) * (0.08 + (5 - quality) * 0.02))
    new_ef = max(1.3, min(2.5, new_ef))

    next_date = datetime.now(timezone.utc) + timedelta(days=new_interval)
    return new_ef, new_interval, next_date


# ── Lemmatisation helpers ─────────────────────────────────────────────────────

def _simple_lemmatize(word: str, language: str) -> str:
    """
    Lightweight lemmatisation — strips common inflectional suffixes.
    In production, replace with spaCy's .lemma_ for accuracy.
    """
    w = word.lower().strip(".,!?;:'\"")

    if language == "es":
        # Verb endings
        for suffix, base in [("ando", "ar"), ("iendo", "er"), ("aron", "ar"),
                               ("ieron", "er"), ("aba", "ar"), ("ía", "er")]:
            if w.endswith(suffix) and len(w) > len(suffix) + 2:
                return w[: -len(suffix)] + base
        # Plural nouns
        if w.endswith("es") and len(w) > 4:
            return w[:-2]
        if w.endswith("s") and len(w) > 3:
            return w[:-1]

    elif language == "fr":
        for suffix in ["ais", "ait", "aient", "erai", "era"]:
            if w.endswith(suffix) and len(w) > len(suffix) + 2:
                return w[: -len(suffix)] + "er"

    elif language == "de":
        # Strip common plural/case endings
        for suffix in ["ungen", "ungen", "heit", "keit"]:
            if w.endswith(suffix):
                return w
        if w.endswith("en") and len(w) > 4:
            return w[:-2]

    return w


@dataclass
class WordUpdate:
    """Represents a write-back to the WordRecord table."""
    word: str
    correct_uses_delta: int = 0
    incorrect_uses_delta: int = 0
    new_easiness_factor: float | None = None
    new_interval_days: int | None = None
    next_review_date: datetime | None = None
    mark_known: bool = False
    mark_avoided: bool = False


@dataclass
class VocabularyAgentResult:
    result: VocabularyResult
    word_updates: list[WordUpdate] = field(default_factory=list)


async def run_vocabulary_agent(
    transcript: str,
    target_language: str,
    prompt_vocabulary: list[str],           # Words the tutor intended the learner to use
    known_words: set[str],                  # From learner profile
    word_records: dict[str, dict],          # word → {correct_uses, ef, interval, ...}
    avoided_targets: list[str] | None = None,
) -> VocabularyAgentResult:
    """
    Main entry point called by the LangGraph graph node.

    Args:
        transcript: Learner's speech text
        target_language: Language being studied
        prompt_vocabulary: Words/lemmas the tutor expected in this turn
        known_words: Set of already-mastered words from learner profile
        word_records: Full word-level tracking data from DB
        avoided_targets: Historical list of words learner tends to avoid
    """
    logger.info(
        "vocabulary_agent.start",
        language=target_language,
        transcript_words=len(transcript.split()),
        prompt_vocab_count=len(prompt_vocabulary),
    )

    # ── 1. Extract and lemmatise words from transcript ────────────────────────
    raw_words = transcript.lower().replace(".", " ").replace(",", " ").split()
    used_lemmas = {_simple_lemmatize(w, target_language) for w in raw_words if len(w) > 2}

    # ── 2. Lemmatise the prompt vocabulary for comparison ─────────────────────
    prompt_lemmas = {_simple_lemmatize(w, target_language) for w in prompt_vocabulary}

    # ── 3. Identify new words (used correctly for first time) ─────────────────
    new_words = [w for w in used_lemmas if w not in known_words and w in prompt_lemmas]

    # ── 4. Identify avoided words ─────────────────────────────────────────────
    current_avoided = [w for w in prompt_lemmas if w not in used_lemmas]

    # ── 5. Coverage score ─────────────────────────────────────────────────────
    if prompt_lemmas:
        coverage = len(used_lemmas & prompt_lemmas) / len(prompt_lemmas)
    else:
        coverage = 1.0 if used_lemmas else 0.5

    # ── 6. Generate word-level updates ───────────────────────────────────────
    updates: list[WordUpdate] = []

    for lemma in used_lemmas:
        record = word_records.get(lemma, {})
        current_ef = record.get("easiness_factor", 2.5)
        current_interval = record.get("interval_days", 1)
        current_correct = record.get("correct_uses", 0)

        # Quality: 5 if unprompted use, 4 if prompted
        quality = 5 if lemma not in prompt_lemmas else 4

        new_ef, new_interval, next_review = sm2_next_review(
            current_ef, current_interval, quality
        )
        new_correct = current_correct + 1
        mark_known = new_correct >= settings.known_word_uses

        updates.append(
            WordUpdate(
                word=lemma,
                correct_uses_delta=1,
                new_easiness_factor=new_ef,
                new_interval_days=new_interval,
                next_review_date=next_review,
                mark_known=mark_known,
            )
        )

    # Mark avoided words (don't reset SM-2, just flag)
    avoided_history = set(avoided_targets or [])
    for lemma in current_avoided:
        record = word_records.get(lemma, {})
        avoid_count = record.get("avoid_count", 0) + 1
        if avoid_count >= 3:
            updates.append(WordUpdate(word=lemma, mark_avoided=True))

    # ── 7. Generate feedback ──────────────────────────────────────────────────
    feedback = _generate_vocab_feedback(
        used_lemmas, prompt_lemmas, new_words, current_avoided, coverage
    )

    result = VocabularyResult(
        words_used=sorted(used_lemmas),
        new_words=new_words,
        avoided_targets=current_avoided,
        coverage_score=round(coverage, 3),
        feedback=feedback,
    )

    logger.info(
        "vocabulary_agent.complete",
        words_used=len(used_lemmas),
        new_words=len(new_words),
        coverage=result.coverage_score,
    )

    return VocabularyAgentResult(result=result, word_updates=updates)


def _generate_vocab_feedback(
    used: set[str],
    expected: set[str],
    new_words: list[str],
    avoided: list[str],
    coverage: float,
) -> str:
    if coverage >= 0.9:
        if new_words:
            return f"Excellent vocabulary! You correctly used {len(new_words)} new word(s)."
        return "Great vocabulary coverage — you're using the target words naturally."

    if coverage >= 0.65:
        if avoided:
            return f"Good effort! Try to use '{avoided[0]}' in your next response."
        return "Good vocabulary use. Challenge yourself to add more detail."

    if avoided:
        top_avoided = avoided[:2]
        return (
            f"Try to incorporate these words: {', '.join(top_avoided)}. "
            f"They'll make your answer more complete."
        )
    return "Expand your answer with more specific vocabulary from the lesson."
