"""
Learner Profile Service

All business logic for reading and writing learner data lives here.
The FastAPI routes and LangGraph nodes call this service; they never
query the DB directly. This keeps the persistence layer swappable.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

import structlog
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from config import get_settings
from models.database import (
    CurriculumItem,
    GrammarPattern,
    Learner,
    PhonemeScore,
    Session,
    WordRecord,
)
from models.schemas import LearnerCreate, LearnerProfileSummary

logger = structlog.get_logger(__name__)
settings = get_settings()


# ── Read operations ───────────────────────────────────────────────────────────

async def get_learner(db: AsyncSession, learner_id: str) -> Learner | None:
    result = await db.execute(
        select(Learner).where(Learner.id == learner_id)
    )
    return result.scalar_one_or_none()


async def get_learner_by_email(db: AsyncSession, email: str) -> Learner | None:
    result = await db.execute(select(Learner).where(Learner.email == email))
    return result.scalar_one_or_none()


async def get_session(db: AsyncSession, session_id: str) -> Session | None:
    result = await db.execute(select(Session).where(Session.id == session_id))
    return result.scalar_one_or_none()


async def get_session_by_thread(db: AsyncSession, thread_id: str) -> Session | None:
    result = await db.execute(
        select(Session).where(Session.langgraph_thread_id == thread_id)
    )
    return result.scalar_one_or_none()


async def load_phoneme_scores(db: AsyncSession, learner_id: str) -> dict[str, float]:
    """Return {ipa_phoneme: score} dict for injection into LangGraph state."""
    result = await db.execute(
        select(PhonemeScore).where(PhonemeScore.learner_id == learner_id)
    )
    return {row.phoneme: row.score for row in result.scalars().all()}


async def load_word_records(db: AsyncSession, learner_id: str) -> dict[str, dict]:
    """Return per-word tracking dict for the vocabulary agent."""
    result = await db.execute(
        select(WordRecord).where(WordRecord.learner_id == learner_id)
    )
    records: dict[str, dict] = {}
    for row in result.scalars().all():
        records[row.word] = {
            "correct_uses": row.correct_uses,
            "incorrect_uses": row.incorrect_uses,
            "is_known": row.is_known,
            "easiness_factor": row.easiness_factor,
            "interval_days": row.new_interval_days if hasattr(row, "new_interval_days") else 1,
        }
    return records


async def load_known_words(db: AsyncSession, learner_id: str) -> set[str]:
    result = await db.execute(
        select(WordRecord.word).where(
            WordRecord.learner_id == learner_id,
            WordRecord.is_known == True,
        )
    )
    return {row for row in result.scalars().all()}


async def load_grammar_patterns(db: AsyncSession, learner_id: str) -> list[str]:
    """Return list of pattern_type strings for the grammar agent."""
    result = await db.execute(
        select(GrammarPattern.pattern_type).where(
            GrammarPattern.learner_id == learner_id
        ).order_by(GrammarPattern.error_count.desc())
    )
    return [row for row in result.scalars().all()]


async def load_curriculum_queue(
    db: AsyncSession, learner_id: str, limit: int = 10
) -> list[dict[str, Any]]:
    """Return top-priority unmastered curriculum items."""
    result = await db.execute(
        select(CurriculumItem)
        .where(
            CurriculumItem.learner_id == learner_id,
            CurriculumItem.mastered == False,
        )
        .order_by(CurriculumItem.priority.asc())
        .limit(limit)
    )
    return [
        {
            "id": item.id,
            "type": item.item_type,
            "content": item.content,
            "priority": item.priority,
        }
        for item in result.scalars().all()
    ]


async def get_profile_summary(
    db: AsyncSession, learner_id: str
) -> LearnerProfileSummary | None:
    """Full profile summary for the dashboard."""
    learner = await get_learner(db, learner_id)
    if not learner:
        return None

    # Weak phonemes (score < 0.65)
    phoneme_result = await db.execute(
        select(PhonemeScore)
        .where(
            PhonemeScore.learner_id == learner_id,
            PhonemeScore.score < 0.65,
        )
        .order_by(PhonemeScore.score.asc())
        .limit(5)
    )
    weak_phonemes = [
        {"phoneme": r.phoneme, "score": round(r.score, 2), "samples": r.sample_count}
        for r in phoneme_result.scalars().all()
    ]

    # Weak grammar patterns (top 5 by error count)
    grammar_result = await db.execute(
        select(GrammarPattern)
        .where(GrammarPattern.learner_id == learner_id)
        .order_by(GrammarPattern.error_count.desc())
        .limit(5)
    )
    weak_grammar = [
        {"pattern": r.pattern_type, "count": r.error_count}
        for r in grammar_result.scalars().all()
    ]

    # Word counts
    known_count_result = await db.execute(
        select(WordRecord)
        .where(WordRecord.learner_id == learner_id, WordRecord.is_known == True)
    )
    known_count = len(known_count_result.scalars().all())

    avoided_count_result = await db.execute(
        select(WordRecord)
        .where(WordRecord.learner_id == learner_id, WordRecord.is_avoided == True)
    )
    avoided_count = len(avoided_count_result.scalars().all())

    # Next curriculum items
    curriculum = await load_curriculum_queue(db, learner_id, limit=5)

    # Recent sessions
    sessions_result = await db.execute(
        select(Session)
        .where(Session.learner_id == learner_id)
        .order_by(Session.started_at.desc())
        .limit(5)
    )
    recent_sessions = list(sessions_result.scalars().all())

    return LearnerProfileSummary(
        learner=learner,
        weak_phonemes=weak_phonemes,
        weak_grammar_patterns=weak_grammar,
        known_word_count=known_count,
        avoided_word_count=avoided_count,
        next_curriculum_items=curriculum,
        recent_sessions=recent_sessions,
    )


# ── Write operations ──────────────────────────────────────────────────────────

async def create_learner(db: AsyncSession, data: LearnerCreate) -> Learner:
    learner = Learner(
        id=str(uuid.uuid4()),
        name=data.name,
        email=data.email,
        native_language=data.native_language,
        target_language=data.target_language,
        cefr_level=data.cefr_level,
    )
    db.add(learner)
    await db.flush()
    logger.info("learner.created", learner_id=learner.id, language=data.target_language)
    return learner


async def create_session(
    db: AsyncSession, learner_id: str, target_language: str
) -> Session:
    learner = await get_learner(db, learner_id)
    if not learner:
        raise ValueError(f"Learner {learner_id} not found")

    thread_id = str(uuid.uuid4())
    session = Session(
        id=str(uuid.uuid4()),
        learner_id=learner_id,
        langgraph_thread_id=thread_id,
        cefr_level_at_start=learner.cefr_level,
    )
    db.add(session)
    await db.flush()

    # Update learner streak
    await _update_streak(db, learner)

    logger.info("session.created", session_id=session.id, learner_id=learner_id)
    return session


async def close_session(
    db: AsyncSession,
    session_id: str,
    final_cefr: str,
    duration_seconds: int,
    turns: int,
    avg_pronunciation: float | None,
    grammar_error_count: int,
    new_words_used: int,
) -> None:
    """Called when a WebSocket disconnects — finalises the session record."""
    await db.execute(
        update(Session)
        .where(Session.id == session_id)
        .values(
            ended_at=datetime.now(timezone.utc),
            cefr_level_at_end=final_cefr,
            duration_seconds=duration_seconds,
            turns=turns,
            avg_pronunciation_score=avg_pronunciation,
            grammar_error_count=grammar_error_count,
            new_words_used=new_words_used,
        )
    )

    # Update learner's total session time and CEFR level
    session_result = await db.execute(select(Session).where(Session.id == session_id))
    session = session_result.scalar_one_or_none()
    if session:
        await db.execute(
            update(Learner)
            .where(Learner.id == session.learner_id)
            .values(
                cefr_level=final_cefr,
                total_session_minutes=Learner.total_session_minutes + (duration_seconds // 60),
            )
        )

    logger.info("session.closed", session_id=session_id, final_cefr=final_cefr, turns=turns)


async def upsert_phoneme_score(
    db: AsyncSession,
    learner_id: str,
    phoneme: str,
    new_score: float,
) -> None:
    """Update or insert a phoneme score using exponential moving average."""
    result = await db.execute(
        select(PhonemeScore).where(
            PhonemeScore.learner_id == learner_id,
            PhonemeScore.phoneme == phoneme,
        )
    )
    existing = result.scalar_one_or_none()

    if existing:
        # EMA blend: new evidence gets 30% weight
        alpha = 0.3
        blended = alpha * new_score + (1 - alpha) * existing.score
        existing.score = round(blended, 4)
        existing.sample_count += 1
        existing.last_updated = datetime.now(timezone.utc)
    else:
        db.add(PhonemeScore(
            learner_id=learner_id,
            phoneme=phoneme,
            score=round(new_score, 4),
            sample_count=1,
        ))


async def upsert_word_record(
    db: AsyncSession,
    learner_id: str,
    word: str,
    correct_delta: int = 0,
    incorrect_delta: int = 0,
    mark_known: bool = False,
    mark_avoided: bool = False,
    new_ef: float | None = None,
    next_review: datetime | None = None,
) -> None:
    result = await db.execute(
        select(WordRecord).where(
            WordRecord.learner_id == learner_id,
            WordRecord.word == word,
        )
    )
    existing = result.scalar_one_or_none()

    if existing:
        existing.correct_uses += correct_delta
        existing.incorrect_uses += incorrect_delta
        if mark_known:
            existing.is_known = True
        if mark_avoided:
            existing.is_avoided = True
        if new_ef is not None:
            existing.easiness_factor = new_ef
        if next_review is not None:
            existing.next_review_date = next_review
    else:
        db.add(WordRecord(
            learner_id=learner_id,
            word=word,
            correct_uses=max(0, correct_delta),
            incorrect_uses=max(0, incorrect_delta),
            is_known=mark_known,
            is_avoided=mark_avoided,
            easiness_factor=new_ef or 2.5,
            next_review_date=next_review,
        ))


async def upsert_grammar_pattern(
    db: AsyncSession,
    learner_id: str,
    pattern_type: str,
    language: str,
) -> None:
    result = await db.execute(
        select(GrammarPattern).where(
            GrammarPattern.learner_id == learner_id,
            GrammarPattern.pattern_type == pattern_type,
        )
    )
    existing = result.scalar_one_or_none()

    if existing:
        existing.error_count += 1
        existing.last_seen = datetime.now(timezone.utc)
    else:
        db.add(GrammarPattern(
            learner_id=learner_id,
            pattern_type=pattern_type,
            language=language,
            error_count=1,
        ))


async def add_curriculum_item(
    db: AsyncSession,
    learner_id: str,
    item_type: str,
    content: str,
    priority: int = 5,
) -> None:
    # Don't add duplicates
    result = await db.execute(
        select(CurriculumItem).where(
            CurriculumItem.learner_id == learner_id,
            CurriculumItem.content == content,
            CurriculumItem.mastered == False,
        )
    )
    if result.scalar_one_or_none():
        return

    db.add(CurriculumItem(
        learner_id=learner_id,
        item_type=item_type,
        content=content,
        priority=priority,
    ))


# ── Internal helpers ──────────────────────────────────────────────────────────

async def _update_streak(db: AsyncSession, learner: Learner) -> None:
    """Increment streak if last session was yesterday; reset if gap > 1 day."""
    today = datetime.now(timezone.utc).date()
    if learner.last_session_date:
        last_date = learner.last_session_date.date()
        delta_days = (today - last_date).days
        if delta_days == 1:
            learner.streak_days += 1
        elif delta_days > 1:
            learner.streak_days = 1
        # Same day: no change
    else:
        learner.streak_days = 1

    learner.last_session_date = datetime.now(timezone.utc)
