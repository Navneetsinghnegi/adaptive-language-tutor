"""
Database models for the learner profile store.

Design choices:
- SQLite via aiosqlite for zero-infrastructure local dev and Docker deployments.
- Swap `database_url` to Postgres in production without touching model code.
- JSON columns store flexible nested structures (phoneme maps, curriculum queues)
  while keeping the schema stable as the feature set evolves.
"""
import json
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    Column, DateTime, Float, ForeignKey, Integer, String, Text, Boolean,
)
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, relationship

from config import get_settings

settings = get_settings()

engine = create_async_engine(
    settings.database_url,
    echo=settings.debug,
    connect_args={"check_same_thread": False} if "sqlite" in settings.database_url else {},
)

AsyncSessionLocal = async_sessionmaker(
    engine, class_=AsyncSession, expire_on_commit=False
)


class Base(DeclarativeBase):
    pass


class Learner(Base):
    """Top-level learner account — one row per user."""
    __tablename__ = "learners"

    id: str = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    created_at: datetime = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Column(DateTime(timezone=True), onupdate=lambda: datetime.now(timezone.utc))

    # Profile
    name: str = Column(String(120), nullable=False)
    email: str = Column(String(255), unique=True, index=True, nullable=False)
    native_language: str = Column(String(10), default="en")
    target_language: str = Column(String(10), default="es")

    # Current level
    cefr_level: str = Column(String(4), default="A2")
    total_session_minutes: int = Column(Integer, default=0)
    streak_days: int = Column(Integer, default=0)
    last_session_date: datetime | None = Column(DateTime(timezone=True), nullable=True)

    # Relationships
    sessions = relationship("Session", back_populates="learner", cascade="all, delete-orphan")
    phoneme_scores = relationship("PhonemeScore", back_populates="learner", cascade="all, delete-orphan")
    word_records = relationship("WordRecord", back_populates="learner", cascade="all, delete-orphan")
    grammar_patterns = relationship("GrammarPattern", back_populates="learner", cascade="all, delete-orphan")
    curriculum_items = relationship("CurriculumItem", back_populates="learner", cascade="all, delete-orphan")


class Session(Base):
    """A single conversation session — maps to one LangGraph checkpointer thread."""
    __tablename__ = "sessions"

    id: str = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    learner_id: str = Column(String, ForeignKey("learners.id"), nullable=False, index=True)
    started_at: datetime = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    ended_at: datetime | None = Column(DateTime(timezone=True), nullable=True)
    duration_seconds: int = Column(Integer, default=0)

    # Per-session aggregates (computed on session close)
    turns: int = Column(Integer, default=0)
    avg_pronunciation_score: float = Column(Float, nullable=True)
    grammar_error_count: int = Column(Integer, default=0)
    new_words_used: int = Column(Integer, default=0)
    cefr_level_at_start: str = Column(String(4), nullable=False)
    cefr_level_at_end: str = Column(String(4), nullable=True)

    # LangGraph thread ID for resuming sessions
    langgraph_thread_id: str = Column(String, unique=True, index=True)

    # Full turn-by-turn log (JSON array of turn dicts)
    turn_log: str = Column(Text, default="[]")

    learner = relationship("Learner", back_populates="sessions")

    @property
    def turns_parsed(self) -> list[dict[str, Any]]:
        return json.loads(self.turn_log or "[]")


class PhonemeScore(Base):
    """
    Per-phoneme accuracy for a learner.
    Stored as IPA phoneme symbols → rolling average score.
    Updated every session using exponential moving average.
    """
    __tablename__ = "phoneme_scores"

    id: int = Column(Integer, primary_key=True, autoincrement=True)
    learner_id: str = Column(String, ForeignKey("learners.id"), nullable=False, index=True)
    phoneme: str = Column(String(10), nullable=False)   # IPA symbol e.g. "ɾ", "ʎ"
    score: float = Column(Float, default=0.5)            # 0.0–1.0
    sample_count: int = Column(Integer, default=0)
    last_updated: datetime = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    learner = relationship("Learner", back_populates="phoneme_scores")


class WordRecord(Base):
    """
    Tracks every vocabulary item the learner has encountered.
    'known' = used correctly ≥ settings.known_word_uses times.
    'avoided' = appeared in prompts ≥ 3× but never used by learner.
    """
    __tablename__ = "word_records"

    id: int = Column(Integer, primary_key=True, autoincrement=True)
    learner_id: str = Column(String, ForeignKey("learners.id"), nullable=False, index=True)
    word: str = Column(String(120), nullable=False)
    correct_uses: int = Column(Integer, default=0)
    incorrect_uses: int = Column(Integer, default=0)
    is_known: bool = Column(Boolean, default=False)
    is_avoided: bool = Column(Boolean, default=False)
    next_review_date: datetime | None = Column(DateTime(timezone=True), nullable=True)
    easiness_factor: float = Column(Float, default=2.5)  # SM-2 EF

    learner = relationship("Learner", back_populates="word_records")


class GrammarPattern(Base):
    """
    Categorised grammar errors — not raw sentences but error *types*.
    e.g. pattern_type='subjunctive_avoidance', language='es'
    """
    __tablename__ = "grammar_patterns"

    id: int = Column(Integer, primary_key=True, autoincrement=True)
    learner_id: str = Column(String, ForeignKey("learners.id"), nullable=False, index=True)
    pattern_type: str = Column(String(80), nullable=False)  # e.g. 'ser_estar_confusion'
    language: str = Column(String(10), nullable=False)
    error_count: int = Column(Integer, default=1)
    last_seen: datetime = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    next_drill_date: datetime | None = Column(DateTime(timezone=True), nullable=True)

    learner = relationship("Learner", back_populates="grammar_patterns")


class CurriculumItem(Base):
    """
    The curriculum queue — ordered list of what to teach next.
    Populated by the difficulty model, consumed by the response generator.
    """
    __tablename__ = "curriculum_items"

    id: int = Column(Integer, primary_key=True, autoincrement=True)
    learner_id: str = Column(String, ForeignKey("learners.id"), nullable=False, index=True)
    item_type: str = Column(String(40), nullable=False)  # 'grammar', 'vocab', 'phoneme', 'topic'
    content: str = Column(String(200), nullable=False)   # e.g. 'subjunctive present tense'
    priority: int = Column(Integer, default=5)           # 1 (highest) – 10 (lowest)
    introduced: bool = Column(Boolean, default=False)
    mastered: bool = Column(Boolean, default=False)
    created_at: datetime = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    learner = relationship("Learner", back_populates="curriculum_items")


async def init_db() -> None:
    """Create all tables on startup if they don't exist."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def get_db():
    """FastAPI dependency — yields an async session, commits/rolls back automatically."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
