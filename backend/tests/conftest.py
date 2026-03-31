"""
Shared pytest fixtures and test configuration.

Design:
- All tests use in-memory SQLite — no file cleanup needed.
- LLM/STT/TTS calls are mocked by default so tests run fully offline.
- Audio fixtures use tiny synthetic WAV files.
"""
import asyncio
import io
import json
import wave
from typing import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio

# ── Env override BEFORE any app imports ──────────────────────────────────────
import os
os.environ.setdefault("ANTHROPIC_API_KEY", "sk-ant-test-placeholder")
os.environ.setdefault("OPENAI_API_KEY", "sk-test-placeholder")
os.environ.setdefault("ELEVENLABS_API_KEY", "test-placeholder")
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///:memory:")
os.environ.setdefault("ENVIRONMENT", "testing")
os.environ.setdefault("TESTING", "true")

from models.schemas import TranscriptionResult


# ── Event loop ────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def event_loop():
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


# ── In-memory test database ───────────────────────────────────────────────────

@pytest_asyncio.fixture(scope="function")
async def test_db_engine():
    from sqlalchemy.ext.asyncio import create_async_engine
    from models.database import Base
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    await engine.dispose()


@pytest_asyncio.fixture(scope="function")
async def db_session(test_db_engine):
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
    factory = async_sessionmaker(test_db_engine, expire_on_commit=False)
    async with factory() as session:
        yield session
        await session.rollback()


# ── Sample data ───────────────────────────────────────────────────────────────

@pytest_asyncio.fixture
async def sample_learner(db_session):
    from models.database import Learner
    learner = Learner(
        id="test-learner-001",
        name="Test Learner",
        email="test@example.com",
        native_language="en",
        target_language="es",
        cefr_level="A2",
    )
    db_session.add(learner)
    await db_session.commit()
    return learner


# ── Audio fixtures ────────────────────────────────────────────────────────────

@pytest.fixture
def silent_wav_bytes() -> bytes:
    """1 second of silence at 16kHz mono — valid WAV for Whisper tests."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 16000)
    return buf.getvalue()


@pytest.fixture
def sample_transcription() -> TranscriptionResult:
    return TranscriptionResult(
        text="Hola, me llamo María y tengo veinte años.",
        language="es",
        confidence=0.91,
        word_timestamps=[
            {"word": "Hola", "start": 0.0, "end": 0.3, "probability": 0.97},
            {"word": "me", "start": 0.4, "end": 0.5, "probability": 0.95},
            {"word": "llamo", "start": 0.5, "end": 0.8, "probability": 0.88},
            {"word": "María", "start": 0.9, "end": 1.2, "probability": 0.93},
            {"word": "tengo", "start": 1.5, "end": 1.8, "probability": 0.85},
            {"word": "veinte", "start": 1.9, "end": 2.2, "probability": 0.82},
            {"word": "años", "start": 2.3, "end": 2.6, "probability": 0.90},
        ],
        duration_seconds=2.8,
    )


@pytest.fixture
def transcription_with_errors() -> TranscriptionResult:
    return TranscriptionResult(
        text="Yo estar muy cansado hoy.",
        language="es",
        confidence=0.85,
        word_timestamps=[
            {"word": "Yo", "start": 0.0, "end": 0.2, "probability": 0.99},
            {"word": "estar", "start": 0.3, "end": 0.6, "probability": 0.85},
            {"word": "muy", "start": 0.7, "end": 0.9, "probability": 0.93},
            {"word": "cansado", "start": 1.0, "end": 1.4, "probability": 0.88},
        ],
        duration_seconds=2.0,
    )


# ── Mock LLMs ─────────────────────────────────────────────────────────────────

@pytest.fixture
def mock_grammar_llm():
    response = json.dumps({
        "overall_score": 0.75,
        "errors": [{"type": "ser_estar_confusion", "original": "estar",
                    "corrected": "estoy", "explanation": "Use estar conjugated."}],
        "error_patterns": ["ser_estar_confusion"],
        "feedback": "Watch ser vs estar.",
    })
    mock = AsyncMock()
    mock.ainvoke = AsyncMock(return_value=MagicMock(content=response))
    return mock


@pytest.fixture
def mock_perfect_grammar_llm():
    response = json.dumps({
        "overall_score": 0.96, "errors": [],
        "error_patterns": [], "feedback": "Excellent!",
    })
    mock = AsyncMock()
    mock.ainvoke = AsyncMock(return_value=MagicMock(content=response))
    return mock


@pytest.fixture
def mock_response_llm():
    mock = AsyncMock()
    mock.ainvoke = AsyncMock(
        return_value=MagicMock(content="¡Muy bien! ¿Cuántos años tienes?")
    )
    return mock
