"""
Pydantic schemas — strict validation boundary between API layer and business logic.
Separate from ORM models so they can evolve independently.
"""
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, EmailStr, Field


# ── Learner ──────────────────────────────────────────────────────────────────

class LearnerCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    email: EmailStr
    native_language: str = Field(default="en", min_length=2, max_length=10)
    target_language: str = Field(default="es", min_length=2, max_length=10)
    cefr_level: str = Field(default="A2", pattern="^(A1|A2|B1|B2|C1|C2)$")


class LearnerResponse(BaseModel):
    id: str
    name: str
    email: str
    native_language: str
    target_language: str
    cefr_level: str
    total_session_minutes: int
    streak_days: int
    last_session_date: datetime | None
    created_at: datetime

    model_config = {"from_attributes": True}


# ── Session ──────────────────────────────────────────────────────────────────

class SessionCreate(BaseModel):
    learner_id: str
    target_language: str = "es"


class SessionResponse(BaseModel):
    id: str
    learner_id: str
    langgraph_thread_id: str
    started_at: datetime
    ended_at: datetime | None
    turns: int
    cefr_level_at_start: str
    cefr_level_at_end: str | None

    model_config = {"from_attributes": True}


# ── Audio & transcription ─────────────────────────────────────────────────────

class TranscriptionResult(BaseModel):
    text: str
    language: str
    confidence: float = Field(ge=0.0, le=1.0)
    word_timestamps: list[dict[str, Any]] = Field(default_factory=list)
    duration_seconds: float


# ── Agent scoring results ─────────────────────────────────────────────────────

class PronunciationResult(BaseModel):
    overall_score: float = Field(ge=0.0, le=1.0)
    phoneme_scores: dict[str, float]   # IPA phoneme → score
    problem_phonemes: list[str]
    feedback: str


class GrammarResult(BaseModel):
    overall_score: float = Field(ge=0.0, le=1.0)
    errors: list[dict[str, str]]       # [{"type": "ser_estar", "original": "...", "corrected": "..."}]
    error_patterns: list[str]          # categorised error type names
    feedback: str


class VocabularyResult(BaseModel):
    words_used: list[str]
    new_words: list[str]               # used correctly for the first time
    avoided_targets: list[str]         # words in prompt that learner avoided
    coverage_score: float = Field(ge=0.0, le=1.0)
    feedback: str


class TurnScore(BaseModel):
    """Aggregated result for a single conversation turn."""
    pronunciation: PronunciationResult
    grammar: GrammarResult
    vocabulary: VocabularyResult
    composite_score: float = Field(ge=0.0, le=1.0)
    difficulty_action: Literal["level_up", "drill", "continue"]


# ── LangGraph turn I/O ────────────────────────────────────────────────────────

class TurnInput(BaseModel):
    session_id: str
    learner_id: str
    audio_b64: str = Field(..., description="Base64-encoded WAV/WebM audio chunk")
    turn_number: int = Field(ge=1)


class TurnOutput(BaseModel):
    turn_number: int
    transcript: str
    scores: TurnScore
    tutor_response_text: str
    tutor_audio_b64: str               # Base64-encoded MP3 from ElevenLabs
    cefr_level: str
    session_summary: dict[str, Any] | None = None  # Populated on session end


# ── WebSocket messages ────────────────────────────────────────────────────────

class WSMessage(BaseModel):
    type: Literal[
        "audio_chunk",
        "turn_result",
        "session_start",
        "session_end",
        "error",
        "heartbeat",
    ]
    payload: dict[str, Any] = Field(default_factory=dict)


# ── Learner profile summary ───────────────────────────────────────────────────

class LearnerProfileSummary(BaseModel):
    learner: LearnerResponse
    weak_phonemes: list[dict[str, Any]]
    weak_grammar_patterns: list[dict[str, Any]]
    known_word_count: int
    avoided_word_count: int
    next_curriculum_items: list[dict[str, Any]]
    recent_sessions: list[SessionResponse]
