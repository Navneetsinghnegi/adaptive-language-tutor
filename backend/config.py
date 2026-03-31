"""
Central configuration — all secrets and tunables come from environment variables.
Pydantic Settings validates types and provides IDE-friendly access throughout the app.
"""
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # ── App ──────────────────────────────────────────────────────────────────
    app_name: str = "Adaptive Voice Language Tutor"
    app_version: str = "1.0.0"
    environment: Literal["development", "staging", "production"] = "development"
    debug: bool = False
    log_level: str = "INFO"

    # ── API keys ─────────────────────────────────────────────────────────────
    openai_api_key: SecretStr = Field(..., description="OpenAI key for Whisper + GPT-4o")
    anthropic_api_key: SecretStr = Field(..., description="Claude for LLM backbone")
    elevenlabs_api_key: SecretStr = Field(..., description="ElevenLabs TTS")
    elevenlabs_voice_id: str = "EXAVITQu4vr4xnSDxMaL"  # Default: Bella (warm, native cadence)

    # ── LLM settings ─────────────────────────────────────────────────────────
    llm_provider: Literal["anthropic", "openai"] = "anthropic"
    llm_model: str = "claude-sonnet-4-20250514"
    llm_temperature: float = 0.7
    llm_max_tokens: int = 1024

    # ── Whisper ───────────────────────────────────────────────────────────────
    whisper_model_size: Literal["tiny", "base", "small", "medium", "large-v3"] = "base"
    whisper_device: Literal["cpu", "cuda", "auto"] = "auto"
    whisper_compute_type: str = "int8"  # Quantised for CPU efficiency

    # ── Audio ────────────────────────────────────────────────────────────────
    audio_sample_rate: int = 16000
    audio_chunk_duration_ms: int = 30
    vad_threshold: float = 0.5
    silence_timeout_ms: int = 1500

    # ── Database ─────────────────────────────────────────────────────────────
    database_url: str = "sqlite+aiosqlite:///./data/tutor.db"
    redis_url: str = "redis://localhost:6379/0"

    # ── Adaptive learning ────────────────────────────────────────────────────
    cefr_levels: list[str] = ["A1", "A2", "B1", "B2", "C1", "C2"]
    default_cefr_level: str = "A2"
    mastery_threshold: float = 0.85   # Score above this → level-up candidate
    struggle_threshold: float = 0.55  # Score below this → drill weak spot
    known_word_uses: int = 3          # Correct uses before word enters known set
    spaced_repetition_base_days: int = 1  # SM-2 starting interval

    # ── Supported languages ───────────────────────────────────────────────────
    supported_languages: list[str] = ["es", "fr", "de", "it", "pt", "ja", "zh", "ko"]
    default_target_language: str = "es"

    # ── CORS ─────────────────────────────────────────────────────────────────
    cors_origins: list[str] = ["http://localhost:3000", "http://localhost:5173"]

    # ── Rate limiting ─────────────────────────────────────────────────────────
    rate_limit_requests_per_minute: int = 60


@lru_cache
def get_settings() -> Settings:
    """Cached singleton — import this throughout the app."""
    return Settings()
