"""
Speech utilities — Whisper STT and ElevenLabs TTS.

Both are thin async wrappers that abstract the underlying libraries so
the graph nodes stay clean and the implementations can be swapped
(e.g. local Whisper ↔ Whisper API) without touching graph code.
"""
from __future__ import annotations

import io
import tempfile
from pathlib import Path

import structlog

from config import get_settings
from models.schemas import TranscriptionResult

logger = structlog.get_logger(__name__)
settings = get_settings()

# Lazy-loaded to avoid slow import at module level
_whisper_model = None
_eleven_client = None


def _get_whisper():
    global _whisper_model
    if _whisper_model is None:
        try:
            from faster_whisper import WhisperModel
            device = settings.whisper_device if settings.whisper_device != "auto" else "cpu"
            _whisper_model = WhisperModel(
                settings.whisper_model_size,
                device=device,
                compute_type=settings.whisper_compute_type,
            )
            logger.info("whisper.loaded", model=settings.whisper_model_size, device=device)
        except ImportError:
            logger.warning("faster_whisper.not_available, falling back to openai-whisper")
            import whisper
            _whisper_model = whisper.load_model(settings.whisper_model_size)
    return _whisper_model


def _get_eleven_client():
    global _eleven_client
    if _eleven_client is None:
        from elevenlabs.client import ElevenLabs
        _eleven_client = ElevenLabs(
            api_key=settings.elevenlabs_api_key.get_secret_value()
        )
    return _eleven_client


async def transcribe_audio(
    audio_bytes: bytes,
    language: str,
) -> TranscriptionResult:
    """
    Transcribe audio bytes using faster-whisper.

    Returns word-level timestamps which the pronunciation agent uses
    to score individual phonemes.

    Args:
        audio_bytes: Raw audio data (WAV or WebM format)
        language: ISO 639-1 target language code

    Returns:
        TranscriptionResult with full transcript and word timestamps
    """
    import asyncio

    def _sync_transcribe() -> TranscriptionResult:
        model = _get_whisper()

        # Write to a temp file — Whisper requires a file path or file-like object
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        try:
            # faster-whisper returns a generator; we materialise it
            segments, info = model.transcribe(
                tmp_path,
                language=language,
                word_timestamps=True,
                vad_filter=True,           # Skip silence regions
                vad_parameters={"min_silence_duration_ms": 500},
            )

            full_text = ""
            word_timestamps = []
            total_confidence = 0.0
            word_count = 0

            for segment in segments:
                full_text += segment.text
                if segment.words:
                    for word in segment.words:
                        word_timestamps.append({
                            "word": word.word.strip(),
                            "start": round(word.start, 3),
                            "end": round(word.end, 3),
                            "probability": round(word.probability, 3),
                        })
                        total_confidence += word.probability
                        word_count += 1

            avg_confidence = total_confidence / word_count if word_count > 0 else 0.8
            duration = info.duration if hasattr(info, "duration") else 0.0

            return TranscriptionResult(
                text=full_text.strip(),
                language=info.language if hasattr(info, "language") else language,
                confidence=round(avg_confidence, 3),
                word_timestamps=word_timestamps,
                duration_seconds=round(duration, 2),
            )

        finally:
            Path(tmp_path).unlink(missing_ok=True)

    # Run blocking Whisper inference in a thread pool
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _sync_transcribe)


async def synthesise_speech(
    text: str,
    language: str,
    voice_id: str | None = None,
) -> bytes:
    """
    Convert text to speech using ElevenLabs.

    Voice selection strategy:
    - Default voice (Bella) works well for Spanish/French/German.
    - For Japanese/Korean/Mandarin, a different voice_id should be configured.
    - Override voice_id to use language-specific voices from your ElevenLabs library.

    Returns:
        MP3 audio bytes
    """
    import asyncio

    selected_voice = voice_id or settings.elevenlabs_voice_id

    def _sync_tts() -> bytes:
        client = _get_eleven_client()

        audio_generator = client.generate(
            text=text,
            voice=selected_voice,
            model="eleven_turbo_v2",       # Low-latency model
            output_format="mp3_44100_128",
        )

        # Generator → bytes
        return b"".join(audio_generator)

    loop = asyncio.get_event_loop()
    try:
        audio_bytes = await loop.run_in_executor(None, _sync_tts)
        logger.info("tts.complete", text_length=len(text), audio_bytes=len(audio_bytes))
        return audio_bytes
    except Exception as exc:
        logger.error("tts.error", error=str(exc))
        # Return empty bytes — the client will handle missing audio gracefully
        return b""
