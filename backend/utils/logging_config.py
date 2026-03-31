"""
Logging configuration — structlog with JSON output for production,
pretty-printed coloured output for development.

Usage throughout the app:
    import structlog
    logger = structlog.get_logger(__name__)
    logger.info("event.name", key=value, ...)

All log events include:
- timestamp (ISO 8601)
- level
- logger name
- session_id and learner_id when available (injected via context vars)

In production, pipe JSON logs to your aggregator (Datadog, Loki, CloudWatch).
"""
import logging
import sys
from contextvars import ContextVar
from typing import Any

import structlog

from config import get_settings

settings = get_settings()

# ── Context variables for per-request tracing ────────────────────────────────
# These are set in the WebSocket handler and propagate to all log calls
# within the same async task tree — no need to pass them explicitly.

_session_id: ContextVar[str | None] = ContextVar("session_id", default=None)
_learner_id: ContextVar[str | None] = ContextVar("learner_id", default=None)
_turn_number: ContextVar[int | None] = ContextVar("turn_number", default=None)


def set_log_context(
    session_id: str | None = None,
    learner_id: str | None = None,
    turn_number: int | None = None,
) -> None:
    """Call this at the start of a WebSocket turn to bind context to all logs."""
    if session_id is not None:
        _session_id.set(session_id)
    if learner_id is not None:
        _learner_id.set(learner_id)
    if turn_number is not None:
        _turn_number.set(turn_number)


def _inject_context(logger, method_name, event_dict: dict[str, Any]) -> dict[str, Any]:
    """structlog processor — injects session context into every log event."""
    session_id = _session_id.get()
    learner_id = _learner_id.get()
    turn_number = _turn_number.get()

    if session_id:
        event_dict["session_id"] = session_id
    if learner_id:
        event_dict["learner_id"] = learner_id
    if turn_number is not None:
        event_dict["turn"] = turn_number

    return event_dict


def configure_logging() -> None:
    """
    Call once at application startup (inside `lifespan` in main.py).

    Development: coloured, human-readable output via ConsoleRenderer.
    Production: JSON output for log aggregators.
    """
    log_level = getattr(logging, settings.log_level.upper(), logging.INFO)

    shared_processors = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        _inject_context,
    ]

    if settings.environment == "development" or settings.debug:
        renderer = structlog.dev.ConsoleRenderer(colors=True)
    else:
        renderer = structlog.processors.JSONRenderer()

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.addHandler(handler)
    root_logger.setLevel(log_level)

    # Suppress noisy third-party loggers in production
    if settings.environment != "development":
        for noisy in ["uvicorn.access", "httpx", "httpcore"]:
            logging.getLogger(noisy).setLevel(logging.WARNING)
