"""
FastAPI application entry point.

Key endpoints:
  POST /learners          — Create a learner profile
  GET  /learners/{id}     — Fetch profile with progress summary
  POST /sessions          — Start a new tutor session
  GET  /sessions/{id}     — Resume a session
  WS   /ws/{session_id}   — Real-time voice stream (audio in → audio out)
  GET  /health            — Health check (used by Docker and load balancers)
  GET  /metrics           — Prometheus metrics

WebSocket protocol:
  Client → Server: { "type": "audio_chunk", "payload": { "audio_b64": "...", "turn": 1 } }
  Server → Client: { "type": "turn_result", "payload": TurnOutput }
  Server → Client: { "type": "error", "payload": { "message": "..." } }
"""
import base64
import json
import uuid
from contextlib import asynccontextmanager

import structlog
from fastapi import Depends, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from langgraph.checkpoint.aiosqlite import AsyncSqliteSaver
from prometheus_client import Counter, Histogram, generate_latest
from starlette.responses import Response

from config import get_settings
from graph.tutor_graph import TutorState, build_tutor_graph
from models.database import Learner, Session, get_db, init_db
from models.schemas import (
    LearnerCreate, LearnerResponse, LearnerProfileSummary,
    SessionCreate, SessionResponse, TurnOutput, TurnScore, WSMessage,
)

logger = structlog.get_logger(__name__)
settings = get_settings()

# ── Prometheus metrics ────────────────────────────────────────────────────────
TURN_COUNTER = Counter("tutor_turns_total", "Total conversation turns processed")
TURN_LATENCY = Histogram("tutor_turn_latency_seconds", "End-to-end turn latency")
SESSION_COUNTER = Counter("tutor_sessions_total", "Total sessions started")

# ── Application state ─────────────────────────────────────────────────────────
_checkpointer = None
_compiled_graph = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _checkpointer, _compiled_graph

    logger.info("startup.begin", version=settings.app_version, env=settings.environment)

    # Initialise DB tables
    await init_db()

    # Build LangGraph with persistent checkpointer
    _checkpointer = AsyncSqliteSaver.from_conn_string("./data/checkpoints.db")
    _compiled_graph = build_tutor_graph(checkpointer=_checkpointer)

    logger.info("startup.complete")
    yield

    logger.info("shutdown.begin")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    lifespan=lifespan,
    docs_url="/docs" if settings.debug else None,
    redoc_url="/redoc" if settings.debug else None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Health & metrics ──────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "version": settings.app_version}


@app.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type="text/plain; version=0.0.4")


# ── Learner endpoints ─────────────────────────────────────────────────────────

@app.post("/learners", response_model=LearnerResponse, status_code=201)
async def create_learner(data: LearnerCreate, db=Depends(get_db)):
    existing = await db.execute(
        __import__("sqlalchemy").select(Learner).where(Learner.email == data.email)
    )
    if existing.scalar_one_or_none():
        raise HTTPException(status_code=409, detail="Email already registered")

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
    logger.info("learner.created", learner_id=learner.id)
    return learner


@app.get("/learners/{learner_id}", response_model=LearnerResponse)
async def get_learner(learner_id: str, db=Depends(get_db)):
    from sqlalchemy import select
    result = await db.execute(select(Learner).where(Learner.id == learner_id))
    learner = result.scalar_one_or_none()
    if not learner:
        raise HTTPException(status_code=404, detail="Learner not found")
    return learner


# ── Session endpoints ─────────────────────────────────────────────────────────

@app.post("/sessions", response_model=SessionResponse, status_code=201)
async def create_session(data: SessionCreate, db=Depends(get_db)):
    from sqlalchemy import select
    result = await db.execute(select(Learner).where(Learner.id == data.learner_id))
    learner = result.scalar_one_or_none()
    if not learner:
        raise HTTPException(status_code=404, detail="Learner not found")

    thread_id = str(uuid.uuid4())
    session = Session(
        id=str(uuid.uuid4()),
        learner_id=data.learner_id,
        langgraph_thread_id=thread_id,
        cefr_level_at_start=learner.cefr_level,
    )
    db.add(session)
    await db.flush()

    SESSION_COUNTER.inc()
    logger.info("session.created", session_id=session.id, thread_id=thread_id)
    return session


# ── WebSocket — real-time voice session ───────────────────────────────────────

@app.websocket("/ws/{session_id}")
async def voice_session(websocket: WebSocket, session_id: str, db=Depends(get_db)):
    """
    Real-time bidirectional voice session over WebSocket.

    Protocol:
    1. Client connects with session_id in URL.
    2. Server loads learner profile and LangGraph state.
    3. Client sends audio chunks as base64 JSON messages.
    4. Server runs the graph pipeline and streams back:
       - Transcript text (immediate)
       - Tutor text response
       - TTS audio (base64 MP3)
       - Score breakdown
    5. Connection persists for the duration of the session.
    """
    await websocket.accept()
    logger.info("ws.connected", session_id=session_id)

    # Load session from DB
    from sqlalchemy import select
    result = await db.execute(select(Session).where(Session.id == session_id))
    session = result.scalar_one_or_none()
    if not session:
        await websocket.send_json({"type": "error", "payload": {"message": "Session not found"}})
        await websocket.close()
        return

    # Load learner profile
    learner_result = await db.execute(select(Learner).where(Learner.id == session.learner_id))
    learner = learner_result.scalar_one_or_none()
    if not learner:
        await websocket.send_json({"type": "error", "payload": {"message": "Learner not found"}})
        await websocket.close()
        return

    # Notify client the session is ready
    await websocket.send_json({
        "type": "session_start",
        "payload": {
            "session_id": session_id,
            "learner_name": learner.name,
            "cefr_level": learner.cefr_level,
            "target_language": learner.target_language,
        },
    })

    turn_number = 1

    try:
        while True:
            raw = await websocket.receive_text()
            msg = WSMessage(**json.loads(raw))

            if msg.type == "heartbeat":
                await websocket.send_json({"type": "heartbeat", "payload": {}})
                continue

            if msg.type != "audio_chunk":
                continue

            audio_b64 = msg.payload.get("audio_b64", "")
            if not audio_b64:
                await websocket.send_json({
                    "type": "error",
                    "payload": {"message": "Empty audio payload"},
                })
                continue

            with TURN_LATENCY.time():
                # Build initial state for this turn
                initial_state: TutorState = {
                    "session_id": session_id,
                    "learner_id": learner.id,
                    "turn_number": turn_number,
                    "target_language": learner.target_language,
                    "native_language": learner.native_language,
                    "cefr_level": learner.cefr_level,
                    "audio_b64": audio_b64,
                    "audio_bytes": None,
                    "transcription": None,
                    "phoneme_scores": {},   # TODO: load from DB
                    "known_words": set(),   # TODO: load from DB
                    "word_records": {},     # TODO: load from DB
                    "grammar_patterns": [], # TODO: load from DB
                    "curriculum_queue": [], # TODO: load from DB
                    "agent_scores": {},
                    "composite_score": None,
                    "difficulty_action": None,
                    "prompt_vocabulary": [],
                    "tutor_response_text": None,
                    "tutor_audio_b64": None,
                    "messages": [],
                    "error": None,
                }

                config = {"configurable": {"thread_id": session.langgraph_thread_id}}
                final_state = await _compiled_graph.ainvoke(initial_state, config)

            if final_state.get("error"):
                await websocket.send_json({
                    "type": "error",
                    "payload": {"message": final_state["error"]},
                })
                continue

            # Build response payload
            scores = final_state.get("agent_scores", {})
            pronunciation = scores.get("pronunciation")
            grammar = scores.get("grammar")
            vocabulary = scores.get("vocabulary")

            turn_output = {
                "turn_number": turn_number,
                "transcript": final_state.get("transcription", {}).text if final_state.get("transcription") else "",
                "tutor_response_text": final_state.get("tutor_response_text", ""),
                "tutor_audio_b64": final_state.get("tutor_audio_b64", ""),
                "cefr_level": final_state.get("cefr_level", learner.cefr_level),
                "difficulty_action": final_state.get("difficulty_action"),
                "composite_score": final_state.get("composite_score"),
                "pronunciation_score": getattr(pronunciation, "overall_score", None),
                "grammar_score": getattr(grammar, "overall_score", None),
                "vocabulary_score": getattr(vocabulary, "coverage_score", None),
                "pronunciation_feedback": getattr(pronunciation, "feedback", ""),
                "grammar_feedback": getattr(grammar, "feedback", ""),
                "vocabulary_feedback": getattr(vocabulary, "feedback", ""),
            }

            await websocket.send_json({"type": "turn_result", "payload": turn_output})

            TURN_COUNTER.inc()
            turn_number += 1
            logger.info("ws.turn_complete", session=session_id, turn=turn_number - 1)

    except WebSocketDisconnect:
        logger.info("ws.disconnected", session_id=session_id, turns=turn_number - 1)
    except Exception as exc:
        logger.error("ws.error", session_id=session_id, error=str(exc))
        try:
            await websocket.send_json({"type": "error", "payload": {"message": str(exc)}})
        except Exception:
            pass
