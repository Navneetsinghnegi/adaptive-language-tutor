"""
API Router — Learner and Session endpoints.

Separated from main.py so the router can be independently tested
and versioned (e.g. /v2/learners) without touching the app entry point.
"""
from fastapi import APIRouter, Depends, HTTPException, Query

from api.learner_service import (
    create_learner as svc_create_learner,
    create_session as svc_create_session,
    get_learner,
    get_learner_by_email,
    get_profile_summary,
)
from models.database import get_db
from models.schemas import (
    LearnerCreate,
    LearnerProfileSummary,
    LearnerResponse,
    SessionCreate,
    SessionResponse,
)

router = APIRouter(prefix="/v1", tags=["learners", "sessions"])


# ── Learners ──────────────────────────────────────────────────────────────────

@router.post("/learners", response_model=LearnerResponse, status_code=201)
async def create_learner(data: LearnerCreate, db=Depends(get_db)):
    """
    Create a new learner profile.

    Returns 409 if the email is already registered — callers should
    handle this by fetching the existing learner instead.
    """
    existing = await get_learner_by_email(db, data.email)
    if existing:
        raise HTTPException(status_code=409, detail="Email already registered")
    learner = await svc_create_learner(db, data)
    return learner


@router.get("/learners/{learner_id}", response_model=LearnerResponse)
async def get_learner_endpoint(learner_id: str, db=Depends(get_db)):
    learner = await get_learner(db, learner_id)
    if not learner:
        raise HTTPException(status_code=404, detail="Learner not found")
    return learner


@router.get("/learners/{learner_id}/profile", response_model=LearnerProfileSummary)
async def get_learner_profile(learner_id: str, db=Depends(get_db)):
    """
    Full learner profile including:
    - Weak phonemes and grammar patterns
    - Known/avoided word counts
    - Next curriculum items
    - Recent session history
    """
    summary = await get_profile_summary(db, learner_id)
    if not summary:
        raise HTTPException(status_code=404, detail="Learner not found")
    return summary


# ── Sessions ──────────────────────────────────────────────────────────────────

@router.post("/sessions", response_model=SessionResponse, status_code=201)
async def create_session(data: SessionCreate, db=Depends(get_db)):
    """
    Start a new tutor session.

    Returns the session_id needed to open the WebSocket connection at
    /ws/{session_id}.
    """
    learner = await get_learner(db, data.learner_id)
    if not learner:
        raise HTTPException(status_code=404, detail="Learner not found")
    session = await svc_create_session(db, data.learner_id, data.target_language)
    return session
