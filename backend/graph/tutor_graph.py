"""
LangGraph Graph — Adaptive Language Tutor

Graph structure:
  START
    └─► transcribe_audio
          └─► [fan-out via Send API]
                ├─► pronunciation_node  ─┐
                ├─► grammar_node        ─┼─► aggregate_scores
                └─► vocabulary_node     ─┘
                                            └─► route_difficulty
                                                  ├─► level_up_node
                                                  ├─► drill_node
                                                  └─► continue_node
                                                        └─► generate_response
                                                              └─► persist_state
                                                                    └─► END

Key LangGraph features used:
- Typed state (TypedDict) with Annotated reducers for fan-out merge
- Send API for true parallel agent execution
- Checkpointer (AsyncSqliteSaver) for full session persistence and resumption
- Conditional edges for adaptive routing
"""
from __future__ import annotations

import asyncio
import base64
import io
import uuid
from typing import Annotated, Any, Literal

import structlog
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.checkpoint.aiosqlite import AsyncSqliteSaver
from langgraph.types import Send
from typing_extensions import TypedDict

from agents.grammar_agent import run_grammar_agent
from agents.pronunciation_agent import run_pronunciation_agent
from agents.vocabulary_agent import run_vocabulary_agent
from config import get_settings
from models.schemas import (
    GrammarResult, PronunciationResult, TranscriptionResult, VocabularyResult,
)
from utils.llm import build_llm
from utils.speech import transcribe_audio, synthesise_speech

logger = structlog.get_logger(__name__)
settings = get_settings()


# ── Graph State ───────────────────────────────────────────────────────────────

class AgentScore(TypedDict, total=False):
    pronunciation: PronunciationResult
    grammar: GrammarResult
    vocabulary: VocabularyResult


class TutorState(TypedDict):
    # Session context
    session_id: str
    learner_id: str
    turn_number: int
    target_language: str
    native_language: str
    cefr_level: str

    # Raw input
    audio_bytes: bytes | None
    audio_b64: str | None

    # Transcription
    transcription: TranscriptionResult | None

    # Learner profile snapshot (loaded at session start)
    phoneme_scores: dict[str, float]
    known_words: set[str]
    word_records: dict[str, dict]
    grammar_patterns: list[str]
    curriculum_queue: list[dict[str, Any]]

    # Per-turn agent outputs — Annotated with dict merger for fan-out
    agent_scores: Annotated[AgentScore, lambda a, b: {**a, **b}]

    # Aggregated results
    composite_score: float | None
    difficulty_action: Literal["level_up", "drill", "continue"] | None
    prompt_vocabulary: list[str]

    # Response
    tutor_response_text: str | None
    tutor_audio_b64: str | None

    # Conversation history (persisted via checkpointer)
    messages: Annotated[list, add_messages]

    # Error signal
    error: str | None


# ── Node implementations ──────────────────────────────────────────────────────

async def transcribe_audio_node(state: TutorState) -> dict:
    """Decode audio and run Whisper STT with word-level timestamps."""
    logger.info("node.transcribe", session=state["session_id"], turn=state["turn_number"])

    try:
        audio_bytes = state.get("audio_bytes")
        if not audio_bytes and state.get("audio_b64"):
            audio_bytes = base64.b64decode(state["audio_b64"])

        if not audio_bytes:
            return {"error": "No audio data received", "transcription": None}

        transcription = await transcribe_audio(
            audio_bytes=audio_bytes,
            language=state["target_language"],
        )

        logger.info("node.transcribe.complete", text=transcription.text[:80])
        return {"transcription": transcription, "error": None}

    except Exception as exc:
        logger.error("node.transcribe.error", error=str(exc))
        return {"error": f"Transcription failed: {exc}", "transcription": None}


def fan_out_agents(state: TutorState) -> list[Send]:
    """
    LangGraph Send API — dispatch all three agents in parallel.
    Each Send creates an independent execution branch that merges
    back into the graph via the Annotated reducer on agent_scores.
    """
    if state.get("error") or not state.get("transcription"):
        return []

    return [
        Send("pronunciation_node", state),
        Send("grammar_node", state),
        Send("vocabulary_node", state),
    ]


async def pronunciation_node(state: TutorState) -> dict:
    """Branch 1 of parallel fan-out."""
    from agents.pronunciation_agent import run_pronunciation_agent

    result = await run_pronunciation_agent(
        transcription=state["transcription"],
        target_language=state["target_language"],
        learner_phoneme_scores=state.get("phoneme_scores", {}),
    )
    return {"agent_scores": {"pronunciation": result.result}}


async def grammar_node(state: TutorState) -> dict:
    """Branch 2 of parallel fan-out."""
    result = await run_grammar_agent(
        transcript=state["transcription"].text,
        target_language=state["target_language"],
        cefr_level=state["cefr_level"],
        native_language=state.get("native_language", "en"),
        known_patterns=state.get("grammar_patterns", []),
    )
    return {"agent_scores": {"grammar": result.result}}


async def vocabulary_node(state: TutorState) -> dict:
    """Branch 3 of parallel fan-out."""
    result = await run_vocabulary_agent(
        transcript=state["transcription"].text,
        target_language=state["target_language"],
        prompt_vocabulary=state.get("prompt_vocabulary", []),
        known_words=state.get("known_words", set()),
        word_records=state.get("word_records", {}),
    )
    return {"agent_scores": {"vocabulary": result.result}}


async def aggregate_scores_node(state: TutorState) -> dict:
    """
    Fan-in: merge agent scores into a weighted composite.

    Weighting rationale (tunable via curriculum config):
    - Grammar: 40% — errors block communication; most important at lower CEFR
    - Pronunciation: 35% — heavily impacts intelligibility
    - Vocabulary: 25% — coverage matters but partial credit is valid
    """
    scores = state.get("agent_scores", {})

    grammar_score = getattr(scores.get("grammar"), "overall_score", 0.7) if scores.get("grammar") else 0.7
    pronunciation_score = getattr(scores.get("pronunciation"), "overall_score", 0.7) if scores.get("pronunciation") else 0.7
    vocabulary_score = getattr(scores.get("vocabulary"), "coverage_score", 0.7) if scores.get("vocabulary") else 0.7

    # Calibrate weights to CEFR level
    cefr = state.get("cefr_level", "A2")
    if cefr in ("A1", "A2"):
        # At beginner level, pronunciation matters more (intelligibility first)
        weights = {"grammar": 0.35, "pronunciation": 0.40, "vocabulary": 0.25}
    elif cefr in ("B1", "B2"):
        weights = {"grammar": 0.40, "pronunciation": 0.35, "vocabulary": 0.25}
    else:
        # Advanced: grammar precision and vocabulary richness matter more
        weights = {"grammar": 0.40, "pronunciation": 0.25, "vocabulary": 0.35}

    composite = (
        grammar_score * weights["grammar"]
        + pronunciation_score * weights["pronunciation"]
        + vocabulary_score * weights["vocabulary"]
    )

    logger.info(
        "node.aggregate",
        composite=round(composite, 3),
        grammar=round(grammar_score, 3),
        pronunciation=round(pronunciation_score, 3),
        vocabulary=round(vocabulary_score, 3),
    )

    return {"composite_score": round(composite, 3)}


def route_difficulty(state: TutorState) -> Literal["level_up_node", "drill_node", "continue_node"]:
    """
    Conditional edge — decides which branch to take based on composite score.
    Thresholds are configurable in Settings.
    """
    score = state.get("composite_score", 0.7)

    if score >= settings.mastery_threshold:
        logger.info("node.route", action="level_up", score=score)
        return "level_up_node"
    elif score < settings.struggle_threshold:
        logger.info("node.route", action="drill", score=score)
        return "drill_node"
    else:
        logger.info("node.route", action="continue", score=score)
        return "continue_node"


async def level_up_node(state: TutorState) -> dict:
    """Advance CEFR level and update curriculum queue."""
    cefr_levels = settings.cefr_levels
    current_idx = cefr_levels.index(state["cefr_level"]) if state["cefr_level"] in cefr_levels else 1
    new_level = cefr_levels[min(current_idx + 1, len(cefr_levels) - 1)]

    logger.info("node.level_up", from_level=state["cefr_level"], to_level=new_level)
    return {
        "cefr_level": new_level,
        "difficulty_action": "level_up",
    }


async def drill_node(state: TutorState) -> dict:
    """Select the highest-priority weak pattern to drill."""
    grammar_scores = state.get("agent_scores", {}).get("grammar")
    patterns = getattr(grammar_scores, "error_patterns", []) if grammar_scores else []

    logger.info("node.drill", patterns=patterns[:3])
    return {
        "difficulty_action": "drill",
        "prompt_vocabulary": state.get("prompt_vocabulary", []),
    }


async def continue_node(state: TutorState) -> dict:
    """Steady progress — advance through curriculum normally."""
    return {"difficulty_action": "continue"}


async def generate_response_node(state: TutorState) -> dict:
    """
    Generate the tutor's next dialogue turn using the LLM.

    The prompt weaves together:
    - What the learner just said (transcript)
    - Their scores and specific errors
    - The difficulty action (level up / drill / continue)
    - Curriculum context (what to introduce next)
    - Conversation history for coherent multi-turn dialogue
    """
    logger.info("node.generate_response", action=state.get("difficulty_action"))

    transcript = state["transcription"].text if state.get("transcription") else ""
    scores = state.get("agent_scores", {})
    action = state.get("difficulty_action", "continue")
    cefr = state.get("cefr_level", "A2")
    language = state.get("target_language", "es")

    # Build error summary for injection into prompt
    grammar_errors = []
    if scores.get("grammar"):
        grammar_errors = [e.get("corrected", "") for e in getattr(scores["grammar"], "errors", [])]

    pronunciation_feedback = ""
    if scores.get("pronunciation"):
        pronunciation_feedback = getattr(scores["pronunciation"], "feedback", "")

    curriculum_next = state.get("curriculum_queue", [{}])[0].get("content", "general conversation")

    system = f"""You are a warm, encouraging {_language_name(language)} language tutor.
The learner's CEFR level is {cefr}. You are having a natural conversation in {_language_name(language)}.

Current task: {action}
Next curriculum topic to introduce: {curriculum_next}

Rules:
- Respond ENTIRELY in {_language_name(language)} (except for corrections which can be bilingual).
- Keep your response to 2–3 sentences maximum.
- Correct errors naturally, embedded in your response (not as a list).
- If action is 'level_up', mention that they're doing really well and introduce a slightly harder concept.
- If action is 'drill', gently repeat/rephrase to elicit the target structure again.
- Always end with a follow-up question to keep the conversation going.
"""

    user_content = f"Learner just said: \"{transcript}\""
    if grammar_errors:
        user_content += f"\nGrammar corrections needed: {'; '.join(grammar_errors[:2])}"
    if pronunciation_feedback and "excellent" not in pronunciation_feedback.lower():
        user_content += f"\nPronunciation note: {pronunciation_feedback}"

    llm = build_llm()
    from langchain_core.messages import HumanMessage, SystemMessage
    response = await llm.ainvoke([
        SystemMessage(content=system),
        *state.get("messages", []),
        HumanMessage(content=user_content),
    ])

    tutor_text = response.content.strip()
    logger.info("node.generate_response.complete", response_preview=tutor_text[:80])

    # Generate TTS audio
    tutor_audio = await synthesise_speech(
        text=tutor_text,
        language=language,
    )

    return {
        "tutor_response_text": tutor_text,
        "tutor_audio_b64": base64.b64encode(tutor_audio).decode() if tutor_audio else "",
        "messages": [
            {"role": "user", "content": transcript},
            {"role": "assistant", "content": tutor_text},
        ],
    }


async def persist_state_node(state: TutorState) -> dict:
    """
    Write turn results back to the learner profile.
    The LangGraph checkpointer handles graph state automatically;
    this node handles the domain-level learner profile writes.
    """
    logger.info(
        "node.persist",
        session=state["session_id"],
        turn=state["turn_number"],
        composite=state.get("composite_score"),
    )
    # In a real deployment this would call the DB service
    # Kept lightweight here — the API layer handles the actual DB writes
    return {"turn_number": state.get("turn_number", 1) + 1}


def _language_name(code: str) -> str:
    names = {
        "es": "Spanish", "fr": "French", "de": "German", "it": "Italian",
        "pt": "Portuguese", "ja": "Japanese", "zh": "Mandarin", "ko": "Korean",
    }
    return names.get(code, code.upper())


# ── Graph construction ────────────────────────────────────────────────────────

def build_tutor_graph(checkpointer=None) -> StateGraph:
    """
    Assemble the LangGraph StateGraph.

    Pass a checkpointer to enable session persistence.
    Example:
        async with AsyncSqliteSaver.from_conn_string("./data/checkpoints.db") as cp:
            graph = build_tutor_graph(checkpointer=cp)
            app = graph.compile()
    """
    builder = StateGraph(TutorState)

    # Register all nodes
    builder.add_node("transcribe_audio", transcribe_audio_node)
    builder.add_node("pronunciation_node", pronunciation_node)
    builder.add_node("grammar_node", grammar_node)
    builder.add_node("vocabulary_node", vocabulary_node)
    builder.add_node("aggregate_scores", aggregate_scores_node)
    builder.add_node("level_up_node", level_up_node)
    builder.add_node("drill_node", drill_node)
    builder.add_node("continue_node", continue_node)
    builder.add_node("generate_response", generate_response_node)
    builder.add_node("persist_state", persist_state_node)

    # Entry point
    builder.add_edge(START, "transcribe_audio")

    # Fan-out via Send API (parallel agent execution)
    builder.add_conditional_edges(
        "transcribe_audio",
        fan_out_agents,
        ["pronunciation_node", "grammar_node", "vocabulary_node"],
    )

    # Fan-in: all three agents converge on aggregate_scores
    builder.add_edge("pronunciation_node", "aggregate_scores")
    builder.add_edge("grammar_node", "aggregate_scores")
    builder.add_edge("vocabulary_node", "aggregate_scores")

    # Conditional difficulty routing
    builder.add_conditional_edges(
        "aggregate_scores",
        route_difficulty,
        {
            "level_up_node": "level_up_node",
            "drill_node": "drill_node",
            "continue_node": "continue_node",
        },
    )

    # All difficulty branches converge on response generation
    builder.add_edge("level_up_node", "generate_response")
    builder.add_edge("drill_node", "generate_response")
    builder.add_edge("continue_node", "generate_response")

    # Persist and end
    builder.add_edge("generate_response", "persist_state")
    builder.add_edge("persist_state", END)

    return builder.compile(checkpointer=checkpointer)
