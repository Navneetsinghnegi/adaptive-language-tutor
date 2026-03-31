"""
Test suite for the Voice Language Tutor backend.

Tests are organised by layer:
  - Unit tests for each agent (pronunciation, grammar, vocabulary)
  - Integration tests for the LangGraph graph pipeline
  - API smoke tests for the FastAPI endpoints

All tests use mocked LLM/STT/TTS calls so they run offline
without API keys in CI/CD environments.
"""
import asyncio
import base64
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from models.schemas import TranscriptionResult


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_transcription():
    return TranscriptionResult(
        text="Hola, me llamo María y tengo veinte años.",
        language="es",
        confidence=0.91,
        word_timestamps=[
            {"word": "Hola", "start": 0.0, "end": 0.3, "probability": 0.97},
            {"word": "me", "start": 0.4, "end": 0.5, "probability": 0.95},
            {"word": "llamo", "start": 0.5, "end": 0.8, "probability": 0.88},
            {"word": "María", "start": 0.9, "end": 1.2, "probability": 0.93},
            {"word": "y", "start": 1.3, "end": 1.4, "probability": 0.99},
            {"word": "tengo", "start": 1.5, "end": 1.8, "probability": 0.85},
            {"word": "veinte", "start": 1.9, "end": 2.2, "probability": 0.82},
            {"word": "años", "start": 2.3, "end": 2.6, "probability": 0.90},
        ],
        duration_seconds=2.8,
    )


@pytest.fixture
def learner_phoneme_scores():
    return {
        "ɾ": 0.72,  # tap-r — moderate
        "r": 0.45,  # trill-r — weak
        "ʎ": 0.68,  # ll-sound — moderate
    }


@pytest.fixture
def mock_llm_response():
    """Returns a mock LLM that emits pre-canned JSON grammar analysis."""
    grammar_json = json.dumps({
        "overall_score": 0.82,
        "errors": [
            {
                "type": "verb_conjugation",
                "original": "tengo veinte años",
                "corrected": "tengo veinte años",
                "explanation": "Correct usage of tener for age.",
            }
        ],
        "error_patterns": [],
        "feedback": "Great effort! Your sentence structure is solid.",
    })
    mock = AsyncMock()
    mock.ainvoke = AsyncMock(return_value=MagicMock(content=grammar_json))
    return mock


# ── Pronunciation Agent Tests ─────────────────────────────────────────────────

class TestPronunciationAgent:
    @pytest.mark.asyncio
    async def test_basic_scoring(self, sample_transcription, learner_phoneme_scores):
        from agents.pronunciation_agent import run_pronunciation_agent

        result = await run_pronunciation_agent(
            transcription=sample_transcription,
            target_language="es",
            learner_phoneme_scores=learner_phoneme_scores,
        )

        assert result.result.overall_score > 0
        assert result.result.overall_score <= 1.0
        assert isinstance(result.result.phoneme_scores, dict)
        assert isinstance(result.result.feedback, str)
        assert len(result.result.feedback) > 0

    @pytest.mark.asyncio
    async def test_detects_ll_phoneme(self, sample_transcription, learner_phoneme_scores):
        """'llamo' in the transcript should trigger ʎ phoneme detection."""
        from agents.pronunciation_agent import run_pronunciation_agent

        result = await run_pronunciation_agent(
            transcription=sample_transcription,
            target_language="es",
            learner_phoneme_scores=learner_phoneme_scores,
        )
        # 'llamo' contains 'll' → ʎ should appear in phoneme scores
        assert "ʎ" in result.result.phoneme_scores

    @pytest.mark.asyncio
    async def test_ema_blends_with_prior(self, sample_transcription):
        """New session score should blend with prior via EMA (α=0.3)."""
        from agents.pronunciation_agent import run_pronunciation_agent

        prior = {"ʎ": 0.4}  # Weak prior
        result = await run_pronunciation_agent(
            transcription=sample_transcription,
            target_language="es",
            learner_phoneme_scores=prior,
        )

        # Blended score should be between Whisper confidence and prior
        if "ʎ" in result.result.phoneme_scores:
            blended = result.result.phoneme_scores["ʎ"]
            assert 0.3 < blended < 1.0  # Not pegged to either extreme

    @pytest.mark.asyncio
    async def test_graceful_with_empty_timestamps(self):
        """Agent should not crash when word_timestamps is empty."""
        from agents.pronunciation_agent import run_pronunciation_agent

        transcription = TranscriptionResult(
            text="Buenos días",
            language="es",
            confidence=0.8,
            word_timestamps=[],
            duration_seconds=1.0,
        )

        result = await run_pronunciation_agent(
            transcription=transcription,
            target_language="es",
            learner_phoneme_scores={},
        )
        assert result.result.overall_score == pytest.approx(0.8, abs=0.05)

    def test_feedback_excellent_at_high_score(self):
        from agents.pronunciation_agent import _generate_feedback

        feedback = _generate_feedback([], "es", 0.92, "test")
        assert "excellent" in feedback.lower() or "clear" in feedback.lower()

    def test_feedback_targets_worst_phoneme(self):
        from agents.pronunciation_agent import _generate_feedback

        feedback = _generate_feedback(["r", "ɾ"], "es", 0.50, "test")
        # Should mention trill-r since it comes first in problem list
        assert "r" in feedback.lower() or "rolled" in feedback.lower() or "trill" in feedback.lower()


# ── Grammar Agent Tests ───────────────────────────────────────────────────────

class TestGrammarAgent:
    @pytest.mark.asyncio
    async def test_returns_valid_result(self, mock_llm_response):
        from agents.grammar_agent import run_grammar_agent

        with patch("agents.grammar_agent._build_llm", return_value=mock_llm_response):
            result = await run_grammar_agent(
                transcript="Hola, me llamo María y tengo veinte años.",
                target_language="es",
                cefr_level="A2",
            )

        assert 0.0 <= result.result.overall_score <= 1.0
        assert isinstance(result.result.errors, list)
        assert isinstance(result.result.error_patterns, list)
        assert isinstance(result.result.feedback, str)

    @pytest.mark.asyncio
    async def test_identifies_new_patterns(self, mock_llm_response):
        """Patterns not in known_patterns should appear in new_patterns."""
        # Modify mock to return a specific error pattern
        grammar_json = json.dumps({
            "overall_score": 0.65,
            "errors": [],
            "error_patterns": ["ser_estar_confusion"],
            "feedback": "Watch your use of ser vs estar.",
        })
        mock_llm_response.ainvoke = AsyncMock(
            return_value=MagicMock(content=grammar_json)
        )

        from agents.grammar_agent import run_grammar_agent

        with patch("agents.grammar_agent._build_llm", return_value=mock_llm_response):
            result = await run_grammar_agent(
                transcript="Estoy cansado hoy.",
                target_language="es",
                cefr_level="A2",
                known_patterns=[],  # Empty — all patterns are new
            )

        assert "ser_estar_confusion" in result.new_patterns

    @pytest.mark.asyncio
    async def test_graceful_on_malformed_json(self):
        """Agent should return a fallback result if LLM returns invalid JSON."""
        bad_mock = AsyncMock()
        bad_mock.ainvoke = AsyncMock(return_value=MagicMock(content="not valid json {{"))

        from agents.grammar_agent import run_grammar_agent

        with patch("agents.grammar_agent._build_llm", return_value=bad_mock):
            result = await run_grammar_agent(
                transcript="Algo.",
                target_language="es",
                cefr_level="A1",
            )

        # Should not raise; should return fallback
        assert result.result.overall_score == pytest.approx(0.7)
        assert result.result.errors == []


# ── Vocabulary Agent Tests ────────────────────────────────────────────────────

class TestVocabularyAgent:
    @pytest.mark.asyncio
    async def test_detects_used_words(self):
        from agents.vocabulary_agent import run_vocabulary_agent

        result = await run_vocabulary_agent(
            transcript="Hola me llamo María tengo veinte años",
            target_language="es",
            prompt_vocabulary=["llamo", "tengo", "años"],
            known_words=set(),
            word_records={},
        )

        assert len(result.result.words_used) > 0
        assert result.result.coverage_score > 0.5

    @pytest.mark.asyncio
    async def test_marks_word_known_at_threshold(self):
        """A word used 3 times should be marked known."""
        from agents.vocabulary_agent import run_vocabulary_agent
        from config import get_settings

        settings = get_settings()

        # Simulate word already used (threshold - 1) times
        existing_records = {
            "llamo": {"correct_uses": settings.known_word_uses - 1, "easiness_factor": 2.5, "interval_days": 1}
        }

        result = await run_vocabulary_agent(
            transcript="me llamo Pedro",
            target_language="es",
            prompt_vocabulary=["llamo"],
            known_words=set(),
            word_records=existing_records,
        )

        llamo_update = next((u for u in result.word_updates if u.word == "llamo"), None)
        assert llamo_update is not None
        assert llamo_update.mark_known is True

    @pytest.mark.asyncio
    async def test_detects_avoided_words(self):
        from agents.vocabulary_agent import run_vocabulary_agent

        result = await run_vocabulary_agent(
            transcript="yo soy estudiante",      # Doesn't use 'llamo'
            target_language="es",
            prompt_vocabulary=["llamo", "soy"],  # 'llamo' was expected
            known_words=set(),
            word_records={},
        )

        assert "llamo" in result.result.avoided_targets

    def test_sm2_advances_interval_on_success(self):
        from agents.vocabulary_agent import sm2_next_review

        ef, interval, _ = sm2_next_review(easiness_factor=2.5, interval_days=6, quality=5)
        assert interval > 6  # Good recall → longer interval

    def test_sm2_resets_interval_on_failure(self):
        from agents.vocabulary_agent import sm2_next_review

        ef, interval, _ = sm2_next_review(easiness_factor=2.5, interval_days=21, quality=1)
        assert interval == 1  # Failure → reset to 1 day

    def test_sm2_ef_floor(self):
        from agents.vocabulary_agent import sm2_next_review

        ef, _, _ = sm2_next_review(easiness_factor=1.3, interval_days=1, quality=0)
        assert ef >= 1.3  # EF cannot go below 1.3


# ── LangGraph Graph Tests ─────────────────────────────────────────────────────

class TestTutorGraph:
    def test_graph_compiles_without_error(self):
        from graph.tutor_graph import build_tutor_graph

        graph = build_tutor_graph(checkpointer=None)
        assert graph is not None

    def test_graph_has_expected_nodes(self):
        from graph.tutor_graph import build_tutor_graph

        graph = build_tutor_graph(checkpointer=None)
        node_names = set(graph.nodes.keys())

        expected = {
            "transcribe_audio",
            "pronunciation_node",
            "grammar_node",
            "vocabulary_node",
            "aggregate_scores",
            "level_up_node",
            "drill_node",
            "continue_node",
            "generate_response",
            "persist_state",
        }
        assert expected.issubset(node_names)

    def test_route_difficulty_level_up(self):
        from graph.tutor_graph import route_difficulty

        state = {"composite_score": 0.92, "cefr_level": "A2"}
        assert route_difficulty(state) == "level_up_node"

    def test_route_difficulty_drill(self):
        from graph.tutor_graph import route_difficulty

        state = {"composite_score": 0.40, "cefr_level": "A2"}
        assert route_difficulty(state) == "drill_node"

    def test_route_difficulty_continue(self):
        from graph.tutor_graph import route_difficulty

        state = {"composite_score": 0.70, "cefr_level": "A2"}
        assert route_difficulty(state) == "continue_node"

    @pytest.mark.asyncio
    async def test_level_up_advances_cefr(self):
        from graph.tutor_graph import level_up_node

        state = {"cefr_level": "A2", "session_id": "test", "learner_id": "test"}
        result = await level_up_node(state)

        assert result["cefr_level"] == "B1"
        assert result["difficulty_action"] == "level_up"

    @pytest.mark.asyncio
    async def test_level_up_caps_at_c2(self):
        from graph.tutor_graph import level_up_node

        state = {"cefr_level": "C2", "session_id": "test", "learner_id": "test"}
        result = await level_up_node(state)

        # Should not go beyond C2
        assert result["cefr_level"] == "C2"

    @pytest.mark.asyncio
    async def test_aggregate_scores_computes_composite(self):
        from graph.tutor_graph import aggregate_scores_node
        from models.schemas import GrammarResult, PronunciationResult, VocabularyResult

        state = {
            "cefr_level": "B1",
            "agent_scores": {
                "pronunciation": PronunciationResult(
                    overall_score=0.80,
                    phoneme_scores={},
                    problem_phonemes=[],
                    feedback="Good",
                ),
                "grammar": GrammarResult(
                    overall_score=0.75,
                    errors=[],
                    error_patterns=[],
                    feedback="Good",
                ),
                "vocabulary": VocabularyResult(
                    words_used=[],
                    new_words=[],
                    avoided_targets=[],
                    coverage_score=0.70,
                    feedback="Good",
                ),
            },
        }

        result = await aggregate_scores_node(state)

        assert "composite_score" in result
        assert 0.0 <= result["composite_score"] <= 1.0
        # Expected: 0.75*0.40 + 0.80*0.35 + 0.70*0.25 = 0.30 + 0.28 + 0.175 = 0.755
        assert result["composite_score"] == pytest.approx(0.755, abs=0.01)


# ── API Smoke Tests ───────────────────────────────────────────────────────────

class TestAPI:
    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient
        from main import app
        return TestClient(app)

    def test_health_endpoint(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"
