"""
Test suite for the Voice Language Tutor backend.

Tests are organised by layer:
  - Unit tests for individual agents (pronunciation, grammar, vocabulary)
  - Integration tests for the LangGraph pipeline
  - API tests for FastAPI endpoints

Run: pytest tests/ -v --cov=. --cov-report=term-missing
"""
import asyncio
import base64
import json
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio

from models.schemas import TranscriptionResult


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_transcription():
    return TranscriptionResult(
        text="Ayer fui al mercado y compré muchas verduras frescas.",
        language="es",
        confidence=0.92,
        word_timestamps=[
            {"word": "Ayer", "start": 0.0, "end": 0.4, "probability": 0.95},
            {"word": "fui", "start": 0.5, "end": 0.8, "probability": 0.93},
            {"word": "al", "start": 0.9, "end": 1.0, "probability": 0.98},
            {"word": "mercado", "start": 1.1, "end": 1.6, "probability": 0.91},
            {"word": "compré", "start": 1.8, "end": 2.2, "probability": 0.89},
            {"word": "verduras", "start": 2.4, "end": 2.9, "probability": 0.87},
            {"word": "frescas", "start": 3.0, "end": 3.5, "probability": 0.90},
        ],
        duration_seconds=3.5,
    )


@pytest.fixture
def sample_learner_phoneme_scores():
    """Simulates a B1 Spanish learner's phoneme profile — weak on trilled-r."""
    return {
        "ɾ": 0.72,   # tap-r — decent
        "r": 0.41,   # trill-r — weak
        "x": 0.58,   # jota — moderate
        "ʎ": 0.65,   # ll-sound — moderate
        "θ": 0.80,   # castilian theta — good
    }


@pytest.fixture
def sample_word_records():
    return {
        "ir": {"correct_uses": 2, "easiness_factor": 2.5, "interval_days": 1},
        "comprar": {"correct_uses": 5, "easiness_factor": 2.8, "interval_days": 14},
        "mercado": {"correct_uses": 1, "easiness_factor": 2.5, "interval_days": 1},
        "verdura": {"correct_uses": 0, "easiness_factor": 2.5, "interval_days": 1},
    }


# ── Pronunciation Agent Tests ─────────────────────────────────────────────────

class TestPronunciationAgent:

    @pytest.mark.asyncio
    async def test_returns_result_with_scores(self, sample_transcription, sample_learner_phoneme_scores):
        from agents.pronunciation_agent import run_pronunciation_agent

        result = await run_pronunciation_agent(
            transcription=sample_transcription,
            target_language="es",
            learner_phoneme_scores=sample_learner_phoneme_scores,
        )

        assert result.result is not None
        assert 0.0 <= result.result.overall_score <= 1.0
        assert isinstance(result.result.phoneme_scores, dict)
        assert isinstance(result.result.feedback, str)
        assert len(result.result.feedback) > 0

    @pytest.mark.asyncio
    async def test_identifies_weak_trill_r(self, sample_transcription, sample_learner_phoneme_scores):
        from agents.pronunciation_agent import run_pronunciation_agent

        # Give the trill-r a very low prior score
        sample_learner_phoneme_scores["r"] = 0.25

        result = await run_pronunciation_agent(
            transcription=sample_transcription,
            target_language="es",
            learner_phoneme_scores=sample_learner_phoneme_scores,
        )

        # Should flag r as a problem phoneme
        assert "r" in result.result.problem_phonemes or result.result.overall_score < 0.85

    @pytest.mark.asyncio
    async def test_ema_blending_prevents_overreaction(self, sample_learner_phoneme_scores):
        """A single session shouldn't flip a strong phoneme to weak."""
        from agents.pronunciation_agent import _score_phonemes

        # Learner normally scores 0.9 on θ but has a bad recording this turn
        phoneme_map = {"cerveza": ["θ"]}
        word_scores = {"cerveza": 0.3}  # Low confidence this turn
        prior_scores = {"θ": 0.90}

        result = _score_phonemes(phoneme_map, word_scores, prior_scores)

        # EMA (α=0.3): 0.3*0.3 + 0.7*0.9 = 0.72 — should stay above 0.65
        assert result.get("θ", 0.5) > 0.65, "EMA should prevent single bad turn from crashing score"

    @pytest.mark.asyncio
    async def test_score_updates_list_populated(self, sample_transcription, sample_learner_phoneme_scores):
        from agents.pronunciation_agent import run_pronunciation_agent

        result = await run_pronunciation_agent(
            transcription=sample_transcription,
            target_language="es",
            learner_phoneme_scores=sample_learner_phoneme_scores,
        )

        assert isinstance(result.score_updates, list)

    @pytest.mark.asyncio
    async def test_graceful_with_empty_timestamps(self, sample_learner_phoneme_scores):
        from agents.pronunciation_agent import run_pronunciation_agent

        transcription = TranscriptionResult(
            text="Hola",
            language="es",
            confidence=0.75,
            word_timestamps=[],   # Empty — should still return a result
            duration_seconds=0.5,
        )

        result = await run_pronunciation_agent(
            transcription=transcription,
            target_language="es",
            learner_phoneme_scores=sample_learner_phoneme_scores,
        )

        assert result.result is not None
        assert 0.0 <= result.result.overall_score <= 1.0


# ── Grammar Agent Tests ───────────────────────────────────────────────────────

class TestGrammarAgent:

    @pytest.mark.asyncio
    async def test_returns_structured_result(self):
        from agents.grammar_agent import run_grammar_agent

        mock_response_content = json.dumps({
            "overall_score": 0.75,
            "errors": [
                {
                    "type": "ser_estar_confusion",
                    "original": "estoy cansado de siempre",
                    "corrected": "estoy siempre cansado",
                    "explanation": "Adjective placement differs from English word order.",
                }
            ],
            "error_patterns": ["ser_estar_confusion"],
            "feedback": "Good effort! Watch your word order with adjectives.",
        })

        with patch("agents.grammar_agent._build_llm") as mock_llm_factory:
            mock_llm = AsyncMock()
            mock_llm.ainvoke = AsyncMock(return_value=MagicMock(content=mock_response_content))
            mock_llm_factory.return_value = mock_llm

            result = await run_grammar_agent(
                transcript="Ayer fui al mercado y estoy cansado de siempre.",
                target_language="es",
                cefr_level="B1",
            )

        assert result.result.overall_score == 0.75
        assert len(result.result.errors) == 1
        assert result.result.errors[0]["type"] == "ser_estar_confusion"
        assert "ser_estar_confusion" in result.result.error_patterns

    @pytest.mark.asyncio
    async def test_identifies_new_patterns(self):
        from agents.grammar_agent import run_grammar_agent

        mock_response = json.dumps({
            "overall_score": 0.65,
            "errors": [],
            "error_patterns": ["subjunctive_avoidance", "preterite_imperfect"],
            "feedback": "Try using the subjunctive mood.",
        })

        with patch("agents.grammar_agent._build_llm") as mock_llm_factory:
            mock_llm = AsyncMock()
            mock_llm.ainvoke = AsyncMock(return_value=MagicMock(content=mock_response))
            mock_llm_factory.return_value = mock_llm

            result = await run_grammar_agent(
                transcript="Si tengo dinero, voy a la playa.",
                target_language="es",
                cefr_level="B2",
                known_patterns=["preterite_imperfect"],  # Already known
            )

        # Only subjunctive_avoidance is new
        assert "subjunctive_avoidance" in result.new_patterns
        assert "preterite_imperfect" not in result.new_patterns

    @pytest.mark.asyncio
    async def test_graceful_fallback_on_bad_json(self):
        from agents.grammar_agent import run_grammar_agent

        with patch("agents.grammar_agent._build_llm") as mock_llm_factory:
            mock_llm = AsyncMock()
            mock_llm.ainvoke = AsyncMock(return_value=MagicMock(content="This is not JSON"))
            mock_llm_factory.return_value = mock_llm

            result = await run_grammar_agent(
                transcript="Test transcript.",
                target_language="es",
                cefr_level="A2",
            )

        # Should return a safe fallback, not raise
        assert result.result is not None
        assert result.result.overall_score == 0.7
        assert result.result.errors == []

    @pytest.mark.asyncio
    async def test_perfect_transcript_scores_high(self):
        from agents.grammar_agent import run_grammar_agent

        mock_response = json.dumps({
            "overall_score": 0.97,
            "errors": [],
            "error_patterns": [],
            "feedback": "Excellent grammar — you're using complex structures confidently.",
        })

        with patch("agents.grammar_agent._build_llm") as mock_llm_factory:
            mock_llm = AsyncMock()
            mock_llm.ainvoke = AsyncMock(return_value=MagicMock(content=mock_response))
            mock_llm_factory.return_value = mock_llm

            result = await run_grammar_agent(
                transcript="Aunque hubiera sabido la respuesta, no habría contestado.",
                target_language="es",
                cefr_level="C1",
            )

        assert result.result.overall_score >= 0.85
        assert result.result.errors == []


# ── Vocabulary Agent Tests ────────────────────────────────────────────────────

class TestVocabularyAgent:

    @pytest.mark.asyncio
    async def test_detects_new_words(self, sample_word_records):
        from agents.vocabulary_agent import run_vocabulary_agent

        result = await run_vocabulary_agent(
            transcript="Ayer fui al mercado y compré verduras frescas.",
            target_language="es",
            prompt_vocabulary=["mercado", "verdura", "fresco", "comprar"],
            known_words={"ir", "ayer"},
            word_records=sample_word_records,
        )

        # "mercado" and "verdura" are in prompt and used — should appear as new words
        assert result.result.coverage_score > 0.5
        assert isinstance(result.result.new_words, list)

    @pytest.mark.asyncio
    async def test_detects_avoided_vocab(self, sample_word_records):
        from agents.vocabulary_agent import run_vocabulary_agent

        result = await run_vocabulary_agent(
            transcript="Fui a comprar cosas.",   # Avoids "mercado" and "verdura"
            target_language="es",
            prompt_vocabulary=["mercado", "verdura", "fresco"],
            known_words=set(),
            word_records=sample_word_records,
        )

        # Coverage should be low since prompt words weren't used
        assert result.result.coverage_score < 0.5
        assert len(result.result.avoided_targets) > 0

    @pytest.mark.asyncio
    async def test_sm2_increases_interval_on_correct_use(self):
        from agents.vocabulary_agent import sm2_next_review

        ef, interval, next_date = sm2_next_review(
            easiness_factor=2.5,
            interval_days=6,
            quality=5,
        )

        assert interval > 6, "Interval should increase on correct use"
        assert 1.3 <= ef <= 2.5, "EF should stay within bounds"

    @pytest.mark.asyncio
    async def test_sm2_resets_interval_on_failure(self):
        from agents.vocabulary_agent import sm2_next_review

        ef, interval, next_date = sm2_next_review(
            easiness_factor=2.5,
            interval_days=14,
            quality=1,  # Barely recalled
        )

        assert interval == 1, "Interval should reset to 1 on failure"
        assert ef < 2.5, "EF should decrease on failure"

    @pytest.mark.asyncio
    async def test_mark_known_after_threshold(self, sample_word_records):
        from agents.vocabulary_agent import run_vocabulary_agent

        # Give "mercado" exactly 2 correct uses — one more should trigger mark_known
        sample_word_records["mercado"]["correct_uses"] = 2

        result = await run_vocabulary_agent(
            transcript="Fui al mercado ayer.",
            target_language="es",
            prompt_vocabulary=["mercado"],
            known_words=set(),
            word_records=sample_word_records,
        )

        mercado_update = next(
            (u for u in result.word_updates if u.word == "mercado"), None
        )
        assert mercado_update is not None
        assert mercado_update.mark_known is True, "3rd correct use should mark word as known"


# ── LangGraph Graph Tests ─────────────────────────────────────────────────────

class TestTutorGraph:

    def test_graph_compiles_without_error(self):
        from graph.tutor_graph import build_tutor_graph

        graph = build_tutor_graph(checkpointer=None)
        assert graph is not None

    def test_graph_has_required_nodes(self):
        from graph.tutor_graph import build_tutor_graph
        import inspect

        graph = build_tutor_graph(checkpointer=None)
        # The compiled graph should have all our nodes
        node_names = list(graph.get_graph().nodes.keys())

        required = [
            "transcribe_audio",
            "pronunciation_node",
            "grammar_node",
            "vocabulary_node",
            "aggregate_scores",
            "generate_response",
            "persist_state",
        ]
        for node in required:
            assert node in node_names, f"Missing node: {node}"

    @pytest.mark.asyncio
    async def test_route_difficulty_level_up(self):
        from graph.tutor_graph import route_difficulty

        state = {"composite_score": 0.92, "cefr_level": "B1"}
        result = route_difficulty(state)
        assert result == "level_up_node"

    @pytest.mark.asyncio
    async def test_route_difficulty_drill(self):
        from graph.tutor_graph import route_difficulty

        state = {"composite_score": 0.40, "cefr_level": "A2"}
        result = route_difficulty(state)
        assert result == "drill_node"

    @pytest.mark.asyncio
    async def test_route_difficulty_continue(self):
        from graph.tutor_graph import route_difficulty

        state = {"composite_score": 0.72, "cefr_level": "B2"}
        result = route_difficulty(state)
        assert result == "continue_node"

    @pytest.mark.asyncio
    async def test_aggregate_scores_weighted_average(self):
        from graph.tutor_graph import aggregate_scores_node
        from unittest.mock import MagicMock

        pronunciation = MagicMock()
        pronunciation.overall_score = 0.80
        grammar = MagicMock()
        grammar.overall_score = 0.70
        vocabulary = MagicMock()
        vocabulary.coverage_score = 0.90

        state = {
            "cefr_level": "B1",
            "agent_scores": {
                "pronunciation": pronunciation,
                "grammar": grammar,
                "vocabulary": vocabulary,
            },
        }

        result = await aggregate_scores_node(state)
        composite = result["composite_score"]

        # B1 weights: grammar=0.40, pronunciation=0.35, vocabulary=0.25
        expected = 0.70 * 0.40 + 0.80 * 0.35 + 0.90 * 0.25
        assert abs(composite - round(expected, 3)) < 0.01


# ── API Endpoint Tests ────────────────────────────────────────────────────────

class TestAPIEndpoints:

    @pytest_asyncio.fixture
    async def client(self):
        from httpx import AsyncClient, ASGITransport
        from main import app

        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test"
        ) as client:
            yield client

    @pytest.mark.asyncio
    async def test_health_check(self, client):
        response = await client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "version" in data

    @pytest.mark.asyncio
    async def test_create_learner(self, client):
        payload = {
            "name": "Test User",
            "email": f"test-{uuid.uuid4()}@example.com",
            "native_language": "en",
            "target_language": "es",
            "cefr_level": "B1",
        }
        response = await client.post("/learners", json=payload)
        assert response.status_code == 201
        data = response.json()
        assert data["name"] == payload["name"]
        assert data["cefr_level"] == "B1"
        assert "id" in data

    @pytest.mark.asyncio
    async def test_create_learner_duplicate_email(self, client):
        email = f"duplicate-{uuid.uuid4()}@example.com"
        payload = {
            "name": "First User",
            "email": email,
            "native_language": "en",
            "target_language": "fr",
            "cefr_level": "A2",
        }
        # First creation should succeed
        r1 = await client.post("/learners", json=payload)
        assert r1.status_code == 201

        # Second with same email should fail
        r2 = await client.post("/learners", json=payload)
        assert r2.status_code == 409

    @pytest.mark.asyncio
    async def test_get_learner_not_found(self, client):
        response = await client.get(f"/learners/{uuid.uuid4()}")
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_create_session(self, client):
        # First create a learner
        learner_res = await client.post("/learners", json={
            "name": "Session Test",
            "email": f"session-{uuid.uuid4()}@example.com",
            "native_language": "en",
            "target_language": "de",
            "cefr_level": "A1",
        })
        learner_id = learner_res.json()["id"]

        # Create session
        session_res = await client.post("/sessions", json={
            "learner_id": learner_id,
            "target_language": "de",
        })
        assert session_res.status_code == 201
        data = session_res.json()
        assert data["learner_id"] == learner_id
        assert "langgraph_thread_id" in data
        assert data["cefr_level_at_start"] == "A1"
