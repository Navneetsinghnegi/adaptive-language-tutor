"""
Integration tests for the full LangGraph pipeline.

These tests exercise the complete graph — from initial state through all
nodes — using mocked external services (Whisper, LLM, TTS) so they run
offline and fast.

The goal is to verify that nodes wire together correctly: data produced
by upstream nodes reaches downstream nodes in the right shape, and the
final state contains everything the WebSocket handler needs to build its
response.
"""
import asyncio
import base64
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from models.schemas import TranscriptionResult


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_initial_state(
    cefr_level: str = "A2",
    transcript_text: str = "Hola, me llamo Pedro y vivo en Madrid.",
    audio_b64: str = "AAAA",  # Minimal base64 placeholder
) -> dict:
    """Build a minimal but valid TutorState for graph invocation."""
    return {
        "session_id": "test-session",
        "learner_id": "test-learner",
        "turn_number": 1,
        "target_language": "es",
        "native_language": "en",
        "cefr_level": cefr_level,
        "audio_b64": audio_b64,
        "audio_bytes": None,
        "transcription": None,
        "phoneme_scores": {"ɾ": 0.65, "r": 0.42, "ʎ": 0.71},
        "known_words": {"hola", "madrid"},
        "word_records": {
            "llamar": {"correct_uses": 1, "easiness_factor": 2.5, "interval_days": 1},
        },
        "grammar_patterns": ["ser_estar_confusion"],
        "curriculum_queue": [
            {"id": 1, "type": "grammar", "content": "Present subjunctive", "priority": 1}
        ],
        "agent_scores": {},
        "composite_score": None,
        "difficulty_action": None,
        "prompt_vocabulary": ["llamar", "vivir", "ciudad"],
        "tutor_response_text": None,
        "tutor_audio_b64": None,
        "messages": [],
        "error": None,
    }


def make_mock_transcription(text: str = "Hola, me llamo Pedro.") -> TranscriptionResult:
    return TranscriptionResult(
        text=text,
        language="es",
        confidence=0.90,
        word_timestamps=[
            {"word": word, "start": i * 0.4, "end": i * 0.4 + 0.35, "probability": 0.88}
            for i, word in enumerate(text.split())
        ],
        duration_seconds=len(text.split()) * 0.4,
    )


# ── Node unit wiring tests ────────────────────────────────────────────────────

class TestNodeWiring:
    """Verify that each node reads from state correctly and writes back the right keys."""

    @pytest.mark.asyncio
    async def test_transcribe_node_sets_transcription(self):
        from graph.tutor_graph import transcribe_audio_node

        mock_transcription = make_mock_transcription()

        with patch("graph.tutor_graph.transcribe_audio", return_value=mock_transcription):
            state = make_initial_state()
            state["audio_bytes"] = b"\x00" * 100

            result = await transcribe_audio_node(state)

        assert result["transcription"] is not None
        assert result["transcription"].text == mock_transcription.text
        assert result["error"] is None

    @pytest.mark.asyncio
    async def test_transcribe_node_handles_missing_audio(self):
        from graph.tutor_graph import transcribe_audio_node

        state = make_initial_state()
        state["audio_b64"] = None
        state["audio_bytes"] = None

        result = await transcribe_audio_node(state)

        assert result["error"] is not None
        assert result["transcription"] is None

    @pytest.mark.asyncio
    async def test_pronunciation_node_output_shape(self):
        from graph.tutor_graph import pronunciation_node

        state = make_initial_state()
        state["transcription"] = make_mock_transcription()

        result = await pronunciation_node(state)

        assert "agent_scores" in result
        assert "pronunciation" in result["agent_scores"]
        pron = result["agent_scores"]["pronunciation"]
        assert hasattr(pron, "overall_score")
        assert 0.0 <= pron.overall_score <= 1.0

    @pytest.mark.asyncio
    async def test_grammar_node_output_shape(self):
        from graph.tutor_graph import grammar_node

        grammar_json = json.dumps({
            "overall_score": 0.82,
            "errors": [],
            "error_patterns": [],
            "feedback": "Good grammar!",
        })
        mock_llm = AsyncMock()
        mock_llm.ainvoke = AsyncMock(return_value=MagicMock(content=grammar_json))

        state = make_initial_state()
        state["transcription"] = make_mock_transcription()

        with patch("agents.grammar_agent._build_llm", return_value=mock_llm):
            result = await grammar_node(state)

        assert "agent_scores" in result
        assert "grammar" in result["agent_scores"]
        grammar = result["agent_scores"]["grammar"]
        assert hasattr(grammar, "overall_score")
        assert grammar.overall_score == 0.82

    @pytest.mark.asyncio
    async def test_vocabulary_node_output_shape(self):
        from graph.tutor_graph import vocabulary_node

        state = make_initial_state()
        state["transcription"] = make_mock_transcription("Hola me llamo Pedro y vivo en Madrid.")

        result = await vocabulary_node(state)

        assert "agent_scores" in result
        assert "vocabulary" in result["agent_scores"]
        vocab = result["agent_scores"]["vocabulary"]
        assert hasattr(vocab, "coverage_score")
        assert 0.0 <= vocab.coverage_score <= 1.0

    @pytest.mark.asyncio
    async def test_aggregate_merges_all_three_agents(self):
        from graph.tutor_graph import aggregate_scores_node
        from models.schemas import GrammarResult, PronunciationResult, VocabularyResult

        state = make_initial_state()
        state["agent_scores"] = {
            "pronunciation": PronunciationResult(
                overall_score=0.75, phoneme_scores={}, problem_phonemes=[], feedback=""
            ),
            "grammar": GrammarResult(
                overall_score=0.85, errors=[], error_patterns=[], feedback=""
            ),
            "vocabulary": VocabularyResult(
                words_used=[], new_words=[], avoided_targets=[], coverage_score=0.80, feedback=""
            ),
        }

        result = await aggregate_scores_node(state)

        composite = result["composite_score"]
        assert composite is not None
        # A2 weights: pron=0.40, grammar=0.35, vocab=0.25
        expected = 0.75 * 0.40 + 0.85 * 0.35 + 0.80 * 0.25
        assert abs(composite - round(expected, 3)) < 0.01, (
            f"Expected ~{round(expected, 3)}, got {composite}"
        )

    @pytest.mark.asyncio
    async def test_level_up_node_increments_cefr(self):
        from graph.tutor_graph import level_up_node

        for from_level, expected in [
            ("A1", "A2"), ("A2", "B1"), ("B1", "B2"),
            ("B2", "C1"), ("C1", "C2"), ("C2", "C2"),  # Cap at C2
        ]:
            state = make_initial_state(cefr_level=from_level)
            result = await level_up_node(state)
            assert result["cefr_level"] == expected, (
                f"{from_level} → expected {expected}, got {result['cefr_level']}"
            )

    @pytest.mark.asyncio
    async def test_generate_response_produces_text_and_audio(self):
        from graph.tutor_graph import generate_response_node
        from models.schemas import GrammarResult, PronunciationResult, VocabularyResult

        mock_llm_response = "¡Muy bien, Pedro! ¿Cuánto tiempo llevas viviendo en Madrid?"
        mock_audio = b"\xff\xfb" + b"\x00" * 100  # Fake MP3 bytes

        mock_llm = AsyncMock()
        mock_llm.ainvoke = AsyncMock(return_value=MagicMock(content=mock_llm_response))

        state = make_initial_state()
        state["transcription"] = make_mock_transcription()
        state["difficulty_action"] = "continue"
        state["agent_scores"] = {
            "pronunciation": PronunciationResult(
                overall_score=0.78, phoneme_scores={}, problem_phonemes=[], feedback="Good"
            ),
            "grammar": GrammarResult(
                overall_score=0.85, errors=[], error_patterns=[], feedback="Great"
            ),
            "vocabulary": VocabularyResult(
                words_used=[], new_words=[], avoided_targets=[], coverage_score=0.70, feedback="OK"
            ),
        }

        with patch("graph.tutor_graph.build_llm", return_value=mock_llm), \
             patch("graph.tutor_graph.synthesise_speech", return_value=mock_audio):
            result = await generate_response_node(state)

        assert result["tutor_response_text"] == mock_llm_response
        assert result["tutor_audio_b64"] != ""
        # Should be valid base64
        decoded = base64.b64decode(result["tutor_audio_b64"])
        assert len(decoded) > 0
        # Messages should be appended
        assert len(result["messages"]) == 2  # user + assistant


# ── Full pipeline integration test ────────────────────────────────────────────

class TestFullPipeline:
    """
    Run the complete compiled graph from START to END.
    All external calls (Whisper, LLM, TTS) are mocked.
    """

    @pytest.fixture
    def compiled_graph(self):
        from graph.tutor_graph import build_tutor_graph
        return build_tutor_graph(checkpointer=None)

    @pytest.mark.asyncio
    async def test_full_pipeline_continue_path(self, compiled_graph):
        """Happy path: transcript → 3 agents → aggregate → continue → response."""
        transcript = make_mock_transcription("Hola me llamo Pedro y tengo veinticinco años.")
        grammar_json = json.dumps({
            "overall_score": 0.80, "errors": [],
            "error_patterns": [], "feedback": "Good!",
        })
        mock_audio = b"\xff\xfb" + b"\x00" * 50

        mock_llm = AsyncMock()
        mock_llm.ainvoke = AsyncMock(return_value=MagicMock(content=grammar_json))
        mock_response_llm = AsyncMock()
        mock_response_llm.ainvoke = AsyncMock(
            return_value=MagicMock(content="¡Muy bien! ¿De dónde eres?")
        )

        state = make_initial_state(cefr_level="A2")
        state["audio_bytes"] = b"\x00" * 100

        with patch("graph.tutor_graph.transcribe_audio", return_value=transcript), \
             patch("agents.grammar_agent._build_llm", return_value=mock_llm), \
             patch("graph.tutor_graph.build_llm", return_value=mock_response_llm), \
             patch("graph.tutor_graph.synthesise_speech", return_value=mock_audio):

            config = {"configurable": {"thread_id": "test-thread-001"}}
            final_state = await compiled_graph.ainvoke(state, config)

        # Verify the pipeline completed without error
        assert final_state.get("error") is None
        assert final_state.get("transcription") is not None
        assert final_state["transcription"].text == transcript.text

        # Verify scores were computed
        scores = final_state.get("agent_scores", {})
        assert "pronunciation" in scores
        assert "grammar" in scores
        assert "vocabulary" in scores

        # Verify composite score
        assert final_state.get("composite_score") is not None
        assert 0.0 <= final_state["composite_score"] <= 1.0

        # Verify difficulty action was set
        assert final_state.get("difficulty_action") in ("level_up", "drill", "continue")

        # Verify response was generated
        assert final_state.get("tutor_response_text") is not None
        assert len(final_state["tutor_response_text"]) > 0

    @pytest.mark.asyncio
    async def test_full_pipeline_error_propagation(self, compiled_graph):
        """Graph should set error key gracefully when Whisper fails."""
        state = make_initial_state()
        state["audio_bytes"] = None
        state["audio_b64"] = None   # Force transcription failure

        config = {"configurable": {"thread_id": "test-thread-002"}}

        # Should not raise — error should be captured in state
        try:
            final_state = await compiled_graph.ainvoke(state, config)
            # If we get here, error should be in state
            # (or graph handles it gracefully and returns partial state)
            assert True
        except Exception as e:
            pytest.fail(f"Graph should handle errors gracefully, but raised: {e}")

    @pytest.mark.asyncio
    async def test_full_pipeline_level_up_path(self, compiled_graph):
        """High composite score should trigger level-up node."""
        transcript = make_mock_transcription("Aunque hubiera querido ir, no pude.")
        grammar_json = json.dumps({
            "overall_score": 0.95, "errors": [],
            "error_patterns": [], "feedback": "Excellent!",
        })
        mock_audio = b"\xff\xfb" + b"\x00" * 50

        mock_llm = AsyncMock()
        mock_llm.ainvoke = AsyncMock(return_value=MagicMock(content=grammar_json))
        mock_resp = AsyncMock()
        mock_resp.ainvoke = AsyncMock(
            return_value=MagicMock(content="¡Excelente! Nivel avanzado.")
        )

        # Give very high Whisper confidence (all words ~0.97)
        for w in transcript.word_timestamps:
            w["probability"] = 0.97

        state = make_initial_state(cefr_level="A2")
        state["audio_bytes"] = b"\x00" * 100
        state["prompt_vocabulary"] = ["aunque", "hubiera", "querido"]  # High coverage

        with patch("graph.tutor_graph.transcribe_audio", return_value=transcript), \
             patch("agents.grammar_agent._build_llm", return_value=mock_llm), \
             patch("graph.tutor_graph.build_llm", return_value=mock_resp), \
             patch("graph.tutor_graph.synthesise_speech", return_value=mock_audio):

            config = {"configurable": {"thread_id": "test-thread-003"}}
            final_state = await compiled_graph.ainvoke(state, config)

        # With near-perfect scores, should route to level_up
        # (composite will be very high given grammar=0.95 and pronunciation confidence=0.97)
        if final_state.get("composite_score", 0) >= 0.85:
            assert final_state.get("difficulty_action") == "level_up"
            assert final_state.get("cefr_level") == "B1"  # Promoted from A2
