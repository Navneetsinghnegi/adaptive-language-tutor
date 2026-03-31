"""
Unit tests for the learner profile service layer.

Tests the business logic in api/learner_service.py in isolation
from the HTTP layer — pure async DB operations using the in-memory
SQLite fixture from conftest.py.
"""
from datetime import datetime, timedelta, timezone

import pytest
import pytest_asyncio

from models.database import Learner, Session, PhonemeScore, WordRecord, GrammarPattern


class TestLearnerService:

    @pytest.mark.asyncio
    async def test_create_learner(self, db_session):
        from api.learner_service import create_learner
        from models.schemas import LearnerCreate

        data = LearnerCreate(
            name="Test Learner",
            email="new@example.com",
            native_language="en",
            target_language="fr",
            cefr_level="B1",
        )
        learner = await create_learner(db_session, data)

        assert learner.id is not None
        assert learner.name == "Test Learner"
        assert learner.target_language == "fr"
        assert learner.cefr_level == "B1"
        assert learner.streak_days == 1  # First session sets streak to 1

    @pytest.mark.asyncio
    async def test_get_learner_by_email(self, db_session, sample_learner):
        from api.learner_service import get_learner_by_email

        found = await get_learner_by_email(db_session, sample_learner.email)
        assert found is not None
        assert found.id == sample_learner.id

    @pytest.mark.asyncio
    async def test_get_learner_by_email_not_found(self, db_session):
        from api.learner_service import get_learner_by_email

        result = await get_learner_by_email(db_session, "nobody@nowhere.com")
        assert result is None

    @pytest.mark.asyncio
    async def test_create_session(self, db_session, sample_learner):
        from api.learner_service import create_session

        session = await create_session(db_session, sample_learner.id, "es")

        assert session.id is not None
        assert session.learner_id == sample_learner.id
        assert session.langgraph_thread_id is not None
        assert session.cefr_level_at_start == sample_learner.cefr_level

    @pytest.mark.asyncio
    async def test_create_session_invalid_learner(self, db_session):
        from api.learner_service import create_session

        with pytest.raises(ValueError, match="not found"):
            await create_session(db_session, "nonexistent-id", "es")

    @pytest.mark.asyncio
    async def test_load_phoneme_scores_empty(self, db_session, sample_learner):
        from api.learner_service import load_phoneme_scores

        scores = await load_phoneme_scores(db_session, sample_learner.id)
        assert scores == {}

    @pytest.mark.asyncio
    async def test_upsert_phoneme_score_creates_new(self, db_session, sample_learner):
        from api.learner_service import upsert_phoneme_score, load_phoneme_scores

        await upsert_phoneme_score(db_session, sample_learner.id, "ɾ", 0.72)
        await db_session.commit()

        scores = await load_phoneme_scores(db_session, sample_learner.id)
        assert "ɾ" in scores
        assert scores["ɾ"] == pytest.approx(0.72, abs=0.01)

    @pytest.mark.asyncio
    async def test_upsert_phoneme_score_ema_blend(self, db_session, sample_learner):
        """Second upsert should blend via EMA (α=0.3), not overwrite."""
        from api.learner_service import upsert_phoneme_score, load_phoneme_scores

        # First score: 0.80
        await upsert_phoneme_score(db_session, sample_learner.id, "r", 0.80)
        await db_session.commit()

        # Second score: 0.40 (bad session)
        await upsert_phoneme_score(db_session, sample_learner.id, "r", 0.40)
        await db_session.commit()

        scores = await load_phoneme_scores(db_session, sample_learner.id)
        # Expected EMA: 0.3 * 0.40 + 0.7 * 0.80 = 0.12 + 0.56 = 0.68
        assert abs(scores["r"] - 0.68) < 0.02, (
            f"Expected ~0.68 after EMA blend, got {scores['r']}"
        )

    @pytest.mark.asyncio
    async def test_upsert_word_record_creates(self, db_session, sample_learner):
        from api.learner_service import upsert_word_record, load_word_records

        await upsert_word_record(
            db_session, sample_learner.id, "hablar",
            correct_delta=1, new_ef=2.5
        )
        await db_session.commit()

        records = await load_word_records(db_session, sample_learner.id)
        assert "hablar" in records
        assert records["hablar"]["correct_uses"] == 1

    @pytest.mark.asyncio
    async def test_upsert_word_record_mark_known(self, db_session, sample_learner):
        from api.learner_service import upsert_word_record, load_known_words

        await upsert_word_record(
            db_session, sample_learner.id, "hablar",
            correct_delta=1, mark_known=True
        )
        await db_session.commit()

        known = await load_known_words(db_session, sample_learner.id)
        assert "hablar" in known

    @pytest.mark.asyncio
    async def test_upsert_grammar_pattern_creates(self, db_session, sample_learner):
        from api.learner_service import upsert_grammar_pattern, load_grammar_patterns

        await upsert_grammar_pattern(
            db_session, sample_learner.id, "ser_estar_confusion", "es"
        )
        await db_session.commit()

        patterns = await load_grammar_patterns(db_session, sample_learner.id)
        assert "ser_estar_confusion" in patterns

    @pytest.mark.asyncio
    async def test_upsert_grammar_pattern_increments_count(self, db_session, sample_learner):
        from api.learner_service import upsert_grammar_pattern
        from sqlalchemy import select

        # Add same pattern twice
        await upsert_grammar_pattern(db_session, sample_learner.id, "word_order", "es")
        await db_session.commit()
        await upsert_grammar_pattern(db_session, sample_learner.id, "word_order", "es")
        await db_session.commit()

        result = await db_session.execute(
            select(GrammarPattern).where(
                GrammarPattern.learner_id == sample_learner.id,
                GrammarPattern.pattern_type == "word_order",
            )
        )
        pattern = result.scalar_one_or_none()
        assert pattern is not None
        assert pattern.error_count == 2

    @pytest.mark.asyncio
    async def test_streak_increments_on_consecutive_days(self, db_session):
        from api.learner_service import create_learner, create_session
        from models.schemas import LearnerCreate
        from sqlalchemy import select

        data = LearnerCreate(
            name="Streak Test",
            email="streak@test.com",
            native_language="en",
            target_language="es",
            cefr_level="A2",
        )
        learner = await create_learner(db_session, data)
        await db_session.commit()

        # Simulate last session was yesterday
        yesterday = datetime.now(timezone.utc) - timedelta(days=1)
        learner.last_session_date = yesterday
        learner.streak_days = 5
        await db_session.commit()

        # New session today should increment streak
        await create_session(db_session, learner.id, "es")
        await db_session.commit()

        result = await db_session.execute(
            select(Learner).where(Learner.id == learner.id)
        )
        updated = result.scalar_one()
        assert updated.streak_days == 6

    @pytest.mark.asyncio
    async def test_streak_resets_after_gap(self, db_session):
        from api.learner_service import create_learner, create_session
        from models.schemas import LearnerCreate
        from sqlalchemy import select

        data = LearnerCreate(
            name="Gap Test",
            email="gap@test.com",
            native_language="en",
            target_language="de",
            cefr_level="A1",
        )
        learner = await create_learner(db_session, data)
        await db_session.commit()

        # Simulate last session was 3 days ago (gap)
        three_days_ago = datetime.now(timezone.utc) - timedelta(days=3)
        learner.last_session_date = three_days_ago
        learner.streak_days = 10
        await db_session.commit()

        # New session today should reset streak to 1
        await create_session(db_session, learner.id, "de")
        await db_session.commit()

        result = await db_session.execute(
            select(Learner).where(Learner.id == learner.id)
        )
        updated = result.scalar_one()
        assert updated.streak_days == 1

    @pytest.mark.asyncio
    async def test_load_curriculum_queue_returns_ordered(self, db_session, sample_learner):
        from api.learner_service import add_curriculum_item, load_curriculum_queue

        # Add items out of order
        await add_curriculum_item(db_session, sample_learner.id, "grammar", "Subjunctive", priority=3)
        await add_curriculum_item(db_session, sample_learner.id, "vocab", "Discourse markers", priority=1)
        await add_curriculum_item(db_session, sample_learner.id, "phoneme", "Trill-r", priority=2)
        await db_session.commit()

        queue = await load_curriculum_queue(db_session, sample_learner.id)

        # Should come back in priority order (1 = highest priority)
        priorities = [item["priority"] for item in queue]
        assert priorities == sorted(priorities)

    @pytest.mark.asyncio
    async def test_add_curriculum_item_no_duplicates(self, db_session, sample_learner):
        from api.learner_service import add_curriculum_item, load_curriculum_queue

        content = "Present subjunctive"
        await add_curriculum_item(db_session, sample_learner.id, "grammar", content)
        await add_curriculum_item(db_session, sample_learner.id, "grammar", content)  # Duplicate
        await db_session.commit()

        queue = await load_curriculum_queue(db_session, sample_learner.id)
        matching = [i for i in queue if i["content"] == content]
        assert len(matching) == 1, "Duplicate curriculum items should be deduplicated"
