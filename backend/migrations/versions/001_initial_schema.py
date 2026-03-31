"""Initial schema — all tables

Revision ID: 001
Revises:
Create Date: 2025-01-01 00:00:00.000000
"""
from alembic import op
import sqlalchemy as sa

revision = "001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "learners",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("name", sa.String(120), nullable=False),
        sa.Column("email", sa.String(255), nullable=False, unique=True),
        sa.Column("native_language", sa.String(10), default="en"),
        sa.Column("target_language", sa.String(10), default="es"),
        sa.Column("cefr_level", sa.String(4), default="A2"),
        sa.Column("total_session_minutes", sa.Integer(), default=0),
        sa.Column("streak_days", sa.Integer(), default=0),
        sa.Column("last_session_date", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_learners_email", "learners", ["email"])

    op.create_table(
        "sessions",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("learner_id", sa.String(), sa.ForeignKey("learners.id"), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("duration_seconds", sa.Integer(), default=0),
        sa.Column("turns", sa.Integer(), default=0),
        sa.Column("avg_pronunciation_score", sa.Float(), nullable=True),
        sa.Column("grammar_error_count", sa.Integer(), default=0),
        sa.Column("new_words_used", sa.Integer(), default=0),
        sa.Column("cefr_level_at_start", sa.String(4), nullable=False),
        sa.Column("cefr_level_at_end", sa.String(4), nullable=True),
        sa.Column("langgraph_thread_id", sa.String(), nullable=False, unique=True),
        sa.Column("turn_log", sa.Text(), default="[]"),
    )
    op.create_index("ix_sessions_learner_id", "sessions", ["learner_id"])
    op.create_index("ix_sessions_thread_id", "sessions", ["langgraph_thread_id"])

    op.create_table(
        "phoneme_scores",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("learner_id", sa.String(), sa.ForeignKey("learners.id"), nullable=False),
        sa.Column("phoneme", sa.String(10), nullable=False),
        sa.Column("score", sa.Float(), default=0.5),
        sa.Column("sample_count", sa.Integer(), default=0),
        sa.Column("last_updated", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_phoneme_scores_learner", "phoneme_scores", ["learner_id"])

    op.create_table(
        "word_records",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("learner_id", sa.String(), sa.ForeignKey("learners.id"), nullable=False),
        sa.Column("word", sa.String(120), nullable=False),
        sa.Column("correct_uses", sa.Integer(), default=0),
        sa.Column("incorrect_uses", sa.Integer(), default=0),
        sa.Column("is_known", sa.Boolean(), default=False),
        sa.Column("is_avoided", sa.Boolean(), default=False),
        sa.Column("next_review_date", sa.DateTime(timezone=True), nullable=True),
        sa.Column("easiness_factor", sa.Float(), default=2.5),
    )
    op.create_index("ix_word_records_learner", "word_records", ["learner_id"])

    op.create_table(
        "grammar_patterns",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("learner_id", sa.String(), sa.ForeignKey("learners.id"), nullable=False),
        sa.Column("pattern_type", sa.String(80), nullable=False),
        sa.Column("language", sa.String(10), nullable=False),
        sa.Column("error_count", sa.Integer(), default=1),
        sa.Column("last_seen", sa.DateTime(timezone=True), nullable=False),
        sa.Column("next_drill_date", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_grammar_patterns_learner", "grammar_patterns", ["learner_id"])

    op.create_table(
        "curriculum_items",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("learner_id", sa.String(), sa.ForeignKey("learners.id"), nullable=False),
        sa.Column("item_type", sa.String(40), nullable=False),
        sa.Column("content", sa.String(200), nullable=False),
        sa.Column("priority", sa.Integer(), default=5),
        sa.Column("introduced", sa.Boolean(), default=False),
        sa.Column("mastered", sa.Boolean(), default=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_curriculum_learner", "curriculum_items", ["learner_id"])


def downgrade() -> None:
    op.drop_table("curriculum_items")
    op.drop_table("grammar_patterns")
    op.drop_table("word_records")
    op.drop_table("phoneme_scores")
    op.drop_table("sessions")
    op.drop_table("learners")
