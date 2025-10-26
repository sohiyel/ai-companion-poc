"""create fact tables"""

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision = "0001_create_fact_tables"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "user_facts",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("user_id", sa.String(length=255), nullable=False),
        sa.Column("fact_type", sa.String(length=100), nullable=False),
        sa.Column("fact_category", sa.String(length=100), nullable=True),
        sa.Column("fact_key", sa.String(length=255), nullable=False),
        sa.Column("fact_value", sa.Text(), nullable=False),
        sa.Column(
            "confidence_score", sa.Float(), nullable=False, server_default=sa.text("0.5")
        ),
        sa.Column(
            "extraction_count", sa.Integer(), nullable=False, server_default=sa.text("1")
        ),
        sa.Column(
            "last_extracted", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column(
            "last_updated", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column("source_conversation_id", sa.String(length=255), nullable=True),
        sa.Column("extraction_context", sa.Text(), nullable=True),
        sa.UniqueConstraint("user_id", "fact_type", "fact_key", name="_user_fact_unique"),
    )
    op.create_index(
        "idx_user_facts_user_type",
        "user_facts",
        ["user_id", "fact_type"],
    )
    op.create_index(
        "idx_user_facts_confidence",
        "user_facts",
        ["confidence_score"],
    )
    op.create_index(
        "idx_user_facts_updated",
        "user_facts",
        ["last_updated"],
    )

    op.create_table(
        "fact_history",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("fact_id", sa.Integer(), sa.ForeignKey("user_facts.id"), nullable=False),
        sa.Column("confidence_before", sa.Float(), nullable=False),
        sa.Column("confidence_after", sa.Float(), nullable=False),
        sa.Column("change_reason", sa.String(length=100), nullable=False),
        sa.Column("change_details", sa.Text(), nullable=True),
        sa.Column("conversation_id", sa.String(length=255), nullable=True),
        sa.Column(
            "timestamp", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )
    op.create_index(
        "idx_fact_history_fact",
        "fact_history",
        ["fact_id"],
    )
    op.create_index(
        "idx_fact_history_timestamp",
        "fact_history",
        ["timestamp"],
    )


def downgrade() -> None:
    op.drop_index("idx_fact_history_timestamp", table_name="fact_history")
    op.drop_index("idx_fact_history_fact", table_name="fact_history")
    op.drop_table("fact_history")

    op.drop_index("idx_user_facts_updated", table_name="user_facts")
    op.drop_index("idx_user_facts_confidence", table_name="user_facts")
    op.drop_index("idx_user_facts_user_type", table_name="user_facts")
    op.drop_table("user_facts")
