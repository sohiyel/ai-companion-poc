"""create memory tables

Revision ID: 0002
Revises: 0001
Create Date: 2025-10-06

"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector

# revision identifiers, used by Alembic.
revision: str = "0002_create_memory_tables"
down_revision: Union[str, None] = "0001_create_fact_tables"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create memory system tables and enable pgvector extension."""

    # Enable pgvector extension
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    # Create conversations table
    op.create_table(
        "conversations",
        sa.Column("id", sa.String(length=255), nullable=False),
        sa.Column("user_id", sa.String(length=255), nullable=False),
        sa.Column("title", sa.String(length=500), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "last_message_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("message_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("metadata", sa.JSON(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )

    # Create indexes for conversations
    op.create_index(
        "idx_conversations_user_id", "conversations", ["user_id"], unique=False
    )
    op.create_index(
        "idx_conversations_last_message",
        "conversations",
        ["user_id", "last_message_at"],
        unique=False,
    )

    # Create conversation_messages table
    op.create_table(
        "conversation_messages",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("conversation_id", sa.String(length=255), nullable=False),
        sa.Column("role", sa.String(length=50), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("embedding", Vector(1536), nullable=True),
        sa.Column(
            "timestamp",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("agent_name", sa.String(length=100), nullable=True),
        sa.Column("routing_confidence", sa.Float(), nullable=True),
        sa.Column("metadata", sa.JSON(), nullable=True),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
    )

    # Create indexes for conversation_messages
    op.create_index(
        "idx_messages_conversation_id",
        "conversation_messages",
        ["conversation_id"],
        unique=False,
    )
    op.create_index(
        "idx_messages_timestamp",
        "conversation_messages",
        ["timestamp"],
        unique=False,
    )
    op.create_index(
        "idx_messages_role", "conversation_messages", ["role"], unique=False
    )

    # Create vector similarity index using ivfflat
    # This index enables fast approximate nearest neighbor search
    # lists=100 is a good starting point for small to medium datasets
    op.execute(
        """
        CREATE INDEX idx_messages_embedding_vector
        ON conversation_messages
        USING ivfflat (embedding vector_cosine_ops)
        WITH (lists = 100)
        """
    )


def downgrade() -> None:
    """Drop memory system tables."""

    # Drop indexes first
    op.drop_index("idx_messages_embedding_vector", table_name="conversation_messages")
    op.drop_index("idx_messages_role", table_name="conversation_messages")
    op.drop_index("idx_messages_timestamp", table_name="conversation_messages")
    op.drop_index("idx_messages_conversation_id", table_name="conversation_messages")

    # Drop tables
    op.drop_table("conversation_messages")

    op.drop_index("idx_conversations_last_message", table_name="conversations")
    op.drop_index("idx_conversations_user_id", table_name="conversations")
    op.drop_table("conversations")

    # Note: We don't drop the vector extension as it might be used elsewhere
