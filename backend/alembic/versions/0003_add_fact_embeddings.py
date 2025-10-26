"""add fact embeddings

Revision ID: 0003
Revises: 0002
Create Date: 2025-10-07

"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector

# revision identifiers, used by Alembic.
revision: str = "0003_add_fact_embeddings"
down_revision: Union[str, None] = "0002_create_memory_tables"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add embedding column to user_facts table for semantic search."""

    # Add embedding column to user_facts table
    # Nullable to support existing facts and gradual backfill
    op.add_column(
        "user_facts",
        sa.Column("embedding", Vector(1536), nullable=True),
    )

    # Create vector similarity index using ivfflat
    # This enables fast approximate nearest neighbor search
    # lists=100 is a good starting point for small to medium datasets
    op.execute(
        """
        CREATE INDEX idx_user_facts_embedding_vector
        ON user_facts
        USING ivfflat (embedding vector_cosine_ops)
        WITH (lists = 100)
        """
    )


def downgrade() -> None:
    """Remove embedding column and index from user_facts table."""

    # Drop vector index first
    op.drop_index("idx_user_facts_embedding_vector", table_name="user_facts")

    # Drop embedding column
    op.drop_column("user_facts", "embedding")
