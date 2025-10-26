"""Add fact deprecation and conflict tracking

Revision ID: 0004
Revises: 0003
Create Date: 2025-10-08 13:30:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '0004_add_fact_deprecation_and_conflict_tracking'
down_revision: Union[str, None] = '0003_add_fact_embeddings'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Create conflict_status enum type
    conflict_status_enum = sa.Enum('NONE', 'POTENTIAL', 'RESOLVED', name='conflictstatus')
    conflict_status_enum.create(op.get_bind(), checkfirst=True)

    # Add new columns to user_facts table
    op.add_column('user_facts', sa.Column('is_deprecated', sa.Boolean(), nullable=False, server_default='false'))
    op.add_column('user_facts', sa.Column('deprecated_at', sa.DateTime(timezone=True), nullable=True))
    op.add_column('user_facts', sa.Column('superseded_by_fact_id', sa.Integer(), nullable=True))
    op.add_column('user_facts', sa.Column('conflict_status', conflict_status_enum, nullable=False, server_default='NONE'))

    # Create foreign key for superseded_by_fact_id
    op.create_foreign_key(
        'fk_user_facts_superseded_by',
        'user_facts',
        'user_facts',
        ['superseded_by_fact_id'],
        ['id']
    )

    # Create indexes for new columns
    op.create_index('idx_user_facts_deprecated', 'user_facts', ['is_deprecated'])
    op.create_index('idx_user_facts_conflict', 'user_facts', ['conflict_status'])


def downgrade() -> None:
    # Drop indexes
    op.drop_index('idx_user_facts_conflict', table_name='user_facts')
    op.drop_index('idx_user_facts_deprecated', table_name='user_facts')

    # Drop foreign key
    op.drop_constraint('fk_user_facts_superseded_by', 'user_facts', type_='foreignkey')

    # Drop columns
    op.drop_column('user_facts', 'conflict_status')
    op.drop_column('user_facts', 'superseded_by_fact_id')
    op.drop_column('user_facts', 'deprecated_at')
    op.drop_column('user_facts', 'is_deprecated')

    # Drop enum type
    sa.Enum(name='conflictstatus').drop(op.get_bind(), checkfirst=True)
