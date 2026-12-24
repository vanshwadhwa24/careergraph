"""memory history and conversation summary

Revision ID: c7f1b93e2d05
Revises: c5d2a8f70b13
Create Date: 2026-12-24 18:30:00.000000

Superseding a preference now keeps the version it replaced, so the history is
visible instead of being overwritten. A deleted fact also carries an evidence
cutoff: evidence from before the deletion cannot recreate it, but a genuinely
new statement can, which is the difference between respecting a deletion and
locking someone out of changing their mind.

Conversations get a bounded summary so a long chat is carried by a paragraph
rather than by its whole transcript.
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = 'c7f1b93e2d05'
down_revision = 'c5d2a8f70b13'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column('conversations', sa.Column('summary', sa.Text(), server_default='', nullable=False))

    op.create_table(
        'preference_history',
        sa.Column('id', sa.UUID(), nullable=False),
        sa.Column('user_id', sa.UUID(), nullable=False),
        sa.Column('kind', sa.String(length=32), nullable=False),
        sa.Column('key', sa.String(length=120), nullable=False),
        sa.Column('value', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column('confidence', sa.Float(), nullable=False),
        sa.Column('quote', sa.Text(), server_default='', nullable=False),
        sa.Column('superseded_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_preference_history_user_key', 'preference_history', ['user_id', 'kind', 'key'])


def downgrade() -> None:
    op.drop_index('ix_preference_history_user_key', table_name='preference_history')
    op.drop_table('preference_history')
    op.drop_column('conversations', 'summary')
