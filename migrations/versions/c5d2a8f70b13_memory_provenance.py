"""memory provenance

Revision ID: c5d2a8f70b13
Revises: 7b3e9c1d4a62
Create Date: 2026-12-24 18:26:00.000000

A learned preference without its quote is indistinguishable from a
hallucination, and one the user cannot delete is not memory, it is a leak. So
each fact carries the sentence that produced it, the message it came from, and
whether the user has confirmed it; a tombstone stops a deleted fact coming back
the next time the same thing is said.
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = 'c5d2a8f70b13'
down_revision = '7b3e9c1d4a62'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column('preferences', sa.Column('quote', sa.Text(), server_default='', nullable=False))
    op.add_column('preferences', sa.Column('message_id', sa.UUID(), nullable=True))
    op.add_column('preferences', sa.Column('confirmed', sa.Boolean(), server_default=sa.text('false'), nullable=False))
    op.create_foreign_key(
        'fk_preferences_message', 'preferences', 'messages', ['message_id'], ['id'], ondelete='SET NULL'
    )

    op.create_table(
        'preference_tombstones',
        sa.Column('id', sa.UUID(), nullable=False),
        sa.Column('user_id', sa.UUID(), nullable=False),
        sa.Column('kind', sa.String(length=32), nullable=False),
        sa.Column('key', sa.String(length=120), nullable=False),
        sa.Column('deleted_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('user_id', 'kind', 'key', name='uq_preference_tombstones_user_kind_key'),
    )


def downgrade() -> None:
    op.drop_table('preference_tombstones')
    op.drop_constraint('fk_preferences_message', 'preferences', type_='foreignkey')
    op.drop_column('preferences', 'confirmed')
    op.drop_column('preferences', 'message_id')
    op.drop_column('preferences', 'quote')
