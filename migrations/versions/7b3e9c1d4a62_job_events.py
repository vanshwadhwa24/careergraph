"""job events

Revision ID: 7b3e9c1d4a62
Revises: 4d1c7a2e5b90
Create Date: 2026-12-24 18:06:00.000000

What a user did with a result: shown, opened, saved, dismissed. Recorded with
an idempotency key so a retried request does not count twice, and with the
request id so an event can be traced back to the response that produced it.
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = '7b3e9c1d4a62'
down_revision = '4d1c7a2e5b90'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        'job_events',
        sa.Column('id', sa.UUID(), nullable=False),
        sa.Column('user_id', sa.UUID(), nullable=False),
        sa.Column('job_id', sa.UUID(), nullable=False),
        sa.Column('kind', sa.String(length=24), nullable=False),
        sa.Column('idempotency_key', sa.String(length=128), nullable=True),
        sa.Column('request_id', sa.String(length=64), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.CheckConstraint(
            "kind IN ('impression', 'view', 'click', 'save', 'unsave', 'dismiss')",
            name='ck_job_events_kind',
        ),
        sa.ForeignKeyConstraint(['job_id'], ['jobs.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_job_events_user_created', 'job_events', ['user_id', 'created_at'])
    op.create_index('ix_job_events_job', 'job_events', ['job_id'])
    op.create_index(
        'uq_job_events_user_key',
        'job_events',
        ['user_id', 'idempotency_key'],
        unique=True,
        postgresql_where=sa.text('idempotency_key IS NOT NULL'),
    )


def downgrade() -> None:
    op.drop_index('uq_job_events_user_key', table_name='job_events', postgresql_where=sa.text('idempotency_key IS NOT NULL'))
    op.drop_index('ix_job_events_job', table_name='job_events')
    op.drop_index('ix_job_events_user_created', table_name='job_events')
    op.drop_table('job_events')
