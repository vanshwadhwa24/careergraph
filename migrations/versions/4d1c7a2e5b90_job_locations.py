"""job locations

Revision ID: 4d1c7a2e5b90
Revises: 9c4a7e1b2f30
Create Date: 2026-12-24 12:30:00.000000

One requisition can be open in several places: a single employer posts the
same role once per US state. A single location string cannot hold that, and a
merge that keeps one state silently drops the others, so locations becomes an
array and `location` stays as the display string.
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = '4d1c7a2e5b90'
down_revision = '9c4a7e1b2f30'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        'jobs',
        sa.Column('locations', postgresql.ARRAY(sa.String(length=200)), nullable=False, server_default='{}'),
    )
    # Every existing row already knows its one location.
    op.execute("UPDATE jobs SET locations = ARRAY[location] WHERE location <> ''")
    op.create_index(
        'ix_jobs_locations',
        'jobs',
        ['locations'],
        postgresql_using='gin',
    )


def downgrade() -> None:
    op.drop_index('ix_jobs_locations', table_name='jobs', postgresql_using='gin')
    op.drop_column('jobs', 'locations')
