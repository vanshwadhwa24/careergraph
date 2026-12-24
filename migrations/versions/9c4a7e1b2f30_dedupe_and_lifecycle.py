"""dedupe and lifecycle

Revision ID: 9c4a7e1b2f30
Revises: 52ab2e86156f
Create Date: 2026-12-24 11:41:00.000000

Adds what milestone M3 needs: normalised identity columns for blocking,
a lifecycle status with its timestamps, the audited merge table and the
ingestion run log the mass-closure guard reads.

The normalisation expressions are duplicated from app/models.py on purpose:
a migration has to keep describing the schema it created even after the
models move on.
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = '9c4a7e1b2f30'
down_revision = '52ab2e86156f'
branch_labels = None
depends_on = None

COMPANY_SUFFIXES = (
    "(( inc| llc| ltd| limited| gmbh| corp| corporation| company| pvt| private| plc| co| sa| ag))+$"
)
_NORMALISED = (
    "regexp_replace(regexp_replace(lower(coalesce({column}, '')), "
    "'[^a-z0-9]+', ' ', 'g'), ' +', ' ', 'g')"
)
TITLE_NORM = "btrim(" + _NORMALISED.format(column="title") + ")"
COMPANY_NORM = (
    "btrim(regexp_replace(btrim(" + _NORMALISED.format(column="company") + f"), '{COMPANY_SUFFIXES}', '', 'g'))"
)


def upgrade() -> None:
    # Blocking for near-duplicate detection runs on trigram similarity, which
    # is what the GIN indexes below are for.
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")

    op.add_column('jobs', sa.Column('title_norm', sa.Text(), sa.Computed(TITLE_NORM, persisted=True), nullable=True))
    op.add_column('jobs', sa.Column('company_norm', sa.Text(), sa.Computed(COMPANY_NORM, persisted=True), nullable=True))
    op.add_column('jobs', sa.Column('status', sa.String(length=16), server_default='active', nullable=False))
    op.add_column('jobs', sa.Column('first_seen_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False))
    op.add_column('jobs', sa.Column('last_seen_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False))
    op.add_column('jobs', sa.Column('missed_runs', sa.Integer(), server_default='0', nullable=False))
    op.add_column('jobs', sa.Column('closed_at', sa.DateTime(timezone=True), nullable=True))
    op.add_column('jobs', sa.Column('closed_reason', sa.Text(), server_default='', nullable=False))
    op.add_column('jobs', sa.Column('reposted_at', sa.DateTime(timezone=True), nullable=True))
    op.add_column('jobs', sa.Column('merged_into_id', sa.UUID(), nullable=True))

    op.create_foreign_key('fk_jobs_merged_into', 'jobs', 'jobs', ['merged_into_id'], ['id'], ondelete='SET NULL')
    op.create_check_constraint('ck_jobs_status', 'jobs', "status IN ('active', 'stale', 'closed')")
    op.create_index('ix_jobs_company_norm', 'jobs', ['company_norm'])
    op.create_index(
        'ix_jobs_title_trgm', 'jobs', ['title_norm'], postgresql_using='gin', postgresql_ops={'title_norm': 'gin_trgm_ops'}
    )
    op.create_index('ix_jobs_merged_into', 'jobs', ['merged_into_id'])
    op.create_index(
        'ix_jobs_live',
        'jobs',
        ['posted_at'],
        postgresql_where=sa.text("status = 'active' AND merged_into_id IS NULL"),
    )

    # Existing rows were ingested once and never seen again; their ingest time
    # is the honest first and last sighting.
    op.execute("UPDATE jobs SET first_seen_at = ingested_at, last_seen_at = ingested_at")

    op.create_table(
        'job_duplicates',
        sa.Column('id', sa.UUID(), nullable=False),
        sa.Column('loser_job_id', sa.UUID(), nullable=False),
        sa.Column('winner_job_id', sa.UUID(), nullable=False),
        sa.Column('method', sa.String(length=24), nullable=False),
        sa.Column('score', sa.Float(), nullable=False),
        sa.Column('reason', sa.Text(), nullable=False),
        sa.Column('actor', sa.String(length=64), nullable=False),
        sa.Column('winner_before', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('reverted_at', sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint('loser_job_id <> winner_job_id', name='ck_job_duplicates_distinct'),
        sa.ForeignKeyConstraint(['loser_job_id'], ['jobs.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['winner_job_id'], ['jobs.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_job_duplicates_winner', 'job_duplicates', ['winner_job_id'])
    op.create_index(
        'uq_job_duplicates_active_loser',
        'job_duplicates',
        ['loser_job_id'],
        unique=True,
        postgresql_where=sa.text('reverted_at IS NULL'),
    )

    op.create_table(
        'ingestion_runs',
        sa.Column('id', sa.UUID(), nullable=False),
        sa.Column('source', sa.String(length=32), nullable=False),
        sa.Column('full', sa.Boolean(), nullable=False),
        sa.Column('status', sa.String(length=24), nullable=False),
        sa.Column('fetched', sa.Integer(), nullable=False),
        sa.Column('inserted', sa.Integer(), nullable=False),
        sa.Column('updated', sa.Integer(), nullable=False),
        sa.Column('skipped', sa.Integer(), nullable=False),
        sa.Column('staled', sa.Integer(), nullable=False),
        sa.Column('closed', sa.Integer(), nullable=False),
        sa.Column('reopened', sa.Integer(), nullable=False),
        sa.Column('baseline', sa.Integer(), nullable=True),
        sa.Column('error_sample', sa.Text(), nullable=False),
        sa.Column('started_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('finished_at', sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_ingestion_runs_source_started', 'ingestion_runs', ['source', 'started_at'])


def downgrade() -> None:
    op.drop_index('ix_ingestion_runs_source_started', table_name='ingestion_runs')
    op.drop_table('ingestion_runs')
    op.drop_index('uq_job_duplicates_active_loser', table_name='job_duplicates', postgresql_where=sa.text('reverted_at IS NULL'))
    op.drop_index('ix_job_duplicates_winner', table_name='job_duplicates')
    op.drop_table('job_duplicates')
    op.drop_index('ix_jobs_live', table_name='jobs', postgresql_where=sa.text("status = 'active' AND merged_into_id IS NULL"))
    op.drop_index('ix_jobs_merged_into', table_name='jobs')
    op.drop_index('ix_jobs_title_trgm', table_name='jobs', postgresql_using='gin', postgresql_ops={'title_norm': 'gin_trgm_ops'})
    op.drop_index('ix_jobs_company_norm', table_name='jobs')
    op.drop_constraint('ck_jobs_status', 'jobs', type_='check')
    op.drop_constraint('fk_jobs_merged_into', 'jobs', type_='foreignkey')
    op.drop_column('jobs', 'merged_into_id')
    op.drop_column('jobs', 'reposted_at')
    op.drop_column('jobs', 'closed_reason')
    op.drop_column('jobs', 'closed_at')
    op.drop_column('jobs', 'missed_runs')
    op.drop_column('jobs', 'last_seen_at')
    op.drop_column('jobs', 'first_seen_at')
    op.drop_column('jobs', 'status')
    op.drop_column('jobs', 'company_norm')
    op.drop_column('jobs', 'title_norm')
