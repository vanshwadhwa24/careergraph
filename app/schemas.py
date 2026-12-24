"""Request and response models for the HTTP API."""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class TokenRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=200)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    email: str
    created_at: datetime


class ProfileIn(BaseModel):
    headline: str = ""
    summary: str = ""
    target_roles: list[str] = []
    skills: list[str] = []
    locations: list[str] = []
    seniority: str = ""
    min_salary: int | None = None
    years_experience: int | None = None


class ProfileOut(ProfileIn):
    model_config = ConfigDict(from_attributes=True)

    updated_at: datetime | None = None


class JobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    source: str
    title: str
    company: str
    location: str
    locations: list[str] = []
    remote: bool
    employment_type: str
    category: str
    salary_min: int | None
    salary_max: int | None
    salary_currency: str
    tags: list[str]
    url: str
    posted_at: datetime | None
    status: str = "active"


class FactorOut(BaseModel):
    name: str
    contribution: float
    detail: str


class MatchOut(BaseModel):
    job: JobOut
    score: float
    semantic_similarity: float
    factors: list[FactorOut]
    gaps: list[str]
    saved: bool = False
    dismissed: bool = False


class SearchResponse(BaseModel):
    query: str
    count: int
    results: list[MatchOut]


class ToolCallTrace(BaseModel):
    name: str
    arguments: dict
    result_summary: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


class ChatResponse(BaseModel):
    conversation_id: uuid.UUID
    reply: str
    tool_calls: list[ToolCallTrace]
    matches: list[MatchOut]
    preferences: dict[str, dict]


class SaveJobRequest(BaseModel):
    note: str = ""


class DismissJobRequest(BaseModel):
    reason: str = ""


class IngestRequest(BaseModel):
    limit: int = Field(default=100, ge=1, le=500)
    # A full run is the source's whole catalogue, and only a full run may
    # close a posting that stopped appearing.
    full: bool = False


class IngestStatsOut(BaseModel):
    fetched: int
    inserted: int
    updated: int
    skipped: int


class ConversationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    title: str
    created_at: datetime


class MessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    role: str
    content: str
    tool_calls: list[dict] | None = None
    created_at: datetime


class ConversationDetail(ConversationOut):
    messages: list[MessageOut] = []


class DedupeRequest(BaseModel):
    dry_run: bool = True
    title_threshold: float = Field(default=0.62, ge=0.0, le=1.0)
    apply_threshold: float = Field(default=0.86, ge=0.0, le=1.0)
    limit: int = Field(default=200, ge=1, le=1000)


class DedupeCandidateOut(BaseModel):
    loser_id: uuid.UUID
    winner_id: uuid.UUID
    method: str
    score: float
    title_similarity: float
    description_similarity: float
    seniority_mismatch: bool
    reason: str
    loser_title: str
    loser_company: str
    loser_source: str
    winner_title: str
    winner_company: str
    winner_source: str


class MergeOut(BaseModel):
    duplicate_id: uuid.UUID
    loser_job_id: uuid.UUID
    winner_job_id: uuid.UUID


class MergeRequest(BaseModel):
    into: uuid.UUID
    reason: str = ""


class DuplicateOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    loser_job_id: uuid.UUID
    winner_job_id: uuid.UUID
    method: str
    score: float
    reason: str
    actor: str
    created_at: datetime
    reverted_at: datetime | None = None


class DedupeReport(BaseModel):
    dry_run: bool
    candidates: list[DedupeCandidateOut]
    applied: list[MergeOut]
    corpus: dict


class RunOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    source: str
    full: bool
    status: str
    fetched: int
    inserted: int
    updated: int
    skipped: int
    staled: int
    closed: int
    reopened: int
    baseline: int | None = None
    started_at: datetime
    finished_at: datetime | None = None


class EventRequest(BaseModel):
    kind: str = Field(default="impression", pattern="^(impression|view|click|save|unsave|dismiss)$")
    idempotency_key: str | None = Field(default=None, max_length=128)


class EventOut(BaseModel):
    id: uuid.UUID
    job_id: uuid.UUID
    kind: str
    duplicate: bool = False
    created_at: datetime | None = None


class MemoryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    kind: str
    key: str
    value: dict
    confidence: float
    quote: str = ""
    confirmed: bool = False
    message_id: uuid.UUID | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class HistoryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    kind: str
    key: str
    value: dict
    confidence: float
    quote: str = ""
    superseded_at: datetime | None = None
