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
    remote: bool
    employment_type: str
    category: str
    salary_min: int | None
    salary_max: int | None
    salary_currency: str
    tags: list[str]
    url: str
    posted_at: datetime | None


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
