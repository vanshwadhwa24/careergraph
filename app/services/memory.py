"""Conversational memory.

Preferences the agent learns are stored as rows, not as chat history, so they
survive across conversations and can be shown to the user. Extraction uses a
JSON-schema structured output from the LLM.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from datetime import datetime, timezone

from ..models import Preference, PreferenceHistory, PreferenceTombstone, User
from .llm import LLM

PREFERENCE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "preferences": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": ["role", "skill", "location", "salary", "constraint", "company"],
                    },
                    "key": {"type": "string"},
                    "value": {"type": "object"},
                    "confidence": {"type": "number"},
                    "quote": {
                        "type": "string",
                        "description": "The exact words from the user's message that support this fact.",
                    },
                },
                "required": ["kind", "key", "value", "confidence", "quote"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["preferences"],
    "additionalProperties": False,
}

EXTRACTION_PROMPT = (
    "Extract durable job-search preferences from the user's message. "
    "Return only preferences the user actually stated or clearly implied. "
    "Use kind=constraint for things to avoid (for example 'no on-site roles'). "
    "Every preference must carry the exact quote from the user's message that supports it; "
    "a preference without a quote is not extracted. "
    "If the message contains no durable preference, return an empty list."
)


@dataclass
class LearnedPreference:
    kind: str
    key: str
    value: dict[str, Any]
    confidence: float
    quote: str = ""
    message_id: Any = None


class PreferenceStore:
    def __init__(self, session: Session):
        self.session = session

    def tombstoned(self, user: User, kind: str, key: str, evidence_at: datetime | None = None) -> bool:
        """Was this fact deleted at or after the evidence we are looking at?

        The cutoff is the deletion time: evidence older than the deletion cannot
        recreate the fact, and a genuinely new statement can, so deleting
        something does not lock the user out of changing their mind later.
        """
        tombstones = self.session.scalars(
            select(PreferenceTombstone.deleted_at).where(
                PreferenceTombstone.user_id == user.id,
                PreferenceTombstone.kind == kind,
                PreferenceTombstone.key == key,
            )
        ).all()
        if not tombstones:
            return False
        if evidence_at is None:
            # No timestamp to compare, so treat any deletion as covering it.
            return True
        return any(deleted_at is None or deleted_at >= evidence_at for deleted_at in tombstones)

    def delete(self, user: User, preference: Preference) -> None:
        """Forget a fact, and remember that it was forgotten."""
        self.session.add(PreferenceTombstone(user_id=user.id, kind=preference.kind, key=preference.key))
        self.session.delete(preference)
        self.session.flush()

    def upsert(
        self, user: User, preference: LearnedPreference, *, evidence_at: datetime | None = None
    ) -> Preference | None:
        if not (preference.quote or "").strip():
            # No quote, no memory: an unquoted fact cannot be told apart from
            # something the model made up.
            return None
        if self.tombstoned(user, preference.kind, preference.key, evidence_at):
            return None
        row = self.session.scalar(
            select(Preference).where(
                Preference.user_id == user.id,
                Preference.kind == preference.kind,
                Preference.key == preference.key,
            )
        )
        if row is None:
            row = Preference(
                user_id=user.id,
                kind=preference.kind,
                key=preference.key,
                value=preference.value,
                confidence=preference.confidence,
                source="conversation",
                quote=preference.quote,
                message_id=preference.message_id,
            )
            self.session.add(row)
        else:
            if row.value != preference.value:
                # Keep the version being replaced, so the history is visible
                # rather than overwritten.
                self.session.add(
                    PreferenceHistory(
                        user_id=user.id,
                        kind=row.kind,
                        key=row.key,
                        value=row.value,
                        confidence=row.confidence,
                        quote=row.quote,
                        superseded_at=datetime.now(timezone.utc),
                    )
                )
            row.value = preference.value
            row.confidence = preference.confidence
            row.quote = preference.quote
            row.message_id = preference.message_id
        self.session.flush()
        return row

    def list(self, user: User) -> list[Preference]:
        return list(
            self.session.scalars(
                select(Preference).where(Preference.user_id == user.id).order_by(Preference.kind, Preference.key)
            )
        )

    def history(self, user: User) -> list[PreferenceHistory]:
        return list(
            self.session.scalars(
                select(PreferenceHistory)
                .where(PreferenceHistory.user_id == user.id)
                .order_by(PreferenceHistory.superseded_at.desc())
            )
        )

    def as_dict(self, user: User) -> dict[str, dict[str, Any]]:
        return {f"{row.kind}:{row.key}": row.value for row in self.list(user)}


def extract_preferences(llm: LLM, message: str) -> list[LearnedPreference]:
    response = llm.complete(
        messages=[
            {"role": "system", "content": EXTRACTION_PROMPT},
            {"role": "user", "content": message},
        ],
        response_schema=PREFERENCE_SCHEMA,
    )
    if not response.content:
        return []
    try:
        payload = json.loads(response.content)
    except json.JSONDecodeError:
        return []
    learned: list[LearnedPreference] = []
    for item in payload.get("preferences", []):
        try:
            learned.append(
                LearnedPreference(
                    kind=str(item["kind"]),
                    key=str(item["key"]),
                    value=dict(item.get("value") or {}),
                    confidence=float(item.get("confidence", 0.5)),
                    quote=str(item.get("quote") or ""),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    return learned


def render_preferences(preferences: list[Preference]) -> str:
    if not preferences:
        return "No stored preferences yet."
    lines = []
    for row in preferences:
        value = json.dumps(row.value, ensure_ascii=False)
        lines.append(f"- {row.kind}/{row.key}: {value} (confidence {row.confidence:.2f})")
    return "\n".join(lines)
