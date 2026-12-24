"""What the system thinks it knows about you, and how to take it back.

A fact here carries the sentence it came from. A fact the user deletes leaves a
tombstone, so the same sentence next week does not quietly recreate it.
"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import get_session
from ..models import Preference, User
from ..schemas import HistoryOut, MemoryOut
from ..security import current_user
from ..services.memory import PreferenceStore

router = APIRouter(prefix="/memory", tags=["memory"])


@router.get("", response_model=list[MemoryOut])
def list_memory(user: User = Depends(current_user), session: Session = Depends(get_session)) -> list[Preference]:
    return list(
        session.scalars(
            select(Preference)
            .where(Preference.user_id == user.id)
            .order_by(Preference.kind, Preference.key)
        )
    )


@router.get("/history", response_model=list[HistoryOut])
def memory_history(
    user: User = Depends(current_user), session: Session = Depends(get_session)
) -> list:
    """The versions a fact replaced, so a change of mind is visible."""
    return PreferenceStore(session).history(user)


@router.post("/{preference_id}/confirm", response_model=MemoryOut)
def confirm_memory(
    preference_id: uuid.UUID,
    user: User = Depends(current_user),
    session: Session = Depends(get_session),
) -> Preference:
    preference = session.get(Preference, preference_id)
    if preference is None or preference.user_id != user.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Preference not found")
    preference.confirmed = True
    session.commit()
    session.refresh(preference)
    return preference


@router.delete("/{preference_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_memory(
    preference_id: uuid.UUID,
    user: User = Depends(current_user),
    session: Session = Depends(get_session),
) -> None:
    preference = session.get(Preference, preference_id)
    if preference is None or preference.user_id != user.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Preference not found")
    PreferenceStore(session).delete(user, preference)
    session.commit()
