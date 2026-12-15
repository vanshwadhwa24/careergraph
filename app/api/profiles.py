from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from ..db import get_session
from ..models import User
from ..schemas import ProfileIn, ProfileOut
from ..security import current_user
from ..services.search import get_or_create_profile

router = APIRouter(prefix="/profile", tags=["profile"])


@router.get("", response_model=ProfileOut)
def read_profile(user: User = Depends(current_user), session: Session = Depends(get_session)) -> ProfileOut:
    return ProfileOut.model_validate(get_or_create_profile(session, user))


@router.put("", response_model=ProfileOut)
def update_profile(
    payload: ProfileIn,
    user: User = Depends(current_user),
    session: Session = Depends(get_session),
) -> ProfileOut:
    profile = get_or_create_profile(session, user)
    for field, value in payload.model_dump().items():
        setattr(profile, field, value)
    session.commit()
    session.refresh(profile)
    return ProfileOut.model_validate(profile)
