from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import get_session
from ..models import Conversation, User
from ..schemas import ChatRequest, ChatResponse, ConversationDetail, ConversationOut, ToolCallTrace
from ..security import current_user
from ..services.agent import JobAgent, create_conversation
from ..services.embeddings import get_embedder
from ..services.search import dismissed_job_ids, saved_job_ids
from .serializers import match_out

router = APIRouter(prefix="/conversations", tags=["conversations"])


@router.post("", response_model=ConversationOut, status_code=status.HTTP_201_CREATED)
def create(user: User = Depends(current_user), session: Session = Depends(get_session)) -> Conversation:
    conversation = create_conversation(session, user)
    session.commit()
    session.refresh(conversation)
    return conversation


@router.get("", response_model=list[ConversationOut])
def list_conversations(
    user: User = Depends(current_user), session: Session = Depends(get_session)
) -> list[Conversation]:
    return list(
        session.scalars(
            select(Conversation).where(Conversation.user_id == user.id).order_by(Conversation.created_at.desc())
        )
    )


@router.get("/{conversation_id}", response_model=ConversationDetail)
def read_conversation(
    conversation_id: uuid.UUID,
    user: User = Depends(current_user),
    session: Session = Depends(get_session),
) -> Conversation:
    conversation = session.get(Conversation, conversation_id)
    if conversation is None or conversation.user_id != user.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found")
    return conversation


@router.post("/{conversation_id}/messages", response_model=ChatResponse)
def post_message(
    conversation_id: uuid.UUID,
    payload: ChatRequest,
    user: User = Depends(current_user),
    session: Session = Depends(get_session),
) -> ChatResponse:
    conversation = session.get(Conversation, conversation_id)
    if conversation is None or conversation.user_id != user.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found")

    agent = JobAgent(session, user, embedder=get_embedder())
    result = agent.run(conversation, payload.message)
    session.commit()

    saved_ids = saved_job_ids(session, user)
    dismissed_ids = dismissed_job_ids(session, user)
    return ChatResponse(
        conversation_id=conversation.id,
        reply=result.reply,
        tool_calls=[ToolCallTrace(**call) for call in result.tool_calls],
        matches=[match_out(item, saved_ids, dismissed_ids) for item in result.matches],
        preferences=result.preferences,
    )
