"""A bounded summary of a long conversation.

The transcript grows without limit and the prompt cannot. Every few turns the
conversation is summarised into a paragraph that carries the user's stated
preferences and what was already recommended, and that paragraph goes into the
system prompt instead of the whole history.
"""

from __future__ import annotations

from sqlalchemy.orm import Session

from ..models import Conversation
from .llm import LLM

SUMMARY_PROMPT = (
    "Summarise this job-search conversation in at most four sentences. Keep the roles "
    "the user asked for, the constraints they gave, and what was already recommended. "
    "Do not invent anything that was not said."
)

SUMMARY_EVERY = 6


def summarise(llm: LLM, transcript: str, previous: str = "") -> str:
    content = f"Previous summary:\n{previous or '(none)'}\n\nConversation:\n{transcript}"
    response = llm.complete(
        messages=[
            {"role": "system", "content": SUMMARY_PROMPT},
            {"role": "user", "content": content[:8000]},
        ]
    )
    return (response.content or "").strip()[:2000]


def maybe_summarise(
    session: Session, conversation: Conversation, llm: LLM, *, every: int = SUMMARY_EVERY
) -> str | None:
    """Re-summarise every `every` turns, and return the new summary if it changed."""
    turns = [message for message in conversation.messages if message.role == "user"]
    if not turns or len(turns) % every != 0:
        return None
    transcript = "\n".join(
        f"{message.role}: {message.content}"
        for message in conversation.messages
        if message.role in {"user", "assistant"} and message.content
    )
    summary = summarise(llm, transcript, conversation.summary or "")
    if not summary:
        return None
    conversation.summary = summary
    session.flush()
    return summary
