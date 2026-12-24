from __future__ import annotations

from app.models import Conversation, Message
from app.services.summary import maybe_summarise


class FakeLLM:
    def __init__(self, reply="They want backend roles in Pune, and were shown three."):
        self.reply = reply
        self.calls = []

    def complete(self, messages, tools=None):
        self.calls.append(messages)

        class Response:
            content = self.reply
            tool_calls = []

        return Response()


def _conversation(session, user, turns):
    conversation = Conversation(user_id=user.id, title="t")
    session.add(conversation)
    session.flush()
    for index in range(turns):
        session.add(Message(conversation_id=conversation.id, role="user", content=f"question {index}"))
        session.add(Message(conversation_id=conversation.id, role="assistant", content=f"answer {index}"))
    session.commit()
    return conversation


def test_a_short_conversation_is_not_summarised(session, user):
    conversation = _conversation(session, user, turns=2)
    assert maybe_summarise(session, conversation, FakeLLM()) is None
    assert conversation.summary == ""


def test_a_long_conversation_is_summarised_every_few_turns(session, user):
    llm = FakeLLM()
    conversation = _conversation(session, user, turns=6)

    summary = maybe_summarise(session, conversation, llm)

    assert summary == llm.reply
    assert conversation.summary == llm.reply
    assert len(llm.calls) == 1
    assert "question 0" in llm.calls[0][1]["content"]


def test_the_summary_carries_into_the_next_turn(session, user):
    conversation = _conversation(session, user, turns=6)
    maybe_summarise(session, conversation, FakeLLM())
    session.commit()

    assert conversation.summary
    assert "question 5" in "\n".join(m.content for m in conversation.messages)
