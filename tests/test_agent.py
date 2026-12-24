from __future__ import annotations

import json

from sqlalchemy import select

from app.models import Message, Preference
from app.services.agent import JobAgent, create_conversation
from app.services.llm import LLMResponse, StubLLM, ToolCall


def _extractor(preferences: list[dict]) -> StubLLM:
    return StubLLM(script=[LLMResponse(content=json.dumps({"preferences": preferences}))])


def test_agent_runs_a_tool_call_and_answers(session, user, embedder, seeded_jobs):
    llm = StubLLM(
        script=[
            LLMResponse(
                tool_calls=[
                    ToolCall(id="call_1", name="search_jobs", arguments={"query": "python backend postgres", "limit": 5})
                ]
            ),
            LLMResponse(content="Top match: Senior Python Backend Engineer at Acme, remote and uses your stack."),
        ]
    )
    agent = JobAgent(session, user, embedder=embedder, llm=llm, extractor=_extractor([]))
    conversation = create_conversation(session, user)

    result = agent.run(conversation, "Find me a remote python backend job")
    session.commit()

    assert result.reply.startswith("Top match")
    assert [call["name"] for call in result.tool_calls] == ["search_jobs"]
    assert result.matches
    assert result.matches[0].job.title == "Senior Python Backend Engineer"
    assert result.matches[0].factors

    messages = session.scalars(
        select(Message).where(Message.conversation_id == conversation.id).order_by(Message.created_at)
    ).all()
    roles = [message.role for message in messages]
    assert roles == ["user", "assistant", "tool", "assistant"]
    assert messages[1].tool_calls[0]["function"]["name"] == "search_jobs"
    assert "job_id" in messages[2].content


def test_agent_saves_a_job_when_asked(session, user, embedder, seeded_jobs):
    job_id = str(seeded_jobs[0].id)
    llm = StubLLM(
        script=[
            LLMResponse(tool_calls=[ToolCall(id="call_1", name="save_job", arguments={"job_id": job_id, "note": "good fit"})]),
            LLMResponse(content="Saved it to your shortlist."),
        ]
    )
    agent = JobAgent(session, user, embedder=embedder, llm=llm, extractor=_extractor([]))
    conversation = create_conversation(session, user)
    result = agent.run(conversation, "Save that backend job for me")
    session.commit()

    assert result.reply == "Saved it to your shortlist."
    assert "saved" in result.tool_calls[0]["result_summary"]


def test_preferences_are_stored_and_returned(session, user, embedder, seeded_jobs):
    llm = StubLLM(script=[LLMResponse(content="Noted, remote only.")])
    extractor = _extractor(
        [
            {
                "kind": "location",
                "key": "remote",
                "value": {"remote": True},
                "confidence": 0.9,
                "quote": "remote only please",
            },
            {
                "kind": "constraint",
                "key": "no_on_site",
                "value": {"on_site": False},
                "confidence": 0.8,
                "quote": "nothing on-site",
            },
        ]
    )
    agent = JobAgent(session, user, embedder=embedder, llm=llm, extractor=extractor)
    conversation = create_conversation(session, user)
    result = agent.run(conversation, "Only remote roles please, no on-site")
    session.commit()

    stored = session.scalars(select(Preference).where(Preference.user_id == user.id)).all()
    assert {row.key for row in stored} == {"remote", "no_on_site"}
    assert "location:remote" in result.preferences


def test_agent_stops_after_max_steps(session, user, embedder, seeded_jobs):
    looping = LLMResponse(tool_calls=[ToolCall(id="call_x", name="get_profile", arguments={})])
    llm = StubLLM(script=[looping] * 3)
    agent = JobAgent(session, user, embedder=embedder, llm=llm, extractor=_extractor([]), max_steps=3)
    conversation = create_conversation(session, user)
    result = agent.run(conversation, "loop please")
    session.commit()

    assert "stopped after several tool steps" in result.reply
    assert len(result.tool_calls) == 3
