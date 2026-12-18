"""Compaction: limits, the transcript ladder, the new history, and the agent compacting
on its own before an LLM call."""

import importlib
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from coreloop import Agent
from coreloop.compact import (
    HEADINGS,
    CompactionError,
    compact_limit,
    compacted_history,
    missing_headings,
    reserve_for,
    transcript,
)
from coreloop.events import Compacted, RunEnd
from coreloop.types import FunctionCall, Message, ToolCall, Usage

SUMMARY = "\n".join(f"## {h}\nsomething" for h in HEADINGS)


def _call(name: str, args: dict[str, Any], id: str) -> ToolCall:
    return ToolCall(id=id, function=FunctionCall(name=name, arguments=json.dumps(args)))


def test_reserve_scales_with_the_window():
    assert reserve_for(8192) == 1638
    assert reserve_for(4096) == 1024
    assert reserve_for(65536) == 13107
    assert reserve_for(1_000_000) == 16384
    assert reserve_for(65536, 4000) == 4000


def test_limit_is_the_smaller_of_window_and_cap():
    assert compact_limit(1_000_000, None, 200_000) == 200_000
    assert compact_limit(65536, None, None) == 65536 - 13107
    assert compact_limit(None, None, 50_000) == 50_000
    assert compact_limit(None, None, None) is None


def test_missing_headings():
    assert missing_headings(SUMMARY) == []
    assert missing_headings("## Goal\nx\n## Files\n") == [
        "Constraints",
        "Progress",
        "Key Decisions",
        "Next Steps",
    ]


def _exchange(i: int, output: int) -> list[Message]:
    call = _call("read", {"path": f"f{i}.py"}, f"c{i}")
    return [
        Message(role="user", content=f"request {i}"),
        Message(role="assistant", content=None, tool_calls=[call]),
        Message(role="tool", content="o" * output, tool_call_id=f"c{i}", name="read"),
        Message(role="assistant", content=f"answer {i}"),
    ]


def test_transcript_whole_when_it_fits():
    text = transcript(_exchange(1, 10), 10_000)
    assert "[User]: request 1" in text and "[Tool result]: oooooooooo" in text
    assert '[Assistant tool call]: read({"path": "f1.py"})' in text


def test_transcript_clips_outputs_before_user_text_oldest_first():
    messages = [m for i in range(5) for m in _exchange(i, 5000)]
    text = transcript(messages, 15_000)
    assert len(text) <= 15_000
    assert all(f"request {i}" in text for i in range(5))  # user words survive
    assert "o" * 5000 in text  # the newest output is whole
    assert "characters omitted" in text


def test_transcript_omits_old_exchanges_but_never_the_newest():
    messages = [m for i in range(50) for m in _exchange(i, 100)]
    text = transcript(messages, 300)
    assert "older exchanges omitted" in text
    assert "request 49" in text


def test_history_between_prompts_ends_with_an_ack():
    history = [Message(role="system", content="sys"), *_exchange(1, 10)]
    new = compacted_history(history, SUMMARY)
    assert [m.role for m in new] == ["system", "user", "assistant"]
    assert new[1].meta["summary"] and len(new[1].meta["compacted"]) == 4
    assert "task in progress" not in (new[1].content or "")


def test_history_mid_run_carries_the_task_and_files():
    edit = _call("edit", {"path": "a.py"}, "e1")
    history = [
        Message(role="system", content="sys"),
        Message(role="user", content="fix the bug in a.py"),
        Message(role="assistant", tool_calls=[edit]),
        Message(role="tool", content="ok", tool_call_id="e1", name="edit"),
    ]
    new = compacted_history(history, SUMMARY)
    assert [m.role for m in new] == ["system", "user"]
    text = new[1].content or ""
    assert "fix the bug in a.py" in text and "Continue from Next Steps" in text
    assert "Files changed with edit or write: a.py" in text
    # A second compaction keeps the files the first one recorded.
    again = compacted_history([*new, Message(role="assistant", content="done")], SUMMARY)
    assert "a.py" in (again[1].content or "")


def test_pinned_messages_and_skills_survive():
    skill = _call("skill", {"name": "x"}, "s1")
    history = [
        Message(role="user", content="context files", meta={"pinned": True}),
        Message(role="assistant", tool_calls=[skill]),
        Message(role="tool", content="<skill>body</skill>", tool_call_id="s1", name="skill"),
        Message(role="assistant", content="ok"),
    ]
    new = compacted_history(history, SUMMARY)
    pinned = [m.content for m in new if m.meta.get("pinned")]
    assert pinned == ["context files", "<skill>body</skill>"]
    # Strict chat templates reject two user messages in a row.
    assert [m.role for m in new] == ["user", "assistant"] * 3
    again = compacted_history(new, SUMMARY)
    assert [m.role for m in again] == ["user", "assistant"] * 3


def test_skill_command_text_is_pinned_and_the_request_is_the_task():
    text = '<skill name="review">\nreview rules\n</skill>\n\ncheck a.py'
    history = [
        Message(role="user", content=text, meta={"skill": "review"}),
        Message(role="assistant", tool_calls=[_call("read", {"path": "a.py"}, "r1")]),
        Message(role="tool", content="code", tool_call_id="r1", name="read"),
    ]
    new = compacted_history(history, SUMMARY)
    assert new[0].content == '<skill name="review">\nreview rules\n</skill>'
    assert new[0].meta["pinned"]
    task = new[-1].content or ""
    assert "check a.py" in task and "review rules" not in task


def _complete(replies: list[str], seen: list[dict[str, Any]]):
    async def complete(messages: list[Message], **kwargs: Any) -> Message:
        seen.append({"messages": messages, **kwargs})
        return Message(role="assistant", content=replies.pop(0))

    return complete


def _stream(seen: list[list[Message]], prompt_tokens: int = 0):
    async def stream_chat(*, messages: list[Message], **_k: Any) -> AsyncIterator[Message]:
        seen.append(list(messages))
        usage = Usage(
            prompt_tokens=prompt_tokens, completion_tokens=1, total_tokens=prompt_tokens + 1
        )
        yield Message(role="assistant", content="answer", usage=usage)

    return stream_chat


@pytest.mark.asyncio
async def test_agent_compacts_before_the_call_that_would_overflow(monkeypatch: pytest.MonkeyPatch):
    sent: list[list[Message]] = []
    asked: list[dict[str, Any]] = []
    monkeypatch.setattr("coreloop.agent.stream_chat", _stream(sent))
    monkeypatch.setattr(
        importlib.import_module("coreloop.complete"), "complete", _complete([SUMMARY], asked)
    )
    agent = Agent(model="m", system="sys", context_window=65536, llm_extra_body={"x": 1})
    history = [m for i in range(20) for m in _exchange(i, 8000)]  # ~54k tokens: over 52k
    events = [ev async for ev in agent.events([*history, Message(role="user", content="next")])]
    compacted = [ev for ev in events if isinstance(ev, Compacted)]
    assert len(compacted) == 1 and compacted[0].reason == "auto"
    assert compacted[0].tokens_after < compacted[0].tokens_before
    # The summary request repeats the agent's own request, plus the prompt.
    request = asked[0]["messages"]
    assert [m.content for m in request[:-1]] == ["sys", *[m.content for m in history], "next"]
    assert asked[0]["llm_extra_body"] == {"x": 1} and asked[0]["tools"] == []
    # The model then sees the system prompt and the summary with the task.
    assert [m.role for m in sent[0]] == ["system", "user"]
    assert "next" in (sent[0][1].content or "")
    end = events[-1]
    assert isinstance(end, RunEnd) and end.reason == "done"


@pytest.mark.asyncio
async def test_no_compaction_without_a_window(monkeypatch: pytest.MonkeyPatch):
    sent: list[list[Message]] = []
    monkeypatch.setattr("coreloop.agent.stream_chat", _stream(sent))
    agent = Agent(model="m")
    history = [m for i in range(10) for m in _exchange(i, 3000)]
    events = [ev async for ev in agent.events([*history, Message(role="user", content="next")])]
    assert not any(isinstance(ev, Compacted) for ev in events)


@pytest.mark.asyncio
async def test_measured_prompt_tokens_drive_the_trigger(monkeypatch: pytest.MonkeyPatch):
    sent: list[list[Message]] = []
    monkeypatch.setattr("coreloop.agent.stream_chat", _stream(sent, prompt_tokens=9000))
    agent = Agent(model="m", compact_at=10_000)
    await agent.ask("hi")
    assert agent.context_tokens() >= 9000
    agent.start([*agent.messages, Message(role="user", content="more")])
    assert agent.context_tokens() >= 9000  # same history: the measurement still applies
    agent.start([Message(role="user", content="fresh")])
    assert agent.context_tokens() < 100


@pytest.mark.asyncio
async def test_thrashing_ends_the_run_with_the_history_unchanged(monkeypatch: pytest.MonkeyPatch):
    sent: list[list[Message]] = []
    monkeypatch.setattr("coreloop.agent.stream_chat", _stream(sent))
    monkeypatch.setattr(
        importlib.import_module("coreloop.complete"), "complete", _complete([SUMMARY], [])
    )
    agent = Agent(model="m", system="s" * 30_000, context_window=8192)
    history = [Message(role="user", content="hi")]
    events = [ev async for ev in agent.events(history)]
    end = events[-1]
    assert isinstance(end, RunEnd) and end.reason == "context_full"
    assert end.error and "after compacting" in end.error
    assert sent == []
    assert [m.content for m in agent.messages][1:] == ["hi"]


@pytest.mark.asyncio
async def test_missing_headings_get_one_nudge(monkeypatch: pytest.MonkeyPatch):
    asked: list[dict[str, Any]] = []
    monkeypatch.setattr(
        importlib.import_module("coreloop.complete"),
        "complete",
        _complete(["just text", SUMMARY], asked),
    )
    agent = Agent(model="m")
    agent.start([*_exchange(1, 10)])
    ev = await agent.compact()
    assert ev.summary == SUMMARY and len(asked) == 2
    assert "missing these headings" in (asked[1]["messages"][-1].content or "")


@pytest.mark.asyncio
async def test_an_empty_summary_is_asked_again_without_tools(monkeypatch: pytest.MonkeyPatch):
    """A model that answers the summary request with a tool call gives no text."""
    asked: list[dict[str, Any]] = []
    monkeypatch.setattr(
        importlib.import_module("coreloop.complete"), "complete", _complete(["", SUMMARY], asked)
    )
    agent = Agent(model="m")
    agent.start([*_exchange(1, 10)])
    assert (await agent.compact()).summary == SUMMARY
    [request] = asked[1]["messages"]
    assert "<transcript>" in (request.content or "") and asked[1]["tools"] is None


@pytest.mark.asyncio
async def test_a_summary_after_pinned_messages_is_updated(monkeypatch: pytest.MonkeyPatch):
    asked: list[dict[str, Any]] = []
    monkeypatch.setattr(
        importlib.import_module("coreloop.complete"),
        "complete",
        _complete([SUMMARY, SUMMARY], asked),
    )
    agent = Agent(model="m")
    agent.start([Message(role="user", content="files", meta={"pinned": True}), *_exchange(1, 10)])
    await agent.compact()
    agent.append(*_exchange(2, 10))
    await agent.compact()
    assert "Update it" in (asked[1]["messages"][-1].content or "")


@pytest.mark.asyncio
async def test_empty_summary_raises_and_keeps_history(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        importlib.import_module("coreloop.complete"), "complete", _complete(["", ""], [])
    )
    agent = Agent(model="m")
    agent.start([*_exchange(1, 10)])
    with pytest.raises(CompactionError):
        await agent.compact()
    assert len(agent.messages) == 4


@pytest.mark.asyncio
async def test_a_rejected_request_falls_back_to_the_transcript(monkeypatch: pytest.MonkeyPatch):
    asked: list[dict[str, Any]] = []

    async def complete(messages: list[Message], **kwargs: Any) -> Message:
        asked.append({"messages": messages, **kwargs})
        if len(asked) == 1:
            request = httpx.Request("POST", "http://x")
            raise httpx.HTTPStatusError(
                "400", request=request, response=httpx.Response(400, request=request)
            )
        return Message(role="assistant", content=SUMMARY)

    monkeypatch.setattr(importlib.import_module("coreloop.complete"), "complete", complete)
    agent = Agent(model="m")
    agent.start([*_exchange(1, 10)])
    await agent.compact("the bug")
    [request] = asked[1]["messages"]
    assert "<transcript>" in (request.content or "") and "Focus on: the bug" in (
        request.content or ""
    )
    assert asked[1]["tools"] is None


@pytest.mark.asyncio
async def test_second_compaction_updates_the_summary(monkeypatch: pytest.MonkeyPatch):
    asked: list[dict[str, Any]] = []
    monkeypatch.setattr(
        importlib.import_module("coreloop.complete"),
        "complete",
        _complete([SUMMARY, SUMMARY], asked),
    )
    agent = Agent(model="m")
    agent.start([*_exchange(1, 10)])
    await agent.compact()
    agent.append(*_exchange(2, 10))
    await agent.compact()
    assert "Update it" in (asked[1]["messages"][-1].content or "")
    assert len(agent.messages[0].meta["compacted"]) == 6  # the first summary, its ack, exchange 2
