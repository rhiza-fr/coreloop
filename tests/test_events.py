"""Tests for the event stream, trace sink, end reasons, usage, and multimodal attachments."""

import asyncio
import base64
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from coreloop import (
    Agent,
    AgentHooks,
    Event,
    HookError,
    ImagePart,
    JsonlTrace,
    MaxTurnsHook,
    Message,
    RunEnd,
    ToolEnd,
    ToolStart,
    Usage,
    read_trace,
)
from coreloop.tool_registry import ToolInfo
from coreloop.types import FunctionCall, ToolCall, _dump_messages


def _text(content: str) -> Message:
    return Message(role="assistant", content=content, model="test")


def _calls(name: str = "echo", args: str = "{}") -> Message:
    return Message(
        role="assistant",
        tool_calls=[ToolCall(id="c1", function=FunctionCall(name=name, arguments=args))],
        model="test",
    )


class Script(AgentHooks):
    def __init__(self, *responses: Message) -> None:
        self._responses = iter(responses)

    async def on_before_llm(self, agent: Agent) -> Message | None:
        return next(self._responses, _text("[end]"))


def _tool(fn: Any = None) -> ToolInfo:
    async def default() -> str:
        return "ok"

    return ToolInfo(
        name="echo",
        description="",
        parameters={"type": "object", "properties": {}},
        fn=fn or default,
    )


async def _events(agent: Agent, prompt: str = "go") -> list[Event]:
    return [e async for e in agent.events([Message(role="user", content=prompt)])]


# -- event stream --------------------------------------------------------------


@pytest.mark.asyncio
async def test_event_sequence_for_a_tool_turn():
    agent = Agent(model="t", cache_dir=None, tools=[_tool()], hooks=Script(_calls(), _text("done")))
    evs = await _events(agent)
    assert [e.kind for e in evs] == [
        "run_start",
        "turn_start",
        "llm_end",
        "tool_start",
        "tool_end",
        "turn_end",
        "turn_start",
        "llm_end",
        "turn_end",
        "run_end",
    ]
    assert {e.run_id for e in evs} == {agent.run_id}
    assert [e.turn for e in evs] == [0, 1, 1, 1, 1, 1, 2, 2, 2, 2]


@pytest.mark.asyncio
async def test_tool_start_is_emitted_before_the_tool_runs():
    seen: list[Event] = []

    async def fn() -> str:
        assert any(isinstance(e, ToolStart) for e in seen)
        return "ok"

    agent = Agent(
        model="t",
        cache_dir=None,
        tools=[_tool(fn)],
        hooks=Script(_calls(), _text("done")),
        trace=seen.append,
    )
    await _events(agent)
    tool_end = next(e for e in seen if isinstance(e, ToolEnd))
    assert tool_end.result.content == "ok"


@pytest.mark.asyncio
async def test_run_yields_the_same_messages_as_before():
    agent = Agent(model="t", cache_dir=None, tools=[_tool()], hooks=Script(_calls(), _text("done")))
    msgs = [m async for m in agent.run([Message(role="user", content="go")])]
    assert [m.role for m in msgs] == ["assistant", "tool", "assistant"]


# -- end reasons ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_reason_done():
    agent = Agent(model="t", cache_dir=None, hooks=Script(_text("hi")))
    evs = await _events(agent)
    assert isinstance(evs[-1], RunEnd)
    assert evs[-1].reason == "done"
    assert agent.last_run is evs[-1]


@pytest.mark.asyncio
async def test_reason_max_turns():
    hooks = [Script(_calls(), _calls(), _text("x")), MaxTurnsHook(1)]
    agent = Agent(model="t", cache_dir=None, tools=[_tool()], hooks=hooks)
    await _events(agent)
    assert agent.last_run is not None and agent.last_run.reason == "max_turns"
    assert agent.stop_reason == "max_turns"


@pytest.mark.asyncio
async def test_reason_from_stop_in_a_tool():
    agent: Agent

    async def fn() -> str:
        agent.stop("needs_human")
        return "paused"

    agent = Agent(model="t", cache_dir=None, tools=[_tool(fn)], hooks=Script(_calls()))
    await _events(agent)
    assert agent.last_run is not None and agent.last_run.reason == "needs_human"


@pytest.mark.asyncio
async def test_reason_aborted():
    agent: Agent

    async def fn() -> str:
        agent.abort()
        await asyncio.sleep(10)
        return "never"

    agent = Agent(model="t", cache_dir=None, tools=[_tool(fn)], hooks=Script(_calls()))
    await asyncio.wait_for(_events(agent), timeout=2)
    assert agent.last_run is not None and agent.last_run.reason == "aborted"


@pytest.mark.asyncio
async def test_reason_error_is_traced_before_raising():
    class Veto(AgentHooks):
        async def on_before_turn(self, agent: Agent) -> None:
            raise HookError("budget exceeded")

    seen: list[Event] = []
    agent = Agent(model="t", cache_dir=None, hooks=Veto(), trace=seen.append)
    with pytest.raises(HookError):
        await _events(agent)
    end = seen[-1]
    assert isinstance(end, RunEnd)
    assert end.reason == "error"
    assert end.error == "HookError: budget exceeded"


# -- usage and deltas ----------------------------------------------------------


@pytest.mark.asyncio
async def test_usage_is_summed_per_run_and_deltas_emitted(monkeypatch):
    replies = iter(["call", "text"])

    async def fake_stream_chat(**_: Any):
        kind = next(replies)
        u = Usage(prompt_tokens=10, completion_tokens=2, total_tokens=12)
        if kind == "call":
            yield _calls().model_copy(update={"usage": u})
        else:
            yield Message(role="assistant", content="do", partial=True)
            yield Message(role="assistant", content="done", usage=u)

    monkeypatch.setattr("coreloop.agent.stream_chat", fake_stream_chat)
    agent = Agent(model="t", cache_dir=None, tools=[_tool()])
    evs = await _events(agent)
    assert "llm_delta" in [e.kind for e in evs]
    assert agent.last_run is not None
    assert agent.last_run.usage == Usage(prompt_tokens=20, completion_tokens=4, total_tokens=24)


# -- trace sink ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_jsonl_trace_from_path(tmp_path: Path):
    path = tmp_path / "trace.jsonl"
    agent = Agent(
        model="t",
        cache_dir=None,
        tools=[_tool()],
        hooks=Script(_calls(), _text("done")),
        trace=str(path),
    )
    await _events(agent)
    rows = read_trace(path)
    assert rows[0]["kind"] == "run_start"
    assert rows[-1]["kind"] == "run_end"
    assert rows[-1]["reason"] == "done"
    assert {r["run_id"] for r in rows} == {agent.run_id}


def test_jsonl_trace_skips_deltas_by_default(tmp_path: Path):
    from coreloop import LLMDelta

    ev = LLMDelta(run_id="r", message=Message(role="assistant", content="x", partial=True))
    JsonlTrace(tmp_path / "a.jsonl")(ev)
    JsonlTrace(tmp_path / "b.jsonl", deltas=True)(ev)
    assert not (tmp_path / "a.jsonl").exists()
    assert read_trace(tmp_path / "b.jsonl")[0]["kind"] == "llm_delta"


@pytest.mark.asyncio
async def test_step_mode_emits_turn_events_only():
    seen: list[Event] = []
    agent = Agent(model="t", cache_dir=None, hooks=Script(_text("hi")), trace=seen.append)
    agent.start([Message(role="user", content="go")])
    await agent.step()
    assert [e.kind for e in seen] == ["turn_start", "llm_end", "turn_end"]


@pytest.mark.asyncio
async def test_failing_trace_sink_does_not_break_the_run():
    def broken(_: Event) -> None:
        raise OSError("disk full")

    agent = Agent(model="t", cache_dir=None, hooks=Script(_text("hi")), trace=broken)
    await _events(agent)
    assert agent.messages[-1].content == "hi"


# -- ontology ------------------------------------------------------------------


def test_unknown_role_is_rejected():
    with pytest.raises(ValidationError):
        Message.model_validate({"role": "bogus", "content": "x"})


def test_attachments_are_sent_as_content_parts(tmp_path: Path):
    png = tmp_path / "dot.png"
    png.write_bytes(b"\x89PNG fake")
    msg = Message(role="user", content="What is this?", attachments=[ImagePart.from_path(png)])
    (dumped,) = _dump_messages([msg])
    data = base64.b64encode(b"\x89PNG fake").decode()
    assert dumped["content"] == [
        {"type": "text", "text": "What is this?"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}},
    ]


def test_attachments_without_text():
    msg = Message(role="user", attachments=[ImagePart.from_url("https://x/y.jpg", "low")])
    (dumped,) = _dump_messages([msg])
    assert dumped["content"] == [
        {"type": "image_url", "image_url": {"url": "https://x/y.jpg", "detail": "low"}}
    ]
