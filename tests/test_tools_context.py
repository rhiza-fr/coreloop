"""Tests for RunContext injection, sync tools, parallel_safe, ToolResult, the mutable
tool set, and abort() not leaking its cancellation."""

import asyncio
import tempfile
import threading
import time
from typing import Any

import pytest

from coreloop import (
    Agent,
    AgentHooks,
    Event,
    JsonlTrace,
    Message,
    RunContext,
    ToolDecision,
    ToolEnd,
    ToolResult,
    read_trace,
    tool,
)
from coreloop.tool_registry import ToolInfo
from coreloop.tools import make_tools
from coreloop.tools.bash import make_bash_tool
from coreloop.types import FunctionCall, ToolCall


def _text(content: str) -> Message:
    return Message(role="assistant", content=content, model="test")


def _calls(*names: str, args: str = "{}") -> Message:
    return Message(
        role="assistant",
        tool_calls=[
            ToolCall(id=f"c{i}", function=FunctionCall(name=n, arguments=args))
            for i, n in enumerate(names)
        ],
        model="test",
    )


class Script(AgentHooks):
    def __init__(self, *responses: Message) -> None:
        self._responses = iter(responses)

    async def on_before_llm(self, agent: Agent) -> Message | None:
        return next(self._responses, _text("[end]"))


async def _drain(agent: Agent) -> list[Message]:
    return [m async for m in agent.run([Message(role="user", content="go")])]


def _tool_msgs(agent: Agent) -> list[Message]:
    return [m for m in agent.messages if m.role == "tool"]


# -- RunContext ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_context_is_injected_and_hidden_from_schema():
    seen: list[RunContext] = []

    @tool
    async def whoami(x: str, ctx: RunContext) -> str:
        """Report the call."""
        seen.append(ctx)
        return f"{x}:{ctx.call.id}"

    assert set(whoami.parameters["properties"]) == {"x"}
    assert whoami.parameters["required"] == ["x"]
    assert whoami.context_param == "ctx"

    agent = Agent(
        model="t", cache_dir=None, tools=[whoami], hooks=Script(_calls("whoami", args='{"x": "a"}'))
    )
    await _drain(agent)
    assert _tool_msgs(agent)[0].content == "a:c0"
    (ctx,) = seen
    assert ctx.agent is agent
    assert ctx.run_id == agent.run_id
    assert ctx.turn == 1
    assert ctx.usage is agent.run_usage


def test_string_annotation_is_recognised():
    async def fn(ctx: "RunContext", y: int) -> str:  # noqa: V107
        return ""

    info = tool(fn, name="strann")
    assert info.context_param == "ctx"
    assert set(info.parameters["properties"]) == {"y"}


@pytest.mark.asyncio
async def test_run_context_can_stop_the_agent():
    @tool
    async def handoff(ctx: RunContext) -> str:
        """Stop and hand off."""
        ctx.agent.stop("handed_off")
        return "ok"

    agent = Agent(model="t", cache_dir=None, tools=[handoff], hooks=Script(_calls("handoff")))
    await _drain(agent)
    assert agent.last_run is not None and agent.last_run.reason == "handed_off"


# -- sync tools ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_sync_tool_runs_in_a_worker_thread():
    main = threading.get_ident()
    threads: list[int] = []

    @tool
    def blocking(n: int) -> str:
        """A sync tool."""
        threads.append(threading.get_ident())
        time.sleep(0.01)
        return str(n * 2)

    assert blocking.parameters["properties"] == {"n": {"type": "integer"}}
    agent = Agent(
        model="t",
        cache_dir=None,
        tools=[blocking],
        hooks=Script(_calls("blocking", args='{"n": 21}')),
    )
    await _drain(agent)
    assert _tool_msgs(agent)[0].content == "42"
    assert threads and threads[0] != main


# -- parallel_safe -------------------------------------------------------------


def _concurrency_tool(name: str, safe: bool, peak: list[int], active: list[int]) -> ToolInfo:
    async def fn() -> str:
        active[0] += 1
        peak[0] = max(peak[0], active[0])
        await asyncio.sleep(0.05)
        active[0] -= 1
        return name

    return ToolInfo(
        name=name,
        description="",
        parameters={"type": "object", "properties": {}},
        fn=fn,
        parallel_safe=safe,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("safe", "expected_peak"), [(True, 2), (False, 1)])
async def test_parallel_safe_controls_concurrency(safe: bool, expected_peak: int):
    peak, active = [0], [0]
    tools = [_concurrency_tool("a", safe, peak, active), _concurrency_tool("b", safe, peak, active)]
    agent = Agent(model="t", cache_dir=None, tools=tools, hooks=Script(_calls("a", "b")))
    await _drain(agent)
    assert peak[0] == expected_peak
    assert [m.content for m in _tool_msgs(agent)] == ["a", "b"]  # call order kept


def test_edit_and_bash_are_not_parallel_safe():
    with tempfile.TemporaryDirectory() as root:
        by_name = {t.name: t for t in make_tools(root)}
        assert not by_name["edit"].parallel_safe
        assert by_name["read"].parallel_safe
        assert not make_bash_tool(root).parallel_safe


# -- ToolResult ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_tool_result_carries_data_and_error_flag():
    @tool
    async def lookup(key: str) -> ToolResult:
        """Structured lookup."""
        return ToolResult(content=f"no {key}", data={"key": key, "hits": 0}, is_error=True)

    events: list[Event] = []
    agent = Agent(
        model="t",
        cache_dir=None,
        tools=[lookup],
        hooks=Script(_calls("lookup", args='{"key": "k"}')),
        trace=events.append,
    )
    await _drain(agent)
    (msg,) = _tool_msgs(agent)
    assert (msg.content, msg.data, msg.is_error) == ("no k", {"key": "k", "hits": 0}, True)
    end = next(e for e in events if isinstance(e, ToolEnd))
    assert end.result.data == {"key": "k", "hits": 0}


@pytest.mark.asyncio
async def test_internal_errors_set_is_error():
    @tool
    async def boom() -> str:
        """Fails."""
        raise RuntimeError("bad")

    agent = Agent(model="t", cache_dir=None, tools=[boom], hooks=Script(_calls("boom", "nope")))
    await _drain(agent)
    assert [m.is_error for m in _tool_msgs(agent)] == [True, True]


@pytest.mark.asyncio
async def test_hooks_can_inject_tool_results_and_str_replacement_keeps_flags():
    class Inject(AgentHooks):
        async def on_before_tool(self, agent, name, args, call) -> ToolDecision:
            return ToolResult(content="cached", data=[1], is_error=False)

    class Redact(AgentHooks):
        async def on_after_tool(self, agent, name, args, result, call) -> str | None:
            return result.upper()

    t = ToolInfo(
        name="t", description="", parameters={"type": "object", "properties": {}}, fn=lambda: ""
    )
    agent = Agent(
        model="t", cache_dir=None, tools=[t], hooks=[Script(_calls("t")), Inject(), Redact()]
    )
    await _drain(agent)
    (msg,) = _tool_msgs(agent)
    assert (msg.content, msg.data) == ("CACHED", [1])


def test_trace_falls_back_to_repr_for_non_json_data(tmp_path):
    class Opaque:
        def __repr__(self) -> str:
            return "<opaque>"

    msg = Message(role="tool", content="x", tool_call_id="c", data=Opaque())
    call = ToolCall(id="c", function=FunctionCall(name="t"))
    JsonlTrace(tmp_path / "t.jsonl")(ToolEnd(run_id="r", call=call, result=msg))
    assert read_trace(tmp_path / "t.jsonl")[0]["result"]["data"] == "<opaque>"


# -- mutable tool set ----------------------------------------------------------


@pytest.mark.asyncio
async def test_tool_set_can_change_between_turns(monkeypatch):
    offered: list[list[str]] = []
    replies = iter([_calls("ls"), _text("done")])

    async def fake_stream_chat(*, tools: list[ToolInfo] | None, **_: Any):
        offered.append(sorted(t.name for t in tools or []))
        yield next(replies)

    monkeypatch.setattr("coreloop.agent.stream_chat", fake_stream_chat)

    class DropAfterFirstTurn(AgentHooks):
        async def on_before_turn(self, agent: Agent) -> None:
            if agent.turn == 2:
                agent.tools.pop("ls")

    with tempfile.TemporaryDirectory() as root:
        agent = Agent(model="t", cache_dir=None, root=root, hooks=DropAfterFirstTurn())
        agent.add_tools("ls", "read")
        await _drain(agent)
    assert offered == [["ls", "read"], ["read"]]


# -- abort() does not leak its cancellation ------------------------------------


@pytest.mark.asyncio
async def test_abort_without_a_suspension_point_does_not_leak():
    class AbortOnTurn(AgentHooks):
        async def on_before_turn(self, agent: Agent) -> None:
            agent.abort()

    agent = Agent(model="t", cache_dir=None, hooks=[AbortOnTurn(), Script(_text("x"))])
    await _drain(agent)
    assert agent.last_run is not None and agent.last_run.reason == "aborted"
    await asyncio.sleep(0.01)  # would raise CancelledError if the cancel leaked
    task = asyncio.current_task()
    assert task is not None and task.cancelling() == 0


@pytest.mark.asyncio
async def test_abort_during_tools_answers_every_call():
    """A history with unanswered tool calls is rejected by the next request."""
    started = asyncio.Event()

    async def quick() -> str:
        """Finish at once."""
        return "done"

    async def slow() -> str:
        """Never finish."""
        started.set()
        await asyncio.sleep(60)
        return "never"

    agent = Agent(
        model="t",
        cache_dir=None,
        tools=[tool(quick), tool(slow)],
        hooks=Script(_calls("quick", "slow")),
    )

    async def abort_when_started() -> None:
        await started.wait()
        await asyncio.sleep(0.05)
        agent.abort()

    await asyncio.gather(_drain(agent), abort_when_started())
    assert agent.last_run is not None and agent.last_run.reason == "aborted"
    results = [m for m in agent.messages if m.role == "tool"]
    assert [m.tool_call_id for m in results] == ["c0", "c1"]
    assert results[0].content == "done" and not results[0].is_error
    assert "interrupted" in (results[1].content or "") and results[1].is_error
