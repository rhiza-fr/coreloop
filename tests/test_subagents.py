"""Tests for subagents (fork, as_tool), ask(), parent links in events, and stop/abort
propagation."""

import asyncio
import sys
from typing import Any

import pytest
from pydantic import BaseModel

from coreloop import Agent, AgentHooks, Event, MaxTurnsHook, Message, RunStart, ToolResult, Usage
from coreloop.tool_registry import ToolInfo
from coreloop.types import FunctionCall, ToolCall

_U = Usage(prompt_tokens=10, completion_tokens=1, total_tokens=11)


def _text(content: str) -> Message:
    return Message(role="assistant", content=content, model="test", usage=_U)


def _call(name: str, args: str, call_id: str = "c1") -> Message:
    return Message(
        role="assistant",
        tool_calls=[ToolCall(id=call_id, function=FunctionCall(name=name, arguments=args))],
        model="test",
        usage=_U,
    )


class Script(AgentHooks):
    def __init__(self, *responses: Message) -> None:
        self._responses = iter(responses)

    async def on_before_llm(self, agent: Agent) -> Message | None:
        return next(self._responses, _text("[end]"))


def _fake_llm(monkeypatch: pytest.MonkeyPatch, reply: Any) -> None:
    """Route every LLM call (agent and complete) through reply(messages) -> Message."""

    async def fake_stream_chat(*, messages: list[Message], usage: Usage | None = None, **_: Any):
        msg = reply(messages)
        if usage is not None and msg.usage is not None:  # as the real client does
            usage.prompt_tokens += msg.usage.prompt_tokens
            usage.completion_tokens += msg.usage.completion_tokens
            usage.total_tokens += msg.usage.total_tokens
        yield msg

    monkeypatch.setattr("coreloop.agent.stream_chat", fake_stream_chat)
    # "coreloop.complete" names the re-exported function; patch the module itself.
    monkeypatch.setattr(sys.modules["coreloop.complete"], "stream_chat", fake_stream_chat)


# -- fork ----------------------------------------------------------------------


def test_fork_copies_settings_but_not_hooks_or_history():
    def sink(_: Event) -> None:
        pass

    tool = ToolInfo(
        name="t", description="", parameters={"type": "object", "properties": {}}, fn=lambda: ""
    )
    parent = Agent(
        model="m",
        base_url="http://x/v1",
        api_key="k",
        system="sys",
        tools=[tool],
        hooks=MaxTurnsHook(2),
        trace=sink,
        llm_extra_body={"a": 1},
        tool_timeout=5.0,
    )
    parent.start("hello")
    child = parent.fork()
    assert (child.model, child.system, child.trace, child.llm_extra_body, child.tool_timeout) == (
        "m",
        "sys",
        sink,
        {"a": 1},
        5.0,
    )
    assert child.tools == parent.tools and child.tools is not parent.tools
    assert child._cache is parent._cache
    assert type(child.hooks) is AgentHooks
    assert child.messages == []
    assert child.depth == 1
    assert parent.fork(model="other").model == "other"


# -- ask -----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ask_returns_the_final_text_and_accepts_a_string():
    agent = Agent(model="t", cache_dir=None, hooks=Script(_text("42")))
    assert await agent.ask("question") == "42"
    assert agent.messages[0].content == "question"


@pytest.mark.asyncio
async def test_ask_returns_empty_when_the_run_ends_without_a_reply():
    agent = Agent(
        model="t",
        cache_dir=None,
        hooks=[Script(_text("old"), _call("missing", "{}")), MaxTurnsHook(1)],
    )
    assert await agent.ask("first") == "old"
    assert await agent.ask([*agent.messages, Message(role="user", content="next")]) == ""


class Answer(BaseModel):
    value: int


@pytest.mark.asyncio
async def test_ask_with_schema_validates_and_counts_usage(monkeypatch):
    def reply(messages: list[Message]) -> Message:
        if messages[-1].content and "JSON" in messages[-1].content:
            return _text('{"value": 7}')
        return _text("seven")

    _fake_llm(monkeypatch, reply)
    agent = Agent(model="t", cache_dir=None)
    result = await agent.ask("how many?", schema=Answer)
    assert result == Answer(value=7)
    assert agent.last_run is not None
    assert agent.last_run.usage.total_tokens == 22  # run + schema call


# -- as_tool -------------------------------------------------------------------


@pytest.mark.asyncio
async def test_as_tool_runs_a_linked_child_and_rolls_up_usage(monkeypatch):
    def reply(messages: list[Message]) -> Message:
        last = messages[-1]
        if last.role == "tool":
            return _text("parent done")
        if last.content == "go":
            return _call("research", '{"task": "find x"}', call_id="call_r")
        return _text("x is 3")  # the child's task

    _fake_llm(monkeypatch, reply)
    events: list[Event] = []
    researcher = Agent(model="t", cache_dir=None, system="You research.")
    parent = Agent(
        model="t",
        cache_dir=None,
        tools=[researcher.as_tool("research", "Research a topic")],
        trace=events.append,
    )
    await parent.ask("go")

    (tool_msg,) = [m for m in parent.messages if m.role == "tool"]
    assert tool_msg.content == "x is 3" and not tool_msg.is_error
    starts = [e for e in events if isinstance(e, RunStart)]
    assert [s.depth for s in starts] == [0, 1]
    assert starts[1].parent_run_id == parent.run_id
    assert starts[1].parent_call_id == "call_r"
    # every event, not only RunStart, says which level of the tree it came from
    assert {e.depth for e in events if e.run_id == parent.run_id} == {0}
    assert {e.depth for e in events if e.run_id == starts[1].run_id} == {1}
    assert parent.last_run is not None
    assert parent.last_run.usage.total_tokens == 33  # two parent calls + one child call


@pytest.mark.asyncio
async def test_as_tool_with_schema_returns_data(monkeypatch):
    def reply(messages: list[Message]) -> Message:
        last = messages[-1]
        if last.role == "tool":
            return _text("done")
        if last.content == "go":
            return _call("count", '{"task": "count"}')
        if last.content and "JSON" in last.content:
            return _text('{"value": 3}')
        return _text("three")

    _fake_llm(monkeypatch, reply)
    counter = Agent(model="t", cache_dir=None)
    parent = Agent(
        model="t", cache_dir=None, tools=[counter.as_tool("count", "Count", schema=Answer)]
    )
    await parent.ask("go")
    (tool_msg,) = [m for m in parent.messages if m.role == "tool"]
    assert tool_msg.data == Answer(value=3)
    assert tool_msg.content == '{"value":3}'


@pytest.mark.asyncio
async def test_depth_limit_returns_an_error_instead_of_recursing(monkeypatch):
    def reply(messages: list[Message]) -> Message:
        last = messages[-1]
        if last.role == "tool":
            return _text(f"saw: {last.content}")
        return _call("delegate", '{"task": "again"}')

    _fake_llm(monkeypatch, reply)
    agent = Agent(model="t", cache_dir=None)
    agent.add_tools(agent.as_tool("delegate", "Delegate", max_depth=1))
    await agent.ask("go")
    (tool_msg,) = [m for m in agent.messages if m.role == "tool"]
    # depth 0 -> child at depth 1 runs; its own delegate call is refused
    assert "saw: Error: subagent depth limit (1) reached" in (tool_msg.content or "")


# -- stop/abort propagation ----------------------------------------------------


@pytest.mark.asyncio
async def test_abort_reaches_a_running_child():
    started = asyncio.Event()

    async def slow() -> str:
        started.set()
        await asyncio.sleep(10)
        return "never"

    tool = ToolInfo(
        name="slow", description="", parameters={"type": "object", "properties": {}}, fn=slow
    )
    parent = Agent(model="t", cache_dir=None)
    child = parent.fork(tools=[tool], hooks=Script(_call("slow", "{}")))

    task = asyncio.create_task(child.ask("go"))
    await asyncio.wait_for(started.wait(), 2)
    parent.abort()
    await asyncio.wait_for(task, 2)
    assert child.last_run is not None and child.last_run.reason == "aborted"


@pytest.mark.asyncio
async def test_idle_children_are_not_stopped():
    parent = Agent(model="t", cache_dir=None)
    child = parent.fork(hooks=Script(_text("ok")))
    parent.stop()
    assert await child.ask("go") == "ok"


def test_tool_result_is_reexported():
    assert ToolResult(content="x").is_error is False
