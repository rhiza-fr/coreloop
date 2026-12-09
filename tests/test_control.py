"""Tests for hook composition, tool decisions, fail-closed hooks, step(), and prepare_messages."""

import asyncio
from typing import Any

import pytest

from coreloop import (
    Agent,
    AgentHooks,
    Deny,
    HookError,
    Message,
    Rewrite,
    ToolDecision,
    Turn,
)
from coreloop.tool_registry import ToolInfo
from coreloop.types import FunctionCall, ToolCall, _dump_messages


def _text(content: str) -> Message:
    return Message(role="assistant", content=content, model="test")


def _calls(name: str, args: str = "{}", call_id: str = "call_1") -> Message:
    return Message(
        role="assistant",
        tool_calls=[ToolCall(id=call_id, function=FunctionCall(name=name, arguments=args))],
        model="test",
    )


def _echo_tool(executed: list[str] | None = None) -> ToolInfo:
    async def fn(x: str = "") -> str:
        if executed is not None:
            executed.append(x)
        return f"echo:{x}"

    return ToolInfo(
        name="echo",
        description="",
        parameters={"type": "object", "properties": {"x": {"type": "string"}}},
        fn=fn,
    )


class Script(AgentHooks):
    """Injects pre-canned LLM responses, skipping HTTP."""

    def __init__(self, *responses: Message) -> None:
        self._responses = iter(responses)

    async def on_before_llm(self, agent: Agent) -> Message | None:
        return next(self._responses, _text("[end]"))


class Recorder(AgentHooks):
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def on_before_agent(self, agent: Agent) -> None:
        self.calls.append("before_agent")

    async def on_before_turn(self, agent: Agent) -> None:
        self.calls.append("before_turn")

    async def on_after_turn(self, agent: Agent) -> None:
        self.calls.append("after_turn")


async def _drain(agent: Agent, prompt: str = "go") -> list[Message]:
    return [m async for m in agent.run([Message(role="user", content=prompt)])]


def _tool_results(agent: Agent) -> list[str | None]:
    return [m.content for m in agent.messages if m.role == "tool"]


# -- composition ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_hook_list_notifies_every_hook():
    a, b = Recorder(), Recorder()
    await _drain(Agent(model="t", cache_dir=None, hooks=[Script(_text("hi")), a, b]))
    assert a.calls == b.calls == ["before_agent", "before_turn", "after_turn"]


@pytest.mark.asyncio
async def test_before_llm_first_injection_wins():
    agent = Agent(model="t", cache_dir=None, hooks=[Script(_text("a")), Script(_text("b"))])
    await _drain(agent)
    assert agent.messages[-1].content == "a"


@pytest.mark.asyncio
async def test_after_llm_is_a_pipeline():
    class Suffix(AgentHooks):
        def __init__(self, s: str) -> None:
            self.s = s

        async def on_after_llm(self, agent: Agent, message: Message) -> Message | None:
            return message.model_copy(update={"content": (message.content or "") + self.s})

    agent = Agent(model="t", cache_dir=None, hooks=[Script(_text("x")), Suffix("1"), Suffix("2")])
    await _drain(agent)
    assert agent.messages[-1].content == "x12"


@pytest.mark.asyncio
async def test_failing_hook_does_not_skip_later_hooks():
    class Broken(AgentHooks):
        async def on_after_turn(self, agent: Agent) -> None:
            raise RuntimeError("boom")

    rec = Recorder()
    await _drain(Agent(model="t", cache_dir=None, hooks=[Script(_text("hi")), Broken(), rec]))
    assert "after_turn" in rec.calls


# -- tool decisions ------------------------------------------------------------


class RewriteX(AgentHooks):
    def __init__(self, suffix: str) -> None:
        self.suffix = suffix

    async def on_before_tool(
        self, agent: Agent, name: str, args: dict[str, Any], call: ToolCall
    ) -> ToolDecision:
        return Rewrite({"x": args.get("x", "") + self.suffix})


@pytest.mark.asyncio
async def test_rewrite_chains_and_reaches_tool():
    executed: list[str] = []
    hooks = [Script(_calls("echo", '{"x": "_"}'), _text("done")), RewriteX("a"), RewriteX("b")]
    agent = Agent(model="t", cache_dir=None, tools=[_echo_tool(executed)], hooks=hooks)
    await _drain(agent)
    assert executed == ["_ab"]
    assert _tool_results(agent) == ["echo:_ab"]


@pytest.mark.asyncio
async def test_rewrite_is_validated_against_schema():
    class BadRewrite(AgentHooks):
        async def on_before_tool(self, agent, name, args, call) -> ToolDecision:
            return Rewrite({"nope": 1})

    executed: list[str] = []
    hooks = [Script(_calls("echo"), _text("done")), BadRewrite()]
    agent = Agent(model="t", cache_dir=None, tools=[_echo_tool(executed)], hooks=hooks)
    await _drain(agent)
    assert not executed
    assert "unexpected arguments: nope" in (_tool_results(agent)[0] or "")


@pytest.mark.asyncio
async def test_deny_skips_tool_and_reports_reason():
    seen: list[str] = []

    class Policy(AgentHooks):
        async def on_before_tool(self, agent, name, args, call) -> ToolDecision:
            return Deny("not allowed here")

        async def on_after_tool(self, agent, name, args, result, call) -> str | None:
            seen.append(result)
            return None

    executed: list[str] = []
    hooks = [Script(_calls("echo"), _text("done")), Policy()]
    agent = Agent(model="t", cache_dir=None, tools=[_echo_tool(executed)], hooks=hooks)
    await _drain(agent)
    assert not executed
    assert _tool_results(agent) == ["Error: tool 'echo' denied: not allowed here"]
    assert seen == _tool_results(agent)


@pytest.mark.asyncio
async def test_deny_short_circuits_later_hooks():
    called: list[str] = []

    class Later(AgentHooks):
        async def on_before_tool(self, agent, name, args, call) -> ToolDecision:
            called.append("later")
            return None

    class Policy(AgentHooks):
        async def on_before_tool(self, agent, name, args, call) -> ToolDecision:
            return Deny()

    hooks = [Script(_calls("echo"), _text("done")), Policy(), Later()]
    await _drain(Agent(model="t", cache_dir=None, tools=[_echo_tool()], hooks=hooks))
    assert called == []


@pytest.mark.asyncio
async def test_before_tool_exception_denies_call():
    class Broken(AgentHooks):
        async def on_before_tool(self, agent, name, args, call) -> ToolDecision:
            raise RuntimeError("policy crashed")

    executed: list[str] = []
    hooks = [Script(_calls("echo"), _text("done")), Broken()]
    agent = Agent(model="t", cache_dir=None, tools=[_echo_tool(executed)], hooks=hooks)
    await _drain(agent)
    assert not executed
    result = _tool_results(agent)[0] or ""
    assert "denied" in result
    assert "policy crashed" in result


@pytest.mark.asyncio
async def test_tool_hooks_receive_the_tool_call():
    ids: list[tuple[str, str]] = []

    class Correlate(AgentHooks):
        async def on_before_tool(self, agent, name, args, call) -> ToolDecision:
            ids.append(("before", call.id))
            return None

        async def on_after_tool(self, agent, name, args, result, call) -> str | None:
            ids.append(("after", call.id))
            return None

    hooks = [Script(_calls("echo", call_id="abc"), _text("done")), Correlate()]
    await _drain(Agent(model="t", cache_dir=None, tools=[_echo_tool()], hooks=hooks))
    assert ids == [("before", "abc"), ("after", "abc")]


# -- fail-closed ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_critical_hook_exception_ends_run():
    class Critical(AgentHooks):
        critical = True

        async def on_after_turn(self, agent: Agent) -> None:
            raise RuntimeError("audit log unavailable")

    agent = Agent(model="t", cache_dir=None, hooks=[Script(_text("hi")), Critical()])
    with pytest.raises(HookError, match="audit log unavailable"):
        await _drain(agent)


@pytest.mark.asyncio
async def test_hook_error_propagates_from_any_hook():
    class Veto(AgentHooks):
        async def on_before_turn(self, agent: Agent) -> None:
            raise HookError("budget exceeded")

    with pytest.raises(HookError, match="budget exceeded"):
        await _drain(Agent(model="t", cache_dir=None, hooks=Veto()))


@pytest.mark.asyncio
async def test_hook_error_on_one_call_cancels_the_others():
    cancelled: list[str] = []

    async def slow() -> str:
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.append("slow")
            raise
        return "never"

    slow_tool = ToolInfo(
        name="slow", description="", parameters={"type": "object", "properties": {}}, fn=slow
    )

    class Veto(AgentHooks):
        async def on_before_tool(self, agent, name, args, call) -> ToolDecision:
            if name == "echo":
                await asyncio.sleep(0.05)  # let slow start first
                raise HookError("vetoed")
            return None

    both = Message(
        role="assistant",
        tool_calls=[
            ToolCall(id="a", function=FunctionCall(name="slow", arguments="{}")),
            ToolCall(id="b", function=FunctionCall(name="echo", arguments="{}")),
        ],
    )
    agent = Agent(
        model="t", cache_dir=None, tools=[slow_tool, _echo_tool()], hooks=[Script(both), Veto()]
    )
    with pytest.raises(HookError, match="vetoed"):
        await _drain(agent)
    assert cancelled == ["slow"]


@pytest.mark.asyncio
async def test_noncritical_hook_exception_is_swallowed():
    class Broken(AgentHooks):
        async def on_after_turn(self, agent: Agent) -> None:
            raise RuntimeError("boom")

    agent = Agent(model="t", cache_dir=None, hooks=[Script(_text("hi")), Broken()])
    await _drain(agent)
    assert agent.messages[-1].content == "hi"


# -- step / call_llm / exec_tools ----------------------------------------------


@pytest.mark.asyncio
async def test_step_drives_one_turn_at_a_time():
    rec = Recorder()
    hooks = [Script(_calls("echo", '{"x": "1"}'), _text("done")), rec]
    agent = Agent(model="t", cache_dir=None, system="sys", tools=[_echo_tool()], hooks=hooks)
    agent.start([Message(role="user", content="go")])

    turns: list[Turn] = []
    while not (turns and turns[-1].done):
        turns.append(await agent.step())

    assert len(turns) == 2
    assert turns[0].assistant is not None and turns[0].assistant.tool_calls
    assert [m.content for m in turns[0].tool_results] == ["echo:1"]
    assert turns[1].assistant is not None and turns[1].assistant.content == "done"
    assert [m.role for m in agent.messages] == ["system", "user", "assistant", "tool", "assistant"]
    # step() fires per-turn hooks only
    assert rec.calls == ["before_turn", "after_turn", "before_turn", "after_turn"]


@pytest.mark.asyncio
async def test_call_llm_and_exec_tools_split_the_turn():
    executed: list[str] = []
    hooks = Script(_calls("echo", '{"x": "a"}'), _text("done"))
    agent = Agent(model="t", cache_dir=None, tools=[_echo_tool(executed)], hooks=hooks)
    agent.start([Message(role="user", content="go")])

    msg = await agent.call_llm()
    assert msg is not None and msg.tool_calls
    assert executed == []  # code decides whether and how to run the calls

    results = await agent.exec_tools(msg.tool_calls)
    assert [r.content for r in results] == ["echo:a"]
    assert executed == ["a"]

    agent.append(Message(role="user", content="thanks"))
    final = await agent.call_llm()
    assert final is not None and final.content == "done"
    assert [m.role for m in agent.messages] == ["user", "assistant", "tool", "user", "assistant"]


@pytest.mark.asyncio
async def test_abort_during_step_returns_partial_turn():
    agent: Agent

    async def slow(x: str = "") -> str:
        agent.abort()
        await asyncio.sleep(10)
        return "never"

    tool = ToolInfo(
        name="echo",
        description="",
        parameters={"type": "object", "properties": {"x": {"type": "string"}}},
        fn=slow,
    )
    agent = Agent(model="t", cache_dir=None, tools=[tool], hooks=Script(_calls("echo")))
    agent.start([Message(role="user", content="go")])
    turn = await asyncio.wait_for(agent.step(), timeout=2)
    assert turn.assistant is not None
    assert turn.tool_results == []
    assert agent.stopped


# -- prepare_messages / meta ---------------------------------------------------


@pytest.mark.asyncio
async def test_prepare_messages_changes_what_is_sent_not_history(monkeypatch):
    sent: list[list[Message]] = []

    async def fake_stream_chat(*, messages: list[Message], **_: Any):
        sent.append(list(messages))
        yield Message(role="assistant", content="ok")

    monkeypatch.setattr("coreloop.agent.stream_chat", fake_stream_chat)

    class LastOnly(AgentHooks):
        async def prepare_messages(self, agent, messages) -> list[Message] | None:
            return [m for m in messages if not m.meta.get("private")]

    agent = Agent(model="t", cache_dir=None, system="sys", hooks=[LastOnly()])
    history = [
        Message(role="user", content="secret", meta={"private": True}),
        Message(role="user", content="hello"),
    ]
    await _drain_messages(agent, history)

    assert [m.content for m in sent[0]] == ["sys", "hello"]
    assert [m.content for m in agent.messages] == ["sys", "secret", "hello", "ok"]


@pytest.mark.asyncio
async def test_prepare_messages_not_called_when_llm_injected():
    called: list[str] = []

    class Spy(AgentHooks):
        async def prepare_messages(self, agent, messages) -> list[Message] | None:
            called.append("x")
            return None

    await _drain(Agent(model="t", cache_dir=None, hooks=[Script(_text("hi")), Spy()]))
    assert called == []


def test_meta_is_not_sent_to_the_api():
    dumped = _dump_messages([Message(role="user", content="hi", meta={"pinned": True})])
    assert dumped == [{"role": "user", "content": "hi"}]


async def _drain_messages(agent: Agent, messages: list[Message]) -> None:
    async for _ in agent.run(messages):
        pass
