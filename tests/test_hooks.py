"""Tests for AgentHooks firing order and injection/replacement contracts."""

from typing import Any

import pytest

from coreloop import Agent, AgentHooks, MaxTurnsHook, Message, ToolDecision
from coreloop.hooks import HookChain, find_hook
from coreloop.tool_registry import ToolInfo
from coreloop.types import FunctionCall, ToolCall

# -- Helpers --------------------------------------------------------------------


def _text_msg(content: str = "hello") -> Message:
    return Message(role="assistant", content=content, model="test")


def _tool_msg(name: str, args: str = "{}") -> Message:
    return Message(
        role="assistant",
        tool_calls=[ToolCall(id="call_1", function=FunctionCall(name=name, arguments=args))],
        model="test",
    )


def _noop_tool(name: str) -> ToolInfo:
    async def fn() -> str:
        return f"{name} result"

    return ToolInfo(
        name=name, description="test", parameters={"type": "object", "properties": {}}, fn=fn
    )


class RecordingHook(AgentHooks):
    """Records every hook invocation name; subclass to override individual hooks."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def on_before_agent(self, agent: Agent) -> None:
        """Record the before_agent event."""
        self.calls.append("before_agent")

    async def on_after_agent(self, agent: Agent) -> None:
        """Record the after_agent event."""
        self.calls.append("after_agent")

    async def on_before_turn(self, agent: Agent) -> None:
        """Record the before_turn event."""
        self.calls.append("before_turn")

    async def on_after_turn(self, agent: Agent) -> None:
        """Record the after_turn event."""
        self.calls.append("after_turn")

    async def on_before_llm(self, agent: Agent) -> Message | None:
        """Record the before_llm event and return None (no injection)."""
        self.calls.append("before_llm")
        return None

    async def on_after_llm(self, agent: Agent, message: Message) -> Message | None:
        """Record the after_llm event and return None (no replacement)."""
        self.calls.append("after_llm")
        return None

    async def on_before_tool(
        self, agent: Agent, name: str, args: dict[str, Any], call: ToolCall
    ) -> ToolDecision:
        """Record the before_tool event and return None (no injection)."""
        self.calls.append(f"before_tool:{name}")
        return None

    async def on_after_tool(
        self, agent: Agent, name: str, args: dict[str, Any], result: str, call: ToolCall
    ) -> None:
        """Record the after_tool event."""
        self.calls.append(f"after_tool:{name}")


class InjectingHook(RecordingHook):
    """RecordingHook that injects LLM responses via on_before_llm, skipping HTTP."""

    def __init__(self, responses: list[Message]) -> None:
        super().__init__()
        self._responses = iter(responses)

    async def on_before_llm(self, agent: Agent) -> Message | None:
        """Return the next pre-canned response, skipping the real LLM call."""
        await super().on_before_llm(agent)  # records "before_llm"
        return next(self._responses, _text_msg("[end]"))


def _agent(hook: AgentHooks, tools: list[ToolInfo] | None = None) -> Agent:
    # ollama requires no API key, so Agent construction always succeeds.
    return Agent(model="test", hooks=hook, tools=tools)


# -- Firing-order tests ---------------------------------------------------------


@pytest.mark.asyncio
async def test_text_turn_hook_order():
    """Single text response: all hooks fire in correct order."""
    hook = InjectingHook([_text_msg("hi")])
    async for _ in _agent(hook).run([Message(role="user", content="hello")]):
        pass

    assert hook.calls == [
        "before_agent",
        "before_turn",
        "before_llm",
        "after_llm",
        "after_turn",
        "after_agent",
    ]


@pytest.mark.asyncio
async def test_tool_turn_hook_order():
    """Tool-calling turn followed by text: correct order across both turns."""
    hook = InjectingHook([_tool_msg("mytool"), _text_msg("done")])
    agent = _agent(hook, tools=[_noop_tool("mytool")])

    async for _ in agent.run([Message(role="user", content="go")]):
        pass

    assert hook.calls == [
        "before_agent",
        # turn 1: LLM requests tool
        "before_turn",
        "before_llm",
        "after_llm",
        "before_tool:mytool",
        "after_tool:mytool",
        "after_turn",
        # turn 2: LLM returns text
        "before_turn",
        "before_llm",
        "after_llm",
        "after_turn",
        "after_agent",
    ]


# -- Injection / replacement contracts -----------------------------------------


@pytest.mark.asyncio
async def test_on_before_llm_injection_triggers_after_llm():
    """Injected response from on_before_llm still passes through on_after_llm."""
    hook = InjectingHook([_text_msg("injected")])
    collected: list[Message] = []
    async for msg in _agent(hook).run([Message(role="user", content="hi")]):
        collected.append(msg)

    assert "before_llm" in hook.calls
    assert "after_llm" in hook.calls
    assert any(m.content == "injected" for m in collected)


@pytest.mark.asyncio
async def test_on_after_llm_replaces_history():
    """Returning a Message from on_after_llm replaces what's stored in conversation history."""
    replacement = _text_msg("replaced")

    class ReplacingHook(InjectingHook):
        async def on_after_llm(self, agent: Agent, message: Message) -> Message | None:
            await super().on_after_llm(agent, message)
            return replacement

    hook = ReplacingHook([_text_msg("original")])
    agent = _agent(hook)
    async for _ in agent.run([Message(role="user", content="hi")]):
        pass

    assistant_msgs = [m for m in agent.messages if m.role == "assistant"]
    assert any(m.content == "replaced" for m in assistant_msgs)
    assert not any(m.content == "original" for m in assistant_msgs)


@pytest.mark.asyncio
async def test_on_after_llm_replacement_is_what_run_yields():
    """run() yields the on_after_llm replacement, never the original message."""

    class ReplacingHook(InjectingHook):
        async def on_after_llm(self, agent: Agent, message: Message) -> Message | None:
            return _text_msg("replaced")

    collected = [m async for m in _agent(ReplacingHook([_text_msg("original")])).run("hi")]
    assert [m.content for m in collected] == ["replaced"]


@pytest.mark.asyncio
async def test_on_before_tool_injection_skips_real_tool():
    """Returning a str from on_before_tool skips execution; on_after_tool still fires."""
    executed: list[str] = []

    async def real_tool() -> str:
        executed.append("ran")
        return "real"

    tool = ToolInfo(
        name="t", description="", parameters={"type": "object", "properties": {}}, fn=real_tool
    )

    class InjectingToolHook(InjectingHook):
        async def on_before_tool(
            self, agent: Agent, name: str, args: dict[str, Any], call: ToolCall
        ) -> ToolDecision:
            await super().on_before_tool(agent, name, args, call)
            return "injected"

    hook = InjectingToolHook([_tool_msg("t"), _text_msg("done")])
    agent = _agent(hook, tools=[tool])
    async for _ in agent.run([Message(role="user", content="go")]):
        pass

    assert not executed
    assert "before_tool:t" in hook.calls
    assert "after_tool:t" in hook.calls
    tool_results = [m for m in agent.messages if m.role == "tool"]
    assert any(m.content == "injected" for m in tool_results)


@pytest.mark.asyncio
async def test_on_after_agent_not_called_after_abort():
    """on_after_agent does not fire when the agent is aborted."""

    class AbortOnLlmHook(RecordingHook):
        async def on_before_llm(self, agent: Agent) -> Message | None:
            await super().on_before_llm(agent)
            agent.abort()
            return None

    hook = AbortOnLlmHook()
    try:
        async for _ in _agent(hook).run([Message(role="user", content="hi")]):
            pass
    except Exception:  # noqa: BLE001, S110 -- the raising hook's error is not what this asserts
        pass

    assert "after_agent" not in hook.calls


# -- Base class on_before_llm default -------------------------------------------


@pytest.mark.asyncio
async def test_on_before_llm_default_returns_none():
    """Base AgentHooks.on_before_llm returns None (no injection, LLM proceeds normally)."""
    hooks = AgentHooks()
    agent = _agent(hooks)
    result = await hooks.on_before_llm(agent)
    assert result is None


# -- MaxTurnsHook --------------------------------------------------------------


def test_max_turns_hook_init():
    """MaxTurnsHook stores the turn limit and initialises the counter at zero."""
    hook = MaxTurnsHook(5)
    assert hook._n == 5
    assert hook._turns == 0


@pytest.mark.asyncio
async def test_max_turns_hook_stops_after_n_turns():
    """MaxTurnsHook stops the agent when the turn budget is exhausted."""
    # Use tool-call responses so the agent would loop forever without MaxTurnsHook.
    tool = _noop_tool("t")
    responses = [_tool_msg("t"), _tool_msg("t"), _text_msg("final")]
    hook = InjectingHook(responses)
    max_turns = MaxTurnsHook(1)

    class Combined(AgentHooks):
        async def on_before_agent(self, agent: Agent) -> None:
            """Reset both hooks."""
            await hook.on_before_agent(agent)
            await max_turns.on_before_agent(agent)

        async def on_before_llm(self, agent: Agent) -> Message | None:
            """Inject from InjectingHook."""
            return await hook.on_before_llm(agent)

        async def on_after_llm(self, agent: Agent, message: Message) -> Message | None:
            """No replacement."""
            return None

        async def on_after_turn(self, agent: Agent) -> None:
            """Let MaxTurnsHook stop after 1 turn."""
            await max_turns.on_after_turn(agent)

        async def on_after_agent(self, agent: Agent) -> None:
            """No-op."""

    msgs: list[Message] = []
    async for m in _agent(Combined(), tools=[tool]).run([Message(role="user", content="go")]):
        msgs.append(m)

    # With max_turns=1, the agent stops after the first tool-call turn.
    # "final" (the third response) must NOT appear.
    texts = [m.content for m in msgs if m.content]
    assert "final" not in texts


@pytest.mark.asyncio
async def test_on_after_llm_default_returns_none():
    """Base AgentHooks.on_after_llm returns None (no replacement, original message kept)."""
    hooks = AgentHooks()
    agent = _agent(hooks)
    result = await hooks.on_after_llm(agent, _text_msg("hi"))
    assert result is None


# -- add_hook / find_hook ------------------------------------------------------


class _Marker(AgentHooks):
    pass


class _Absent(AgentHooks):
    pass


def test_add_hook_replaces_the_default_then_chains():
    agent = Agent(model="t", cache_dir=None)
    first, second = _Marker(), MaxTurnsHook(3)
    agent.add_hook(first)
    assert agent.hooks is first
    agent.add_hook(second)
    assert isinstance(agent.hooks, HookChain) and agent.hooks.hooks == [first, second]


def test_add_hook_appends_to_an_existing_chain():
    limit = MaxTurnsHook(3)
    agent = Agent(model="t", cache_dir=None, hooks=[limit])
    chain = agent.hooks
    assert isinstance(chain, HookChain)
    marker = _Marker()
    agent.add_hook(marker)
    assert agent.hooks is chain and chain.hooks == [limit, marker]


def test_find_hook_looks_inside_nested_chains_in_order():
    inner, outer = _Marker(), _Marker()
    hooks = HookChain([MaxTurnsHook(1), HookChain([inner]), outer])
    assert find_hook(hooks, _Marker) is inner
    assert find_hook(hooks, _Absent) is None
    assert find_hook(None, _Marker) is None
