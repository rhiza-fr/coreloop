"""Tests for code mode: scripts whose tool calls run through the agent's pipeline."""

import asyncio
from typing import Any

import pytest

from coreloop import (
    Agent,
    AgentHooks,
    Deny,
    Event,
    Message,
    ToolDecision,
    ToolStart,
    make_code_tool,
)
from coreloop.tool_registry import ToolInfo
from coreloop.types import FunctionCall, ToolCall


def _run_script(code: str) -> Message:
    import json

    return Message(
        role="assistant",
        tool_calls=[
            ToolCall(
                id="c1", function=FunctionCall(name="python", arguments=json.dumps({"code": code}))
            )
        ],
    )


class Script(AgentHooks):
    def __init__(self, *responses: Message) -> None:
        self._responses = iter(responses)

    async def on_before_llm(self, agent: Agent) -> Message | None:
        return next(self._responses, Message(role="assistant", content="[end]"))


def _add_tool() -> ToolInfo:
    async def add(a: int, b: int) -> str:
        return str(a + b)

    return ToolInfo(
        name="add",
        description="Add.",
        parameters={
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        },
        fn=add,
    )


async def _result(agent: Agent) -> Message:
    async for _ in agent.run("go"):
        pass
    (msg,) = [m for m in agent.messages if m.role == "tool"]
    return msg


@pytest.mark.asyncio
async def test_script_calls_tools_and_returns_printed_output():
    code = "total = 0\nfor i in range(3):\n    total = int(add(a=total, b=i + 1))\nprint('total', total)"
    events: list[Event] = []
    agent = Agent(
        model="t",
        tools=[_add_tool(), "python"],
        hooks=Script(_run_script(code)),
        trace=events.append,
    )
    msg = await _result(agent)
    assert msg.content == "total 6\n"
    assert not msg.is_error
    assert msg.data == {"tool_calls": 3}
    nested = [
        e.call.id for e in events if isinstance(e, ToolStart) and e.call.function.name == "add"
    ]
    assert nested == ["c1:1", "c1:2", "c1:3"]


@pytest.mark.asyncio
async def test_hooks_apply_to_script_calls():
    seen: list[tuple[str, str]] = []

    class Policy(AgentHooks):
        async def on_before_tool(self, agent, name, args, call) -> ToolDecision:
            seen.append((name, call.id))
            if name == "add" and args.get("a") == 13:
                return Deny("unlucky")
            return None

    code = (
        "print(add(a=1, b=1))\n"
        "try:\n    add(a=13, b=1)\nexcept ToolError as e:\n    print('refused:', e)"
    )
    agent = Agent(
        model="t", tools=[_add_tool(), "python"], hooks=[Script(_run_script(code)), Policy()]
    )
    msg = await _result(agent)
    assert msg.content == "2\nrefused: Error: tool 'add' denied: unlucky\n"
    assert ("add", "c1:1") in seen and ("add", "c1:2") in seen


@pytest.mark.asyncio
async def test_script_calls_take_large_arguments():
    async def size(text: str) -> str:
        return str(len(text))

    tool = ToolInfo(
        name="size",
        description="Length.",
        parameters={"type": "object", "properties": {"text": {"type": "string"}}},
        fn=size,
    )
    code = "print(size(text='x' * 200_000))"
    agent = Agent(model="t", tools=[tool, "python"], hooks=Script(_run_script(code)))
    msg = await _result(agent)
    assert msg.content == "200000\n"
    assert not msg.is_error


@pytest.mark.asyncio
async def test_tool_functions_have_signatures_and_docs():
    code = "import inspect\nprint(inspect.signature(add))\nprint(add.__doc__)"
    agent = Agent(model="t", tools=[_add_tool(), "python"], hooks=Script(_run_script(code)))
    msg = await _result(agent)
    assert msg.content == "(*, a, b)\nAdd.\n"


@pytest.mark.asyncio
async def test_script_exception_is_an_error_result():
    agent = Agent(model="t", tools=["python"], hooks=Script(_run_script("print('a')\n1/0")))
    msg = await _result(agent)
    assert msg.is_error
    assert msg.content is not None and msg.content.startswith("a\n")
    assert "ZeroDivisionError" in msg.content


@pytest.mark.asyncio
async def test_scripts_cannot_call_code_tools_or_unlisted_tools():
    code = "for f in ('python', 'add'):\n    print(f, f in globals())"
    tool = make_code_tool(tools=["nothing"])
    agent = Agent(model="t", tools=[_add_tool(), tool], hooks=Script(_run_script(code)))
    msg = await _result(agent)
    assert msg.content == "python False\nadd False\n"


@pytest.mark.asyncio
async def test_timeout_kills_the_script():
    agent = Agent(
        model="t",
        tools=["python"],
        hooks=Script(_run_script("while True:\n    pass")),
        tool_timeout=1.0,
    )
    msg = await asyncio.wait_for(_result(agent), timeout=10)
    assert msg.is_error and "timed out" in (msg.content or "")


@pytest.mark.asyncio
async def test_script_runs_in_the_agent_root(tmp_path: Any):
    (tmp_path / "data.txt").write_text("hello", encoding="utf-8")
    code = "print(open('data.txt').read())"
    agent = Agent(model="t", tools=["python"], root=tmp_path, hooks=Script(_run_script(code)))
    msg = await _result(agent)
    assert msg.content == "hello\n"
