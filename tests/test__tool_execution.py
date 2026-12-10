"""Tests for exec_tool and run_tool: argument validation, hooks, timeout, and error paths."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from coreloop._tool_execution import exec_tool, run_tool
from coreloop.hooks import AgentHooks
from coreloop.tool_registry import ToolInfo
from coreloop.types import FunctionCall, ToolCall


def _make_tool(name: str, fn=None, *, required: list[str] | None = None) -> ToolInfo:
    """Build a ToolInfo for testing."""
    if fn is None:

        async def fn(**kwargs) -> str:
            return "ok"

    props = {p: {"type": "string"} for p in (required or [])}
    schema: dict = {"type": "object", "properties": props}
    if required:
        schema["required"] = required
    return ToolInfo(name=name, description="", parameters=schema, fn=fn)


def _make_tc(name: str, args: str = "{}") -> ToolCall:
    """Build a ToolCall with the given name and JSON args string."""
    return ToolCall(id="c1", function=FunctionCall(name=name, arguments=args))


def _make_agent(tool: ToolInfo | None = None, hooks: AgentHooks | None = None) -> MagicMock:
    """Build a minimal Agent mock that resolves a single optional tool."""
    agent = MagicMock()
    agent.hooks = hooks or AgentHooks()
    agent.tool_timeout = 5.0
    agent._resolve_tool = MagicMock(return_value=tool)
    agent._all_tools = MagicMock(return_value=[tool] if tool else [])
    return agent


# -- run_tool ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_tool_executes_and_returns_result():
    """A valid call returns the tool's return value as a string."""
    tool = _make_tool("t", fn=AsyncMock(return_value="hello"))
    result = (await run_tool(tool, {}, timeout=5.0)).content
    assert result == "hello"


@pytest.mark.asyncio
async def test_run_tool_missing_required_arg():
    """Missing a required argument returns an error without calling the tool."""
    called = []

    async def fn(path: str) -> str:
        called.append(path)
        return "ok"

    tool = _make_tool("t", fn=fn, required=["path"])
    result = (await run_tool(tool, {}, timeout=5.0)).content
    assert "missing required" in result
    assert not called


@pytest.mark.asyncio
async def test_run_tool_unknown_arg():
    """Passing an unknown argument returns an error without calling the tool."""
    called = []

    async def fn() -> str:
        called.append(True)
        return "ok"

    tool = _make_tool("t", fn=fn)
    result = (await run_tool(tool, {"extra": "x"}, timeout=5.0)).content
    assert "unexpected arguments" in result
    assert not called


def _typed_tool(props: dict, fn=None) -> ToolInfo:
    """Build a ToolInfo whose parameters are *props*, all optional."""
    return ToolInfo(
        name="t",
        description="",
        parameters={"type": "object", "properties": props},
        fn=fn or AsyncMock(return_value="ok"),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("schema", "value", "expected"),
    [
        ({"type": "integer"}, "2", "must be integer, got string"),
        ({"type": "integer"}, True, "must be integer, got boolean"),
        ({"type": "integer"}, 1.5, "must be integer, got number"),
        ({"type": "number"}, False, "must be number, got boolean"),
        ({"type": "boolean"}, "false", "must be boolean, got string"),
        ({"type": "string"}, 3, "must be string, got integer"),
        ({"type": "array", "items": {"type": "string"}}, "a", "must be array, got string"),
        ({"type": "array", "items": {"type": "integer"}}, [1, "x"], "'a[1]' must be integer"),
        ({"type": "object"}, [], "must be object, got array"),
        ({"type": "string", "enum": ["x", "y"]}, "z", "must be one of ['x', 'y']"),
        ({"type": ["string", "null"]}, 1, "must be string or null, got integer"),
    ],
)
async def test_run_tool_rejects_wrong_type(schema, value, expected):
    """A value that does not match the schema returns an error without calling the tool."""
    fn = AsyncMock(return_value="ok")
    result = await run_tool(_typed_tool({"a": schema}, fn), {"a": value}, timeout=5.0)
    assert result.is_error
    assert expected in result.content
    fn.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("schema", "value"),
    [
        ({"type": "integer"}, 2),
        ({"type": "number"}, 2),
        ({"type": "number"}, 2.5),
        ({"type": "boolean"}, False),
        ({"type": "array", "items": {"type": "integer"}}, [1, 2]),
        ({"type": "object"}, {"k": 1}),
        ({"type": "integer", "enum": [1, 2]}, 2),
        ({"enum": ["x", 1]}, 1),
        ({"type": ["string", "null"]}, None),
        ({"type": "integer"}, None),  # optional argument sent as null
        ({"type": "integer"}, 3.0),  # JSON allows 3.0 as an integer
        ({}, object()),  # no type: not checked
    ],
)
async def test_run_tool_accepts_matching_type(schema, value):
    """A value that matches the schema reaches the tool."""
    result = await run_tool(_typed_tool({"a": schema}), {"a": value}, timeout=5.0)
    assert not result.is_error, result.content


@pytest.mark.asyncio
async def test_run_tool_passes_integral_float_as_int():
    """An integer argument sent as 3.0 reaches the tool as int 3."""
    fn = AsyncMock(return_value="ok")
    await run_tool(_typed_tool({"a": {"type": "integer"}}, fn), {"a": 3.0}, timeout=5.0)
    assert type(fn.call_args.kwargs["a"]) is int


@pytest.mark.asyncio
async def test_run_tool_rejects_null_for_required_arg():
    """A required argument sent as null is a type error."""
    tool = _make_tool("t", required=["path"])
    result = await run_tool(tool, {"path": None}, timeout=5.0)
    assert result.is_error
    assert "must be string, got null" in result.content


@pytest.mark.asyncio
async def test_run_tool_timeout():
    """A tool that exceeds its timeout returns a timeout error."""

    async def slow() -> str:
        await asyncio.sleep(10)
        return "never"

    tool = _make_tool("t", fn=slow)
    result = (await run_tool(tool, {}, timeout=0.05)).content
    assert "timed out" in result


@pytest.mark.asyncio
async def test_sync_tool_runs_in_a_daemon_thread():
    """A sync tool abandoned on timeout must not hold up interpreter exit."""
    import threading

    def where() -> str:
        return str(threading.current_thread().daemon)

    assert (await run_tool(_make_tool("t", fn=where), {}, timeout=5.0)).content == "True"


@pytest.mark.asyncio
async def test_sync_tool_exception_is_caught():
    def boom() -> str:
        raise ValueError("kaboom")

    result = await run_tool(_make_tool("t", fn=boom), {}, timeout=5.0)
    assert result.is_error and "kaboom" in result.content


@pytest.mark.asyncio
async def test_run_tool_exception_is_caught():
    """An exception raised by the tool is caught and returned as an error string."""

    async def boom() -> str:
        raise ValueError("kaboom")

    tool = _make_tool("t", fn=boom)
    result = (await run_tool(tool, {}, timeout=5.0)).content
    assert "Error in tool" in result
    assert "kaboom" in result


# -- exec_tool -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_exec_tool_bad_json_args():
    """Malformed JSON arguments return an error without calling the tool."""
    tc = ToolCall(id="c1", function=FunctionCall(name="t", arguments="{bad json}"))
    agent = _make_agent()
    _, res, _ = await exec_tool(tc, agent)
    result = res.content
    assert "failed to parse arguments" in result


@pytest.mark.asyncio
async def test_exec_tool_unknown_tool():
    """Requesting an unknown tool returns an error naming the tool."""
    tc = _make_tc("no_such_tool")
    agent = _make_agent(tool=None)
    _, res, _ = await exec_tool(tc, agent)
    result = res.content
    assert "unknown tool" in result


@pytest.mark.asyncio
async def test_exec_tool_calls_tool_and_returns_result():
    """exec_tool runs the tool and returns its result."""
    tool = _make_tool("t", fn=AsyncMock(return_value="done"))
    tc = _make_tc("t")
    agent = _make_agent(tool=tool)
    _, res, duration = await exec_tool(tc, agent)
    result = res.content
    assert result == "done"
    assert duration >= 0


@pytest.mark.asyncio
async def test_exec_tool_on_before_tool_injection_skips_real_tool():
    """on_before_tool returning a string skips execution and uses the injected value."""
    executed = []

    async def real_fn() -> str:
        executed.append(True)
        return "real"

    tool = _make_tool("t", fn=real_fn)

    class InjectHook(AgentHooks):
        async def on_before_tool(self, agent, name, args, call):
            """Inject a fixed result."""
            return "injected"

    tc = _make_tc("t")
    agent = _make_agent(tool=tool, hooks=InjectHook())
    _, res, _ = await exec_tool(tc, agent)
    result = res.content
    assert result == "injected"
    assert not executed


@pytest.mark.asyncio
async def test_exec_tool_on_after_tool_can_replace_result():
    """on_after_tool returning a string replaces the real tool result."""
    tool = _make_tool("t", fn=AsyncMock(return_value="original"))

    class ReplaceHook(AgentHooks):
        async def on_after_tool(self, agent, name, args, result, call):
            """Return a replacement result."""
            return "replaced"

    tc = _make_tc("t")
    agent = _make_agent(tool=tool, hooks=ReplaceHook())
    _, res, _ = await exec_tool(tc, agent)
    result = res.content
    assert result == "replaced"


@pytest.mark.asyncio
async def test_run_tool_null_optional_arg_uses_default():
    """An optional argument sent as null is dropped, so the function default applies."""

    async def fn(limit: int = 7) -> str:
        return str(limit)

    tool = _typed_tool({"limit": {"type": "integer"}}, fn=fn)
    result = await run_tool(tool, {"limit": None}, timeout=5.0)
    assert not result.is_error
    assert result.content == "7"


@pytest.mark.asyncio
@pytest.mark.parametrize("args", ["[]", "null", '"x"', "3"])
async def test_exec_tool_non_object_args(args):
    """Arguments that parse to a non-object are an error result, not an exception."""
    agent = _make_agent(_make_tool("t"))
    _, res, _ = await exec_tool(_make_tc("t", args), agent)
    assert res.is_error
    assert "must be a JSON object" in res.content


@pytest.mark.asyncio
async def test_builtin_tool_failure_sets_is_error(tmp_path):
    """A built-in tool's own failure (ToolError) is reported with is_error; normal output is not."""
    from coreloop.tools.edit import make_edit_tool

    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    tool = make_edit_tool(str(tmp_path))
    agent = _make_agent(tool)
    _, bad, _ = await exec_tool(
        _make_tc("edit", '{"path": "a.py", "old_text": "y", "new_text": "z"}'), agent
    )
    assert bad.is_error and bad.content.startswith("Error: old_text not found")
    _, good, _ = await exec_tool(
        _make_tc("edit", '{"path": "a.py", "old_text": "x", "new_text": "z"}'), agent
    )
    assert not good.is_error
