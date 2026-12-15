"""Tool execution -- argument validation, timeout handling, and error formatting."""

import asyncio
import contextlib
import contextvars
import inspect
import json
import logging
import threading
import time
from typing import TYPE_CHECKING, Any

from .hooks import Deny, Rewrite, _safe_hook
from .tool_registry import RunContext, ToolInfo
from .types import ToolCall, ToolError, ToolResult

if TYPE_CHECKING:
    from .agent import Agent

logger = logging.getLogger("coreloop.tools")


def _error(text: str) -> ToolResult:
    return ToolResult(content=text, is_error=True)


_JSON_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
    "null": (type(None),),
}


def _json_type(value: Any) -> str:
    """The JSON Schema type name of a parsed JSON value."""
    if isinstance(value, bool):  # an int in Python, not an integer in JSON
        return "boolean"
    if isinstance(value, float) and value.is_integer():  # JSON allows 3.0 as an integer
        return "integer"
    return next((n for n, ts in _JSON_TYPES.items() if isinstance(value, ts)), type(value).__name__)


def _check(value: Any, schema: dict[str, Any], path: str) -> str | None:
    """Describe the first mismatch between *value* and *schema*, or return None.

    Covers what `_pytype_to_jsonschema` emits: `type` (a name or a list), `enum`
    and array `items`. Other keywords are not checked.
    """
    types = schema.get("type")
    if types is not None:
        types = types if isinstance(types, list) else [types]
        accepted = set(types) | ({"integer"} if "number" in types else set())
        actual = _json_type(value)
        if all(t in _JSON_TYPES for t in types) and actual not in accepted:
            return f"argument '{path}' must be {' or '.join(types)}, got {actual}"
    if "enum" in schema and value not in schema["enum"]:
        return f"argument '{path}' must be one of {schema['enum']}, got {value!r}"
    items = schema.get("items")
    if isinstance(value, list) and isinstance(items, dict):
        for i, item in enumerate(value):
            if err := _check(item, items, f"{path}[{i}]"):
                return err
    return None


async def _after(
    agent: "Agent", name: str, args: dict[str, Any], result: ToolResult, tc: ToolCall
) -> ToolResult:
    """Run on_after_tool; a str replacement keeps the original is_error/data."""
    r = await _safe_hook(agent.hooks, "on_after_tool", agent, name, args, result.content, tc)
    if isinstance(r, ToolResult):
        return r
    if isinstance(r, str):
        return result.model_copy(update={"content": r})
    return result


async def exec_tool(tc: ToolCall, agent: "Agent") -> tuple[ToolCall, ToolResult, float]:
    """Execute a single tool call and return (call, result, duration)."""
    name = tc.function.name
    try:
        args: dict[str, Any] = json.loads(tc.function.arguments) if tc.function.arguments else {}
    except json.JSONDecodeError as exc:
        logger.warning("Failed to parse arguments for tool '%s': %s", name, exc)
        return tc, _error(f"Error: failed to parse arguments for '{name}': {exc}"), 0.0
    if not isinstance(args, dict):
        return tc, _error(f"Error: arguments for '{name}' must be a JSON object"), 0.0

    decision = await _safe_hook(agent.hooks, "on_before_tool", agent, name, args, tc)
    if isinstance(decision, Rewrite):
        logger.debug("Tool '%s' arguments rewritten by on_before_tool hook", name)
        args = decision.args
        decision = None
    if isinstance(decision, Deny):
        logger.debug("Tool '%s' denied by on_before_tool hook: %s", name, decision.reason)
        decision = _error(f"Error: tool '{name}' denied: {decision.reason}")
    if decision is not None:
        logger.debug("Tool '%s' result injected by on_before_tool hook", name)
        injected = decision if isinstance(decision, ToolResult) else ToolResult(content=decision)
        return tc, await _after(agent, name, args, injected, tc), 0.0

    info = agent._resolve_tool(name)
    if info is None:
        logger.warning("Unknown tool requested: '%s'", name)
        result = _error(
            f"Error: unknown tool '{name}'. "
            f"Available tools: {', '.join(t.name for t in agent._all_tools())}"
        )
        return tc, await _after(agent, name, args, result, tc), 0.0

    logger.debug("Tool call: %s(%s)", name, json.dumps(args, ensure_ascii=False) if args else "")
    ctx = RunContext(agent=agent, call=tc, run_id=agent.run_id, turn=agent.turn)
    t0 = time.perf_counter()
    timeout = info.timeout if info.timeout is not None else agent.tool_timeout
    if info.parallel_safe:
        result = await run_tool(info, args, timeout, ctx)
    else:
        async with agent._serial_lock:
            result = await run_tool(info, args, timeout, ctx)
    duration = time.perf_counter() - t0
    logger.debug("Tool '%s' completed in %.2fs", name, duration)

    return tc, await _after(agent, name, args, result, tc), duration


async def _call(info: ToolInfo, args: dict[str, Any]) -> Any:
    """Await an async tool; run a sync one in a worker thread."""
    if inspect.iscoroutinefunction(info.fn):
        return await info.fn(**args)
    result = await _in_daemon_thread(info.fn, args)
    if inspect.isawaitable(result):  # a sync callable that returned a coroutine
        result = await result
    return result


async def _in_daemon_thread(fn: Any, args: dict[str, Any]) -> Any:
    """Run *fn* in a new daemon thread, like asyncio.to_thread.

    asyncio.to_thread's executor threads are joined at shutdown, so a sync tool
    abandoned on timeout would hold up interpreter exit until it returned.
    """
    loop = asyncio.get_running_loop()
    future: asyncio.Future[Any] = loop.create_future()
    ctx = contextvars.copy_context()

    def settle(ok: bool, value: Any) -> None:
        if future.done():  # cancelled by the timeout
            return
        if ok:
            future.set_result(value)
        else:
            future.set_exception(value)

    def target() -> None:
        try:
            ok, value = True, ctx.run(fn, **args)
        except BaseException as exc:  # noqa: BLE001 -- handed to the awaiting task
            ok, value = False, exc
        with contextlib.suppress(RuntimeError):  # the loop closed while the tool ran
            loop.call_soon_threadsafe(settle, ok, value)

    threading.Thread(target=target, daemon=True).start()
    return await future


async def run_tool(
    info: ToolInfo, args: dict[str, Any], timeout: float, ctx: RunContext | None = None
) -> ToolResult:
    """Validate arguments and execute a tool with timeout.

    A sync tool runs in a daemon thread; on timeout the thread is abandoned,
    not killed, so it may still finish in the background.
    """
    allowed = set(info.parameters.get("properties", {}).keys())
    required = set(info.parameters.get("required", []))
    # An optional argument sent as null is dropped, so the tool's default applies.
    args = {k: v for k, v in args.items() if v is not None or k in required}
    missing = required - set(args.keys())
    unknown = set(args.keys()) - allowed
    if missing:
        return _error(
            f"Error: tool '{info.name}' missing required arguments: {', '.join(sorted(missing))}"
        )
    if unknown:
        return _error(
            f"Error: tool '{info.name}' received unexpected arguments: {', '.join(sorted(unknown))}"
        )
    properties = info.parameters.get("properties", {})
    for key, value in args.items():
        if err := _check(value, properties[key], key):
            return _error(f"Error: tool '{info.name}' {err}")
    args = {
        k: int(v) if isinstance(v, float) and properties[k].get("type") == "integer" else v
        for k, v in args.items()
    }
    if info.context_param is not None:
        args = {**args, info.context_param: ctx}

    try:
        async with asyncio.timeout(timeout):
            result = await _call(info, args)
    except TimeoutError:
        logger.error("Tool '%s' timed out after %.1fs", info.name, timeout)
        return _error(f"Error: tool '{info.name}' timed out after {timeout}s")
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 -- tool failures are reported to the LLM, not raised
        logger.error("Tool '%s' raised %s: %s", info.name, type(exc).__name__, exc)
        return _error(f"Error in tool '{info.name}': {exc}")
    if isinstance(result, ToolResult):
        return result
    return ToolResult(content=str(result), is_error=isinstance(result, ToolError))
