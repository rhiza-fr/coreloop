"""Code mode: a tool that runs a Python script whose tool calls go back through the agent.

The model writes one script instead of many tool calls. The script runs in a
separate Python process (``python -I``, working directory = the agent's root).
Every other tool of the agent is available in it as a plain function taking
keyword arguments; each call is sent to the parent over stdin/stdout and runs
through the agent's normal tool pipeline -- argument validation, hooks
(``on_before_tool`` can deny or rewrite), ``parallel_safe``, timeouts -- and is
recorded in the trace. Only what the script prints is returned to the LLM.

This is not a sandbox. The script runs with your user's privileges and can read
and write files, start processes and use the network directly; only calls to
the agent's tools pass through hooks. Enable it only where you would enable
``bash``.
"""

import asyncio
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from ..events import ToolEnd, ToolStart
from ..tool_registry import RunContext, ToolInfo
from ..types import FunctionCall, Message, ToolCall, ToolResult

_RUNNER = r'''
import contextlib, inspect, io, json, sys, traceback

_out, _in = sys.stdout, sys.stdin


def _send(obj):
    _out.write(json.dumps(obj) + "\n")
    _out.flush()


def _recv():
    line = _in.readline()
    if not line:
        raise SystemExit(1)
    return json.loads(line)


class ToolError(Exception):
    """A tool call failed; the message is the tool's error text."""


_count = 0


def _stub(name, spec):
    def call(**kwargs):
        global _count
        _count += 1
        _send({"type": "call", "id": _count, "name": name, "args": kwargs})
        reply = _recv()
        if reply.get("is_error"):
            raise ToolError(reply["result"])
        return reply["result"]

    call.__name__ = name
    call.__doc__ = spec["doc"]
    call.__signature__ = inspect.Signature(
        [
            inspect.Parameter(
                p,
                inspect.Parameter.KEYWORD_ONLY,
                default=inspect.Parameter.empty if p in spec["required"] else None,
            )
            for p in spec["params"]
        ]
    )
    return call


_init = _recv()
_ns = {"__name__": "__main__", "ToolError": ToolError}
for _name, _spec in _init["tools"].items():
    _ns[_name] = _stub(_name, _spec)
_buf, _err = io.StringIO(), None
try:
    with contextlib.redirect_stdout(_buf):
        exec(compile(_init["code"], "<script>", "exec"), _ns)
except BaseException:
    _err = traceback.format_exc()
_send({"type": "done", "stdout": _buf.getvalue(), "error": _err})
'''

# Longest protocol line read from the script: a call's arguments, or the
# script's whole output. asyncio's default of 64 KiB fails ordinary writes.
_LINE_LIMIT = 64 * 1024 * 1024

_DESCRIPTION = (
    "Run a Python script that can call your other tools.\n\n"
    "Your other tools are available in it as Python functions that take keyword arguments and return the tool's result as a string; a failed "
    "call raises ToolError. Only what the script prints is returned to you, so print "
    "the results you need. Use this to chain many tool calls, loop over items, or "
    "filter and combine results in one step. Each call runs in a new process in the "
    "project root, so variables do not carry over."
)


def make_code_tool(
    *,
    name: str = "python",
    tools: Sequence[str] | None = None,
    python: str = sys.executable,
    max_chars: int | None = None,
) -> ToolInfo:
    """Build the code-mode tool.

    *tools* limits which of the agent's tools the script may call (default: all
    except code tools). *python* is the interpreter to run scripts with. Output
    beyond *max_chars* is truncated (default: only the agent's result cap). The agent's ``tool_timeout`` bounds the
    whole script; the process is killed when it expires.
    """

    async def run_code(code: str, ctx: RunContext) -> ToolResult:
        agent = ctx.agent
        exposed = {
            n: t
            for n, t in agent.tools.items()
            if (tools is None or n in tools) and t.fn is not run_code and n.isidentifier()
        }
        cwd = Path(agent.root) if agent.root else None
        proc = await asyncio.create_subprocess_exec(
            python,
            "-I",
            "-c",
            _RUNNER,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd,
            limit=_LINE_LIMIT,
        )
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
        stderr_task = asyncio.create_task(proc.stderr.read())
        calls = 0
        try:
            specs = {
                n: {
                    "params": list(t.parameters.get("properties", {})),
                    "required": list(t.parameters.get("required", [])),
                    "doc": t.description,
                }
                for n, t in exposed.items()
            }
            await _write(proc, {"code": code, "tools": specs})
            while True:
                line = await proc.stdout.readline()
                if not line:
                    stderr = (await stderr_task).decode("utf-8", "replace")
                    return _result(
                        f"Error: script process exited unexpectedly.\n{stderr[-2000:]}",
                        True,
                        calls,
                        max_chars,
                    )
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue  # the script wrote to the real stdout; not a protocol line
                if msg["type"] == "done":
                    out = msg["stdout"] or ""
                    if msg["error"]:
                        out += ("\n" if out else "") + msg["error"]
                    return _result(out or "(no output)", bool(msg["error"]), calls, max_chars)
                calls += 1
                result = await _nested_call(ctx, msg["id"], msg["name"], msg["args"], exposed)
                await _write(proc, {"result": result.content, "is_error": result.is_error})
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
            stderr_task.cancel()

    return ToolInfo(
        name=name,
        description=_DESCRIPTION,
        parameters={
            "type": "object",
            "properties": {"code": {"type": "string", "description": "The Python script to run."}},
            "required": ["code"],
        },
        fn=run_code,
        context_param="ctx",
    )


async def _write(proc: asyncio.subprocess.Process, obj: dict) -> None:
    assert proc.stdin is not None
    proc.stdin.write((json.dumps(obj) + "\n").encode("ascii"))
    await proc.stdin.drain()


def _result(text: str, is_error: bool, calls: int, max_chars: int | None) -> ToolResult:
    if max_chars is not None and len(text) > max_chars:
        text = text[:max_chars] + f"\n[truncated: {len(text) - max_chars} more characters]"
    return ToolResult(content=text, data={"tool_calls": calls}, is_error=is_error)


async def _nested_call(
    ctx: RunContext, n: int, name: str, args: dict, exposed: dict[str, ToolInfo]
) -> ToolResult:
    """Run one call from the script through the agent's tool pipeline, traced."""
    from .._tool_execution import exec_tool  # imports the agent's modules

    agent = ctx.agent
    call = ToolCall(
        id=f"{ctx.call.id}:{n}", function=FunctionCall(name=name, arguments=json.dumps(args))
    )
    agent._emit(ToolStart(run_id=ctx.run_id, turn=ctx.turn, call=call))
    if name not in exposed:
        result = ToolResult(
            content=f"Error: tool '{name}' is not available to scripts", is_error=True
        )
        duration = 0.0
    else:
        _, result, duration = await exec_tool(call, agent)
    message = Message(
        role="tool",
        content=result.content,
        tool_call_id=call.id,
        name=name,
        duration=duration,
        is_error=result.is_error,
        data=result.data,
    )
    agent._emit(ToolEnd(run_id=ctx.run_id, turn=ctx.turn, call=call, result=message))
    return result
