"""Tools from MCP (Model Context Protocol) servers, as ordinary coreloop tools.

Needs the ``[mcp]`` extra. ``connect(servers)`` starts or reaches each server, keeps
the sessions open while the ``async with`` block runs, and yields their tools as
``ToolInfo`` objects named ``<server>__<tool>``. Hooks, schema validation, timeouts,
tracing, code mode and forks treat them like any other tool.

``core`` connects the servers in ``[config.mcp.servers]`` itself (see ``lifespan``).
"""

import asyncio
import json
import logging
import re
from collections.abc import AsyncGenerator, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Any

try:
    from mcp import Client, StdioServerParameters, types
    from mcp.client.stdio import stdio_client
    from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client
except ImportError as exc:  # pragma: no cover
    raise ImportError("MCP servers need the [mcp] extra: pip install 'coreloop[mcp]'") from exc

from .agent import Agent
from .profiles import _interpolate, get_config
from .tool_registry import ToolInfo
from .types import ToolResult

logger = logging.getLogger("coreloop.mcp")

DEFAULT_LOG_DIR = Path.home() / ".cache" / "coreloop-mcp"

_KEYS = {"command", "args", "env", "cwd", "url", "headers", "tools"}


@asynccontextmanager
async def connect(
    servers: Mapping[str, Mapping[str, Any]],
    *,
    log_dir: str | Path = DEFAULT_LOG_DIR,
    timeout: float = 60.0,
) -> AsyncGenerator[list[ToolInfo]]:
    """Connect to MCP *servers* and yield their tools; disconnect on exit.

    *servers* maps a server name to its settings: ``command`` (with optional
    ``args``, ``env``, ``cwd``) to launch a stdio server, or ``url`` (with optional
    ``headers``) for a Streamable HTTP server. An optional ``tools`` list keeps only
    those tools. A stdio server's stderr goes to ``<log_dir>/<name>.log``.

    A server that fails to start, or to list its tools within *timeout* seconds,
    raises ``ConnectionError`` and closes the others; so do an unknown setting, an
    allow-listed tool the server does not have, and two tools with the same name.
    """
    # The SDK's anyio task groups wrap whatever passes through them in exception
    # groups; remember the real exception and raise it, not the group.
    if not isinstance(servers, Mapping):
        # ValueError, not TypeError: cli_errors reports it like other config errors.
        raise ValueError("MCP servers must be a table of name = settings")  # noqa: TRY004
    failure: BaseException | None = None
    try:
        async with AsyncExitStack() as stack:
            tools: dict[str, ToolInfo] = {}
            for name, spec in servers.items():
                try:
                    async with asyncio.timeout(timeout):
                        client = await stack.enter_async_context(
                            Client(await _transport(name, spec, stack, Path(log_dir)))
                        )
                        listed = _select(await _list_tools(client), spec.get("tools"))
                    for info in (_tool(name, client, t) for t in listed):
                        if info.name in tools:
                            raise ValueError(f"two tools are both named {info.name!r}")
                        tools[info.name] = info
                except Exception as exc:
                    if isinstance(exc, TimeoutError):
                        exc = TimeoutError(f"no answer within {timeout:g} s")
                    stdio = isinstance(spec, Mapping) and "command" in spec
                    stdio = stdio and not isinstance(exc, (ValueError, TypeError))
                    log = f" (stderr: {Path(log_dir) / name}.log)" if stdio else ""
                    failure = ConnectionError(f"MCP server {name!r} failed: {_reason(exc)}{log}")
                    raise failure from exc
            try:
                yield list(tools.values())
            except BaseException as exc:
                failure = exc
                raise
    except BaseException as exc:
        if failure is None and isinstance(exc, Exception):
            # Only closing failed (a server that already exited, say): the work is done.
            logger.warning("closing MCP servers: %s", _reason(exc))
            return
        if failure is None or exc is failure:
            raise
        raise failure from failure.__cause__


@asynccontextmanager
async def lifespan(agent: Agent, profile: dict[str, Any]) -> AsyncGenerator[None]:
    """``core``'s lifespan: add the tools of the profile's ``[config.mcp.servers]``."""
    servers = _interpolate_tree(get_config("mcp.servers", profile, {}))
    log_dir = Path(get_config("mcp.log_dir", profile, DEFAULT_LOG_DIR)).expanduser()
    timeout = float(get_config("mcp.timeout", profile, 60.0))
    async with connect(servers, log_dir=log_dir, timeout=timeout) as tools:
        agent.tools.update({t.name: t for t in tools})
        yield


def _interpolate_tree(value: Any) -> Any:
    """Resolve {{VAR}} in every string of a nested config value."""
    if isinstance(value, dict):
        return {k: _interpolate_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate_tree(v) for v in value]
    return _interpolate(value)


async def _transport(name: str, spec: Mapping[str, Any], stack: AsyncExitStack, log_dir: Path):
    if not isinstance(spec, Mapping):
        raise TypeError(f"settings must be a table, not {type(spec).__name__}")
    if unknown := sorted(spec.keys() - _KEYS):
        raise ValueError(f"unknown setting {', '.join(unknown)}; known: {', '.join(sorted(_KEYS))}")
    if not isinstance(spec.get("tools", []), list):
        raise TypeError("'tools' must be a list of tool names")
    if "url" in spec and "command" in spec:
        raise ValueError("set either 'command' or 'url', not both")
    if "url" in spec:
        http = await stack.enter_async_context(create_mcp_http_client(headers=spec.get("headers")))
        return streamable_http_client(spec["url"], http_client=http)
    if "command" not in spec:
        raise ValueError("set 'command' (stdio) or 'url' (Streamable HTTP)")
    log_dir.mkdir(parents=True, exist_ok=True)
    errlog = stack.enter_context((log_dir / f"{name}.log").open("a", encoding="utf-8"))
    params = StdioServerParameters(
        command=spec["command"],
        args=spec.get("args", []),
        env=spec.get("env"),
        cwd=spec.get("cwd"),
    )
    return stdio_client(params, errlog=errlog)


async def _list_tools(client: Client) -> list[types.Tool]:
    tools: list[types.Tool] = []
    cursor = None
    while True:
        page = await client.list_tools(cursor=cursor)
        tools += page.tools
        if not (cursor := page.next_cursor):
            return tools


def _select(tools: list[types.Tool], keep: list[str] | None) -> list[types.Tool]:
    if keep is None:
        return tools
    if missing := sorted(set(keep) - {t.name for t in tools}):
        have = ", ".join(t.name for t in tools)
        raise ValueError(f"no tool named {', '.join(missing)} (it has: {have})")
    return [t for t in tools if t.name in keep]


def _tool(server: str, client: Client, tool: types.Tool) -> ToolInfo:
    async def call(**args: Any) -> ToolResult:
        return _result(await client.call_tool(tool.name, args))

    # OpenAI-compatible APIs accept [a-zA-Z0-9_-], at most 64 characters; no "-" so
    # that code mode, which needs Python identifiers, can call it.
    name = re.sub(r"[^a-zA-Z0-9_]", "_", f"{server}__{tool.name}")[:64]
    description = tool.description or tool.title or tool.name
    return ToolInfo(name, description, tool.input_schema, call)


def _result(result: types.CallToolResult) -> ToolResult:
    parts = [_text(part) for part in result.content]
    text = "\n".join(parts)
    if not text and result.structured_content is not None:
        text = json.dumps(result.structured_content, ensure_ascii=False)
    return ToolResult(content=text, data=result.structured_content, is_error=bool(result.is_error))


def _text(part: Any) -> str:
    match part:
        case types.TextContent():
            return part.text
        case types.EmbeddedResource(resource=types.TextResourceContents(text=text)):
            return text
        case types.EmbeddedResource(resource=res):
            return f"[resource: {res.uri}]"
        case types.ResourceLink(uri=uri):
            return f"[resource: {uri}]"
        case _:  # image, audio
            return f"[{part.type}: {getattr(part, 'mime_type', '?')}]"


def _reason(exc: BaseException) -> str:
    # anyio wraps failures in exception groups; report the first real one.
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return str(exc) or type(exc).__name__
