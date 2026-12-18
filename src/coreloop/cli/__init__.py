"""The `core` CLI, and the pieces to build your own: `once`, `repl`, `builtin_commands`."""

import asyncio
import io
import json
import os
import sys
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager, AsyncExitStack
from typing import Any

try:
    import typer
except ImportError:
    raise SystemExit('core needs the cli extra: pip install "coreloop[cli]"') from None

from .. import __version__
from .._logging import setup_logging
from ..agent import Agent
from ..permissions import Permissions
from ..profiles import (
    default_profile_name,
    get_config,
    home_dir,
    load_profile,
    resolve_profile,
)
from ..toolset import BUILTIN_TOOL_NAMES, build_tools, default_system, load_plugins
from ..types import load_messages
from ._run import (
    Command,
    Prompt,
    _default_header,
    _sessions_dir,
    builtin_commands,
    cli_errors,
    end_note,
    once,
    print_http_error,
    repl,
    session_file,
    session_name_error,
    timeout_message,
    turn_limit,
)

__all__ = [
    "Command",
    "Lifespan",
    "Prompt",
    "app",
    "builtin_commands",
    "cli_errors",
    "commands",
    "end_note",
    "lifespans",
    "once",
    "print_http_error",
    "repl",
    "timeout_message",
    "turn_limit",
]


def _utf8_output() -> None:
    """Write UTF-8 to a redirected stdout and stderr: on Windows a pipe or file gets
    the ANSI code page (cp1252), which cannot encode most of what a model writes."""
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
        if encoding != "utf8" and isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors=stream.errors)


commands: dict[str, Command | None] = {}
"""Extra REPL slash commands for ``core``. A plugin module adds to it on import
(``commands["/usage"] = usage``); entries override built-ins, None removes one."""

Lifespan = Callable[[Agent, dict[str, Any]], AbstractAsyncContextManager[Any]]

lifespans: list[Lifespan] = []
"""Async context managers ``core`` wraps around the run or REPL, called as
``lifespan(agent, profile)`` with the merged profile. A plugin appends one on import
to hold a resource for the whole session (a server connection, a database) and to add
tools to ``agent.tools``. They are entered in order on the event loop the agent runs
on, and exited in reverse when the run ends, also on Ctrl-C or an error."""

app = typer.Typer(
    name="core",
    invoke_without_command=True,
    rich_markup_mode="rich",
    no_args_is_help=False,
    add_completion=False,
)

_R = "Run"
_P = "Model"
_T = "Tools"
_A = "Timeouts and cache"
_O = "Output"


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"coreloop {__version__}")
        raise typer.Exit()


def _mcp_lifespan(profile: dict[str, Any]) -> list[Lifespan]:
    """The MCP lifespan when the profile configures ``[config.mcp.servers]``."""
    if not get_config("mcp.servers", profile):
        return []
    from ..mcp import lifespan

    return [lifespan]


def _ensure_home_config() -> None:
    """Create ``~/.coreloop/config.toml`` from the bundled config on first run, and read it
    from then on (``$CORELOOP_CONFIG`` names the file to use instead). Says so on stderr,
    and asks to move a ``~/.coreloop.toml`` from coreloop 0.5 and earlier."""
    try:
        from ._config import config_file, ensure_file
    except ImportError:  # no tomlkit: core still runs, from the config it found
        return
    path = config_file()
    new = home_dir() / "config.toml"
    if path.exists() and path != new and not os.environ.get("CORELOOP_CONFIG"):
        typer.echo(f"Note: core reads {path}, its old place; move it to {new}", err=True)
    elif not path.exists() and ensure_file().exists():
        typer.echo(
            f"Created {path} with the default profiles; core config or /config shows them.",
            err=True,
        )


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    # -- run -------------------------------------------------------------------
    prompt: str | None = typer.Option(
        None,
        "--prompt",
        "-p",
        help="Run once and print result (non-interactive); - reads the prompt from stdin",
        rich_help_panel=_R,
    ),
    system: str | None = typer.Option(
        None, "--system", "-s", help="System prompt", rich_help_panel=_R
    ),
    max_turns: int | None = typer.Option(
        None,
        "--max-turns",
        "-n",
        help="Maximum agent loop iterations (0: no limit)",
        rich_help_panel=_R,
    ),
    # -- model -----------------------------------------------------------------
    profile: str | None = typer.Option(
        None,
        "--profile",
        help="Named profile from ~/.coreloop/config.toml (default: its default_profile, else default)",
        rich_help_panel=_P,
    ),
    model: str | None = typer.Option(
        None,
        "--model",
        "-m",
        help="Model name (overrides profile)",
        envvar="CORELOOP_MODEL",
        rich_help_panel=_P,
    ),
    base_url: str | None = typer.Option(
        None,
        "--base-url",
        help="API base URL (overrides profile)",
        envvar="CORELOOP_BASE_URL",
        rich_help_panel=_P,
    ),
    api_key: str | None = typer.Option(
        None,
        "--api-key",
        help="API key (overrides profile)",
        envvar="CORELOOP_API_KEY",
        rich_help_panel=_P,
    ),
    think: bool | None = typer.Option(
        None,
        "--think/--no-think",
        help="Set reasoning_effort to medium / none",
        rich_help_panel=_P,
    ),
    llm_extra_body: str | None = typer.Option(
        None,
        "--extra",
        "-e",
        help="Extra JSON merged into the API request body",
        rich_help_panel=_P,
    ),
    # -- tools -----------------------------------------------------------------
    tools: str | None = typer.Option(
        None,
        "--tools",
        metavar="TOOLS",
        help=f"Comma-separated: {', '.join(sorted(BUILTIN_TOOL_NAMES))}, or a registered @tool",
        rich_help_panel=_T,
    ),
    plugin: list[str] | None = typer.Option(  # noqa: B008 (typer reads the default)
        None,
        "--plugin",
        metavar="MODULE",
        help="Import a module that registers @tool functions (repeatable; adds to profile plugins)",
        rich_help_panel=_T,
    ),
    root: str | None = typer.Option(
        None, "--root", "-r", help="Allowed root for file tools (default: cwd)", rich_help_panel=_T
    ),
    searxng_url: str | None = typer.Option(
        None,
        "--searxng-url",
        help="SearXNG base URL for web_search/web_fetch",
        envvar="SEARXNG_URL",
        rich_help_panel=_T,
    ),
    # -- timeouts and cache ----------------------------------------------------
    llm_timeout: float | None = typer.Option(
        None,
        "--llm-timeout",
        "-t",
        help="Asyncio wall-clock timeout per LLM turn (seconds)",
        rich_help_panel=_A,
    ),
    http_request_timeout: float | None = typer.Option(
        None,
        "--http-request-timeout",
        help="httpx per-chunk read timeout (seconds)",
        rich_help_panel=_A,
    ),
    tool_timeout: float | None = typer.Option(
        None, "--tool-timeout", help="Hard timeout per tool call (seconds)", rich_help_panel=_A
    ),
    cache_dir: str | None = typer.Option(
        None, "--cache-dir", help="LLM response cache directory", rich_help_panel=_A
    ),
    no_cache: bool = typer.Option(
        False, "--no-cache", help="Disable LLM response caching", rich_help_panel=_A
    ),
    # -- output ----------------------------------------------------------------
    inline: bool = typer.Option(
        False,
        "--inline",
        metavar="",  # Typer shows <bool> for a flag, as if it took a value
        help="REPL in the terminal's scrollback, even if \\[config.ui.core] fullscreen is true",
        rich_help_panel=_O,
    ),
    resume: str | None = typer.Option(
        None,
        "--resume",
        metavar="SESSION",
        help="Continue a saved session: a number (1 = newest, as /resume lists), name, or path",
        rich_help_panel=_O,
    ),
    session_id: str | None = typer.Option(
        None,
        "--session-id",
        metavar="NAME",
        help="Continue the session with this name, or start it; with -p it saves the conversation",
        rich_help_panel=_O,
    ),
    json_out: bool = typer.Option(
        False, "--json", help="With -p: print every message as JSONL", rich_help_panel=_O
    ),
    trace: str | None = typer.Option(
        None,
        "--trace",
        metavar="PATH",
        help="Append run events (turns, tool calls, end reason, usage) as JSONL to PATH",
        rich_help_panel=_O,
    ),
    log_level: str | None = typer.Option(
        None,
        "--log-level",
        "-l",
        help="Logging level: DEBUG, INFO, WARNING, ERROR",
        metavar="LEVEL",
        rich_help_panel=_O,
    ),
    _version: bool = typer.Option(
        False,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show version and exit",
        rich_help_panel=_O,
    ),
) -> None:
    """A minimal LLM agent -- interactive REPL or one-shot with [bold]-p PROMPT[/bold].

    On first run, [cyan]~/.coreloop/config.toml[/cyan] is created from the bundled default.
    Edit it to set your provider credentials and default tools.

    [bold]Examples[/bold]
      core                                              REPL with default profile (Ollama)
      core --profile openai -p "Hello"                  one-shot with a named profile
      core -m gpt-4o --tools read,ls,grep --root .      override model and add file tools
      core --base-url http://localhost:11434/v1 -m qwen  direct endpoint, no config needed
    """
    _utf8_output()
    if ctx.invoked_subcommand is not None:
        return

    if json_out and prompt is None:
        typer.echo("Error: --json needs -p PROMPT", err=True)
        raise typer.Exit(1)
    if resume is not None and session_id is not None:
        typer.echo("Error: use --resume or --session-id, not both", err=True)
        raise typer.Exit(1)
    if prompt == "-":
        prompt = sys.stdin.buffer.read().decode("utf-8-sig", errors="replace").strip()
        if not prompt:
            typer.echo("Error: -p - reads the prompt from stdin, which was empty", err=True)
            raise typer.Exit(1)

    if log_level is not None:
        _valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        level_upper = log_level.upper()
        if level_upper not in _valid_levels:
            typer.echo(
                f"Error: invalid log level {log_level!r}. "
                f"Valid levels: {', '.join(sorted(_valid_levels))}",
                err=True,
            )
            raise typer.Exit(1)
        setup_logging(level_upper)

    _ensure_home_config()

    with cli_errors():
        profile = profile or default_profile_name()
        agent_cfg = resolve_profile(profile)
        raw = load_profile(profile)
        load_plugins([*(raw.get("plugins") or []), *(plugin or [])])

    # CLI flags override profile values
    if model is not None:
        agent_cfg.model = model
    if base_url is not None:
        agent_cfg.base_url = base_url
    if api_key is not None:
        agent_cfg.api_key = api_key
    if system is not None:
        agent_cfg.system = system
    if root is not None:
        agent_cfg.root = root
    if llm_timeout is not None:
        agent_cfg.llm_timeout = llm_timeout
    if tool_timeout is not None:
        agent_cfg.tool_timeout = tool_timeout
    if http_request_timeout is not None:
        agent_cfg.http_request_timeout = http_request_timeout
    if trace is not None:
        agent_cfg.trace = trace
    if no_cache:
        agent_cfg.cache_dir = None
    elif cache_dir is not None:
        agent_cfg.cache_dir = cache_dir

    extra_body: dict | None = None
    if llm_extra_body:
        try:
            extra_body = json.loads(llm_extra_body)
        except json.JSONDecodeError as exc:
            typer.echo(f"Error: --extra must be valid JSON: {exc}", err=True)
            raise typer.Exit(1)
    if think is not None:
        extra_body = (extra_body or {}) | {"reasoning_effort": "medium" if think else "none"}
    if extra_body is not None:
        agent_cfg.llm_extra_body = extra_body

    # Resolve tools: --tools flag overrides profile tools list; --tools "" means none
    tools_opt = tools
    if tools_opt is None and agent_cfg.tools:
        tools_opt = ",".join(agent_cfg.tools)
    if max_turns is None:
        max_turns = int(get_config("ui.core.max_turns", raw, 0))

    with cli_errors():
        built_tools = (
            build_tools(tools_opt, agent_cfg.root, raw, searxng_url=searxng_url)
            if tools_opt is not None
            else None
        )
        permissions = Permissions.from_config(get_config("permissions", raw))
        agent = Agent.from_config(
            agent_cfg, hooks=[turn_limit(max_turns), permissions], tools=built_tools
        )

    session_path = None
    if resume is not None:
        if (session_path := session_file(resume)) is None:
            typer.echo(
                f"Error: no saved session {resume!r} (core, then /resume, lists them)", err=True
            )
            raise typer.Exit(1)
    elif session_id is not None:
        if error := session_name_error(session_id):
            typer.echo(f"Error: {error}", err=True)
            raise typer.Exit(1)
        session_path = _sessions_dir() / f"{session_id}.jsonl"
    if session_path is not None:
        # With -p, stdout is only the answer.
        if session_path.is_file():
            with cli_errors():
                messages = load_messages(session_path)
            agent.start(messages)
            agent.system = agent.system  # replaces the saved system prompt with the current one
            note = f"Resumed {len(messages)} messages from {session_path}"
        else:
            note = f"New session: {session_path}"
        typer.echo(note, err=prompt is not None)

    async def session() -> bool:
        async with AsyncExitStack() as stack:
            for lifespan in _mcp_lifespan(raw) + lifespans:
                await stack.enter_async_context(lifespan(agent, raw))
            # After the lifespans, so the default prompt lists the tools they added.
            if agent_cfg.system is None and built_tools:
                agent.system = default_system(list(agent.tools.values()), agent_cfg.root)
            if prompt is not None:
                await agent.discover_context_window()  # for the result cap and compaction
                return await once(agent, prompt, json_out=json_out, session=session_path)
            header = _default_header(agent, profile)
            await repl(
                agent,
                profile=raw,
                commands=commands,
                header=header,
                profile_name=profile,
                fullscreen=False if inline else None,
                session=session_path,
            )
            return True

    with cli_errors(agent):
        if not asyncio.run(session()):
            raise typer.Exit(1)


@app.command()
def update(
    check: bool = typer.Option(False, "--check", help="Only report whether a newer version exists"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Upgrade without asking"),
) -> None:
    """Upgrade coreloop to the latest release, the way it was installed (uv tool, pipx, pip)."""
    from ._update import run

    raise typer.Exit(run(check=check, yes=yes, echo=typer.echo, confirm=typer.confirm))


try:
    from ._config_cli import config_app as _config_app
except ImportError as _exc:
    # tomlkit missing (an upgrade that skipped the cli extra): the rest of core works.
    _missing = _exc.name
    _config_app = typer.Typer(name="config", help="View and edit profiles (needs tomlkit).")

    @_config_app.callback(invoke_without_command=True)
    def _config_unavailable() -> None:
        raise SystemExit(f'core config needs {_missing}: pip install "coreloop[cli]"')


app.add_typer(_config_app, name="config")
