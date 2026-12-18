"""Execution modes: one-shot (-p PROMPT) and interactive REPL."""

import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Awaitable, Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Self, cast

import httpx
import typer
from prompt_toolkit import PromptSession
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.lexers import SimpleLexer
from rich.console import Console
from rich.text import Text

from ..agent import Agent
from ..events import Compacted, Event, RunStart, ToolEnd, ToolStart
from ..hooks import MaxTurnsHook
from ..permissions import Decision, Permissions, Request
from ..profiles import config_path, get_config
from ..subagents import is_agent_tool
from ..tool_registry import ToolInfo, list_tools
from ..tools.ask import AskUser
from ..toolset import BUILTIN_TOOL_NAMES, FILE_TOOL_NAMES, build_tools, default_system
from ..types import Message, ToolCall, load_messages, save_messages
from . import _herdr
from ._theme import ACCENT, DIM, ERROR, KEY, MARKDOWN, WARN


class Prompt(str):
    """Returned by a slash command, a message to send to the model (as if typed)
    instead of text to print. Skills are commands that return one. *after* are
    messages sent after it in the same request: a template skill's prepared calls
    and later turns. *meta* goes on the user message (a skill command sets
    ``{"skill": name}``, so compaction keeps the skill text)."""

    after: tuple[Message, ...] = ()
    meta: dict[str, Any]

    def __new__(
        cls, text: str = "", after: Sequence[Message] = (), meta: dict[str, Any] | None = None
    ) -> Self:
        self = super().__new__(cls, text)
        self.after = tuple(after)
        self.meta = dict(meta or {})
        return self


Command = Callable[[Agent, str], str | None | Awaitable[str | None]]
"""A REPL slash command: called with the agent and the text after the command name;
returns text to print, a ``Prompt`` to send to the model, or None."""


def watch_subagents(agent: Agent, on_event: Callable[[Event], None]) -> Callable[[], None]:
    """Also send the events of *agent*'s subagents (depth above 0) to *on_event*.

    Subagents write to their caller's trace sink, so this wraps the sink (an existing
    ``--trace`` file keeps getting every event). Returns the function that undoes it.
    """
    old = getattr(agent, "trace", None)

    def sink(event: Event) -> None:
        if old is not None:
            old(event)
        if event.depth > 0:
            on_event(event)

    agent.trace = sink

    def restore() -> None:
        if agent.trace is sink:
            agent.trace = old

    return restore


class Subagents:
    """Who is who among the subagents of a run, from their events: ``track()`` each
    event (and ``note()`` the top agent's calls), then ``name()`` says which subagent
    an event or tool call belongs to."""

    def __init__(self) -> None:
        self.calls: dict[str, ToolCall] = {}  # every call seen, by id
        self.runs: dict[str, str] = {}  # subagent run id -> its tool name
        self.owners: dict[str, str] = {}  # a subagent's call id -> the subagent's name

    def note(self, call: ToolCall) -> None:
        self.calls[call.id] = call

    def track(self, event: Event) -> None:
        if isinstance(event, RunStart):
            parent = self.calls.get(event.parent_call_id or "")
            self.runs[event.run_id] = _subagent_label(parent) if parent else "subagent"
        elif isinstance(event, ToolStart):
            self.note(event.call)
            self.owners[event.call.id] = self.name(event)

    def name(self, event: Event) -> str:
        return self.runs.get(event.run_id, "subagent")

    def owner(self, call: ToolCall | None) -> str | None:
        """The subagent making *call*, or None for the top agent's own calls."""
        return self.owners.get(call.id) if call is not None else None

    def task(self, event: RunStart) -> str:
        """The first line of the task the subagent of *event* was given."""
        parent = self.calls.get(event.parent_call_id or "")
        try:
            args = json.loads(parent.function.arguments) if parent else {}
            strings = (v for v in args.values() if isinstance(v, str))
            task = args.get("task") or next(strings, "")  # first parameter for params
        except (ValueError, AttributeError):
            task = ""
        lines = str(task).strip().splitlines()
        return lines[0] if lines else ""


def _subagent_label(call: ToolCall) -> str:
    """The tool name, or for ``subagent`` the name the model gave the child."""
    if call.function.name == "subagent":
        try:
            name = json.loads(call.function.arguments).get("name")
        except (ValueError, AttributeError):
            name = None
        if isinstance(name, str) and name.strip():
            return name.strip()
    return call.function.name


_console = Console(theme=MARKDOWN)
_COMMAND_STYLE = KEY
_HTTP_ERROR_BODY_PREVIEW = 500

_HTTP_HINTS: dict[int, str] = {
    401: "Authentication failed. Check your API key.",
    403: "Access denied. Your API key may lack permissions for this resource.",
    404: "Endpoint not found. Check the base URL and model name.",
    429: "Rate limited. Wait before retrying, or reduce request frequency.",
}


def request_error_message(exc: httpx.RequestError, base_url: str | None = None) -> str:
    """The message for a request that got no HTTP response. A server that cannot be
    reached is named, with what to do next."""
    if not (isinstance(exc, httpx.ConnectError) and base_url):
        return f"Error: request failed: {exc}"
    return (
        f"Error: cannot reach {base_url} ({exc})\n"
        "  Is the model server running? Or pick another profile: /profile NAME, core --profile NAME\n"
        f"  Add one with core config add; profiles are in {config_path()}"
    )


def print_http_error(exc: httpx.HTTPStatusError) -> None:
    status = exc.response.status_code
    typer.echo(f"Error: HTTP {status} from {exc.request.url}", err=True)
    body = exc.response.text[:_HTTP_ERROR_BODY_PREVIEW].strip()
    if body:
        typer.echo(f"  {body}", err=True)
    hint = _HTTP_HINTS.get(status) or (
        "Server error. The provider may be temporarily unavailable." if status >= 500 else None
    )
    if hint:
        typer.echo(f"  Hint: {hint}", err=True)


_MAX_NUDGES = 2
_NUDGE_EMPTY = (
    "Your last reply was empty. If you meant to call a tool, the call was not valid JSON: "
    "use double-quoted strings and escape quotes and newlines inside them. Try again."
)
_NUDGE_CODE = (
    "Code in a text reply is not saved. Make the change with a tool call, "
    "then reply with a short summary."
)


def nudge_for(agent: Agent) -> str | None:
    """A follow-up prompt when a one-shot run ended on a reply that does no work.

    Weak models often end a run with an empty reply (a malformed tool call the server
    dropped) or with the solution as a code block instead of a tool call.
    """
    if agent.stopped or not agent.messages:
        return None
    last = agent.messages[-1]
    if last.role != "assistant" or last.tool_calls:
        return None
    content = last.content or ""
    if not content.strip():
        return _NUDGE_EMPTY
    can_write = bool(agent.tools.keys() & {"write", "edit"})
    if can_write and "```" in content:
        return _NUDGE_CODE
    return None


def turn_limit(max_turns: int) -> MaxTurnsHook | None:
    """The hook for ``--max-turns``; 0 or less means no limit."""
    return MaxTurnsHook(max_turns) if max_turns > 0 else None


def answered(messages: list[Message]) -> list[Message]:
    """*messages* without trailing user messages the model never answered (after an
    error or an interrupt), so the next user message does not follow another one:
    strict chat templates reject two in a row."""
    end = len(messages)
    while end and messages[end - 1].role == "user":
        end -= 1
    return messages[:end]


def end_note(agent: Agent) -> str | None:
    """Why the last run ended without a final answer, or None if it ended with one.

    Without this, a run cut short by max_turns (common in long sessions with many
    tool calls) or ending on an empty reply shows nothing at all.
    """
    end = agent.last_run
    if end is None:
        return None
    if end.reason == "max_turns":
        return (
            f"Stopped after {end.turn} turns (max_turns) before a final answer. "
            "Raise the limit with --max-turns or [config.ui.core] max_turns."
        )
    if end.reason != "done":
        return f"Run ended: {end.reason}"
    last = agent.messages[-1] if agent.messages else None
    if last is not None and last.role == "assistant" and not (last.content or "").strip():
        return "The model returned an empty reply."
    return None


def timeout_message(exc: Exception, agent: Agent) -> str:
    """Explain an LLM timeout: the whole reply (llm_timeout) or one read (http_request_timeout)."""
    if isinstance(exc, httpx.TimeoutException):
        return (
            f"Error: {agent.model} sent no data for {agent.http_request_timeout}s"
            " (increase with --http-request-timeout)"
        )
    return (
        f"Error: {agent.model} did not finish its reply within {agent.llm_timeout}s"
        " (increase with --llm-timeout)"
    )


@contextmanager
def cli_errors(agent: Agent | None = None) -> Generator[None]:
    """Turn errors a CLI run can hit into a message on stderr and a ``typer.Exit``.

    Ctrl-C exits 130. HTTP, timeout and connection errors, and configuration errors
    (missing config file, unknown profile or tool, a plugin that fails to import,
    an unset {{VAR}}) exit 1 without a traceback. *agent* names the model and its
    limits in timeout messages.
    """
    try:
        yield
    except KeyboardInterrupt:
        typer.echo(err=True)
        raise typer.Exit(130) from None
    except httpx.HTTPStatusError as exc:
        print_http_error(exc)
        raise typer.Exit(1) from None
    except (httpx.TimeoutException, TimeoutError) as exc:
        msg = timeout_message(exc, agent) if agent is not None else f"Error: timed out: {exc}"
        typer.echo(msg, err=True)
        raise typer.Exit(1) from None
    except httpx.RequestError as exc:
        typer.echo(request_error_message(exc, getattr(agent, "base_url", None)), err=True)
        raise typer.Exit(1) from None
    except (FileNotFoundError, ConnectionError, KeyError, ValueError, ImportError) as exc:
        # KeyError's str() adds quotes around the message.
        detail = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        typer.echo(f"Error: {detail}", err=True)
        raise typer.Exit(1) from None


def compacted_line(ev: Compacted) -> str:
    """One line for a compaction: 'Compacted 812k -> 6.1k tokens'."""
    return f"Compacted {fmt_tokens(ev.tokens_before)} -> {fmt_tokens(ev.tokens_after)} tokens"


async def once(
    agent: Agent, prompt: str, *, json_out: bool = False, session: Path | None = None
) -> bool:
    """Run the agent once and print the final response.

    Returns False if the run ended without a final answer (see ``end_note``).

    With *session*, the prompt continues the agent's history (load it first with
    ``agent.start()``) and the conversation is saved to that file, also when the run
    fails. Without it, the run starts afresh and nothing is saved.

    If the run ends on an empty reply or on code that was not saved, sends up to
    ``_MAX_NUDGES`` follow-up prompts and continues the same conversation.
    """
    history = answered(agent.messages) if session is not None else []
    messages = [*history, Message(role="user", content=prompt)]
    final: str | None = None
    trace = agent.trace

    def sink(ev: Event) -> None:
        if isinstance(ev, Compacted) and ev.depth == 0:
            typer.echo(compacted_line(ev), err=True)
        if trace is not None:
            trace(ev)

    agent.trace = sink
    try:
        for attempt in range(_MAX_NUDGES + 1):
            if json_out:
                typer.echo(messages[-1].model_dump_json(exclude_none=True))
            async for msg in agent.run(messages):
                if msg.partial:
                    continue
                if json_out:
                    typer.echo(msg.model_dump_json(exclude_none=True))
                elif msg.role == "assistant" and msg.content:
                    final = msg.content
            nudge = nudge_for(agent) if attempt < _MAX_NUDGES else None
            if nudge is None:
                break
            messages = agent.messages + [Message(role="user", content=nudge)]
    finally:
        agent.trace = trace
        if session is not None:
            save_messages(agent.messages, session)
    if not json_out and final is not None:
        typer.echo(final)
    if note := end_note(agent):
        typer.echo(note, err=True)
        return False
    return True


# Built-in aliases; a command of the same name takes precedence.
_ALIASES = {"/clear": "/new"}
# A lone "/word" that names no command is a typo, not a prompt; "/etc/hosts" is a path.
_COMMAND_LIKE = re.compile(r"/[A-Za-z][\w-]*")


_KEY_STYLE = KEY
_NAME_STYLE = f"bold {ACCENT}"
_VALUE_STYLE = ""
_HINT_STYLE = DIM
_WARN_STYLE = WARN
_WARN_PREFIXES = (
    "Not a directory:",
    "Unknown command:",
    "No saved session:",
    "Not added:",
    "Not removed:",
    "Usage:",
)
# "/help  List..." or "  read: ..."
_NAME_ROW = re.compile(r"(\s*)(/[\w-]+|(?<=\s)[\w-]+:)(\s+.*)?")
_LABEL_ROW = re.compile(r"([A-Z][^:]{0,40}:)( .*)?")  # "Model: x" or "Enabled:"
_HINT = re.compile(r"\s+\([^()]*\)$")  # trailing "(/model <name> to change)"


def _style_line(line: str) -> Text:
    """One line of command output: names, labels, values and hints in their own colours."""
    if line.startswith(_WARN_PREFIXES):
        return Text(line, style=_WARN_STYLE)
    out = Text()
    hint = _HINT.search(line)
    body = line[: hint.start()] if hint else line
    if m := _NAME_ROW.fullmatch(body):
        indent, name, rest = m.group(1), m.group(2), m.group(3) or ""
        out.append(indent)
        out.append(name.rstrip(":"), style=_NAME_STYLE)
        out.append((":" if name.endswith(":") else "") + rest)
    elif m := _LABEL_ROW.fullmatch(body):
        out.append(m.group(1), style=_KEY_STYLE)
        out.append(m.group(2) or "", style=_VALUE_STYLE)
    else:
        out.append(body, style=_COMMAND_STYLE)
    if hint:
        out.append(hint.group(), style=_HINT_STYLE)
    return out


def _command_output(text: str, out: Callable[[Any], None] | None = None) -> None:
    """Print a slash command's output, styled apart from the conversation."""
    lines = Text("\n").join(_style_line(line) for line in text.splitlines())
    if out is not None:
        out(lines)
    else:
        _console.print(lines, highlight=False)


def _sessions_dir() -> Path:
    from ..profiles import home_dir

    return home_dir() / "sessions"


def _saved_sessions() -> list[Path]:
    d = _sessions_dir()
    return (
        sorted(d.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
        if d.is_dir()
        else []
    )


def session_file(arg: str) -> Path | None:
    """A saved session by number (1 is the newest, as /resume lists them), name, or path."""
    saved = _saved_sessions()
    if arg.isdigit() and 1 <= int(arg) <= len(saved):
        return saved[int(arg) - 1]
    for path in (_sessions_dir() / f"{arg}.jsonl", Path(arg).expanduser()):
        if path.is_file():
            return path
    return None


def session_name_error(name: str) -> str | None:
    """Why *name* cannot name a session, or None if it can."""
    if name.isdigit():
        return f"{name!r} is a number, which means a position in the /resume list."
    if not re.fullmatch(r"\w[\w .-]*", name) or name.endswith((".", " ")):
        return f"{name!r} is not a session name: use letters, digits, spaces and . _ -"
    return None


def _first_prompt(path: Path) -> str:
    try:
        for m in load_messages(path):
            if m.role == "user" and m.content:
                return m.content.strip().splitlines()[0][:70]
    except (OSError, ValueError):
        pass
    return ""


def builtin_commands(profile: dict[str, Any] | None = None) -> dict[str, Command]:
    """The REPL's built-in commands: /new, /model, /tools, /root, /think, /usage,
    /system. ``repl()`` adds /resume and /rename.

    *profile* (from ``load_profile()``) configures the tools /root rebuilds.
    """

    def new(agent: Agent, _arg: str) -> str:
        """Start a new conversation (also /clear)."""
        agent.reset()
        return "Started new conversation."

    async def model(agent: Agent, arg: str) -> str:
        """Show the model and the endpoint's models, or switch: /model <name>."""
        if arg:
            agent.model = arg
            return f"Model changed to {arg}"
        lines = [f"Model: {agent.model}  (/model <name> to change)"]
        lister = getattr(agent, "list_models", None)
        if lister is None:
            return lines[0]
        if not (models := await lister()):
            lines.append(f"Endpoint: {agent.base_url} listed no models (is it running?)")
            return "\n".join(lines)
        lines.append(f"Endpoint: {agent.base_url}")
        lines.append("Available:")
        lines += [f"  {m}{'  (current)' if m == agent.model else ''}" for m in models]
        return "\n".join(lines)

    def tools(agent: Agent, _arg: str) -> str:
        """List the enabled tools, each with where it comes from, and those --tools can enable."""
        tools = [t for t in agent.tools.values() if not is_agent_tool(t)]
        lines = ["Tools:"] if tools else ["No tools enabled."]
        lines += [_row(t.name, t.description, tool_source(t)) for t in tools]
        available = sorted(BUILTIN_TOOL_NAMES - agent.tools.keys() - {"subagent"})
        if available:
            lines.append(f"Available (enable with /tools add): {', '.join(available)}")
        registered = sorted({t.name for t in list_tools()} - agent.tools.keys())
        if registered:
            lines.append(f"Registered (enable with /tools add): {', '.join(registered)}")
        lines.append("Agents: /agents  Skills: /skills")
        return "\n".join(lines)

    def root(agent: Agent, arg: str) -> str:
        """Show the file-tool root, or change it: /root <path>."""
        if not arg:
            return f"Root: {Path(agent.root or os.getcwd()).resolve()}  (/root <path> to change)"
        if not Path(arg).expanduser().is_dir():
            return f"Not a directory: {arg}"
        arg = str(Path(arg).expanduser())
        # The default system prompt names the root; regenerate it, but keep a custom one.
        was_default = agent.system == default_system(list(agent.tools.values()), agent.root)
        from ._skills import self_roots

        scoped = [n for n in agent.tools if n in FILE_TOOL_NAMES | {"bash", "skill"}]
        built = build_tools(scoped, arg, profile, **self_roots(agent))
        agent.tools.update({t.name: t for t in built})
        agent.root = arg
        if was_default:
            agent.system = default_system(list(agent.tools.values()), arg)
        return f"Root changed to {Path(arg).resolve()}"

    def think(agent: Agent, arg: str) -> str:
        """Show or set the reasoning effort: /think <none|low|medium|high>."""
        extra = dict(agent.llm_extra_body or {})
        if not arg:
            effort = extra.get("reasoning_effort", "server default")
            return f"Thinking: {effort}  (/think <none|low|medium|high> to change)"
        extra["reasoning_effort"] = arg
        agent.llm_extra_body = extra
        return f"Thinking: {arg}"

    def usage(agent: Agent, _arg: str) -> str:
        """Show context use and the token usage of the last run."""
        used = next((m.usage.total_tokens for m in reversed(agent.messages) if m.usage), 0)
        window = getattr(agent, "served_context_window", None)
        ctx = f"{used:,} tokens"
        if window:
            ctx += f" of {window:,} ({100 * used / window:.0f}%)"
        lines = [f"Context: {ctx}", f"Messages: {len(agent.messages)}"]
        if (end := agent.last_run) is not None:
            u = end.usage
            lines.append(
                f"Last run: {u.prompt_tokens:,} prompt + {u.completion_tokens:,} completion"
                f" tokens in {end.turn} turn{'s' * (end.turn != 1)}"
            )
        return "\n".join(lines)

    def context(agent: Agent, _arg: str) -> str:
        """Show what fills the context: prompt, tools, messages by kind, the largest ones."""
        return context_report(agent)

    def system(agent: Agent, _arg: str) -> str:
        """Show the system prompt."""
        return agent.system or "No system prompt."

    return {
        "/new": new,
        "/model": model,
        "/tools": tools,
        "/root": root,
        "/think": think,
        "/usage": usage,
        "/context": context,
        "/system": system,
    }


def _describe(cmds: Mapping[str, Command]) -> list[tuple[str, str]]:
    """Each command's name and the first line of its docstring ("" if none)."""
    return [(name, (inspect.getdoc(fn) or "").split("\n", 1)[0]) for name, fn in cmds.items()]


def _row(name: str, description: str, source: str) -> str:
    """A listing line: name, the description's first line, and the source."""
    return f"  {name}: {description.strip().split(chr(10), 1)[0]}  ({source})"


def agents_report(agent: Agent, profile: dict[str, Any] | None) -> str:
    """``/agents``: the enabled subagent tools, the ``[config.agents]`` tables (with their
    settings) and the file that defines them."""
    from ._skills import _config_file

    defined: dict[str, Any] = get_config("agents", profile) or {}
    enabled = [t for t in agent.tools.values() if is_agent_tool(t)]

    def settings(spec: dict[str, Any]) -> list[str]:
        parts = []
        for key in (
            "profile",
            "tools",
            "context",
            "template",
            "permissions",
            "max_turns",
            "timeout",
        ):
            if (value := spec.get(key)) is not None:
                if isinstance(value, list):
                    value = ",".join(map(str, value))
                elif isinstance(value, dict):
                    value = json.dumps(value)
                elif key == "template" and "\n" in str(value):
                    value = "inline"
                parts.append(f"{key}={value}")
        if spec.get("system"):
            parts.append("system=set")
        return [f"    {'  '.join(parts)}"] if parts else []

    lines = ["Enabled:"] if enabled else ["No agents enabled."]
    for t in enabled:
        source = tool_source(t)
        label = f"[config.agents.{t.name}]" if source == "config" else source
        lines.append(_row(t.name, t.description, label))
        if source == "config" and isinstance(spec := defined.get(t.name), dict):
            lines += settings(spec)
    if "subagent" not in agent.tools:
        lines.append("Available (enable with /tools add): subagent, agents the model designs")
    if idle := [n for n in defined if n not in agent.tools]:
        lines.append("Defined, not enabled (add the name to a profile's tools):")
        for name in idle:
            spec = defined[name] if isinstance(defined[name], dict) else {}
            lines.append(_row(name, str(spec.get("description", "")), f"[config.agents.{name}]"))
            lines += settings(spec)
    if defined:
        lines.append(f"Defined in {_config_file()}")
        lines.append("Change them with /self or by editing that file.")
    else:
        lines.append("Define one with a [config.agents.<name>] table (see docs/tools.md).")
    return "\n".join(lines)


def tool_source(info: ToolInfo) -> str:
    """Where a tool comes from, by the module that defines its function: "built-in",
    "config" (a [config.agents] subagent), "Agent.as_tool", "mcp", "/self" or "plugin"."""
    module = getattr(info.fn, "__module__", None) or ""
    if module == "coreloop.subagents":
        return "built-in" if info.name == "subagent" else "config"
    if module == "coreloop.agent":
        return "Agent.as_tool"
    if module == "coreloop.mcp":
        return "mcp"
    if info.name == "coreloop_config":
        return "/self"
    return "built-in" if module.startswith("coreloop.") else "plugin"


def _default_header(agent: Agent, profile: str | None = None) -> Text:
    """The `[profile=...]  model=...  tools=...  agents=...  skills=...  root=...` status
    line, keys greyed orange."""
    from ._skills import listed_skills

    pairs = [("profile", profile)] if profile else []
    pairs.append(("model", agent.model))
    tools = [t for t in agent.tools.values() if not is_agent_tool(t)]
    agents = [t for t in agent.tools.values() if is_agent_tool(t)]
    if tools:
        pairs.append(("tools", ",".join(t.name for t in tools)))
    if agents:
        pairs.append(("agents", ",".join(t.name for t in agents)))
    if skills := listed_skills(agent.root):
        pairs.append(("skills", ",".join(s.name for s in skills)))
    if agent.tools:
        pairs.append(("root", str(Path(agent.root or os.getcwd()).resolve())))
    header = Text()
    for key, value in pairs:
        if header:
            header.append("  ")
        header.append(f"{key}=", style=_KEY_STYLE)
        header.append(value)
    return header


def fmt_tokens(n: int) -> str:
    """Compact token count (k = 1024) for the context display: 200 -> '0.2k', 65536 -> '64k'."""
    k = n / 1024
    if k >= 10:
        return f"{round(k)}k"
    return f"{k:.1f}k"


def context_report(agent: Agent) -> str:
    """Where the context goes: the system prompt, the tool schemas and each kind of
    message, and the three largest messages. Shares are estimated from sizes (4
    characters a token), scaled to the total the server last reported."""
    from ._render import args_summary

    calls = {tc.id: tc for m in agent.messages for tc in m.tool_calls or []}
    schemas = [
        {"name": t.name, "description": t.description, "parameters": t.parameters}
        for t in agent.tools.values()
    ]
    kinds = {"system": "system prompt", "user": "your messages", "assistant": "replies"}
    names = ["system prompt", "tool schemas", "your messages", "replies", "tool results"]
    parts = dict.fromkeys(names, 0)
    parts["tool schemas"] = len(json.dumps(schemas)) if schemas else 0
    sizes: list[tuple[int, str]] = []
    for m in agent.messages:
        size = len(m.content or "") + sum(
            len(tc.function.name) + len(tc.function.arguments) for tc in m.tool_calls or []
        )
        if m.role == "tool":
            call = calls.get(m.tool_call_id or "")
            args = args_summary(call.function.arguments, 50) if call else ""
            label = f"{m.name or 'tool'}({args})"
        else:
            first = (m.content or "").strip().splitlines()[:1]
            label = f"{kinds.get(m.role, m.role)}: {first[0][:50] if first else '(tool calls)'}"
        parts[kinds.get(m.role, "tool results")] += size
        sizes.append((size, label))
    used = next((m.usage.total_tokens for m in reversed(agent.messages) if m.usage), 0)
    chars = sum(parts.values())
    scale = used / chars if used and chars else 1 / 4
    window = agent.served_context_window
    total = used or round(chars / 4)
    head = f"Context: {total:,} tokens" if used else f"Context: about {total:,} tokens"
    if window:
        head += f" of {window:,} ({100 * total / window:.0f}%)"
    lines = [head]
    lines += [f"  {name:<14}{round(n * scale):>9,}" for name, n in parts.items()]
    if largest := sorted(sizes, reverse=True)[:3]:
        lines.append("Largest:")
        lines += [f"  {round(n * scale):>9,}  {label}" for n, label in largest]
    lines.append("Shares are estimated from message sizes.")
    return "\n".join(lines)


def _context_label(agent: Agent) -> str:
    """'[1.2k/64k] ' context-usage badge for the prompt, or '' when nothing is known.

    Used is the last reply's prompt plus completion tokens (the history the next
    request carries, give or take dropped reasoning; 0 before the first reply). The
    window is what the server reported.
    """
    used = next((m.usage.total_tokens for m in reversed(agent.messages) if m.usage), 0)
    window = getattr(agent, "served_context_window", None)
    if window:
        return f"[{fmt_tokens(used)}/{fmt_tokens(window)}] "
    return f"[{fmt_tokens(used)}] " if used else ""


def _prompt_session(**kwargs: Any) -> PromptSession[str]:
    """Line editor for a terminal: Enter sends, a paste keeps its newlines as one
    message, Alt+Enter (or Esc then Enter) inserts a newline. Typed text is green."""
    keys = KeyBindings()

    @keys.add("escape", "enter")
    def _newline(event: Any) -> None:
        event.current_buffer.insert_text("\n")

    return PromptSession(key_bindings=keys, lexer=SimpleLexer("class:editor"), **kwargs)


class _Repl:
    """What both REPL front ends share: the agent, the merged command table and
    command dispatch. The terminal UI (``_tui.ReplUI``) and the plain line loop
    (piped stdin) differ only in how they read input and show output."""

    def __init__(
        self,
        agent: Agent,
        *,
        profile: dict[str, Any] | None,
        commands: Mapping[str, Command | None] | None,
        header: str | Text | None,
        profile_name: str | None = None,
    ) -> None:
        self.agent = agent
        self.profile = profile
        self.profile_name = profile_name
        self.extra = commands
        self.header = header
        self.builtins: dict[str, Command] = builtin_commands(profile)
        self.ui_commands: dict[str, Command] = {}
        self.ui: Any = None  # the terminal UI (_tui.ReplUI) when there is one
        self.preview_chars = int(get_config("ui.core.tool_result_preview", profile, 300))
        # "summary": a live row per running subagent; "calls": all their calls printed.
        self.subagent_view = str(get_config("ui.core.subagents", profile, "summary"))
        self.autosave = bool(get_config("ui.core.autosave", profile, True))
        # The file save_session() writes: the resumed or named one, else a new one.
        self.session_path: Path | None = None
        self.resumed = False  # set by /resume; the terminal UI then shows a recap
        self._probed: tuple[str, str] | None = None
        from ._skills import skill_commands

        # The tools /new returns to: the session's start, changed by /tools and /profile.
        self.base_tools = set(agent.tools)
        self._new_builtin = cast(Callable[[Agent, str], str], self.builtins["/new"])
        self._list_tools = cast(Callable[[Agent, str], str], self.builtins["/tools"])
        self.builtins.update({"/new": self._new, "/tools": self._tools})
        self.builtins.update({"/resume": self._resume, "/rename": self._rename})
        self.builtins.update({"/agents": self._agents, "/skills": self._skills})
        self.builtins.update(skill_commands(self))
        if profile_name is not None:
            self.builtins.update(_session_commands(self))

    def commands(self) -> dict[str, Command]:
        """The command table now: built-ins, then UI commands, then *commands* (a live
        mapping, so plugins loaded during the session add theirs)."""
        extra = {"/" + name.lstrip("/"): fn for name, fn in (self.extra or {}).items()}
        merged: dict[str, Command | None] = {**self.builtins, **self.ui_commands, **extra}
        cmds = {name.lower(): fn for name, fn in merged.items() if fn is not None}
        if "/help" not in cmds and "/help" not in extra:
            cmds["/help"] = self._help
        return cmds

    def save_session(self) -> Path | None:
        """Write the conversation to ``session_path`` (a new file in
        ``~/.coreloop/sessions/`` the first time). None when there is nothing to save, or
        with autosave off for a session that was not resumed or named."""
        if not any(m.role == "user" for m in self.agent.messages):
            return None
        if not self.autosave and self.session_path is None:
            return None
        if self.session_path is None:
            self.session_path = _sessions_dir() / f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
        save_messages(self.agent.messages, self.session_path)
        return self.session_path

    def save_turn(self, out: Callable[[Any], None]) -> None:
        """Save after a run, so a crash or a closed terminal loses nothing."""
        try:
            self.save_session()
        except OSError as exc:
            out(Text(f"  Session not saved: {exc}", style=ERROR))

    def _new(self, agent: Agent, arg: str) -> str:
        """Start a new conversation (also /clear), without the tools skills added."""
        result = self._new_builtin(agent, arg)
        dropped = [n for n in agent.tools if n not in self.base_tools]
        if not dropped:
            return result
        _change_tools(agent, remove=dropped)
        return f"{result}\nRemoved the tools skills added: {', '.join(dropped)}"

    def _tools(self, agent: Agent, arg: str) -> str:
        """List the enabled tools, or change them: /tools [add|remove] <names>."""
        sub, _, rest = arg.partition(" ")
        names = [n for n in re.split(r"[,\s]+", rest) if n]
        if not sub:
            return self._list_tools(agent, arg)
        if sub not in ("add", "remove") or not names:
            return "Usage: /tools [add|remove] <names>, e.g. /tools add bash,edit"
        if sub == "remove":
            if missing := [n for n in names if n not in agent.tools]:
                return f"Not removed: not enabled: {', '.join(missing)}"
            _change_tools(agent, remove=names)
            self.base_tools -= set(names)
            return f"Tools removed: {', '.join(names)}"
        if not (new := [n for n in names if n not in agent.tools]):
            return f"Already enabled: {', '.join(names)}"
        from ._skills import self_roots

        try:
            built = build_tools(new, agent.root, self.profile, **self_roots(agent))
        except (ValueError, ImportError) as exc:
            return f"Not added: {exc}"
        _change_tools(agent, add=built)
        self.base_tools |= {t.name for t in built}
        return f"Tools added: {', '.join(t.name for t in built)}"

    def _agents(self, agent: Agent, _arg: str) -> str:
        """List the subagents: enabled, defined in [config.agents], and where."""
        return agents_report(agent, self.profile)

    def _skills(self, agent: Agent, _arg: str) -> str:
        """List the skills with their files and tools, and the ones not loaded."""
        from ._skills import skills_report

        return skills_report(agent)

    def _resume(self, agent: Agent, arg: str) -> str:
        """Continue a saved session: /resume <number|name|path>; no argument lists them."""
        if not arg:
            if not (saved := _saved_sessions()):
                return f"No saved sessions in {_sessions_dir()}"
            lines = ["Saved sessions:"]
            for i, p in enumerate(saved[:15], 1):
                mark = "  (current)" if p == self.session_path else ""
                lines.append(f"  {i}: {p.stem}  {_first_prompt(p)}{mark}")
            lines.append("Continue one with /resume <number>, <name> or <path>.")
            return "\n".join(lines)
        if (path := session_file(arg)) is None:
            return f"No saved session: {arg}"
        self.save_session()  # keep the conversation being replaced
        messages = load_messages(path)
        agent.start(messages)
        agent.system = agent.system  # replaces the saved system prompt with the current one
        self.session_path = path
        self.resumed = True
        return f"Resumed {len(messages)} messages from {path}"

    def _rename(self, _agent: Agent, arg: str) -> str:
        """Name this session, for /resume and core --resume: /rename <name>."""
        old = self.session_path
        if not arg:
            return f"Session: {old or 'not saved yet'}  (/rename <name> to change)"
        if error := session_name_error(arg):
            return error
        new = (old.parent if old else _sessions_dir()) / f"{arg}.jsonl"
        moving = old is not None and old.exists()
        if new.exists() and not (old is not None and moving and new.samefile(old)):
            return f"Not renamed: {new} already exists."
        if old is not None and moving:
            old.rename(new)
        self.session_path = new
        self.save_session()
        return f"Session renamed to {arg}"

    def resume_hint(self, path: Path) -> str:
        """The line printed on exit: where the session went and how to continue it."""
        from ..profiles import default_profile_name

        cmd = "core"
        if self.profile_name and self.profile_name != default_profile_name():
            cmd += f" --profile {self.profile_name}"
        name = path.stem if path.parent == _sessions_dir() else str(path)
        return f"Session saved to {path}\nResume with: {cmd} --resume {name}"

    def _help(self, _agent: Agent, _arg: str) -> str:
        """List commands."""
        rows = [("/quit", "End the session (also /exit, /q)."), *_describe(self.commands())]
        width = max(len(name) for name, _ in rows)
        return "\n".join(f"{name:<{width}}  {text}".rstrip() for name, text in rows)

    async def discover(self) -> None:
        """Ask the server for the context window once per model and endpoint."""
        discover = getattr(self.agent, "discover_context_window", None)
        key = (self.agent.model, str(getattr(self.agent, "base_url", "")))
        if discover is not None and key != self._probed:
            self._probed = key
            await discover()

    async def command(
        self, text: str, out: Callable[[Any], None], *, status_line: bool = False
    ) -> str | None:
        """Run *text* if it is a command: returns "quit", "handled", a ``Prompt`` the
        command wants sent to the model, or None when *text* is itself a prompt.
        *out* prints a renderable."""
        text = text.strip()
        if not text:
            return "handled"
        name, _, arg = text.partition(" ")
        key = name.lower()
        if key in ("/quit", "/exit", "/q"):
            return "quit"
        cmds = self.commands()
        if key not in cmds:
            key = _ALIASES.get(key, key)
        if (fn := cmds.get(key)) is None:
            if _COMMAND_LIKE.fullmatch(text) and not Path(text).exists():
                names = "  ".join(["/quit", *cmds])
                _command_output(f"Unknown command: {text}. Commands: {names}", out)
                return "handled"
            return None
        builtin = fn is self.builtins.get(key)
        arg = arg.strip()
        if builtin and key == "/new":  # keep the conversation being cleared
            self.save_session()
            self.session_path = None
        try:
            result = fn(self.agent, arg)
            if inspect.isawaitable(result):
                result = await result
        except Exception as exc:  # noqa: BLE001 (a broken command must not end the session)
            # KeyError's str() adds quotes around the message.
            detail = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
            out(Text(f"Error in {name}: {type(exc).__name__}: {detail}", style=ERROR))
            return "handled"
        if isinstance(result, Prompt):
            return result
        if result:
            _command_output(result, out)
        # Commands that change the session show where it now stands.
        failed = bool(result) and result.startswith(_WARN_PREFIXES)
        changed = key == "/new" or (
            arg and key in ("/model", "/root", "/profile", "/tools") and not failed
        )
        if status_line and changed:
            out(Text.assemble(_default_header(self.agent), style=ACCENT))
        return "handled"


def addable_tools(agent: Agent, profile: dict[str, Any] | None) -> list[str]:
    """The names ``/tools add`` can enable: built-ins, ``@tool`` functions and the
    ``[config.agents]`` subagents that are not enabled yet."""
    names = (
        BUILTIN_TOOL_NAMES
        | {t.name for t in list_tools()}
        | set(get_config("agents", profile) or {})
    )
    return sorted(names - agent.tools.keys())


def _change_tools(
    agent: Agent, *, add: Sequence[ToolInfo] = (), remove: Sequence[str] = ()
) -> None:
    """Add and remove tools; a default system prompt is regenerated to match."""
    was_default = agent.system == default_system(list(agent.tools.values()), agent.root)
    for name in remove:
        agent.tools.pop(name, None)
    agent.tools.update({t.name: t for t in add})
    if was_default:
        agent.system = default_system(list(agent.tools.values()), agent.root)


def _tool_names(tools: str | list[str] | None) -> list[str]:
    """A profile's ``tools`` value (comma string or list) as names."""
    if isinstance(tools, str):
        tools = tools.split(",")
    return [n.strip() for n in tools or [] if n.strip()]


def _session_commands(repl: _Repl) -> dict[str, Command]:
    """Commands that switch or edit profiles: /profile, /config."""
    from ..profiles import load_profile, profile_names, resolve_profile
    from ..toolset import load_plugins
    from . import _config
    from ._skills import self_roots

    def profile(agent: Agent, arg: str) -> str:
        """Show the profiles, or switch to one: /profile <name>."""
        if not arg:
            lines = [f"Profile: {repl.profile_name}  (/profile <name> to switch)", "Profiles:"]
            for name in profile_names():
                model = str(load_profile(name).get("model", ""))
                mark = "  (current)" if name == repl.profile_name else ""
                lines.append(f"  {name}: {model}{mark}")
            return "\n".join(lines)
        cfg = resolve_profile(arg)
        raw = load_profile(arg)
        load_plugins(raw.get("plugins") or [])
        # Build the new profile's tools before changing anything, so a bad name fails cleanly.
        new_tools = build_tools(cfg.tools or [], agent.root, raw, **self_roots(agent))
        new_rules = Permissions.from_config(get_config("permissions", raw))
        old_rules = Permissions.from_config(get_config("permissions", repl.profile)).rules
        was_default = agent.system == default_system(list(agent.tools.values()), agent.root)
        # Replace the tools a profile gives (built-ins and the old profile's list); keep
        # the ones the session added (MCP servers, /self tools, plugins loaded since).
        old = BUILTIN_TOOL_NAMES | set(_tool_names((repl.profile or {}).get("tools")))
        for name in [n for n in agent.tools if n in old]:
            del agent.tools[name]
        agent.tools.update({t.name: t for t in new_tools})
        repl.base_tools = (repl.base_tools - old) | {t.name for t in new_tools}
        if cfg.system is not None:
            agent.system = cfg.system
        elif was_default:
            agent.system = default_system(list(agent.tools.values()), agent.root)
        # A thinking effort chosen in the session stays unless the profile sets one.
        effort = (agent.llm_extra_body or {}).get("reasoning_effort")
        extra = dict(cfg.llm_extra_body or {})
        if effort is not None:
            extra.setdefault("reasoning_effort", effort)
        agent.llm_extra_body = extra or None
        agent.model = cfg.model
        agent.base_url = cfg.base_url
        agent.api_key = cfg.api_key
        agent.llm_timeout = cfg.llm_timeout
        agent.http_request_timeout = cfg.http_request_timeout
        agent.tool_timeout = cfg.tool_timeout
        agent.context_window = cfg.context_window
        agent.max_result_tokens = cfg.max_result_tokens
        agent.auto_compact = cfg.auto_compact
        agent.compact_reserve = cfg.compact_reserve
        agent.compact_at = cfg.compact_at
        # The profile's permission rules replace the old one's; rules the session added
        # ("always" answers, /self) stay. A hook with other rules is left alone.
        perms = Permissions.of(agent)
        if perms and perms.rules[: len(old_rules)] == old_rules:
            perms.rules[: len(old_rules)] = new_rules.rules
            perms.default = new_rules.default
        repl._probed = None  # the window may differ even for the same model and endpoint
        repl.profile_name = arg
        repl.profile = raw
        repl.preview_chars = int(get_config("ui.core.tool_result_preview", raw, 300))
        repl.subagent_view = str(get_config("ui.core.subagents", raw, "summary"))
        tools = ", ".join(agent.tools) or "none"
        return f"Profile changed to {arg}: {cfg.model} at {cfg.base_url}, tools: {tools}"

    async def config(agent: Agent, arg: str) -> str:
        """Show the config file and profiles: /config [edit | use <profile> | show <profile>]."""
        sub, _, rest = arg.partition(" ")
        path = _config.config_file()
        if sub == "edit":
            if error := await edit_file(path, repl):
                return error
            return f"Edited {path}. /profile <name> applies a profile's changes."
        doc = _config.load(path)
        if sub == "use":
            _config.use_profile(doc, rest.strip())
            _config.save(doc, path)
            return f"Default profile: {rest.strip()} (used when core starts without --profile)"
        if sub == "show":
            return _config.format_profile(doc, rest.strip() or repl.profile_name or "default")
        lines = [f"Config: {path}", f"Default profile: {_config.default_profile(doc)}", "Profiles:"]
        lines += [f"  {name}" for name in _config.profile_names(doc)]
        lines.append("Change with /config edit, or core config set <profile> <key> <value>.")
        return "\n".join(lines)

    return {"/profile": profile, "/config": config}


def editor_command() -> list[str]:
    """$VISUAL or $EDITOR, else notepad on a local Windows desktop, else a terminal editor.

    Over SSH a GUI editor has no desktop to open on, so the first of edit
    (Microsoft Edit), nano, nvim, vim on the PATH is used instead, else vi.
    """
    import shlex

    if env := os.environ.get("VISUAL") or os.environ.get("EDITOR"):
        if os.name != "nt":
            return shlex.split(env)
        # posix=False keeps backslashes, but also the quotes around a path with spaces.
        return [a.strip('"') for a in shlex.split(env, posix=False)]
    over_ssh = "SSH_CONNECTION" in os.environ or "SSH_TTY" in os.environ
    if sys.platform == "win32" and not over_ssh:
        return ["notepad"]
    names = ("edit", "nano", "nvim", "vim") if sys.platform == "win32" else ("nano",)
    return [next((n for n in names if shutil.which(n)), "vi")]


def run_editor(path: Path) -> str | None:
    """Open *path* in the user's editor and wait; return an error message if it cannot start."""
    argv = [*editor_command(), str(path)]
    argv[0] = shutil.which(argv[0]) or argv[0]  # finds .cmd/.bat editors on Windows
    try:
        subprocess.call(argv)
    except OSError as e:
        return (
            f"Could not start editor {argv[0]!r}: {e.strerror or e}. "
            "Set $EDITOR (or $VISUAL) to a terminal editor, e.g. nano or vim."
        )
    return None


async def edit_file(path: Path, repl: _Repl | None = None) -> str | None:
    """Open *path* in the user's editor and wait for it to close; return an error message on failure."""
    from ..profiles import _load_config

    ui = repl.ui if repl is not None else None
    run = lambda: run_editor(path)
    error = await ui.suspend(run) if ui is not None else run()
    _load_config.cache_clear()
    return error


async def repl(
    agent: Agent,
    *,
    profile: dict[str, Any] | None = None,
    commands: Mapping[str, Command | None] | None = None,
    header: str | Text | None = None,
    profile_name: str | None = None,
    fullscreen: bool | None = None,
    session: Path | None = None,
) -> None:
    """Run the interactive REPL until the user quits (/quit, /exit, /q, Ctrl-D).

    *commands* adds slash commands to ``builtin_commands(profile)``, or replaces
    one; map a name to None to remove it. The leading "/" is optional. A command
    that raises prints the error and the REPL carries on. /help lists the commands
    with the first line of each docstring. *profile* (from ``load_profile()``)
    supplies ``[config.ui.core] tool_result_preview`` and tool settings.

    In a terminal this is the full UI (``_tui.ReplUI``): a footer status bar, a
    completion menu, streaming replies and Esc to interrupt; *fullscreen* (default
    ``[config.ui.core] fullscreen``) keeps the conversation in a scrollable pane.
    *profile_name* enables /profile and /config. With piped stdin it is a plain
    line loop.

    The conversation is saved after every run to *session* (the file to continue or
    create), else to a new file in ``~/.coreloop/sessions/`` unless
    ``[config.ui.core] autosave = false``. On exit a ``core --resume`` hint is printed.
    """
    state = _Repl(
        agent, profile=profile, commands=commands, header=header, profile_name=profile_name
    )
    state.session_path = session
    try:
        if sys.stdin.isatty() and sys.stdout.isatty():
            from ._tui import ReplUI
            from ._ui_commands import ui_commands

            if fullscreen is None:
                fullscreen = bool(get_config("ui.core.fullscreen", profile, False))
            ui = ReplUI(state, fullscreen=fullscreen)
            state.ui = ui
            state.ui_commands = ui_commands(ui)
            await ui.run()
        else:
            await _plain_repl(state)
    finally:
        if (path := state.save_session()) is not None:
            _console.print(state.resume_hint(path), style=DIM, highlight=False, soft_wrap=True)


def _rgb(color: str) -> tuple[int, int, int]:
    """ "#61afef" as the (r, g, b) tuple click.style takes."""
    return int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)


async def _plain_repl(state: _Repl) -> None:
    """The REPL for piped stdin (and tests): one line per message, plain output."""
    from ._skills import attach_skill_opener

    agent = state.agent
    _console.print(state.header or _default_header(agent), style=ACCENT, highlight=False)
    names = "  ".join(["/quit", *state.commands()])
    _console.print(f"Commands: {names}\n", style=DIM, soft_wrap=True)

    def out(renderable: Any) -> None:
        _console.print(renderable, highlight=False)

    async def ask_permission(request: Request) -> Decision:
        target = f" {request.path}" if request.path else ""
        by = f" (for {name})" if (name := subagents.owner(request.call)) else ""
        _console.print(
            f"  {request.tool}{target}{by}: {json.dumps(request.args)[:300]}", style=WARN
        )
        try:
            text = typer.prompt("Allow? y yes, a always, n no, or type a reply", default="n")
        except (EOFError, KeyboardInterrupt, typer.Abort):
            return Decision(False)
        key = text.strip().lower()
        if key in ("y", "a", "n"):
            return Decision(key != "n", always=key == "a")
        return Decision(False, reason=text.strip())

    async def ask_user(question: str, options: list[str]) -> str | None:
        _console.print(f"? {question}", style=WARN)
        for i, option in enumerate(options, 1):
            _console.print(f"  {i} {option}", highlight=False)
        try:
            text = typer.prompt("Answer (a number or your own words)").strip()
        except (EOFError, KeyboardInterrupt, typer.Abort):
            return None
        if text.isdigit() and 1 <= int(text) <= len(options):
            return options[int(text) - 1]
        return text or None

    subagents = Subagents()

    def on_subagent(event: Event) -> None:
        subagents.track(event)
        indent = "  " * event.depth
        name = subagents.name(event)
        if isinstance(event, RunStart):
            _console.print(f"{indent}{name}: {subagents.task(event)}", style=DIM, markup=False)
        elif isinstance(event, ToolStart):
            call = event.call
            text = f"{indent}tool: {call.function.name}({call.function.arguments})"
            _console.print(text, style="bold", markup=False)
        elif isinstance(event, ToolEnd):
            display = (event.result.content or "")[: state.preview_chars]
            _console.print(
                f"{indent}[{event.call.function.name}] {display}", style=DIM, markup=False
            )

    perms = Permissions.of(agent)
    if perms is not None and perms.asker is None:
        perms.asker = ask_permission
    unwatch = watch_subagents(agent, on_subagent)
    watched = agent.trace

    def sink(event: Event) -> None:
        if watched is not None:
            watched(event)
        if isinstance(event, Compacted) and event.depth == 0:
            _console.print(f"  {compacted_line(event)}", style=DIM, markup=False)

    agent.trace = sink
    _herdr.report("idle")
    try:
        while True:
            if (tool := AskUser.of(agent)) is not None and tool.asker is None:
                tool.asker = ask_user
            attach_skill_opener(state)
            await state.discover()
            try:
                label = _context_label(agent) + typer.style("You", fg=_rgb(ACCENT), bold=True)
                user_input = typer.prompt(label)
            except (EOFError, KeyboardInterrupt, typer.Abort):
                typer.echo()
                break

            result = await state.command(user_input, out, status_line=True)
            if result == "quit":
                break
            after: tuple[Message, ...] = ()
            meta: dict[str, Any] = {}
            if isinstance(result, Prompt):
                user_input, after, meta = str(result), result.after, result.meta
            elif result is not None:
                continue

            _herdr.report("working")
            messages = [
                *answered(agent.messages),
                Message(role="user", content=user_input, meta=meta),
                *after,
            ]
            typer.echo()

            try:
                async for msg in agent.run(messages):
                    if msg.role == "assistant":
                        if msg.tool_calls:
                            for tc in msg.tool_calls:
                                subagents.note(tc)
                                _console.print(
                                    f"  tool: {tc.function.name}({tc.function.arguments})",
                                    style="bold",
                                )
                        elif msg.content and not msg.partial:
                            _console.print(f"  {msg.content}", markup=False)
                    elif msg.role == "tool":
                        display = (msg.content or "")[: state.preview_chars]
                        _console.print(f"  [{msg.name}] {display}", style=DIM, markup=False)
            # On an error the conversation is kept, as in the terminal UI.
            except httpx.HTTPStatusError as exc:
                print_http_error(exc)
            except (httpx.TimeoutException, TimeoutError) as exc:
                _console.print(timeout_message(exc, agent), style=ERROR, markup=False)
            except httpx.RequestError as exc:
                _console.print(
                    request_error_message(exc, agent.base_url), style=ERROR, markup=False
                )
            else:
                if note := end_note(agent):
                    _console.print(f"  {note}", style=WARN, markup=False)
            state.save_turn(out)
            typer.echo()
            _herdr.report("idle")
    finally:
        if agent.trace is sink:
            agent.trace = watched
        unwatch()
        if perms is not None and perms.asker == ask_permission:
            perms.asker = None
        if (tool := AskUser.of(agent)) is not None and tool.asker == ask_user:
            tool.asker = None
        _herdr.release()
