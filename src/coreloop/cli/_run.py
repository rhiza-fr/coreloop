"""Execution modes: one-shot (-p PROMPT) and interactive REPL."""

import inspect
import os
import re
import sys
from collections.abc import Awaitable, Callable, Generator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import typer
from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.lexers import SimpleLexer
from rich.console import Console
from rich.text import Text

from ..agent import Agent
from ..hooks import MaxTurnsHook
from ..profiles import get_config
from ..tool_registry import list_tools
from ..toolset import BUILTIN_TOOL_NAMES, FILE_TOOL_NAMES, build_tools, default_system
from ..types import Message
from . import _herdr

Command = Callable[[Agent, str], str | None | Awaitable[str | None]]
"""A REPL slash command: called with the agent and the text after the command name;
returns text to print, or None."""

_console = Console()
_COMMAND_STYLE = "magenta"
_HTTP_ERROR_BODY_PREVIEW = 500

_HTTP_HINTS: dict[int, str] = {
    401: "Authentication failed. Check your API key.",
    403: "Access denied. Your API key may lack permissions for this resource.",
    404: "Endpoint not found. Check the base URL and model name.",
    429: "Rate limited. Wait before retrying, or reduce request frequency.",
}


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
        typer.echo(f"Error: request failed: {exc}", err=True)
        raise typer.Exit(1) from None
    except (FileNotFoundError, ConnectionError, KeyError, ValueError, ImportError) as exc:
        # KeyError's str() adds quotes around the message.
        detail = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        typer.echo(f"Error: {detail}", err=True)
        raise typer.Exit(1) from None


async def once(agent: Agent, prompt: str, *, json_out: bool = False) -> bool:
    """Run the agent once and print the final response.

    Returns False if the run ended without a final answer (see ``end_note``).

    If the run ends on an empty reply or on code that was not saved, sends up to
    ``_MAX_NUDGES`` follow-up prompts and continues the same conversation.
    """
    messages = [Message(role="user", content=prompt)]
    final: str | None = None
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


_KEY_STYLE = "#b08050"  # greyed orange, as in the status line
_NAME_STYLE = "bright_magenta"
_VALUE_STYLE = "cyan"
_HINT_STYLE = "bright_black"
_WARN_STYLE = "yellow"
_WARN_PREFIXES = ("Not a directory:", "Unknown command:")
_NAME_ROW = re.compile(r"(\s*)(/[\w-]+|(?<=\s)[\w-]+:)(\s+.*)?")  # "/help  List..." or "  read: ..."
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


def _command_output(text: str) -> None:
    """Print a slash command's output, styled apart from the conversation."""
    for line in text.splitlines():
        _console.print(_style_line(line), highlight=False)


def builtin_commands(profile: dict[str, Any] | None = None) -> dict[str, Command]:
    """The REPL's built-in commands: /new, /model, /tools, /root.

    *profile* (from ``load_profile()``) configures the tools /root rebuilds.
    """

    def new(agent: Agent, _arg: str) -> str:
        """Start a new conversation (also /clear)."""
        agent.reset()
        return "Started new conversation."

    def model(agent: Agent, arg: str) -> str:
        """Show the model, or switch to another: /model <name>."""
        if not arg:
            return f"Model: {agent.model}  (/model <name> to change)"
        agent.model = arg
        return f"Model changed to {arg}"

    def tools(agent: Agent, _arg: str) -> str:
        """List enabled tools and those --tools can enable."""
        lines = ["Enabled:" if agent.tools else "No tools enabled."]
        for t in agent.tools.values():
            summary = t.description.strip().split("\n", 1)[0]
            lines.append(f"  {t.name}: {summary}")
        available = sorted(BUILTIN_TOOL_NAMES - agent.tools.keys())
        if available:
            lines.append(f"Available (enable with --tools): {', '.join(available)}")
        registered = sorted({t.name for t in list_tools()} - agent.tools.keys())
        if registered:
            lines.append(f"Registered (enable with --tools): {', '.join(registered)}")
        return "\n".join(lines)

    def root(agent: Agent, arg: str) -> str:
        """Show the file-tool root, or change it: /root <path>."""
        if not arg:
            return f"Root: {Path(agent.root or os.getcwd()).resolve()}  (/root <path> to change)"
        if not Path(arg).is_dir():
            return f"Not a directory: {arg}"
        # The default system prompt names the root; regenerate it, but keep a custom one.
        was_default = agent.system == default_system(list(agent.tools.values()), agent.root)
        scoped = [n for n in agent.tools if n in FILE_TOOL_NAMES | {"bash"}]
        agent.tools.update({t.name: t for t in build_tools(scoped, arg, profile)})
        agent.root = arg
        if was_default:
            agent.system = default_system(list(agent.tools.values()), arg)
        return f"Root changed to {Path(arg).resolve()}"

    return {"/new": new, "/model": model, "/tools": tools, "/root": root}


def _describe(cmds: Mapping[str, Command]) -> list[tuple[str, str]]:
    """Each command's name and the first line of its docstring ("" if none)."""
    return [(name, (inspect.getdoc(fn) or "").split("\n", 1)[0]) for name, fn in cmds.items()]


def _default_header(agent: Agent, profile: str | None = None) -> Text:
    """The `[profile=...]  model=...  tools=...  root=...` status line, keys greyed orange."""
    pairs = [("profile", profile)] if profile else []
    pairs.append(("model", agent.model))
    if agent.tools:
        pairs.append(("tools", ",".join(agent.tools)))
        pairs.append(("root", str(Path(agent.root or os.getcwd()).resolve())))
    header = Text()
    for key, value in pairs:
        if header:
            header.append("  ")
        header.append(f"{key}=", style=_KEY_STYLE)
        header.append(value)
    return header


def _fmt_tokens(n: int) -> str:
    """Compact token count (k = 1024) for the context display: 200 -> '0.2k', 65536 -> '64k'."""
    k = n / 1024
    if k >= 10:
        return f"{round(k)}k"
    return f"{k:.1f}k"


def _context_label(agent: Agent) -> str:
    """'[1.2k/64k] ' context-usage badge for the prompt, or '' when nothing is known.

    Used is the last reply's prompt plus completion tokens (the history the next
    request carries, give or take dropped reasoning; 0 before the first reply). The
    window is what the server reported.
    """
    used = next((m.usage.total_tokens for m in reversed(agent.messages) if m.usage), 0)
    window = getattr(agent, "served_context_window", None)
    if window:
        return f"[{_fmt_tokens(used)}/{_fmt_tokens(window)}] "
    return f"[{_fmt_tokens(used)}] " if used else ""


def _prompt_session(**kwargs: Any) -> PromptSession[str]:
    """Line editor for a terminal: Enter sends, a paste keeps its newlines as one
    message, Alt+Enter (or Esc then Enter) inserts a newline. Typed text is green."""
    keys = KeyBindings()

    @keys.add("escape", "enter")
    def _newline(event: Any) -> None:
        event.current_buffer.insert_text("\n")

    return PromptSession(key_bindings=keys, lexer=SimpleLexer("ansigreen"), **kwargs)


async def repl(
    agent: Agent,
    *,
    profile: dict[str, Any] | None = None,
    commands: Mapping[str, Command | None] | None = None,
    header: str | Text | None = None,
) -> None:
    """Run the interactive REPL until the user quits (/quit, /exit, /q, Ctrl-D).

    *commands* adds slash commands to ``builtin_commands(profile)``, or replaces
    one; map a name to None to remove it. The leading "/" is optional. A command
    that raises prints the error and the REPL carries on. /help lists the commands
    with the first line of each docstring. *profile* (from ``load_profile()``)
    supplies ``[config.ui.core] tool_result_preview`` and tool settings.
    """
    extra = {"/" + name.lstrip("/"): fn for name, fn in (commands or {}).items()}
    merged: dict[str, Command | None] = {**builtin_commands(profile), **extra}
    cmds = {name.lower(): fn for name, fn in merged.items() if fn is not None}
    if "/help" not in cmds and "/help" not in extra:

        def help_(_agent: Agent, _arg: str) -> str:
            """List commands."""
            rows = [("/quit", "End the session (also /exit, /q)."), *_describe(cmds)]
            width = max(len(name) for name, _ in rows)
            return "\n".join(f"{name:<{width}}  {text}".rstrip() for name, text in rows)

        cmds["/help"] = help_
    _console.print(header or _default_header(agent), style="cyan", highlight=False)
    _console.print(f"Commands: {'  '.join(['/quit', *cmds])}\n", style="bright_black")

    preview_chars = int(get_config("ui.core.tool_result_preview", profile, 300))
    _herdr.report("idle")
    probed_model: str | None = None
    # Piped stdin (and tests) keep the plain line reader.
    session = _prompt_session() if sys.stdin.isatty() and sys.stdout.isatty() else None

    try:
        while True:
            # Ask the server for the window once per model (/model can switch it).
            discover = getattr(agent, "discover_context_window", None)
            if discover is not None and agent.model != probed_model:
                probed_model = agent.model
                await discover()
            try:
                if session is not None:
                    user_input = await session.prompt_async(
                        FormattedText(
                            [("", _context_label(agent)), ("ansigreen bold", "You"), ("", ": ")]
                        )
                    )
                else:
                    # reset=False leaves green on, so the typed text is green too.
                    label = _context_label(agent) + typer.style(
                        "You", fg="green", bold=True, reset=False
                    )
                    user_input = typer.prompt(label)
            except (EOFError, KeyboardInterrupt, typer.Abort):
                typer.echo()
                break
            finally:
                typer.echo(typer.style(""), nl=False)

            text = user_input.strip()
            name, _, arg = text.partition(" ")
            key = name.lower()
            if key in ("/quit", "/exit", "/q"):
                break
            if key not in cmds:
                key = _ALIASES.get(key, key)
            if (fn := cmds.get(key)) is not None:
                try:
                    out = fn(agent, arg.strip())
                    if inspect.isawaitable(out):
                        out = await out
                except Exception as exc:  # noqa: BLE001 (a broken command must not end the session)
                    _console.print(
                        f"Error in {name}: {type(exc).__name__}: {exc}", style="red", markup=False
                    )
                    continue
                if out:
                    _command_output(out)
                # Commands that change the session show where it now stands.
                failed = bool(out) and out.startswith(_WARN_PREFIXES)
                if key == "/new" or (arg.strip() and key in ("/model", "/root") and not failed):
                    _console.print(_default_header(agent), style="cyan")
                continue
            if not text:
                continue
            if _COMMAND_LIKE.fullmatch(text) and not Path(text).exists():
                _command_output(
                    f"Unknown command: {text}. Commands: {'  '.join(['/quit', *cmds])}"
                )
                continue

            _herdr.report("working")
            messages = list(agent.messages) + [Message(role="user", content=user_input)]
            typer.echo()

            try:
                async for msg in agent.run(messages):
                    if msg.role == "assistant":
                        if msg.tool_calls:
                            for tc in msg.tool_calls:
                                _console.print(
                                    f"  tool: {tc.function.name}({tc.function.arguments})",
                                    style="yellow",
                                )
                        elif msg.content and not msg.partial:
                            _console.print(f"  {msg.content}", markup=False)
                    elif msg.role == "tool":
                        display = (msg.content or "")[:preview_chars]
                        _console.print(
                            f"  [{msg.name}] {display}", style="bright_black", markup=False
                        )
            except httpx.HTTPStatusError as exc:
                print_http_error(exc)
                agent.reset()
            except (httpx.TimeoutException, TimeoutError) as exc:
                _console.print(timeout_message(exc, agent), style="red", markup=False)
                agent.reset()
            except httpx.RequestError as exc:
                _console.print(f"Error: request failed: {exc}", style="red")
                agent.reset()
            else:
                if note := end_note(agent):
                    _console.print(f"  {note}", style="yellow", markup=False)
            typer.echo()
            _herdr.report("idle")
    finally:
        _herdr.release()
