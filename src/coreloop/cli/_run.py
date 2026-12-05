"""Execution modes: one-shot (-p PROMPT) and interactive REPL."""

import dataclasses
import os
from pathlib import Path
from typing import Any

import httpx
import typer
from rich.console import Console

from ..agent import Agent
from ..config import AgentConfig
from ..hooks import MaxTurnsHook
from ..profiles import get_config
from ..types import Message
from . import _herdr
from ._tools import _ALL_TOOL_NAMES, build_tools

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
    can_write = any(t.name in ("write", "edit") for t in agent._all_tools())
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


def timeout_message(exc: Exception, cfg: AgentConfig) -> str:
    """Explain an LLM timeout: the whole reply (llm_timeout) or one read (http_request_timeout)."""
    if isinstance(exc, httpx.TimeoutException):
        return (
            f"Error: {cfg.model} sent no data for {cfg.http_request_timeout}s"
            " (increase with --http-request-timeout)"
        )
    return (
        f"Error: {cfg.model} did not finish its reply within {cfg.llm_timeout}s"
        " (increase with --llm-timeout)"
    )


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


def _command_output(text: str) -> None:
    """Print a slash command's output, styled apart from the conversation."""
    _console.print(text, style=_COMMAND_STYLE, markup=False, highlight=False)


async def repl(
    agent: Agent,
    agent_cfg: AgentConfig,
    profile: str,
    tools_opt: str | None,
    searxng_url: str | None,
    max_turns: int,
    raw_profile: dict[str, Any] | None = None,
) -> None:
    """Run the interactive REPL until the user quits."""
    cwd_display = Path(agent_cfg.root or os.getcwd()).resolve()
    header = f"profile={profile}  model={agent_cfg.model}"
    if tools_opt:
        header += f"  tools={tools_opt}  root={cwd_display}"
    _console.print(header, style="cyan")
    cmds = "/quit  /new  /model <name>  /tools"
    if tools_opt:
        cmds += "  /root <path>"
    _console.print(f"Commands: {cmds}\n", style="bright_black")

    current_agent = agent
    preview_chars = int(get_config("ui.core.tool_result_preview", raw_profile, 300))
    _herdr.report("idle")

    try:
        while True:
            try:
                user_input = typer.prompt("You")
            except (EOFError, KeyboardInterrupt, typer.Abort):
                typer.echo()
                break

            cmd = user_input.strip().lower()
            if cmd in ("/quit", "/exit", "/q"):
                break
            if cmd == "/new":
                current_agent.reset()
                _command_output("Started new conversation.")
                continue
            if cmd == "/tools":
                _command_output("Enabled:" if current_agent.tools else "No tools enabled.")
                for t in current_agent.tools.values():
                    summary = t.description.strip().split("\n", 1)[0]
                    _command_output(f"  {t.name}: {summary}")
                available = sorted(_ALL_TOOL_NAMES - current_agent.tools.keys())
                if available:
                    _command_output(f"Available (enable with --tools): {', '.join(available)}")
                continue
            if cmd == "/model" or cmd.startswith("/model "):
                new_model = user_input.strip()[6:].strip()
                if new_model:
                    current_agent.model = new_model
                    _command_output(f"Model changed to {new_model}")
                else:
                    _command_output(f"Model: {current_agent.model}  (/model <name> to change)")
                continue
            if tools_opt and (cmd == "/root" or cmd.startswith("/root ")):
                new_root = user_input.strip()[5:].strip()
                if not new_root:
                    root_now = Path(current_agent.root or os.getcwd()).resolve()
                    _command_output(f"Root: {root_now}  (/root <path> to change)")
                else:
                    new_cfg = dataclasses.replace(agent_cfg, root=new_root)
                    current_agent = Agent.from_config(
                        new_cfg,
                        hooks=turn_limit(max_turns),
                        tools=build_tools(tools_opt, new_root, searxng_url, raw_profile),
                    )
                    _command_output(f"Root changed to {Path(new_root).resolve()}")
                continue
            if not user_input.strip():
                continue

            _herdr.report("working")
            messages = list(current_agent.messages) + [Message(role="user", content=user_input)]
            typer.echo()

            try:
                async for msg in current_agent.run(messages):
                    if msg.role == "assistant":
                        if msg.tool_calls:
                            for tc in msg.tool_calls:
                                _console.print(
                                    f"  tool: {tc.function.name}({tc.function.arguments})",
                                    style="yellow",
                                )
                        elif msg.content and not msg.partial:
                            _console.print(f"  {msg.content}")
                    elif msg.role == "tool":
                        display = (msg.content or "")[:preview_chars]
                        _console.print(
                            f"  [{msg.name}] {display}", style="bright_black", markup=False
                        )
            except httpx.HTTPStatusError as exc:
                print_http_error(exc)
                current_agent.reset()
            except (httpx.TimeoutException, TimeoutError) as exc:
                _console.print(timeout_message(exc, agent_cfg), style="red", markup=False)
                current_agent.reset()
            except httpx.RequestError as exc:
                _console.print(f"Error: request failed: {exc}", style="red")
                current_agent.reset()
            else:
                if note := end_note(current_agent):
                    _console.print(f"  {note}", style="yellow", markup=False)
            typer.echo()
            _herdr.report("idle")
    finally:
        _herdr.release()
