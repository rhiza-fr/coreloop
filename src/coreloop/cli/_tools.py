"""Tool construction from CLI tool names and profile config."""

from pathlib import Path
from typing import Any

import typer

from ..profiles import get_config
from ..tool_registry import ToolInfo
from ..tools import make_tools

_FILE_TOOL_NAMES = frozenset({"read", "ls", "edit", "write", "grep"})
_WEB_TOOL_NAMES = frozenset({"web_search", "web_fetch"})
_BUILTIN_TOOL_NAMES = _FILE_TOOL_NAMES | {"bash", "python"}
_ALL_TOOL_NAMES = _BUILTIN_TOOL_NAMES | _WEB_TOOL_NAMES

# Rules for the default system prompt, included only when the tool they mention is enabled.
_TOOL_RULES = {
    "write": "To create a file or change a short file, write the whole new file with write.",
    "edit": "Use edit for small changes to long files. old_text must match the file exactly, "
    "including indentation, and appear exactly once.",
    "bash": "Use bash to run code and tests and check your work.",
}


def default_system(tools: list[ToolInfo], root: str | None) -> str:
    """System prompt for a CLI run with tools and no configured system prompt."""
    names = [t.name for t in tools]
    listing = "\n".join(f"- {t.name}: {t.description.splitlines()[0]}" for t in tools)
    rules = "\n".join(f"- {rule}" for name, rule in _TOOL_RULES.items() if name in names)
    where = str(Path(root).resolve()) if root else str(Path.cwd())
    return (
        f"You are a coding agent. You work on files under {where} using these tools:\n"
        f"{listing}\n\nRules:\n{rules}\n"
        "- Make changes only with tool calls. Code in a text reply is not saved.\n"
        "- When the task is done, reply with a short summary."
    )


def build_tools(
    tools_opt: str | None,
    root: str | None,
    searxng_url: str | None = None,
    profile: dict[str, Any] | None = None,
) -> list[ToolInfo] | None:
    """Build pre-scoped ToolInfo objects for the given comma-separated tool names.

    Returns None if *tools_opt* is empty (lets the Agent fall back to its own defaults).
    Exits with an error message on unknown tool names.
    """
    if not tools_opt:
        return None
    names = {n.strip().lower() for n in tools_opt.split(",") if n.strip()}
    unknown = names - _ALL_TOOL_NAMES
    if unknown:
        typer.echo(
            f"Unknown tools: {', '.join(sorted(unknown))}. "
            f"Available: {', '.join(sorted(_ALL_TOOL_NAMES))}",
            err=True,
        )
        raise typer.Exit(1)

    result: list[ToolInfo] = []

    if names & _FILE_TOOL_NAMES:
        fs_tools = make_tools(
            allowed_root=root,
            read_max_lines=get_config("tool.read.max_lines", profile, 100),
            read_max_bytes=get_config("tool.read.max_bytes", profile, 10 * 1024 * 1024),
            ls_max_entries=get_config("tool.ls.max_entries", profile, 500),
            edit_max_bytes=get_config("tool.edit.max_bytes", profile, 10 * 1024 * 1024),
            search_max_chars=get_config("tool.grep.max_chars", profile, 20_000),
            search_timeout=get_config("tool.grep.timeout", profile, 30.0),
        )
        result.extend(t for t in fs_tools if t.name in names)

    if "bash" in names:
        from ..tools.bash import make_bash_tool

        result.append(
            make_bash_tool(
                str(Path(root).resolve()) if root else ".",
                max_chars=get_config("tool.bash.max_chars", profile, 10_000),
                max_raw_bytes=get_config("tool.bash.max_raw_bytes", profile, 100 * 1024),
                default_timeout=get_config("tool.bash.default_timeout", profile, 180),
                max_timeout=get_config("tool.bash.max_timeout", profile, 300),
            )
        )

    if "python" in names:
        from ..tools.code import make_code_tool

        result.append(
            make_code_tool(max_chars=get_config("tool.python.max_chars", profile, 20_000))
        )

    if names & _WEB_TOOL_NAMES:
        try:
            from ..web_tools import make_web_tools

            web_tools = make_web_tools(
                searxng_url=searxng_url,
                max_chars=get_config("tool.web_fetch.max_chars", profile, None),
            )
        except ImportError:
            typer.echo(
                "To use web_search or web_fetch, install web extras: pip install coreloop[web]",
                err=True,
            )
            raise typer.Exit(1)
        result.extend(t for t in web_tools if t.name in names)

    return result
