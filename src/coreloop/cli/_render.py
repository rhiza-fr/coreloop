"""Rich renderings for the terminal UI: tool calls, permission previews, paths."""

from __future__ import annotations

import difflib
import io
import json
from pathlib import Path

from rich.console import Console, Group, RenderableType
from rich.syntax import Syntax
from rich.text import Text

from ..permissions import Request
from ..types import Message, ToolCall
from ._run import fmt_tokens
from ._theme import DIM, ERROR, MARKDOWN, OK


def render_ansi(renderable: RenderableType, width: int) -> list[str]:
    """*renderable* rendered by Rich at *width* columns, one ANSI string per line."""
    buf = io.StringIO()
    console = Console(
        file=buf,
        force_terminal=True,
        color_system="truecolor",
        width=max(width, 20),
        legacy_windows=False,
        highlight=False,
        emoji=False,
        theme=MARKDOWN,
    )
    console.print(renderable)
    return buf.getvalue().rstrip("\n").split("\n")


def short_path(path: str | Path) -> str:
    """*path* with the home directory written as ``~``."""
    p = Path(path).resolve()
    try:
        rel = p.relative_to(Path.home())
    except ValueError:
        return str(p)
    return "~" if rel == Path() else str(Path("~") / rel)


def permission_preview(request: Request, max_lines: int = 40) -> RenderableType:
    """What a call that asks permission would do: the diff of an edit, the content of a
    write, the command of bash, else its arguments."""
    args = request.args
    if request.tool == "edit" and {"old_text", "new_text"} <= args.keys():
        old, new = str(args["old_text"]).splitlines(), str(args["new_text"]).splitlines()
        text = "\n".join(difflib.unified_diff(old, new, lineterm="", n=2))
        lexer = "diff"
    elif request.tool == "write" and "content" in args:
        text = str(args["content"])
        lexer = Syntax.guess_lexer(str(request.path or ""), text)
    elif request.tool == "bash" and "command" in args:
        text, lexer = str(args["command"]), "bash"
    else:
        text, lexer = json.dumps(args, indent=2, ensure_ascii=False), "json"
    lines = text.splitlines()
    if len(lines) > max_lines:
        lines = [*lines[:max_lines], f"... {len(lines) - max_lines} more lines"]
    return Syntax("\n".join(lines), lexer, theme="ansi_dark", word_wrap=True)


def args_summary(arguments: str, limit: int = 100) -> str:
    """A tool call's JSON arguments as ``k=v, ...`` within *limit* characters."""
    try:
        args = json.loads(arguments or "{}")
    except ValueError:
        args = None
    if not isinstance(args, dict):
        text = arguments or ""
    else:
        parts = []
        for k, v in args.items():
            val = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
            val = val.replace("\n", "\u23ce")
            parts.append(f"{k}={val[:60] + '\u2026' if len(val) > 60 else val}")
        text = ", ".join(parts)
    return text if len(text) <= limit else text[: limit - 1] + "\u2026"


def tool_item(
    call: ToolCall, result: Message, *, expanded: bool, preview_chars: int, seconds: float
) -> RenderableType:
    """A finished tool call: a ``name(args)`` header and an indented preview of its result."""
    error = bool(result.is_error)
    head = Text(no_wrap=True, overflow="ellipsis")
    head.append("\u25cf ", style=ERROR if error else OK)
    head.append(call.function.name, style="bold")
    head.append(f"({args_summary(call.function.arguments)})", style=DIM)
    if seconds >= 0.5:
        head.append(f"  {seconds:.1f}s", style=DIM)
    content = (result.content or "").rstrip()
    lines = content.splitlines() or [""]
    if expanded:
        shown, cut = lines[:400], max(0, len(lines) - 400)
    else:
        shown = []
        budget = preview_chars
        for line in lines[:3]:
            if budget <= 0:
                break
            shown.append(line[:budget])
            budget -= len(line)
        cut = len(lines) - len(shown)
    rows: list[RenderableType] = [head]
    for i, line in enumerate(shown):
        # Collapsed, a row never wraps: long lines end in an ellipsis.
        row = Text(no_wrap=not expanded, overflow="ellipsis")
        row.append("  \u23bf " if i == 0 else "    ", style=DIM)
        row.append(line.expandtabs(4), style="" if error else DIM)
        rows.append(row)
    if cut:
        hint = "" if expanded else " (ctrl+o to expand)"
        rows.append(Text(f"    \u2026 {cut} more line{'s' * (cut != 1)}{hint}", style=DIM))
    return Group(*rows)


EXPLORE_TOOLS = frozenset({"read", "grep", "ls"})


def explored_item(
    calls: list[tuple[ToolCall, Message, float]], *, expanded: bool, preview_chars: int
) -> RenderableType:
    """A run of read, grep and ls calls as one line, with what they looked at; expanded,
    each call as ``tool_item`` shows it."""
    if expanded:
        items = [
            tool_item(c, r, expanded=True, preview_chars=preview_chars, seconds=s)
            for c, r, s in calls
        ]
        return Group(*items)
    counts: dict[str, int] = {}
    targets: list[str] = []
    for call, _, _ in calls:
        name = call.function.name
        counts[name] = counts.get(name, 0) + 1
        try:
            args = json.loads(call.function.arguments or "{}")
        except ValueError:
            args = {}
        if name == "grep":
            targets.append(json.dumps(str(args.get("pattern", "")), ensure_ascii=False))
        else:
            targets.append(str(args.get("path") or "."))
    failed = sum(1 for _, r, _ in calls if r.is_error)
    head = Text(no_wrap=True, overflow="ellipsis")
    head.append("\u25cf ", style=ERROR if failed else OK)
    head.append("explored", style="bold")
    head.append("  " + " \u00b7 ".join(f"{n} \u00d7{k}" for n, k in counts.items()), style=DIM)
    if failed:
        head.append(f" \u00b7 {failed} failed", style=ERROR)
    row = Text(no_wrap=True, overflow="ellipsis")
    row.append("  \u23bf ", style=DIM)
    row.append(", ".join(dict.fromkeys(targets)), style=DIM)
    return Group(head, row)


def approx_tokens(chars: int) -> str:
    """A rough token count for *chars* characters of text (4 to a token): '~600 tokens'."""
    n = max(1, round(chars / 4))
    return f"~{n} token{'s' * (n != 1)}" if n < 1000 else f"~{fmt_tokens(n)} tokens"
