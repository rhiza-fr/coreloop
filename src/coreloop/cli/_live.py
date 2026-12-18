"""The live area above the editor (what runs, the recap, queued messages, the
question card) and the footer below it, drawn from the ``ReplUI``'s state."""

from __future__ import annotations

import textwrap
import time
from typing import TYPE_CHECKING

import httpx
from prompt_toolkit.formatted_text import ANSI, StyleAndTextTuples, to_formatted_text
from rich.markdown import Markdown
from rich.text import Text

from ._render import args_summary, render_ansi, short_path
from ._run import fmt_tokens
from ._theme import DIM, THINK

if TYPE_CHECKING:
    from ..types import ToolCall
    from ._tui import ReplUI, SubRun

SPINNER = "\u280b\u2819\u2839\u2838\u283c\u2834\u2826\u2827\u2807\u280f"


def live_area(ui: ReplUI) -> StyleAndTextTuples:
    """What runs (the streaming reply, tools, spinner), the recap, queued messages, the
    question card and notices, above the editor."""
    out: StyleAndTextTuples = []
    width = ui._width()
    max_lines = max(3, ui._rows() - 8)
    if ui.running:
        out.extend(_live_stream(ui, width, max_lines))
        now = time.monotonic()
        summary = ui.repl.subagent_view != "calls"
        runs = list(ui._sub_runs.values()) if summary else []
        tops = {run.top for run in runs}
        for call, started in ui._tools.values():
            if call.id not in tops:  # a subagent's call is its row below
                out += _running_tool("  ", call, now - started, width, 70)
        if not summary:
            for call, started, depth in ui._sub_tools.values():
                out += _running_tool("  " * (depth + 1), call, now - started, width, 60)
        for run in runs:
            out += _subagent_row(run, now, width)
        frame = SPINNER[int(now * 10) % len(SPINNER)]
        out.append(("class:live.spinner", f"{frame} "))
        phase = "running tools" if ui._tools else "thinking" if _is_thinking(ui) else "working"
        out.append(("class:live.dim", f"{phase} \u00b7 {now - ui._run_started:.0f}s"))
        if ui.agent.turn > 1:
            out.append(("class:live.dim", f" \u00b7 turn {ui.agent.turn}"))
        out.append(("class:live.dim", " \u00b7 esc to interrupt\n"))
    for label, value in ui.recap.rows:
        style = "class:live.notice" if label == "Question" else "class:live.dim"
        lines = textwrap.wrap(value, max(20, width - 13), max_lines=2, placeholder=" ...")
        for i, line in enumerate(lines):
            out.append(("class:live.tool", f"  {label if i == 0 else '':<8}  "))
            out.append((style, f"{line}\n"))
    for text in ui.queue:
        first = text.strip().splitlines()[0] if text.strip() else ""
        out.append(("class:live.queued", f"  \u21b3 queued: {first[: width - 14]}\n"))
    if (q := ui._question) is not None:
        out.append(("class:live.confirm", f"? {q.text}\n  "))
        # Long labels (the model's options) get a line each.
        apart = sum(len(label) + 4 for _, label in q.choices) > width - 30
        for key, label in q.choices:
            out += [("class:live.key", key), ("class:live.dim", f" {label}   ")]
            if apart:
                out.append(("class:live.dim", "\n  "))
        if q.reply:
            out += [("class:live.key", "tab"), ("class:live.dim", " reply   ")]
        out += [("class:live.key", "esc"), ("class:live.dim", " cancel\n")]
    if ui._notice and time.monotonic() < ui._notice_until:
        out.append(("class:live.notice", f"  {ui._notice}\n"))
    if out and out[-1][1].endswith("\n"):
        style, text = out[-1][:2]
        out[-1] = (style, text[:-1])
    return out


def _running_tool(
    indent: str, call: ToolCall, seconds: float, width: int, most: int
) -> StyleAndTextTuples:
    """One line for a running call: arguments cut to *most* characters, and shorter
    if needed so the line fits *width*."""
    head, tail = f"{indent}\u25cc {call.function.name}", f"  {seconds:.0f}s\n"
    room = max(10, min(most, width - len(head) - len(tail) - 1))
    return [
        ("class:live.tool", head),
        ("class:live.dim", f"({args_summary(call.function.arguments, room)})"),
        ("class:live.dim", tail),
    ]


def _subagent_row(run: SubRun, now: float, width: int) -> StyleAndTextTuples:
    """A subagent's row: name, calls, time and latest call while it runs; "done" with
    its time stopped once it has ended. Counts are padded so the row keeps its shape."""
    done = run.ended is not None
    head = f"{'  ' * run.depth}{'\u25cf' if done else '\u25cc'} {run.name}"
    calls = f"{run.calls:>3} call{' ' if run.calls == 1 else 's'}"
    seconds = (run.ended or now) - run.started
    info = f"{' \u00b7 done' if done else ''} \u00b7 {calls} \u00b7 {seconds:>3.0f}s"
    out: StyleAndTextTuples = [("class:live.tool", head), ("class:live.dim", info)]
    if run.last is not None and not done:
        name = run.last.function.name
        room = max(10, width - len(head) - len(info) - len(name) - 6)
        args = args_summary(run.last.function.arguments, min(60, room))
        out.append(("class:live.dim", f" \u00b7 {name}({args})"))
    out.append(("", "\n"))
    return out


def _is_thinking(ui: ReplUI) -> bool:
    return bool(ui._stream.reasoning) and not ui._stream.content


def _live_stream(ui: ReplUI, width: int, max_lines: int) -> StyleAndTextTuples:
    msg = ui._stream
    key = (msg.content, msg.reasoning, width, max_lines, ui.show_thinking)
    if ui._live_cache is not None and ui._live_cache[0] == key:
        return ui._live_cache[1]
    lines: list[str] = []
    if msg.reasoning and (ui.show_thinking or not msg.content):
        tail = msg.reasoning.strip().splitlines()[-(max_lines if ui.show_thinking else 3) :]
        text = Text("\n".join(tail), style=f"italic {THINK if ui.show_thinking else DIM}")
        lines += render_ansi(text, width)
    if msg.content:
        # Render only the tail: a long reply would re-render on every token.
        lines += render_ansi(Markdown(msg.content[-6000:]), width)
    lines = lines[-max_lines:]
    frags: StyleAndTextTuples = []
    for line in lines:
        frags.extend(to_formatted_text(ANSI(line)))
        frags.append(("", "\n"))
    ui._live_cache = (key, frags)
    return frags


def footer(ui: ReplUI) -> StyleAndTextTuples:
    """One line: profile, model, endpoint, thinking effort on the left; context,
    session tokens and root on the right. Narrow terminals drop the least useful."""
    agent = ui.agent
    # (priority, side, style, text): the highest priority number goes first.
    segs: list[tuple[int, str, str, str]] = []
    if ui.repl.profile_name:
        segs.append((3, "l", "class:footer.key", ui.repl.profile_name))
    segs.append((0, "l", "class:footer.model", agent.model))
    if "://" in agent.base_url:
        segs.append((4, "l", "class:footer", httpx.URL(agent.base_url).netloc.decode()))
    if effort := ui.effort():
        segs.append((2, "l", "class:footer.think", f"think:{effort}"))
    used = ui.context_used()
    window = agent.served_context_window
    if window:
        pct = 100 * used / window
        text = f"ctx {pct:.0f}% of {fmt_tokens(window)}"
        if pct >= 80:
            segs.append((1, "r", "class:footer.warn", text + " \u00b7 /compact"))
        else:
            segs.append((1, "r", "class:footer", text))
    elif used:
        segs.append((1, "r", "class:footer", f"ctx {fmt_tokens(used)}"))
    if ui.total.total_tokens:
        t = ui.total
        text = f"\u2191{fmt_tokens(t.prompt_tokens)} \u2193{fmt_tokens(t.completion_tokens)}"
        segs.append((5, "r", "class:footer", text))
    if ui.repl.session_path is not None:
        segs.append((7, "r", "class:footer", ui.repl.session_path.stem))
    elif not ui.repl.autosave:
        segs.append((7, "r", "class:footer", "not saved"))
    segs.append((6, "r", "class:footer", short_path(ui.root)))

    def size(items: list[tuple[int, str, str, str]]) -> int:
        return sum(len(t) for *_, t in items) + 3 * max(0, len(items) - 2) + 1

    width = ui._width() - 1
    while size(segs) > width and len(segs) > 1:
        segs.remove(max(segs, key=lambda s: s[0]))
    sep = ("class:footer.sep", " \u00b7 ")

    def join(side: str) -> StyleAndTextTuples:
        out: StyleAndTextTuples = []
        for _, where, style, text in segs:
            if where == side:
                out += [sep, (style, text)] if out else [(style, text)]
        return out

    left, right = join("l"), join("r")
    used_w = sum(len(t) for _, t, *_ in left + right)
    if used_w > width:  # only the model is left, and it is too long
        return [("class:footer.model", agent.model[: max(1, width)])]
    return [*left, ("", " " * max(1, width - used_w)), *right]
