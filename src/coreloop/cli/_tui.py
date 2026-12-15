"""The terminal UI of the ``core`` REPL, built on prompt-toolkit and Rich.

One prompt-toolkit ``Application`` stays up for the whole session: an input editor
between two rules, a slash-command and ``@file`` completion menu, a live area (the
reply as it streams, running tools, queued messages) and a footer status bar. Inline
mode (the default) prints the conversation into the terminal's own scrollback, above
the editor; full-screen mode (``[config.ui.core] fullscreen``) keeps it in a scrollable pane.

The agent runs in its own task, so the editor stays live: Enter while it works
queues the message, Esc interrupts, Ctrl+C clears or interrupts, Ctrl+D quits.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import textwrap
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import httpx
from prompt_toolkit.application import Application, run_in_terminal
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.completion import CompleteEvent, Completion, PathCompleter
from prompt_toolkit.document import Document
from prompt_toolkit.filters import Condition, has_completions
from prompt_toolkit.formatted_text import ANSI, StyleAndTextTuples, to_formatted_text
from prompt_toolkit.history import FileHistory, History, InMemoryHistory
from prompt_toolkit.layout import (
    BufferControl,
    ConditionalContainer,
    Dimension,
    FormattedTextControl,
    HSplit,
    Layout,
    Window,
)
from prompt_toolkit.layout.menus import CompletionsMenu
from prompt_toolkit.layout.processors import BeforeInput
from prompt_toolkit.lexers import SimpleLexer
from prompt_toolkit.styles import Style
from rich.console import Console, Group, RenderableType
from rich.markdown import Markdown
from rich.padding import Padding
from rich.text import Text

from .. import __version__
from ..events import Event, LLMDelta, LLMEnd, RunEnd, RunStart, ToolEnd, ToolStart
from ..permissions import Decision, Permissions, Request
from ..profiles import home_dir
from ..tools.ask import AskUser
from ..types import Message, ToolCall, Usage
from . import _herdr
from ._complete import ReplCompleter, command_hint
from ._files import expand_mentions
from ._keys import EFFORTS, key_bindings
from ._recap import RECAP_PROMPT, is_local, recap_rows
from ._render import (
    approx_tokens,
    args_summary,
    permission_preview,
    render_ansi,
    short_path,
    tool_item,
)
from ._run import Prompt, Subagents, fmt_tokens, watch_subagents
from ._shell import copy_os, run_shell
from ._theme import ACCENT, DIM, ERROR, FAINT, KEY, MARKDOWN, THINK, WARN
from ._theme import STYLE as _STYLE
from ._widgets import Answer, Placeholder, Question, Transcript

if TYPE_CHECKING:
    from ._run import _Repl

STYLE = Style.from_dict(_STYLE)

SPINNER = "\u280b\u2819\u2839\u2838\u283c\u2834\u2826\u2827\u2807\u280f"
RECAP_DELAY = 3.0  # idle seconds after a run before the recap panel is written


class ReplUI:
    """The interactive REPL session in a terminal. ``await ReplUI(repl).run()``."""

    def __init__(self, repl: _Repl, *, fullscreen: bool = False, history: History | None = None):
        self.repl = repl
        self.agent = repl.agent
        self.fullscreen = fullscreen
        self.expanded = False
        self.show_thinking = False
        # Inline: the zero-arg items printed for the latest input, each with its
        # rendering, for _reprint_changed().
        self._live_items: list[tuple[Callable[[], RenderableType], list[str]]] = []
        self.running = False
        self.models: list[str] = []
        self.total = Usage()
        self.pending_context: list[str] = []
        self.queue: list[str] = []
        self._inputs: asyncio.Queue[str | None] = asyncio.Queue()
        self._run_task: asyncio.Task[None] | None = None
        self._run_started = 0.0
        self._ctx_before = 0  # context_used() when the run started
        self._tools: dict[str, tuple[ToolCall, float]] = {}
        # Subagents' running calls: (call, start time, depth), and who is who.
        self._sub_tools: dict[str, tuple[ToolCall, float, int]] = {}
        self.subagents = Subagents()
        self._stream = Message(role="assistant")
        self._stream_started = 0.0
        self._live_cache: tuple[tuple[Any, ...], StyleAndTextTuples] | None = None
        self._notice = ""
        self._notice_until = 0.0
        self._ctrl_c_at = 0.0
        self._question: Question | None = None
        self._ask_lock = asyncio.Lock()  # one card at a time
        self._side_task: asyncio.Task[Any] | None = None  # side_call()'s request
        self._recap_task: asyncio.Task[None] | None = None
        self.recap: list[tuple[str, str]] = []  # the panel above the editor
        self.suggestion = ""  # the next message Tab puts in the empty editor
        self._ticker: asyncio.Task[None] | None = None
        self._last_reply = ""
        self._models_url: str | None = None
        self._models_task: asyncio.Task[None] | None = None

        self.transcript = Transcript(self)
        self.buffer = Buffer(
            multiline=True,
            completer=ReplCompleter(self),
            complete_while_typing=True,
            history=history or self._history(),
            enable_history_search=True,
        )
        self.buffer.on_text_changed += lambda _: self._cancel_recap()
        self.app: Application[None] = Application(
            layout=self._layout(),
            key_bindings=key_bindings(self),
            style=STYLE,
            full_screen=fullscreen,
            mouse_support=fullscreen,
            min_redraw_interval=0.03,
            erase_when_done=True,
        )
        # A lone Esc interrupts quickly; Esc then Enter (a newline) still works when typed fast.
        self.app.ttimeoutlen = 0.05
        self.app.timeoutlen = 0.4

    @staticmethod
    def _history() -> History:
        path = home_dir() / "history"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            return FileHistory(str(path))
        except OSError:
            return InMemoryHistory()

    # -- state shown in the UI ----------------------------------------------------

    @property
    def root(self) -> Path:
        return Path(self.agent.root or os.getcwd()).resolve()

    def effort(self) -> str | None:
        extra = self.agent.llm_extra_body or {}
        value = extra.get("reasoning_effort")
        return str(value) if value is not None else None

    def context_used(self) -> int:
        return next((m.usage.total_tokens for m in reversed(self.agent.messages) if m.usage), 0)

    def command_rows(self) -> list[tuple[str, str, str]]:
        """(name, argument hint, description) for the completion menu."""
        import inspect

        rows = [("/quit", "", "End the session (also /exit, Ctrl+D)")]
        state = self.command_state()
        for name, fn in sorted(self.repl.commands().items()):
            doc = inspect.getdoc(fn) or ""
            first = doc.split("\n", 1)[0]
            meta = f"{state[name]} \u00b7 {first}" if name in state else first
            rows.append((name, command_hint(name, doc), meta))
        return rows

    def command_state(self) -> dict[str, str]:
        """Live values shown in the slash menu next to the commands that change them."""
        agent = self.agent
        state = {
            "/model": agent.model,
            "/root": short_path(self.root),
            "/tools": f"{len(agent.tools)} enabled",
            "/think": self.effort() or "default",
        }
        if self.repl.profile_name:
            state["/profile"] = self.repl.profile_name
        used = self.context_used()
        if used:
            state["/compact"] = f"{fmt_tokens(used)} in context"
        return state

    def arg_completions(self, name: str, arg: str, event: CompleteEvent) -> Iterable[Completion]:
        """Completions for the argument of command *name*."""
        word = arg.lstrip()
        if name == "/model":
            hits = [m for m in self.models if word.lower() in m.lower()]
            for m in hits[:100]:
                meta = "current" if m == self.agent.model else ""
                yield Completion(m, start_position=-len(word), display_meta=meta)
        elif name == "/profile":
            from ..profiles import load_profile, profile_names

            for p in profile_names():
                if p.startswith(word):
                    try:
                        model = str(load_profile(p).get("model", ""))
                    except (KeyError, ValueError):
                        model = ""
                    yield Completion(p, start_position=-len(word), display_meta=model)
        elif name == "/think":
            for e in EFFORTS:
                if e.startswith(word):
                    yield Completion(e, start_position=-len(word))
        elif name == "/config":
            for sub, meta in (
                ("edit", "open the config file in $EDITOR"),
                ("use", "make a profile the default: /config use <profile>"),
                ("show", "a profile's settings: /config show <profile>"),
            ):
                if sub.startswith(word):
                    yield Completion(sub, start_position=-len(word), display_meta=meta)
        elif name == "/resume" and "/" not in word and "\\" not in word:
            from ._run import _saved_sessions

            for p in _saved_sessions():
                if p.stem.lower().startswith(word.lower()):
                    yield Completion(p.stem, start_position=-len(word))
        elif name in ("/root", "/resume"):
            completer = PathCompleter(expanduser=True, only_directories=name == "/root")
            yield from completer.get_completions(Document(word, len(word)), event)

    # -- layout and keys ------------------------------------------------------------

    def _layout(self) -> Layout:
        rule_style = lambda: (
            "class:rule.confirm"
            if self._question
            else "class:rule.running"
            if self.running
            else "class:rule"
        )
        live = ConditionalContainer(
            Window(FormattedTextControl(self._live), wrap_lines=True, dont_extend_height=True),
            filter=Condition(lambda: bool(self._live())),
        )
        editor = Window(
            BufferControl(
                self.buffer,
                input_processors=[
                    BeforeInput([("class:prompt", "\u276f ")]),
                    Placeholder(self._placeholder),
                ],
                lexer=SimpleLexer("class:editor"),
            ),
            height=Dimension(min=1, max=12),
            wrap_lines=True,
            dont_extend_height=True,
            get_line_prefix=lambda lineno, wrap: "" if lineno == 0 and not wrap else "  ",
        )
        body = [
            live,
            Window(char="\u2500", height=1, style=rule_style),
            editor,
            CompletionsMenu(max_height=10, scroll_offset=1, extra_filter=has_completions),
            Window(char="\u2500", height=1, style=rule_style),
            Window(FormattedTextControl(self._footer), height=1, dont_extend_height=True),
        ]
        if self.fullscreen:
            body.insert(0, Window(self.transcript, wrap_lines=False))
        return Layout(HSplit(body), focused_element=editor)

    def _placeholder(self) -> str:
        if (q := self._question) is not None:
            if q.replying:
                back = "goes back to the choices" if q.choices else "cancels"
                return f"Type your reply: Enter sends it, Esc {back}"
            return "Press a key from the question above" + (", or Tab to reply" if q.reply else "")
        if self.running:
            return "Type to queue a message"
        if self.suggestion:
            return (
                textwrap.shorten(self.suggestion, max(20, self._width() - 10), placeholder=" ...")
                + " (tab)"
            )
        return "Message, /command, @file or !shell"

    # -- live area and footer ---------------------------------------------------------

    def _width(self) -> int:
        try:
            return self.app.output.get_size().columns
        except Exception:  # noqa: BLE001 (no terminal: tests, DummyOutput)
            return 80

    def _rows(self) -> int:
        try:
            return self.app.output.get_size().rows
        except Exception:  # noqa: BLE001
            return 24

    def _live(self) -> StyleAndTextTuples:
        out: StyleAndTextTuples = []
        width = self._width()
        max_lines = max(3, self._rows() - 8)
        if self.running:
            out.extend(self._live_stream(width, max_lines))
            now = time.monotonic()
            for call, started in self._tools.values():
                out.append(("class:live.tool", f"  \u25cc {call.function.name}"))
                out.append(("class:live.dim", f"({args_summary(call.function.arguments, 70)})"))
                out.append(("class:live.dim", f"  {now - started:.0f}s\n"))
            for call, started, depth in self._sub_tools.values():
                out.append(("class:live.tool", f"{'  ' * (depth + 1)}\u25cc {call.function.name}"))
                out.append(("class:live.dim", f"({args_summary(call.function.arguments, 60)})"))
                out.append(("class:live.dim", f"  {now - started:.0f}s\n"))
            frame = SPINNER[int(now * 10) % len(SPINNER)]
            out.append(("class:live.spinner", f"{frame} "))
            phase = (
                "running tools" if self._tools else "thinking" if self._is_thinking() else "working"
            )
            out.append(("class:live.dim", f"{phase} \u00b7 {now - self._run_started:.0f}s"))
            if self.agent.turn > 1:
                out.append(("class:live.dim", f" \u00b7 turn {self.agent.turn}"))
            out.append(("class:live.dim", " \u00b7 esc to interrupt\n"))
        for label, value in self.recap:
            style = "class:live.notice" if label == "Question" else "class:live.dim"
            lines = textwrap.wrap(value, max(20, width - 13), max_lines=2, placeholder=" ...")
            for i, line in enumerate(lines):
                out.append(("class:live.tool", f"  {label if i == 0 else '':<8}  "))
                out.append((style, f"{line}\n"))
        for text in self.queue:
            first = text.strip().splitlines()[0] if text.strip() else ""
            out.append(("class:live.queued", f"  \u21b3 queued: {first[: width - 14]}\n"))
        if (q := self._question) is not None:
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
        if self._notice and time.monotonic() < self._notice_until:
            out.append(("class:live.notice", f"  {self._notice}\n"))
        if out and out[-1][1].endswith("\n"):
            style, text = out[-1][:2]
            out[-1] = (style, text[:-1])
        return out

    def _is_thinking(self) -> bool:
        return bool(self._stream.reasoning) and not self._stream.content

    def _live_stream(self, width: int, max_lines: int) -> StyleAndTextTuples:
        msg = self._stream
        key = (msg.content, msg.reasoning, width, max_lines, self.show_thinking)
        if self._live_cache is not None and self._live_cache[0] == key:
            return self._live_cache[1]
        lines: list[str] = []
        if msg.reasoning and (self.show_thinking or not msg.content):
            tail = msg.reasoning.strip().splitlines()[-(max_lines if self.show_thinking else 3) :]
            text = Text("\n".join(tail), style=f"italic {THINK if self.show_thinking else DIM}")
            lines += render_ansi(text, width)
        if msg.content:
            # Render only the tail: a long reply would re-render on every token.
            lines += render_ansi(Markdown(msg.content[-6000:]), width)
        lines = lines[-max_lines:]
        frags: StyleAndTextTuples = []
        for line in lines:
            frags.extend(to_formatted_text(ANSI(line)))
            frags.append(("", "\n"))
        self._live_cache = (key, frags)
        return frags

    def _footer(self) -> StyleAndTextTuples:
        """One line: profile, model, endpoint, thinking effort on the left; context,
        session tokens and root on the right. Narrow terminals drop the least useful."""
        agent = self.agent
        # (priority, side, style, text): the highest priority number goes first.
        segs: list[tuple[int, str, str, str]] = []
        if self.repl.profile_name:
            segs.append((3, "l", "class:footer.key", self.repl.profile_name))
        segs.append((0, "l", "class:footer.model", agent.model))
        if "://" in agent.base_url:
            segs.append((4, "l", "class:footer", httpx.URL(agent.base_url).netloc.decode()))
        if effort := self.effort():
            segs.append((2, "l", "class:footer.think", f"think:{effort}"))
        used = self.context_used()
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
        if self.total.total_tokens:
            t = self.total
            text = f"\u2191{fmt_tokens(t.prompt_tokens)} \u2193{fmt_tokens(t.completion_tokens)}"
            segs.append((5, "r", "class:footer", text))
        if self.repl.session_path is not None:
            segs.append((7, "r", "class:footer", self.repl.session_path.stem))
        elif not self.repl.autosave:
            segs.append((7, "r", "class:footer", "not saved"))
        segs.append((6, "r", "class:footer", short_path(self.root)))

        def size(items: list[tuple[int, str, str, str]]) -> int:
            return sum(len(t) for *_, t in items) + 3 * max(0, len(items) - 2) + 1

        width = self._width() - 1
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

    def notice(self, text: str, seconds: float = 3.0) -> None:
        """Show *text* above the editor for *seconds*."""
        self._notice, self._notice_until = text, time.monotonic() + seconds
        self.app.invalidate()
        loop = asyncio.get_event_loop()
        loop.call_later(seconds + 0.05, self.app.invalidate)

    # -- output -----------------------------------------------------------------------

    def print(self, item: RenderableType | Callable[[], RenderableType]) -> None:
        """Add *item* (a renderable, or a function returning one so it can re-render
        when Ctrl+O/Ctrl+T change) to the conversation."""
        make = cast("Callable[[], RenderableType]", item) if callable(item) else lambda: item
        if self.fullscreen:
            self.transcript.add(make)
            self.app.invalidate()
            return
        renderable = make()
        if callable(item):
            self._live_items.append((make, render_ansi(renderable, self._width())))
        if not self.app.is_running:
            Console(highlight=False, theme=MARKDOWN).print(renderable)
            return
        run_in_terminal(lambda: Console(highlight=False, theme=MARKDOWN).print(renderable))

    def _reprint_changed(self) -> None:
        """Inline, printed output stays as it was: print the latest input's
        re-renderable items again (cut tool or ``!`` output, thinking) when Ctrl+O/Ctrl+T
        change how they render."""
        if self.fullscreen:
            return
        items, self._live_items = self._live_items, []
        for make, before in items:
            if render_ansi(make(), self._width()) != before:
                self.print(make)  # appends its new rendering
            else:
                self._live_items.append((make, before))

    def write_raw(self, data: str) -> None:
        """Send escape sequences straight to the terminal (OSC 52 clipboard)."""
        out = self.app.output
        out.write_raw(data)
        out.flush()

    async def suspend(self, fn: Callable[[], Any]) -> Any:
        """Run *fn* with the terminal released (an external editor)."""
        if not self.app.is_running:
            return fn()
        return await run_in_terminal(fn)

    async def ask(
        self,
        question: str,
        choices: Iterable[tuple[str, str]] = (("y", "yes"), ("n", "no")),
        *,
        reply: bool = False,
    ) -> Answer | None:
        """Show *question* in a card above the editor and wait for the answer.

        *choices* are (key, label) pairs; pressing a key answers ``Answer(key)``. With
        *reply*, Tab lets the user type a reply instead, sent with Enter as
        ``Answer("reply", text)`` (Esc goes back to the choices). Esc and Ctrl+C give
        None. Enter never answers, so a key pressed just as the card appears does
        nothing. Questions asked at the same time are shown one after another.
        """
        async with self._ask_lock:
            q = Question(
                question, tuple(choices), reply, asyncio.get_running_loop().create_future()
            )
            if not q.choices and reply:  # nothing to pick: type the answer at once
                q.replying, q.saved = True, self.buffer.text
                self.buffer.reset()
            self._question = q
            _herdr.report("blocked")
            self.app.invalidate()
            try:
                return await q.future
            finally:
                if q.replying:
                    self.buffer.reset(Document(q.saved))
                self._question = None
                _herdr.report("working" if self.running else "idle")
                self.app.invalidate()

    async def ask_permission(self, request: Request) -> Decision:
        """The ``Permissions`` asker: show what the call would do, then ask in a card."""
        self.print(permission_preview(request))
        target = f" {short_path(request.path)}" if request.path else ""
        by = f" (for {name})" if (name := self.subagents.owner(request.call)) else ""
        choices = [("y", "yes"), ("a", "always, this session"), ("n", "no")]
        answer = await self.ask(f"Allow {request.tool}{target}{by}?", choices, reply=True)
        if answer is None:
            return Decision(False)
        if answer.key == "reply":
            return Decision(False, reason=answer.text)
        return Decision(answer.key in ("y", "a"), always=answer.key == "a")

    async def ask_user(self, question: str, options: list[str]) -> str | None:
        """The ``ask_user`` tool's asker: the options get the keys 1 to 9, and Tab (or,
        without options, the editor at once) takes a typed answer."""
        choices = list(zip("123456789", options, strict=False))
        answer = await self.ask(question, choices, reply=True)
        text = None
        if answer is not None:
            text = answer.text if answer.key == "reply" else dict(choices)[answer.key]
        # The card goes away: keep the question and its answer in the transcript.
        record = Text(f"? {question}\n", style=WARN)
        record.append(f"  {text}" if text is not None else "  (no answer)", style=DIM)
        self.print(record)
        return text

    def _attach_askers(self) -> None:
        """Make this UI the asker of the agent's ``ask_user`` tool (also one a
        /profile or skill added since)."""
        tool = AskUser.of(self.agent)
        if tool is not None and tool.asker is None:
            tool.asker = self.ask_user

    async def confirm(self, question: str) -> bool:
        """Ask a yes/no question (``ask``); only y approves."""
        return await self.ask(question) == Answer("y")

    def _answer(self, value: Answer | None) -> None:
        q = self._question
        if q is not None and not q.future.done():
            q.future.set_result(value)

    def set_effort(self, effort: str) -> None:
        extra = dict(self.agent.llm_extra_body or {})
        extra["reasoning_effort"] = effort
        self.agent.llm_extra_body = extra
        self.app.invalidate()

    # -- input ------------------------------------------------------------------------

    def submit(self) -> None:
        text = self.buffer.text
        if not text.strip():
            return
        self.buffer.append_to_history()
        self.buffer.reset()
        if self.running:
            self.queue.append(text)
            self.app.invalidate()
            return
        self._inputs.put_nowait(text)

    def quit(self) -> None:
        if self.running:
            self.interrupt()
        self.queue.clear()
        self._inputs.put_nowait(None)

    def interrupt(self) -> None:
        """Stop the running agent now (abandoning running tools), or a side_call()."""
        if self._side_task is not None:
            self._side_task.cancel()
            self.notice("Interrupted", 2.0)
        elif self.running:
            self.agent.abort()
            self.notice("Interrupted", 2.0)

    async def next_input(self) -> str | None:
        if self.queue:
            return self.queue.pop(0)
        return await self._inputs.get()

    # -- the session --------------------------------------------------------------------

    def banner(self) -> RenderableType:
        text = Text()
        text.append("coreloop ", style=f"bold {ACCENT}")
        text.append(__version__, style=DIM)
        text.append("  \u00b7  ", style=DIM)
        text.append("/help", style=KEY)
        text.append(" commands  ", style=DIM)
        text.append("/hotkeys", style=KEY)
        text.append(" keys  ", style=DIM)
        text.append("esc", style=KEY)
        text.append(" interrupt  ", style=DIM)
        text.append("ctrl+d", style=KEY)
        text.append(" quit", style=DIM)
        header = self.repl.header
        return Group(text, header) if header else text

    async def run(self) -> None:
        """Run the session until the user quits."""
        self.print(self.banner())
        restore = self._capture_logs()
        app_task = asyncio.create_task(self.app.run_async())
        self._ticker = asyncio.create_task(self._tick())
        _herdr.report("idle")
        self.recap_resumed()  # core --resume
        perms = Permissions.of(self.agent)
        if perms is not None and perms.asker is None:
            perms.asker = self.ask_permission
        unwatch = watch_subagents(self.agent, self._on_subagent)
        try:
            while True:
                self._attach_askers()
                await self.repl.discover()
                if self._models_url != self.agent.base_url:  # first time, or /profile
                    self._models_url = self.agent.base_url
                    self._models_task = asyncio.create_task(self.refresh_models())
                self.app.invalidate()
                inp = asyncio.ensure_future(self.next_input())
                done, _ = await asyncio.wait({inp, app_task}, return_when=asyncio.FIRST_COMPLETED)
                if app_task in done:
                    inp.cancel()
                    app_task.result()  # surface an error in the UI itself
                    break
                text = inp.result()
                if text is None:
                    break
                await self.handle(text)
        finally:
            self._ticker.cancel()
            self._cancel_recap()
            if self.app.is_running:
                self.app.exit()
            await asyncio.gather(app_task, return_exceptions=True)
            unwatch()
            if perms is not None and perms.asker == self.ask_permission:
                perms.asker = None
            if (tool := AskUser.of(self.agent)) is not None and tool.asker == self.ask_user:
                tool.asker = None
            restore()
            _herdr.release()

    def _capture_logs(self) -> Callable[[], None]:
        """Show coreloop warnings (retries, MCP errors) and Python warnings in the
        transcript: written to stderr they would tear through the editor. ``-l LEVEL``
        lowers the level shown. Returns a function that undoes it."""
        ui = self

        class _Handler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                try:
                    ui.print(
                        Text(f"  {record.levelname.lower()}: {record.getMessage()}", style=WARN)
                    )
                except Exception:  # noqa: BLE001 (logging must never break the UI)
                    self.handleError(record)

        logger = logging.getLogger("coreloop")
        handler = _Handler(min(logger.getEffectiveLevel(), logging.WARNING))
        logger.addHandler(handler)
        propagate, logger.propagate = logger.propagate, False
        # Python warnings go to the "py.warnings" logger, and from there here too.
        logging.captureWarnings(True)
        py_warnings = logging.getLogger("py.warnings")
        py_warnings.addHandler(handler)
        py_propagate, py_warnings.propagate = py_warnings.propagate, False

        def restore() -> None:
            logger.removeHandler(handler)
            logger.propagate = propagate
            py_warnings.removeHandler(handler)
            py_warnings.propagate = py_propagate
            logging.captureWarnings(False)

        return restore

    async def handle(self, text: str) -> None:
        """One submitted input: a /command, a !shell command, or a prompt."""
        self._live_items.clear()
        self.clear_recap()
        stripped = text.strip()
        if stripped.startswith("!"):
            await self.shell(stripped)
            return
        self.echo_user(text)
        result = await self.repl.command(text, self.print)
        if result == "quit":
            self.quit()
            return
        if isinstance(result, Prompt):
            await self.prompt(str(result))
            return
        if result is not None:
            if self.repl.resumed:
                self.repl.resumed = False
                self.recap_resumed()
            self.app.invalidate()
            return
        await self.prompt(text)

    def echo_user(self, text: str) -> None:
        body = Text()
        lines = text.rstrip().splitlines() or [""]
        for i, line in enumerate(lines):
            body.append("\u276f " if i == 0 else "  ", style=f"bold {ACCENT}")
            body.append(line + ("\n" if i < len(lines) - 1 else ""), style="bold")
        self.print(Group(Text(""), body))

    async def prompt(self, text: str, *, history: list[Message] | None = None) -> None:
        """Send *text* (with @file attachments and pending !shell output) to the agent."""
        content, notes = expand_mentions(text, self.root)
        for note in notes:
            self.print(Text(f"  \u21b3 {note}", style=WARN if note.startswith("not ") else DIM))
        if self.pending_context:
            content = "\n\n".join([*self.pending_context, content])
            self.pending_context.clear()
        from ._run import answered

        base = self.agent.messages if history is None else history
        messages = [*answered(base), Message(role="user", content=content)]
        await self.run_agent(messages)

    async def run_agent(self, messages: list[Message]) -> None:
        self.running = True
        self._run_started = self._stream_started = time.monotonic()
        self._ctx_before = self.context_used()
        self._stream = Message(role="assistant")
        self._tools.clear()
        _herdr.report("working")
        self._run_task = asyncio.create_task(self._consume(messages))
        try:
            await asyncio.wait({self._run_task})
            exc = None if self._run_task.cancelled() else self._run_task.exception()
            if exc is not None:
                self.report_error(exc)
        finally:
            self.running = False
            self._tools.clear()
            self._sub_tools.clear()
            self._stream = Message(role="assistant")
            self._run_task = None
            self.repl.save_turn(self.print)
            _herdr.report("idle")
            self.app.invalidate()
        if exc is None and self._wants_recap():
            self._recap_task = asyncio.create_task(self._auto_recap())

    async def side_call(self, messages: list[Message]) -> Message | None:
        """One reply from the session's model that does not enter the history, or None
        when Esc stopped it. The request has the agent's own tools and extra body, so
        the server can reuse the prompt it has cached for the conversation."""
        self.running = True
        self._run_started = time.monotonic()
        self._side_task = asyncio.ensure_future(self._side_request(messages))
        try:
            return await self._side_task
        except asyncio.CancelledError:
            if (task := asyncio.current_task()) is not None and task.cancelling():
                raise  # the session itself is ending
            return None
        finally:
            self.running = False
            self._side_task = None

    async def _side_request(self, messages: list[Message], retries: int = 2) -> Message:
        from ..complete import complete

        agent = self.agent
        return await complete(
            messages,
            model=agent.model,
            base_url=agent.base_url,
            api_key=agent.api_key,
            timeout=agent.llm_timeout,
            llm_extra_body=agent.llm_extra_body,
            cache_dir=None,
            retries=retries,
            tools=list(agent.tools.values()),
        )

    # -- the recap panel ----------------------------------------------------------------

    def _recap_allowed(self) -> bool:
        """Whether the panel may be written: ``auto_recap`` is on, the endpoint is local,
        and no message is queued."""
        from ..profiles import get_config

        if self.queue or not get_config("ui.core.auto_recap", self.repl.profile, True):
            return False
        return is_local(self.agent.base_url)

    def _wants_recap(self) -> bool:
        """Whether the run that just ended gets a recap: it finished and used tools."""
        end = self.agent.last_run
        if end is None or end.reason != "done" or not self._recap_allowed():
            return False
        for m in reversed(self.agent.messages):
            if m.role == "user":
                break
            if m.tool_calls:
                return True
        return False

    async def _auto_recap(self) -> None:
        """Once the user has been idle for a moment, have the model write the panel.
        Typing cancels it (``_cancel_recap``)."""
        await asyncio.sleep(RECAP_DELAY)
        if self.buffer.text:
            return
        history = self.agent.messages
        ask = Message(role="user", content=RECAP_PROMPT)
        try:
            reply = await self._side_request([*history, ask], retries=0)
        except Exception as exc:  # noqa: BLE001 (nobody asked for it: no error on screen)
            logging.getLogger("coreloop").debug("No recap: %s", exc)
            return
        rows = recap_rows(reply.content or "", history)
        if "Goal" not in dict(rows):  # no task yet ("what time is it?"): nothing to recap
            return
        self.suggestion = dict(rows).get("Next", "")
        self.recap = [r for r in rows if r[0] in ("Goal", "Done", "Question", "Edited")]
        self.app.invalidate()

    def recap_resumed(self) -> None:
        """Start the panel for a conversation just resumed, the moment its context is
        least obvious."""
        if any(m.role == "user" for m in self.agent.messages) and self._recap_allowed():
            self._recap_task = asyncio.create_task(self._auto_recap())

    def _cancel_recap(self) -> None:
        if self._recap_task is not None:
            self._recap_task.cancel()
            self._recap_task = None

    def clear_recap(self) -> None:
        self._cancel_recap()
        self.recap, self.suggestion = [], ""
        self.app.invalidate()

    async def _consume(self, messages: list[Message]) -> None:
        agent = self.agent
        async for ev in agent.events(messages):
            if isinstance(ev, LLMDelta):
                self._stream = ev.message
                self.app.invalidate()
            elif isinstance(ev, LLMEnd):
                self._commit_reply(ev.message)
            elif isinstance(ev, ToolStart):
                self._tools[ev.call.id] = (ev.call, time.monotonic())
                self.subagents.note(ev.call)
                self.app.invalidate()
            elif isinstance(ev, ToolEnd):
                _, started = self._tools.pop(ev.call.id, (ev.call, time.monotonic()))
                self._commit_tool(ev.call, ev.result, time.monotonic() - started)
            elif isinstance(ev, RunEnd):
                self._commit_end(ev)

    def _commit_reply(self, msg: Message) -> None:
        thought = time.monotonic() - (self._stream_started or self._run_started)
        self._stream = Message(role="assistant")
        self._stream_started = time.monotonic()
        if msg.reasoning and not msg.meta.get("content_from_reasoning"):
            reasoning = msg.reasoning.strip()

            def thinking() -> RenderableType:
                if self.show_thinking:
                    return Text(reasoning, style=f"italic {THINK}")
                n = len(reasoning)
                return Text(
                    f"\u2234 thought for {thought:.0f}s ({n} chars, ctrl+t to show)", style=DIM
                )

            self.print(thinking)
        if msg.content and msg.content.strip():
            self._last_reply = msg.content
            self.print(Markdown(msg.content))

    def _on_subagent(self, ev: Event) -> None:
        """A subagent's event (through the trace sink): its task, then its tool calls,
        indented by depth under the call that started it."""
        self.subagents.track(ev)
        pad = 2 * ev.depth
        if isinstance(ev, RunStart):
            head = Text(no_wrap=True, overflow="ellipsis")
            head.append(" " * (pad - 2) + "\u25b8 ", style=ACCENT)
            head.append(self.subagents.name(ev), style="bold")
            head.append(f" {self.subagents.task(ev)}", style=DIM)
            self.print(Group(head))  # Console.print wraps a bare Text despite no_wrap
        elif isinstance(ev, ToolStart):
            self._sub_tools[ev.call.id] = (ev.call, time.monotonic(), ev.depth)
            self.app.invalidate()
        elif isinstance(ev, ToolEnd):
            call, started, _ = self._sub_tools.pop(ev.call.id, (ev.call, time.monotonic(), 0))
            result, seconds = ev.result, time.monotonic() - started
            preview = self.repl.preview_chars

            def item() -> RenderableType:
                shown = tool_item(
                    call, result, expanded=self.expanded, preview_chars=preview, seconds=seconds
                )
                return Padding(shown, (0, 0, 0, pad))

            self.print(item)
        elif isinstance(ev, RunEnd) and ev.reason != "done":
            note = f"{self.subagents.name(ev)} ended: {ev.reason}"
            self.print(Text(" " * pad + note, style=WARN))

    def _commit_tool(self, call: ToolCall, result: Message, seconds: float) -> None:
        preview = self.repl.preview_chars
        self.print(
            lambda: tool_item(
                call, result, expanded=self.expanded, preview_chars=preview, seconds=seconds
            )
        )
        chars, window = len(result.content or ""), self.agent.served_context_window
        if window and chars / 4 >= window / 10:
            share = f"{100 * chars / 4 / window:.0f}% of the context window"
            self.print(Text(f"  \u21b3 large result: {approx_tokens(chars)}, {share}", style=WARN))

    def _commit_end(self, end: RunEnd) -> None:
        from ._run import end_note

        self.total.prompt_tokens += end.usage.prompt_tokens
        self.total.completion_tokens += end.usage.completion_tokens
        self.total.total_tokens += end.usage.total_tokens
        if end.reason == "aborted":
            if partial := (self._stream.content or "").strip():
                self.print(Text(partial, style=DIM))  # what had streamed before Esc
            self.print(Text("  \u23f9 interrupted", style=DIM))
            return
        if note := end_note(self.agent):
            self.print(Text(f"  {note}", style=WARN))
        seconds = time.monotonic() - self._run_started
        parts = [f"{seconds:.1f}s"]
        if end.turn > 1:
            parts.append(f"{end.turn} turns")
        if end.usage.completion_tokens:
            parts.append(f"\u2193{fmt_tokens(end.usage.completion_tokens)}")
            if seconds > 0:
                parts.append(f"{end.usage.completion_tokens / seconds:.0f} tok/s")
        if (added := self.context_used() - self._ctx_before) > 0:
            parts.append(f"+{fmt_tokens(added)} ctx")
        self.print(Text("  " + " \u00b7 ".join(parts), style=FAINT))

    def report_error(self, exc: BaseException) -> None:
        from ._run import timeout_message

        if isinstance(exc, httpx.HTTPStatusError):
            body = exc.response.text[:300].strip()
            msg = f"Error: HTTP {exc.response.status_code} from {exc.request.url}"
            msg += f"\n  {body}" if body else ""
        elif isinstance(exc, (httpx.TimeoutException, TimeoutError)):
            msg = timeout_message(exc, self.agent)  # type: ignore[arg-type]
        elif isinstance(exc, httpx.RequestError):
            msg = f"Error: request failed: {exc}"
        else:
            msg = f"Error: {type(exc).__name__}: {exc}"
        self.print(Text(msg, style=ERROR))

    async def _tick(self) -> None:
        """Redraw for the spinner and clocks while the agent works."""
        while True:
            await asyncio.sleep(0.1)
            if self.running or self._notice_until > time.monotonic():
                self.app.invalidate()

    async def refresh_models(self) -> None:
        """Fetch the endpoint's model list for /model completion."""
        lister = getattr(self.agent, "list_models", None)
        if lister is not None:
            self.models = await lister()

    # -- !shell -------------------------------------------------------------------------

    async def shell(self, text: str) -> None:
        """``!cmd``: run in the root, show the output, and give it to the model with the
        next message; ``!!cmd`` only shows it."""
        private = text.startswith("!!")
        cmd = text[2:].strip() if private else text[1:].strip()
        if not cmd:
            return
        head = Text()
        head.append("$ ", style=f"bold {KEY}")
        head.append(cmd, style="bold")
        self.print(Group(Text(""), head))
        code, output = await asyncio.to_thread(run_shell, cmd, self.root)
        lines = output.rstrip().splitlines()

        def body() -> RenderableType:
            shown = lines if self.expanded else lines[:20]
            text = Text("\n".join(shown), style=DIM if code == 0 else "")
            if len(lines) > len(shown):
                more = len(lines) - len(shown)
                text.append(f"\n\u2026 {more} more lines (ctrl+o to expand)", style=DIM)
            if code:
                text.append(f"\n(exit {code})", style=f"bold {ERROR}")
            return text

        if lines or code:
            self.print(body)
        if not private:
            self.pending_context.append(
                f"I ran `{cmd}` (exit {code}):\n```\n{output.rstrip()[:20000]}\n```"
            )
            self.print(Text("  \u21b3 output goes to the model with your next message", style=DIM))

    # -- clipboard ------------------------------------------------------------------------

    def copy(self, text: str) -> None:
        """Copy *text* to the clipboard: OSC 52 (works over ssh), plus the OS tool."""
        self.write_raw(f"\x1b]52;c;{base64.b64encode(text.encode()).decode()}\x07")
        copy_os(text)
