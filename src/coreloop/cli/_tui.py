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
import re
import textwrap
import time
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import httpx
from prompt_toolkit.application import Application, run_in_terminal
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.completion import CompleteEvent, Completion, PathCompleter
from prompt_toolkit.document import Document
from prompt_toolkit.filters import Condition, has_completions
from prompt_toolkit.formatted_text import StyleAndTextTuples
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
from ..events import Compacted, Event, LLMDelta, LLMEnd, RunEnd, RunStart, ToolEnd, ToolStart
from ..permissions import Decision, Permissions, Request
from ..profiles import home_dir
from ..tools.ask import AskUser
from ..types import Message, ToolCall, Usage
from . import _herdr
from ._complete import ReplCompleter, command_hint
from ._files import expand_mentions
from ._keys import EFFORTS, key_bindings
from ._live import footer, live_area
from ._recap_panel import RecapPanel
from ._render import (
    EXPLORE_TOOLS,
    explored_item,
    permission_preview,
    render_ansi,
    short_path,
    tool_item,
)
from ._run import Prompt, Subagents, compacted_line, fmt_tokens, watch_subagents
from ._shell import copy_os, run_shell
from ._theme import ACCENT, DIM, ERROR, FAINT, KEY, MARKDOWN, THINK, WARN
from ._theme import STYLE as _STYLE
from ._widgets import Answer, Placeholder, Question, Transcript

if TYPE_CHECKING:
    from ._run import _Repl

STYLE = Style.from_dict(_STYLE)


@dataclass
class SubRun:
    """A running subagent, for its row in the live area."""

    name: str
    depth: int
    started: float
    top: str = ""  # the top-level call that started it
    calls: int = 0
    last: ToolCall | None = None
    ended: float | None = None  # its row stays, stopped, until the call's result is shown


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
        self._sub_shown = ""  # the run id of the subagent whose lines were printed last
        # Summary view: running subagents by run id, and per top-level call the finished
        # calls of its subagents (shown with Ctrl+O) and a stats line.
        self._sub_runs: dict[str, SubRun] = {}
        self._sub_top: dict[str, str] = {}  # a subagent's run or call id -> top-level call id
        self._sub_log: dict[str, list[tuple[ToolCall, Message, float, int]]] = {}
        self._sub_stats: dict[str, str] = {}
        # A run of read/grep/ls calls, printed as one line when anything else is printed.
        self._explored: list[tuple[ToolCall, Message, float]] = []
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
        self.recap = RecapPanel(self)  # the panel above the editor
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
        self.buffer.on_text_changed += lambda _: self.recap.cancel()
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
        if fullscreen:
            self.app.after_render += self._capture_drag
        self.app.ttimeoutlen = 0.05
        self.app.timeoutlen = 0.4

    def _capture_drag(self, _app: object) -> None:
        """While a selection is dragged, send every mouse event to the transcript, so a
        release over the editor still ends it. The pane is the top-left of the screen,
        so screen positions are its positions."""
        if self.transcript.dragging:
            size = self.app.output.get_size()
            self.app.renderer.mouse_handlers.set_mouse_handler_for_range(
                0, size.columns, 0, size.rows, self.transcript.mouse_handler
            )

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
        elif name == "/tools":
            yield from self._tool_completions(word)
        elif name == "/resume" and "/" not in word and "\\" not in word:
            from ._run import _saved_sessions

            for p in _saved_sessions():
                if p.stem.lower().startswith(word.lower()):
                    yield Completion(p.stem, start_position=-len(word))
        elif name in ("/root", "/resume"):
            completer = PathCompleter(expanduser=True, only_directories=name == "/root")
            yield from completer.get_completions(Document(word, len(word)), event)

    def _tool_completions(self, word: str) -> Iterable[Completion]:
        """``/tools add|remove``, then the names each can take, after a comma or space."""
        from ._run import addable_tools

        sub, space, rest = word.partition(" ")
        if not space:
            for s, meta in (("add", "enable tools"), ("remove", "disable tools")):
                if s.startswith(sub):
                    yield Completion(s, start_position=-len(word), display_meta=meta)
            return
        last = re.split(r"[,\s]+", rest)[-1]
        if sub == "add":
            names = addable_tools(self.agent, self.repl.profile)
        elif sub == "remove":
            names = list(self.agent.tools)
        else:
            return
        for n in names:
            if n.startswith(last):
                yield Completion(n, start_position=-len(last))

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
            Window(
                FormattedTextControl(lambda: live_area(self)),
                wrap_lines=True,
                dont_extend_height=True,
            ),
            filter=Condition(lambda: bool(live_area(self))),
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
            Window(FormattedTextControl(lambda: footer(self)), height=1, dont_extend_height=True),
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
        if self.recap.suggestion:
            return (
                textwrap.shorten(
                    self.recap.suggestion, max(20, self._width() - 10), placeholder=" ..."
                )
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
        if self._explored:  # a run of read/grep/ls calls ends here: fold it into one line
            self._flush_explored()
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
        question = f"Allow {request.tool}{target}{by}?"
        answer = await self.ask(question, choices, reply=True)
        # The card goes away: keep the question and its answer under the preview.
        said = dict(choices).get(answer.key, f"no: {answer.text}") if answer else "cancelled"
        record = Text(f"? {question} ", style=WARN)
        record.append(said, style=DIM)
        self.print(record)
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
        """Make this UI the asker of the agent's ``ask_user`` tool, and the REPL the
        opener of its ``skill`` tool (also ones a /profile, /root or skill added since)."""
        from ._skills import attach_skill_opener

        tool = AskUser.of(self.agent)
        if tool is not None and tool.asker is None:
            tool.asker = self.ask_user
        attach_skill_opener(self.repl)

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
        self.recap.resumed()  # core --resume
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
            self.recap.cancel()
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
        self.recap.clear()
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
            await self.prompt(str(result), after=result.after, meta=result.meta)
            return
        if result is not None:
            if self.repl.resumed:
                self.repl.resumed = False
                self.recap.resumed()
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

    async def prompt(
        self,
        text: str,
        *,
        history: list[Message] | None = None,
        after: Sequence[Message] = (),
        meta: dict[str, Any] | None = None,
    ) -> None:
        """Send *text* (with @file attachments and pending !shell output) to the agent,
        followed by *after* (a template skill's prepared calls and later turns); *meta*
        goes on the user message."""
        content, notes = expand_mentions(text, self.root)
        for note in notes:
            self.print(Text(f"  \u21b3 {note}", style=WARN if note.startswith("not ") else DIM))
        if self.pending_context:
            content = "\n\n".join([*self.pending_context, content])
            self.pending_context.clear()
        from ._run import answered

        base = self.agent.messages if history is None else history
        messages = [*answered(base), Message(role="user", content=content, meta=meta or {}), *after]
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
            self._sub_runs.clear()
            self._stream = Message(role="assistant")
            self._run_task = None
            self._flush_explored()
            self.repl.save_turn(self.print)
            _herdr.report("idle")
            self.app.invalidate()
        if exc is None and self.recap.wanted():
            self.recap.start()

    async def side_call(self, messages: list[Message]) -> Message | None:
        """One reply from the session's model that does not enter the history, or None
        when Esc stopped it. The request has the agent's own tools and extra body, so
        the server can reuse the prompt it has cached for the conversation."""
        return await self.side_run(self._side_request(messages))

    async def side_run[T](self, work: Awaitable[T]) -> T | None:
        """Await *work* as a side task that Esc cancels (returns None), showing the spinner."""
        self.running = True
        self._run_started = time.monotonic()
        self._side_task = asyncio.ensure_future(work)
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
            elif isinstance(ev, Compacted):
                self._commit_compacted(ev)
            elif isinstance(ev, RunEnd):
                self._commit_end(ev)

    def _commit_compacted(self, ev: Compacted) -> None:
        """One line for a compaction; Ctrl+O shows the summary under it."""
        line = compacted_line(ev)

        def item() -> RenderableType:
            if self.expanded:
                return Group(Text(line, style=DIM), Markdown(ev.summary))
            return Text(f"{line} (ctrl+o to show the summary)", style=DIM)

        self.print(item)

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
        if self.repl.subagent_view != "calls":
            self._on_subagent_summary(ev)
            return
        pad = 2 * ev.depth
        if isinstance(ev, RunStart):
            self._sub_heading(ev, f" {self.subagents.task(ev)}")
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

            if ev.run_id != self._sub_shown:  # another subagent printed since: name this one
                self._sub_heading(ev, "")
            self.print(item)
        elif isinstance(ev, RunEnd) and ev.reason != "done":
            note = f"{self.subagents.name(ev)} ended: {ev.reason}"
            self.print(Text(" " * pad + note, style=WARN))

    def _on_subagent_summary(self, ev: Event) -> None:
        """The summary view: a running subagent is a row in the live area; its finished
        calls wait under the top-level call that started it, for Ctrl+O."""
        if isinstance(ev, RunStart):
            parent = ev.parent_call_id or ""
            top = self._sub_top[ev.run_id] = self._sub_top.get(parent, parent)
            name = self.subagents.name(ev)
            self._sub_runs[ev.run_id] = SubRun(name, ev.depth, time.monotonic(), top)
        elif isinstance(ev, ToolStart):
            self._sub_top[ev.call.id] = self._sub_top.get(ev.run_id, "")
            self._sub_tools[ev.call.id] = (ev.call, time.monotonic(), ev.depth)
            if (run := self._sub_runs.get(ev.run_id)) is not None:
                run.calls += 1
                run.last = ev.call
        elif isinstance(ev, ToolEnd):
            call, started, _ = self._sub_tools.pop(ev.call.id, (ev.call, time.monotonic(), 0))
            log = self._sub_log.setdefault(self._sub_top.get(ev.call.id, ""), [])
            log.append((call, ev.result, time.monotonic() - started, ev.depth))
        elif isinstance(ev, RunEnd):
            run = self._sub_runs.get(ev.run_id)
            if run is not None and ev.depth > 1:
                del self._sub_runs[ev.run_id]
            elif run is not None:
                run.ended = time.monotonic()
                parts = [f"{run.calls} call{'' if run.calls == 1 else 's'}"]
                parts.append(f"{run.ended - run.started:.0f}s")
                if ev.usage and ev.usage.total_tokens:
                    parts.append(f"{fmt_tokens(ev.usage.total_tokens)} tok")
                self._sub_stats[self._sub_top.get(ev.run_id, "")] = " \u00b7 ".join(parts)
            if ev.reason != "done":
                note = f"{self.subagents.name(ev)} ended: {ev.reason}"
                self.print(Text(" " * 2 * ev.depth + note, style=WARN))
        self.app.invalidate()

    def _sub_heading(self, ev: Event, task: str) -> None:
        """A subagent's name (and *task*), above the lines it prints next."""
        self._sub_shown = ev.run_id
        head = Text(no_wrap=True, overflow="ellipsis")
        head.append(" " * (2 * ev.depth - 2) + "\u25b8 ", style=ACCENT)
        head.append(self.subagents.name(ev), style="bold")
        head.append(task, style=DIM)
        self.print(Group(head))  # Console.print wraps a bare Text despite no_wrap

    def _commit_tool(self, call: ToolCall, result: Message, seconds: float) -> None:
        preview = self.repl.preview_chars
        stats = self._sub_stats.pop(call.id, "")
        log = self._sub_log.pop(call.id, [])
        self._sub_runs = {k: r for k, r in self._sub_runs.items() if r.top != call.id}
        chars, window = len(result.content or ""), self.agent.served_context_window
        large = bool(window and chars / 4 >= window / 10)
        if call.function.name in EXPLORE_TOOLS and not large and not stats and not log:
            self._explored.append((call, result, seconds))
            return

        def item() -> RenderableType:
            shown = tool_item(
                call, result, expanded=self.expanded, preview_chars=preview, seconds=seconds
            )
            if not stats and not log:
                return shown
            parts: list[RenderableType] = [shown]
            if stats:
                hint = ", ctrl+o to show" if log and not self.expanded else ""
                parts.append(Text(f"    \u21b3 {stats}{hint}", style=DIM))
            if self.expanded:
                for c, r, s, depth in log:
                    sub = tool_item(c, r, expanded=True, preview_chars=preview, seconds=s)
                    parts.append(Padding(sub, (0, 0, 0, 2 * depth)))
            return Group(*parts)

        self.print(item)
        if large:
            self.print(Text(f"  \u21b3 large result: {chars:,} chars", style=WARN))

    def _flush_explored(self) -> None:
        """Print the pending read/grep/ls calls: one as itself, more as one line."""
        calls, self._explored = self._explored, []
        if not calls:
            return
        preview = self.repl.preview_chars
        if len(calls) == 1:
            call, result, seconds = calls[0]
            self.print(
                lambda: tool_item(
                    call, result, expanded=self.expanded, preview_chars=preview, seconds=seconds
                )
            )
        else:
            self.print(lambda: explored_item(calls, expanded=self.expanded, preview_chars=preview))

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
        from ._run import request_error_message, timeout_message

        if isinstance(exc, httpx.HTTPStatusError):
            body = exc.response.text[:300].strip()
            msg = f"Error: HTTP {exc.response.status_code} from {exc.request.url}"
            msg += f"\n  {body}" if body else ""
        elif isinstance(exc, (httpx.TimeoutException, TimeoutError)):
            msg = timeout_message(exc, self.agent)  # type: ignore[arg-type]
        elif isinstance(exc, httpx.RequestError):
            msg = request_error_message(exc, self.agent.base_url)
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
