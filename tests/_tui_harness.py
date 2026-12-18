"""Drive the REPL the way a user does: keystrokes in, what is on screen out.

``play()`` runs ``coreloop.cli.repl()`` against a scripted fake agent in one of three
modes: ``inline`` and ``fullscreen`` (the terminal UI, fed the bytes a terminal
sends) or ``plain`` (piped stdin, fed lines). It checks expectations (``See``,
``Hidden``, ``Sent``, ``Check``) against what the user would see at that moment:
everything printed so far, plus the transcript pane in full screen.
"""

import asyncio
import queue
import re
import sys
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import typer
from prompt_toolkit.application import create_app_session
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from coreloop._api_client import OPENAI_BACKEND
from coreloop.cli import _run, _tui, _ui_commands
from coreloop.compact import compacted_history, estimate_tokens, summarise
from coreloop.events import Compacted, LLMDelta, LLMEnd, RunEnd, ToolEnd
from coreloop.hooks import AgentHooks, HookChain
from coreloop.types import Message, Usage

# The bytes a terminal sends for each key.
ENTER = "\r"
ALT_ENTER = "\x1b\r"
CTRL_J = "\n"
TAB = "\t"
UP = "\x1b[A"
DOWN = "\x1b[B"
ESC = "\x1b"
CTRL_C = "\x03"
CTRL_D = "\x04"
SHIFT_TAB = "\x1b[Z"
CTRL_O = "\x0f"
CTRL_T = "\x14"
CTRL_L = "\x0c"


def paste(text: str) -> str:
    """*text* as a bracketed paste."""
    return f"\x1b[200~{text}\x1b[201~"


Script = Callable[["FakeAgent", list[Message]], AsyncIterator[Any]]


class FakeAgent:
    """Just enough of Agent for the UI: events() replays a script."""

    def __init__(self, root: Path, script: Script):
        self.model = "m1"
        self.base_url = "http://localhost:8080/v1"
        self.api_key = None
        self.root = str(root)
        self.tools: dict[str, Any] = {}
        self.hooks: Any = AgentHooks()
        self.llm_extra_body: dict[str, Any] | None = None
        self.llm_timeout: float | None = None
        self.http_request_timeout: float | None = None
        self.served_context_window: int | None = 1000
        self.compact_reserve: int | None = None
        self.backend: Any = OPENAI_BACKEND
        self.max_retries = 0
        self.turn = 1
        self.last_run: RunEnd | None = None
        self.system = None
        self.trace: Callable[[Any], None] | None = None  # subagents' events go here
        self.received: list[list[Message]] = []
        self.aborted = asyncio.Event()
        self._messages: list[Message] = []
        self._script = script

    @property
    def messages(self) -> list[Message]:
        return list(self._messages)

    async def events(self, messages: list[Message]) -> AsyncIterator[Any]:
        self.received.append(messages)
        self._messages = list(messages)
        async for ev in self._script(self, messages):
            if self.trace is not None:  # Agent sends every event to its trace sink
                self.trace(ev)
            if isinstance(ev, LLMEnd):
                self._messages.append(ev.message)
            if isinstance(ev, ToolEnd):
                self._messages.append(ev.result)
            if isinstance(ev, RunEnd):
                self.last_run = ev
            yield ev

    async def run(self, messages: list[Message]) -> AsyncIterator[Message]:
        """The messages of a run, as Agent.run yields them (the plain REPL uses it)."""
        async for ev in self.events(messages):
            if isinstance(ev, (LLMDelta, LLMEnd)):
                yield ev.message
            elif isinstance(ev, ToolEnd):
                yield ev.result

    def start(self, messages: list[Message]) -> None:
        self._messages = list(messages)

    async def compact(self, focus: str | None = None) -> Compacted:
        """Agent.compact on this fake: the library's summary request and new history."""
        summary = await summarise(cast("Any", self), focus, Usage())
        before = estimate_tokens(self._messages)
        self._messages = compacted_history(self._messages, summary)
        after = estimate_tokens(self._messages)
        return Compacted(
            run_id="r", reason="manual", tokens_before=before, tokens_after=after, summary=summary
        )

    def abort(self) -> None:
        self.aborted.set()

    def reset(self) -> None:
        self._messages = []

    def add_hook(self, hook: AgentHooks) -> None:
        self.hooks = HookChain([self.hooks, hook])

    async def list_models(self) -> list[str]:
        return ["m1", "m2", "other"]

    async def discover_context_window(self) -> int | None:
        return self.served_context_window


def end(usage: Usage | None = None, reason: str = "done") -> RunEnd:
    return RunEnd(run_id="r", reason=reason, usage=usage or Usage(), turn=1)


async def reply(agent: FakeAgent, messages: list[Message]) -> AsyncIterator[Any]:
    """The default model: streams "Hel", then replies "Hello **there**" (100 tokens)."""
    yield LLMDelta(run_id="r", message=Message(role="assistant", content="Hel", partial=True))
    usage = Usage(prompt_tokens=90, completion_tokens=10, total_tokens=100)
    yield LLMEnd(
        run_id="r", message=Message(role="assistant", content="Hello **there**", usage=usage)
    )
    yield end(usage)


async def wait_for_abort(agent: FakeAgent, messages: list[Message]) -> AsyncIterator[Any]:
    """A model that works until Esc or Ctrl+C."""
    await agent.aborted.wait()
    yield end(reason="aborted")


def make_ui(agent: FakeAgent, *, fullscreen: bool = True) -> _tui.ReplUI:
    repl = _run._Repl(cast("Any", agent), profile=None, commands={}, header=None, profile_name="p")
    ui = _tui.ReplUI(repl, fullscreen=fullscreen, history=InMemoryHistory())
    repl.ui = ui
    repl.ui_commands = _ui_commands.ui_commands(ui)
    return ui


def transcript_text(ui: _tui.ReplUI, width: int = 100) -> str:
    return "\n".join("".join(t for _, t, *_ in line) for line in ui.transcript.lines(width))


# -- expectations -----------------------------------------------------------------

MODES = ("inline", "fullscreen", "plain")
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


@dataclass
class Session:
    """A running scenario: what a Check gets. ``ui`` is None in plain mode."""

    mode: str
    agent: FakeAgent
    capsys: pytest.CaptureFixture[str]
    ui: _tui.ReplUI | None = None
    task: "asyncio.Future[Any] | None" = None
    data: Any = None  # whatever the scenario's setup returned
    _printed: str = ""

    def screen(self) -> str:
        """What the user sees: everything printed so far (stdout and stderr), and in
        full screen the transcript pane too."""
        out = self.capsys.readouterr()
        self._printed += _ANSI.sub("", out.out + out.err)
        if self.mode == "fullscreen" and self.ui is not None:
            return transcript_text(self.ui) + "\n" + self._printed
        return self._printed

    @property
    def tui(self) -> _tui.ReplUI:
        """The terminal UI; a scenario that checks it cannot run in plain mode."""
        assert self.ui is not None, "no terminal UI in plain mode"
        return self.ui

    @property
    def quit(self) -> bool:
        return self.task is not None and self.task.done()

    def sent(self) -> list[str]:
        """The last message of each request the model received."""
        return [m[-1].content or "" for m in self.agent.received]


@dataclass(frozen=True)
class See:
    """*text* is on screen (*count* times, if given). Waits up to 2 s for it."""

    text: str
    count: int | None = None

    def check(self, s: Session) -> None:
        screen = s.screen()
        n = screen.count(self.text)
        ok = n == self.count if self.count is not None else n > 0
        assert ok, f"expected {self.text!r} x{self.count or '1+'}, seen x{n} in:\n{screen}"


@dataclass(frozen=True)
class Hidden:
    """*text* is not on screen now."""

    text: str

    def check(self, s: Session) -> None:
        screen = s.screen()
        assert self.text not in screen, f"did not expect {self.text!r} in:\n{screen}"


@dataclass(frozen=True)
class Sent:
    """The model's last request ends with a user message containing *text*."""

    text: str

    def check(self, s: Session) -> None:
        sent = s.sent()
        assert sent and self.text in sent[-1], f"expected {self.text!r} in the last of {sent}"


@dataclass(frozen=True)
class Check:
    """*fn(session)* is true; *what* says what it checks."""

    what: str
    fn: Callable[[Session], Any] = field(compare=False)

    def check(self, s: Session) -> None:
        assert self.fn(s), f"expected: {self.what}"


Expectation = See | Hidden | Sent | Check
Step = str | float | Expectation


async def _expect(s: Session, e: Expectation) -> None:
    deadline = asyncio.get_running_loop().time() + 2.0
    while True:
        try:
            e.check(s)
            return
        except AssertionError:
            if isinstance(e, Hidden) or asyncio.get_running_loop().time() > deadline:
                raise
            await asyncio.sleep(0.05)


# -- running ------------------------------------------------------------------------


class _TerminalSys:
    """``sys`` for ``_run``, with stdin and stdout that are terminals, so ``repl()``
    picks the terminal UI."""

    stdin = stdout = SimpleNamespace(isatty=lambda: True)

    def __getattr__(self, name: str) -> Any:
        return getattr(sys, name)


def _repl(agent: FakeAgent, mode: str) -> Any:
    return _run.repl(
        cast("Any", agent),
        profile=None,
        commands={},
        header=None,
        profile_name="p",
        fullscreen=mode == "fullscreen",
    )


async def play(
    agent: FakeAgent,
    steps: list[Step],
    *,
    mode: str,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    data: Any = None,
) -> Session:
    """Run ``repl()`` through *steps*: text is typed (then 0.05 s pass), a float
    sleeps, an expectation is checked. Ends with Ctrl+D unless a step quit already."""
    capsys.readouterr()
    s = Session(mode, agent, capsys, data=data)
    if mode == "plain":
        await _play_plain(s, steps, monkeypatch)
    else:
        await _play_terminal(s, steps, monkeypatch)
    return s


async def _run_steps(s: Session, steps: list[Step], send: Callable[[str], None]) -> None:
    for step in steps:
        if isinstance(step, (int, float)):
            await asyncio.sleep(step)
        elif isinstance(step, str):
            send(step)
            await asyncio.sleep(0.05)
        else:
            await _expect(s, step)


async def _play_terminal(s: Session, steps: list[Step], mp: pytest.MonkeyPatch) -> None:
    made: list[_tui.ReplUI] = []

    class Recorded(_tui.ReplUI):
        def __init__(self, repl: Any, *, fullscreen: bool = False, history: Any = None):
            super().__init__(repl, fullscreen=fullscreen, history=history or InMemoryHistory())
            made.append(self)

    mp.setattr(_tui, "ReplUI", Recorded)
    mp.setattr(_run, "sys", _TerminalSys())
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        task = s.task = asyncio.ensure_future(_repl(s.agent, s.mode))
        await asyncio.sleep(0.2)
        s.ui = made[0]
        try:
            await _run_steps(s, steps, inp.send_text)
        except BaseException:
            task.cancel()  # a failed step: stop the UI, report the step
            await asyncio.gather(task, return_exceptions=True)
            raise
        if not task.done():
            inp.send_text(CTRL_D)
        await asyncio.wait_for(task, 5)


async def _play_plain(s: Session, steps: list[Step], mp: pytest.MonkeyPatch) -> None:
    """Piped stdin: each Enter ends a line, Ctrl+D ends the input. The REPL runs in a
    thread, since it blocks in ``typer.prompt``."""
    lines: queue.Queue[str | None] = queue.Queue()
    typed = ""

    def prompt(_label: str, *_a: Any, **_k: Any) -> str:
        line = lines.get(timeout=10)
        if line is None:
            raise EOFError
        return line

    def send(text: str) -> None:
        nonlocal typed
        for ch in text:
            if ch == ENTER:
                lines.put(typed)
                typed = ""
            elif ch == CTRL_D:
                lines.put(None)
            elif ch < " ":
                raise ValueError(f"piped stdin has no key {ch!r}: leave this scenario out of plain")
            else:
                typed += ch

    mp.setattr(typer, "prompt", prompt)
    coro = _repl(s.agent, s.mode)
    task = s.task = asyncio.ensure_future(asyncio.to_thread(asyncio.run, coro))
    try:
        await _run_steps(s, steps, send)
    finally:
        lines.put(None)
        await asyncio.wait_for(task, 5)
