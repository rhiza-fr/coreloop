"""Drive the terminal UI the way a user does: keystrokes in, what is on screen out.

``play()`` runs a ``ReplUI`` against a scripted fake agent, sends each step as the
bytes a terminal would, and checks expectations (``See``, ``Hidden``, ``Sent``,
``Check``) against what the user would see at that moment: the terminal output in
inline mode, the transcript pane in full screen.
"""

import asyncio
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from coreloop.cli import _run, _tui
from coreloop.events import LLMDelta, LLMEnd, RunEnd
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
        self.llm_extra_body: dict[str, Any] | None = None
        self.llm_timeout: float | None = None
        self.served_context_window: int | None = 1000
        self.turn = 1
        self.last_run: RunEnd | None = None
        self.system = None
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
            if isinstance(ev, LLMEnd):
                self._messages.append(ev.message)
            if isinstance(ev, RunEnd):
                self.last_run = ev
            yield ev

    def start(self, messages: list[Message]) -> None:
        self._messages = list(messages)

    def abort(self) -> None:
        self.aborted.set()

    def reset(self) -> None:
        self._messages = []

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
    repl.ui_commands = _tui.ui_commands(ui)
    return ui


def transcript_text(ui: _tui.ReplUI, width: int = 100) -> str:
    return "\n".join("".join(t for _, t, *_ in line) for line in ui.transcript.lines(width))


# -- expectations -----------------------------------------------------------------


@dataclass
class Session:
    """A running scenario: what a Check gets."""

    ui: _tui.ReplUI
    agent: FakeAgent
    capsys: pytest.CaptureFixture[str]
    task: "asyncio.Task[None] | None" = None
    data: Any = None  # whatever the scenario's setup returned
    _printed: str = ""

    def screen(self) -> str:
        """What the user sees: inline, everything printed so far; full screen, the pane."""
        if self.ui.fullscreen:
            return transcript_text(self.ui)
        self._printed += self.capsys.readouterr().out
        return self._printed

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


async def play(
    agent: FakeAgent,
    steps: list[Step],
    *,
    fullscreen: bool,
    capsys: pytest.CaptureFixture[str],
    data: Any = None,
) -> Session:
    """Run the UI through *steps*: text is typed (then 0.05 s pass), a float sleeps,
    an expectation is checked. Ends with Ctrl+D unless a step quit already."""
    capsys.readouterr()
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        ui = make_ui(agent, fullscreen=fullscreen)
        s = Session(ui, agent, capsys, data=data)
        s.task = asyncio.create_task(ui.run())
        await asyncio.sleep(0.2)
        try:
            for step in steps:
                if isinstance(step, (int, float)):
                    await asyncio.sleep(step)
                elif isinstance(step, str):
                    inp.send_text(step)
                    await asyncio.sleep(0.05)
                else:
                    await _expect(s, step)
        except BaseException:
            s.task.cancel()  # a failed step: stop the UI, report the step
            await asyncio.gather(s.task, return_exceptions=True)
            raise
        if not s.task.done():
            inp.send_text(CTRL_D)
        await asyncio.wait_for(s.task, 5)
    return s
