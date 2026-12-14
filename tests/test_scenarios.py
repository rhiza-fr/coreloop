"""What the REPL promises, as scenarios: keys typed, what the user then sees.

Each scenario runs in inline and full-screen mode unless it says otherwise, through
real keystrokes (``_tui_harness.play``). ``covers`` names the rows of the key and
command tables (and the ``!cmd``/``@path`` bullets) in ``docs/cli.md`` that it checks;
``test_every_documented_key_and_command_has_a_scenario`` fails when a documented row
has none, so a new key or command needs a scenario.

To add one: write what the user does and sees, run it, watch it fail, then fix the code.
"""

import json
import re
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from _tui_harness import (
    ALT_ENTER,
    CTRL_C,
    CTRL_D,
    CTRL_J,
    CTRL_L,
    CTRL_O,
    CTRL_T,
    DOWN,
    ENTER,
    ESC,
    SHIFT_TAB,
    TAB,
    UP,
    Check,
    FakeAgent,
    Hidden,
    Script,
    See,
    Sent,
    Step,
    end,
    paste,
    play,
    reply,
    wait_for_abort,
)

from coreloop.cli import _tui
from coreloop.events import LLMDelta, LLMEnd, ToolEnd, ToolStart
from coreloop.types import FunctionCall, Message, ToolCall

DOCS = Path(__file__).parent.parent / "docs" / "cli.md"

Setup = Callable[[pytest.MonkeyPatch, Path], Any]


@dataclass
class Scenario:
    name: str
    covers: tuple[str, ...]
    steps: list[Step]
    script: Script = reply
    modes: tuple[str, ...] = ("inline", "fullscreen")
    setup: Setup | None = None  # runs first; its return value is Session.data


# -- model scripts and setups -----------------------------------------------------------


async def read_tool(agent: FakeAgent, messages: list[Message]) -> AsyncIterator[Any]:
    """Calls read once; the result has 10 lines."""
    call = ToolCall(
        id="c1", function=FunctionCall(name="read", arguments=json.dumps({"path": "a"}))
    )
    yield LLMEnd(run_id="r", message=Message(role="assistant", tool_calls=[call]))
    yield ToolStart(run_id="r", call=call)
    content = "\n".join(f"line {i}" for i in range(10))
    yield ToolEnd(run_id="r", call=call, result=Message(role="tool", name="read", content=content))
    yield LLMEnd(run_id="r", message=Message(role="assistant", content="done"))
    yield end()


def _call(i: int, name: str = "read") -> ToolCall:
    args = json.dumps({"path": f"f{i}"})
    return ToolCall(id=f"c{i}", function=FunctionCall(name=name, arguments=args))


async def thinks_then_reads_twice(agent: FakeAgent, messages: list[Message]) -> AsyncIterator[Any]:
    """A typical agent turn: thinks, calls read twice (10-line results), answers."""
    calls = [_call(1), _call(2)]
    msg = Message(role="assistant", reasoning="plan the reads", tool_calls=calls)
    yield LLMEnd(run_id="r", message=msg)
    for i, call in enumerate(calls, 1):
        yield ToolStart(run_id="r", call=call)
        content = "\n".join(f"f{i} line {n}" for n in range(10))
        result = Message(role="tool", name="read", content=content)
        yield ToolEnd(run_id="r", call=call, result=result)
    yield LLMEnd(run_id="r", message=Message(role="assistant", content="done"))
    yield end()


async def streams_then_waits(agent: FakeAgent, messages: list[Message]) -> AsyncIterator[Any]:
    yield LLMDelta(
        run_id="r", message=Message(role="assistant", content="partial words", partial=True)
    )
    await agent.aborted.wait()
    yield end(reason="aborted")


async def thinks(agent: FakeAgent, messages: list[Message]) -> AsyncIterator[Any]:
    msg = Message(role="assistant", content="answer", reasoning="deep thoughts")
    yield LLMEnd(run_id="r", message=msg)
    yield end()


def shell(output: str, code: int = 0) -> Setup:
    """``!cmd`` prints *output* (prefixed with the command for ``ran``)."""

    def setup(mp: pytest.MonkeyPatch, root: Path) -> None:
        def run(cmd: str, _root: Path) -> tuple[int, str]:
            return code, output.replace("{cmd}", cmd)

        mp.setattr(_tui, "run_shell", run)

    return setup


def file_in_root(mp: pytest.MonkeyPatch, root: Path) -> None:
    (root / "a.txt").write_text("alpha", encoding="utf-8")


def clipboard(mp: pytest.MonkeyPatch, root: Path) -> list[str]:
    copied: list[str] = []
    mp.setattr(_tui, "copy_os", copied.append)
    return copied


def summariser(mp: pytest.MonkeyPatch, root: Path) -> None:
    import importlib

    async def complete(*_a: Any, **_k: Any) -> Message:
        return Message(role="assistant", content="the summary")

    mp.setattr(importlib.import_module("coreloop.complete"), "complete", complete)


ROWS = "\n".join(f"row {i}" for i in range(30))


def effort(s: Any) -> str | None:
    return (s.agent.llm_extra_body or {}).get("reasoning_effort")


# -- the scenarios ----------------------------------------------------------------------

SCENARIOS = [
    # keys
    Scenario(
        "enter sends and the reply renders as markdown",
        ("Enter",),
        ["hi there" + ENTER, See("hi there"), See("Hello there"), Sent("hi there")],
    ),
    Scenario(
        "alt+enter, ctrl+j and backslash-enter make newlines; a paste is one message",
        ("Alt+Enter, Ctrl+J, `\\` then Enter",),
        [
            "a" + ALT_ENTER + "b" + ENTER,
            Check("alt+enter", lambda s: s.sent()[-1:] == ["a\nb"]),
            "c" + CTRL_J + "d" + ENTER,
            Check("ctrl+j", lambda s: s.sent()[-1:] == ["c\nd"]),
            "e\\" + ENTER + "f" + ENTER,
            Check("backslash-enter", lambda s: s.sent()[-1:] == ["e\nf"]),
            paste("one\r\ntwo") + ENTER,
            Check("paste", lambda s: s.sent()[-1:] == ["one\ntwo"]),
        ],
    ),
    Scenario(
        "tab completes a command",
        ("Tab",),
        # Typed, then Tab once the menu is there; Enter on a complete /name runs it.
        ["/hotk", TAB, Check("completed", lambda s: s.ui.buffer.text == "/hotkeys"), ENTER]
        + [See("Shift+Tab")],
    ),
    Scenario(
        "up and down walk the input history",
        ("Up / Down",),
        [
            "first" + ENTER,
            0.2,
            "second" + ENTER,
            0.2,
            UP + UP + DOWN + ENTER,
            Check("resent second", lambda s: s.sent() == ["first", "second", "second"]),
        ],
    ),
    Scenario(
        "esc interrupts the agent",
        ("Esc",),
        ["go" + ENTER, 0.1, ESC, See("interrupted")],
        script=wait_for_abort,
    ),
    Scenario(
        "ctrl+c interrupts, clears the editor, then quits on a quick second press",
        ("Ctrl+C",),
        [
            "go" + ENTER,
            CTRL_C,
            See("interrupted"),
            Check("still running", lambda s: not s.quit),
            "draft",
            CTRL_C,
            Check("editor cleared", lambda s: s.ui.buffer.text == "" and not s.quit),
            CTRL_C,
            CTRL_C,
            Check("quit", lambda s: s.quit),
        ],
        script=wait_for_abort,
    ),
    Scenario("ctrl+d quits", ("Ctrl+D",), [CTRL_D, Check("quit", lambda s: s.quit)]),
    Scenario(
        "shift+tab cycles the thinking effort",
        ("Shift+Tab",),
        [
            SHIFT_TAB,
            Check("low", lambda s: effort(s) == "low"),
            SHIFT_TAB,
            Check("medium", lambda s: effort(s) == "medium"),
        ],
    ),
    Scenario(
        "ctrl+o expands the tool output already shown",
        ("Ctrl+O / Ctrl+T",),
        [
            "go" + ENTER,
            See("read(path=a)"),
            See("line 2"),
            Hidden("line 9"),
            See("(ctrl+o to expand)"),
            CTRL_O,
            See("line 9"),
        ],
        script=read_tool,
    ),
    Scenario(
        "ctrl+o expands the !! output already shown",
        ("Ctrl+O / Ctrl+T",),
        ["!!x" + ENTER, See("row 19"), Hidden("row 29"), CTRL_O, See("row 29")],
        setup=shell(ROWS),
    ),
    Scenario(
        "ctrl+t shows the thinking already shown as a note",
        ("Ctrl+O / Ctrl+T",),
        ["go" + ENTER, See("thought for"), Hidden("deep thoughts"), CTRL_T, See("deep thoughts")],
        script=thinks,
    ),
    Scenario(
        "ctrl+l redraws and keeps the conversation",
        ("Ctrl+L",),
        ["hi" + ENTER, See("Hello there"), CTRL_L, See("Hello there")],
    ),
    # ! and @
    Scenario(
        "!cmd output goes to the model with the next message; !!cmd stays out",
        ("!cmd",),
        [
            "!!secret" + ENTER,
            See("ran secret"),
            "!echo hi" + ENTER,
            See("ran echo hi"),
            See("goes to the model"),
            "now" + ENTER,
            Sent("ran echo hi"),
            Check("!! kept out", lambda s: "ran secret" not in s.sent()[-1]),
        ],
        setup=shell("ran {cmd}\n"),
    ),
    Scenario(
        "@path attaches a file under the root",
        ("@path",),
        ["see @a.txt" + ENTER, Sent('<file path="a.txt">\nalpha\n</file>')],
        setup=file_in_root,
    ),
    # commands
    Scenario("/help lists commands", ("/help",), ["/help" + ENTER, See("/hotkeys"), See("/quit")]),
    Scenario(
        "/model lists the endpoint's models and switches",
        ("/model",),
        [
            "/model" + ENTER,
            See("Available:"),
            See("other"),
            "/model other" + ENTER,
            See("Model changed to other"),
            Check("switched", lambda s: s.agent.model == "other"),
        ],
    ),
    Scenario(
        "/profile lists the profiles",
        ("/profile",),
        ["/profile" + ENTER, See("Profiles:"), See("default")],
    ),
    Scenario(
        "/think sets the effort",
        ("/think",),
        [
            "/think high" + ENTER,
            See("Thinking: high"),
            Check("high", lambda s: effort(s) == "high"),
        ],
    ),
    Scenario(
        "/tools lists enabled and available tools",
        ("/tools",),
        ["/tools" + ENTER, See("No tools enabled."), See("Available (enable with --tools)")],
    ),
    Scenario(
        "/root shows the root and refuses a missing directory",
        ("/root",),
        ["/root" + ENTER, See("Root:"), "/root no-such-dir" + ENTER, See("Not a directory")],
    ),
    Scenario(
        "/new clears the conversation",
        ("/new",),
        [
            "hi" + ENTER,
            See("Hello there"),
            "/new" + ENTER,
            See("Started new conversation."),
            Check("history empty", lambda s: s.agent.messages == []),
        ],
    ),
    Scenario(
        "/save then /load restores the conversation",
        ("/save", "/load"),
        [
            "hi" + ENTER,
            See("Hello there"),
            "/save" + ENTER,
            See("Saved 2 messages"),
            "/new" + ENTER,
            "/load" + ENTER,
            See("1: "),
            "/load 1" + ENTER,
            See("Loaded 2 messages"),
            Check(
                "restored", lambda s: [m.role for m in s.agent.messages] == ["user", "assistant"]
            ),
        ],
    ),
    Scenario(
        "/retry sends the last message again",
        ("/retry",),
        [
            "hi" + ENTER,
            See("Hello there"),
            "/retry" + ENTER,
            Check("resent", lambda s: s.sent() == ["hi", "hi"]),
        ],
    ),
    Scenario(
        "/compact replaces the history with the model's summary",
        ("/compact",),
        [
            "hi" + ENTER,
            See("Hello there"),
            "/compact" + ENTER,
            See("Compacted"),
            See("the summary"),
            Check(
                "history is the summary",
                lambda s: "the summary" in (s.agent.messages[0].content or ""),
            ),
        ],
        setup=summariser,
    ),
    Scenario(
        "/usage shows context use",
        ("/usage",),
        ["hi" + ENTER, See("Hello there"), "/usage" + ENTER, See("Context: 100 tokens of 1,000")],
    ),
    Scenario(
        "/system shows the prompt", ("/system",), ["/system" + ENTER, See("No system prompt.")]
    ),
    Scenario(
        "/copy copies the last reply",
        ("/copy",),
        [
            "/copy" + ENTER,
            See("Nothing to copy yet."),
            "hi" + ENTER,
            See("Hello there"),
            "/copy" + ENTER,
            See("Copied the last reply"),
            Check("on the clipboard", lambda s: s.data == ["Hello **there**"]),
        ],
        setup=clipboard,
    ),
    Scenario("/config shows the config", ("/config",), ["/config" + ENTER, See("Config:")]),
    Scenario("/hotkeys lists the keys", ("/hotkeys",), ["/hotkeys" + ENTER, See("Ctrl+O")]),
    Scenario(
        "/self sends the self skill and the request to the model",
        ("/self",),
        ["/self what can you do" + ENTER, Sent('<skill name="self"'), Sent("what can you do")],
    ),
    Scenario(
        "/quit ends the session", ("/quit",), ["/quit" + ENTER, Check("quit", lambda s: s.quit)]
    ),
    # promises from the prose of docs/cli.md
    Scenario(
        "ctrl+o pressed again collapses the tool output",
        (),
        ["go" + ENTER, See("line 2"), CTRL_O, See("line 9"), CTRL_O, Hidden("line 9")],
        script=read_tool,
        modes=("fullscreen",),  # inline, printed output cannot be taken back
    ),
    Scenario(
        "ctrl+o expands every cut tool output of a run",
        (),
        [
            "go" + ENTER,
            See("done"),
            Hidden("f1 line 9"),
            CTRL_O,
            See("f1 line 9"),
            See("f2 line 9"),
        ],
        script=thinks_then_reads_twice,
    ),
    Scenario(
        "ctrl+t shows the thinking of a run that then called tools",
        (),
        ["go" + ENTER, See("done"), Hidden("plan the reads"), CTRL_T, See("plan the reads")],
        script=thinks_then_reads_twice,
    ),
    Scenario(
        "esc keeps what had streamed",
        (),
        ["go" + ENTER, 0.1, ESC, See("interrupted"), See("partial words")],
        script=streams_then_waits,
    ),
    Scenario(
        "a run ends with a line of time, tokens and tokens per second",
        (),
        ["hi" + ENTER, See("Hello there"), See("tok/s")],
    ),
    Scenario(
        "a lone unknown /word lists the commands; with more words it goes to the model",
        (),
        [
            "/bogus" + ENTER,
            See("Unknown command: /bogus"),
            Check("not sent", lambda s: s.sent() == []),
            "/bogus please" + ENTER,
            Sent("/bogus please"),
        ],
    ),
    Scenario(
        "@words that are not files under the root are left alone",
        (),
        [
            "mail me@x.com about @missing and @../outside.txt" + ENTER,
            Sent("mail me@x.com about @missing and @../outside.txt"),
            Check("nothing attached", lambda s: "<file" not in s.sent()[-1]),
        ],
        setup=lambda mp, root: (root.parent / "outside.txt").write_text("no", encoding="utf-8"),
    ),
]


def _cases() -> list[Any]:
    return [
        pytest.param(sc, mode, id=f"{sc.name} [{mode}]") for sc in SCENARIOS for mode in sc.modes
    ]


@pytest.mark.scenario
@pytest.mark.asyncio
@pytest.mark.parametrize(("scenario", "mode"), _cases())
async def test_scenario(
    scenario: Scenario,
    mode: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    data = scenario.setup(monkeypatch, tmp_path) if scenario.setup else None
    agent = FakeAgent(tmp_path, scenario.script)
    await play(agent, scenario.steps, fullscreen=mode == "fullscreen", capsys=capsys, data=data)


# -- docs coverage ---------------------------------------------------------------------


def documented() -> set[str]:
    """The rows of the key and command tables and the ``!cmd``/``@path`` bullets of the
    REPL section in docs/cli.md: a key row by its first cell, a command by its name."""
    text = DOCS.read_text(encoding="utf-8")
    repl = text[text.index("## The REPL") :]
    repl = repl[: repl.index("\n## ", 1)]
    ids: set[str] = set()
    table = None
    for line in repl.splitlines():
        if line.startswith("| Key |"):
            table = "key"
        elif line.startswith("| Command |"):
            table = "command"
        elif not line.startswith("|"):
            table = None
            if m := re.match(r"- `([!@]\S+)`", line):
                ids.add(m.group(1))
        elif table and not line.startswith("|--"):
            cell = line.split("|")[1].strip()
            if table == "key":
                ids.add(cell)
            elif m := re.match(r"`(/\w+)", cell):
                ids.add(m.group(1))
    return ids


def test_every_documented_key_and_command_has_a_scenario():
    docs = documented()
    covered = {c for sc in SCENARIOS for c in sc.covers}
    assert {"Enter", "Ctrl+O / Ctrl+T", "/model", "!cmd"} <= docs  # the parser still works
    assert not docs - covered, f"documented but no scenario: {sorted(docs - covered)}"
    assert not covered - docs, (
        f"scenario covers what docs/cli.md does not list: {sorted(covered - docs)}"
    )
