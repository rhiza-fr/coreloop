"""The terminal UI, driven through a pipe: prompts, streaming, tools, queueing, keys."""

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any, cast

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from coreloop.cli import _run, _tui
from coreloop.events import LLMDelta, LLMEnd, RunEnd, ToolEnd, ToolStart
from coreloop.types import FunctionCall, Message, ToolCall, Usage


class _Agent:
    """Just enough of Agent for the UI: events() replays a script."""

    def __init__(self, root: Path, script: Callable[["_Agent", list[Message]], AsyncIterator[Any]]):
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

    def abort(self) -> None:
        self.aborted.set()

    def reset(self) -> None:
        self._messages = []

    async def list_models(self) -> list[str]:
        return ["m1", "m2", "other"]

    async def discover_context_window(self) -> int | None:
        return self.served_context_window


def _end(usage: Usage | None = None, reason: str = "done") -> RunEnd:
    return RunEnd(run_id="r", reason=reason, usage=usage or Usage(), turn=1)


async def _reply(agent: _Agent, messages: list[Message]) -> AsyncIterator[Any]:
    yield LLMDelta(run_id="r", message=Message(role="assistant", content="Hel", partial=True))
    usage = Usage(prompt_tokens=90, completion_tokens=10, total_tokens=100)
    yield LLMEnd(
        run_id="r", message=Message(role="assistant", content="Hello **there**", usage=usage)
    )
    yield _end(usage)


async def _drive(ui: _tui.ReplUI, inp: Any, steps: list[str | float]) -> None:
    """Run the UI, sending each text step (or sleeping for a float), then Ctrl-D."""
    task = asyncio.create_task(ui.run())
    await asyncio.sleep(0.2)
    for step in steps:
        if isinstance(step, float):
            await asyncio.sleep(step)
        else:
            inp.send_text(step)
            await asyncio.sleep(0.15)
    inp.send_text("\x04")
    await asyncio.wait_for(task, 5)


def _ui(agent: _Agent, **kw: Any) -> _tui.ReplUI:
    repl = _run._Repl(cast("Any", agent), profile=None, commands={}, header=None, profile_name="p")
    ui = _tui.ReplUI(repl, fullscreen=True, history=InMemoryHistory())
    repl.ui = ui
    repl.ui_commands = _tui.ui_commands(ui)
    return ui


def _text(ui: _tui.ReplUI) -> str:
    lines = ui.transcript.lines(100)
    return "\n".join("".join(t for _, t, *_ in line) for line in lines)


@pytest.mark.asyncio
async def test_prompt_streams_and_commits_markdown(tmp_path: Path):
    agent = _Agent(tmp_path, _reply)
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        ui = _ui(agent)
        await _drive(ui, inp, ["hi there\r", 0.2])
    text = _text(ui)
    assert "hi there" in text  # the echoed prompt
    assert "Hello there" in text  # markdown rendered, ** removed
    assert agent.received[0][-1].content == "hi there"
    assert ui.total.total_tokens == 100
    assert ui.context_used() == 100


@pytest.mark.asyncio
async def test_tool_calls_render_collapsed_and_expand(tmp_path: Path):
    call = ToolCall(
        id="c1", function=FunctionCall(name="read", arguments=json.dumps({"path": "a.txt"}))
    )

    async def script(agent: _Agent, messages: list[Message]) -> AsyncIterator[Any]:
        yield LLMEnd(run_id="r", message=Message(role="assistant", tool_calls=[call]))
        yield ToolStart(run_id="r", call=call)
        content = "\n".join(f"line {i}" for i in range(10))
        yield ToolEnd(
            run_id="r", call=call, result=Message(role="tool", name="read", content=content)
        )
        yield LLMEnd(run_id="r", message=Message(role="assistant", content="done"))
        yield _end()

    agent = _Agent(tmp_path, script)
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        ui = _ui(agent)
        await _drive(ui, inp, ["go\r", 0.2])
        text = _text(ui)
        assert "read(path=a.txt)" in text
        assert "line 2" in text and "line 3" not in text
        assert "7 more lines (ctrl+o to expand)" in text
        ui.expanded = True
        assert "line 9" in _text(ui)


@pytest.mark.asyncio
async def test_input_while_running_is_queued_and_esc_interrupts(tmp_path: Path):
    async def slow(agent: _Agent, messages: list[Message]) -> AsyncIterator[Any]:
        if len(agent.received) == 1:
            await agent.aborted.wait()
            yield _end(reason="aborted")
            return
        yield LLMEnd(run_id="r", message=Message(role="assistant", content="second reply"))
        yield _end()

    agent = _Agent(tmp_path, slow)
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        ui = _ui(agent)
        await _drive(ui, inp, ["first\r", "second\r", 0.1, "\x1b", 0.8])
    assert [m[-1].content for m in agent.received] == ["first", "second"]
    text = _text(ui)
    assert "interrupted" in text and "second reply" in text


@pytest.mark.asyncio
async def test_commands_and_shift_tab(tmp_path: Path):
    agent = _Agent(tmp_path, _reply)
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        ui = _ui(agent)
        await _drive(ui, inp, ["/model other\r", "\x1b[Z", "/hotkeys\r", "/nope\r"])
    assert agent.model == "other"
    assert agent.llm_extra_body == {"reasoning_effort": "low"}
    text = _text(ui)
    assert "Model changed to other" in text
    assert "Shift+Tab" in text
    assert "Unknown command: /nope" in text
    assert agent.received == []


@pytest.mark.asyncio
async def test_shell_output_goes_to_next_prompt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(_tui, "run_shell", lambda cmd, root: (0, f"ran {cmd}\n"))
    agent = _Agent(tmp_path, _reply)
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        ui = _ui(agent)
        await _drive(ui, inp, ["!!secret\r", "!echo hi\r", "now\r", 0.2])
    sent = agent.received[0][-1].content or ""
    assert "ran echo hi" in sent and "ran secret" not in sent
    assert sent.endswith("now")
    assert "ran secret" in _text(ui)


@pytest.mark.asyncio
async def test_inline_ctrl_o_reprints_cut_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    out = "\n".join(f"row {i}" for i in range(30))
    monkeypatch.setattr(_tui, "run_shell", lambda cmd, root: (0, out))
    agent = _Agent(tmp_path, _reply)
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        ui = _ui(agent)
        ui.fullscreen = False
        await _drive(ui, inp, ["!!x\r", 0.2, "\x0f", 0.2, "\x0f", 0.2])
    printed = capsys.readouterr().out
    assert printed.count("row 19") == 2  # cut, then expanded
    assert printed.count("row 29") == 1  # only in the expanded reprint
    assert printed.count("10 more lines") == 1  # collapsing again prints nothing


def test_completions(tmp_path: Path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("x", encoding="utf-8")
    (tmp_path / "readme.md").write_text("x", encoding="utf-8")
    agent = _Agent(tmp_path, _reply)
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        ui = _ui(agent)
        ui.models = ["m1", "m2", "other"]
        completer = _tui.ReplCompleter(ui)

        def complete(text: str) -> list[str]:
            doc = Document(text, len(text))
            return [c.text for c in completer.get_completions(doc, CompleteEvent())]

        assert complete("/mod") == ["/model"]
        assert "/hotkeys" in complete("/")
        assert complete("/model m") == ["m1", "m2"]
        assert complete("/think l") == ["low"]
        assert complete("look at @mai") == ["src/main.py "]
        meta = {
            c.text: c.display_meta_text
            for c in completer.get_completions(Document("/mo", 3), CompleteEvent())
        }
        assert meta["/model"].startswith("m1 ")


def test_expand_mentions(tmp_path: Path):
    (tmp_path / "a.txt").write_text("alpha", encoding="utf-8")
    text, attached = _tui.expand_mentions("see @a.txt, and mail me@x.com or @missing", tmp_path)
    assert attached == ["a.txt"]
    assert text.endswith('<file path="a.txt">\nalpha\n</file>')
    outside = tmp_path.parent / "outside.txt"
    outside.write_text("no", encoding="utf-8")
    assert _tui.expand_mentions("@../outside.txt", tmp_path)[1] == []


def test_footer_fits_and_drops_least_useful(tmp_path: Path):
    agent = _Agent(tmp_path, _reply)
    with create_pipe_input(), create_app_session(output=DummyOutput()):
        ui = _ui(agent)
        ui._width = lambda: 200  # type: ignore[method-assign]
        wide = "".join(t for _, t, *_ in ui._footer())
        assert (
            "p" in wide and "m1" in wide and "localhost:8080" in wide and "ctx 0% of 1.0k" in wide
        )
        ui._width = lambda: 30  # type: ignore[method-assign]
        narrow = "".join(t for _, t, *_ in ui._footer())
        assert len(narrow) <= 30 and "m1" in narrow and "localhost" not in narrow


def test_helpers():
    assert _tui.fmt_tokens(950) == "0.9k"
    assert _tui.fmt_tokens(32768) == "32k"
    assert _tui.args_summary('{"path": "x", "n": 3}') == "path=x, n=3"
    assert _tui.args_summary("not json") == "not json"
    assert _tui.command_hint("/model", "Show or switch: /model <name>.") == "<name>"


@pytest.mark.asyncio
async def test_paste_is_one_message_and_backslash_enter_is_a_newline(tmp_path: Path):
    agent = _Agent(tmp_path, _reply)
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        ui = _ui(agent)
        steps: list[str | float] = ["\x1b[200~one\r\ntwo\x1b[201~\r", 0.2, "a\\\rb\r", 0.2]
        await _drive(ui, inp, steps)
    assert [m[-1].content for m in agent.received] == ["one\ntwo", "a\nb"]


@pytest.mark.asyncio
async def test_library_warnings_go_to_the_transcript(tmp_path: Path):
    import logging

    async def script(agent: _Agent, messages: list[Message]) -> AsyncIterator[Any]:
        logging.getLogger("coreloop.api").warning("retry 1/2 in 1.0s")
        import warnings

        warnings.warn("odd schema", UserWarning, stacklevel=1)
        yield _end()

    agent = _Agent(tmp_path, script)
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        ui = _ui(agent)
        await _drive(ui, inp, ["go\r", 0.2])
    assert "warning: retry 1/2 in 1.0s" in _text(ui)
    assert "odd schema" in _text(ui)
    assert not logging.getLogger("coreloop").handlers


@pytest.mark.asyncio
async def test_only_y_approves_a_confirmation(tmp_path: Path):
    agent = _Agent(tmp_path, _reply)
    answers: list[bool] = []
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        holder: dict[str, _tui.ReplUI] = {}

        async def ask(_agent: Any, _arg: str) -> str:
            answers.append(await holder["ui"].confirm("Change it?"))
            return "asked"

        repl = _run._Repl(cast("Any", agent), profile=None, commands={"/ask": ask}, header=None)
        ui = holder["ui"] = _tui.ReplUI(repl, fullscreen=True, history=InMemoryHistory())
        repl.ui = ui
        # Enter (typed just as the question appears) and other keys must not approve.
        await _drive(ui, inp, ["/ask\r", 0.1, "\r", "x", 0.1, "n", 0.1, "/ask\r", 0.1, "y"])
    assert answers == [False, True]


@pytest.mark.asyncio
async def test_compact_keeps_history_when_it_fails_or_is_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import importlib

    complete_module = importlib.import_module("coreloop.complete")
    agent = _Agent(tmp_path, _reply)
    agent._messages = [Message(role="user", content="q"), Message(role="assistant", content="a")]
    agent.llm_timeout = None  # type: ignore[attr-defined]
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        ui = _ui(agent)
        compact = _tui.ui_commands(ui)["/compact"]

        async def empty(*_a: Any, **_k: Any) -> Message:
            return Message(role="assistant", content="  ")

        monkeypatch.setattr(complete_module, "complete", empty)
        assert "history is unchanged" in await compact(agent, "")

        async def slow(*_a: Any, **_k: Any) -> Message:
            await asyncio.sleep(10)
            return Message(role="assistant", content="never")

        monkeypatch.setattr(complete_module, "complete", slow)
        task = asyncio.create_task(compact(agent, ""))
        await asyncio.sleep(0.05)
        assert ui.running
        ui.interrupt()
        assert "interrupted" in await asyncio.wait_for(task, 2)
        assert not ui.running
    assert [m.content for m in agent.messages] == ["q", "a"]


@pytest.mark.asyncio
async def test_ctrl_c_interrupts_clears_then_quits_on_a_quick_second_press(tmp_path: Path):
    async def slow(agent: _Agent, messages: list[Message]) -> AsyncIterator[Any]:
        await agent.aborted.wait()
        yield _end(reason="aborted")

    agent = _Agent(tmp_path, slow)
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        ui = _ui(agent)
        task = asyncio.create_task(ui.run())
        await asyncio.sleep(0.2)

        async def send(text: str) -> None:
            inp.send_text(text)
            await asyncio.sleep(0.15)

        await send("go\r")
        assert ui.running
        await send("\x03")  # running: interrupt, not quit
        assert agent.aborted.is_set()
        await asyncio.sleep(0.2)
        assert not ui.running and not task.done()

        await send("draft")
        await send("\x03")  # text in the editor: clear it
        assert ui.buffer.text == "" and not task.done()

        await send("\x03")  # empty editor: warn
        ui._ctrl_c_at -= 3  # the second press comes too late
        await send("\x03")
        assert not task.done()
        await send("\x03")  # a quick second press quits
        await asyncio.wait_for(task, 2)
    assert "interrupted" in _text(ui)


def test_history_file_lives_in_coreloop_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from prompt_toolkit.history import FileHistory

    monkeypatch.setenv("CORELOOP_HOME", str(tmp_path / "home"))
    history = _tui.ReplUI._history()
    assert isinstance(history, FileHistory)
    assert Path(str(history.filename)) == tmp_path / "home" / "history"

    blocker = tmp_path / "file"
    blocker.write_text("", encoding="utf-8")
    monkeypatch.setenv("CORELOOP_HOME", str(blocker / "home"))  # cannot be created
    assert isinstance(_tui.ReplUI._history(), InMemoryHistory)
