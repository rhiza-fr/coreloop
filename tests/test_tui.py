"""The terminal UI, driven through a pipe: queueing, confirmations, completion, footer.

What the keys and commands do from the user's side is in test_scenarios.py."""

import asyncio
import shutil
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, cast

import pytest
from _tui_harness import FakeAgent, end, make_ui, reply, transcript_text
from prompt_toolkit.application import create_app_session
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from coreloop.cli import _complete, _files, _live, _render, _run, _tui, _ui_commands, _widgets
from coreloop.types import Message, Usage

_Agent = FakeAgent
_end = end
_reply = reply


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
    return make_ui(agent, **kw)


def _text(ui: _tui.ReplUI) -> str:
    return transcript_text(ui)


@pytest.mark.scenario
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


@pytest.mark.scenario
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


def test_completions(tmp_path: Path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("x", encoding="utf-8")
    (tmp_path / "readme.md").write_text("x", encoding="utf-8")
    (tmp_path / "my notes.txt").write_text("x", encoding="utf-8")
    agent = _Agent(tmp_path, _reply)
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        ui = _ui(agent)
        ui.models = ["m1", "m2", "other"]
        completer = _complete.ReplCompleter(ui)

        def complete(text: str) -> list[str]:
            doc = Document(text, len(text))
            return [c.text for c in completer.get_completions(doc, CompleteEvent())]

        assert complete("/mod") == ["/model"]
        assert "/hotkeys" in complete("/")
        assert complete("/model m") == ["m1", "m2"]
        assert complete("/think l") == ["low"]
        assert complete("look at @mai") == ["src/main.py "]
        assert complete("look at @not") == ['"my notes.txt" ']  # quoted: it has a space
        assert complete('look at @"my n') == ['"my notes.txt" ']
        meta = {
            c.text: c.display_meta_text
            for c in completer.get_completions(Document("/mo", 3), CompleteEvent())
        }
        assert meta["/model"].startswith("m1 ")


def test_expand_mentions(tmp_path: Path):
    (tmp_path / "a.txt").write_text("alpha", encoding="utf-8")
    text, notes = _files.expand_mentions("see @a.txt, and mail me@x.com or @missing", tmp_path)
    assert notes == ["attached a.txt (~1 token)"]  # @missing is not path-like: no note
    assert text.endswith('<file path="a.txt">\nalpha\n</file>')
    outside = tmp_path.parent / "outside.txt"
    outside.write_text("no", encoding="utf-8")
    text, notes = _files.expand_mentions("@../outside.txt", tmp_path)
    assert "<file" not in text and notes == ["not attached: ../outside.txt (outside the root)"]
    (tmp_path / "big.log").write_text("y" * 300_000, encoding="utf-8")
    text, notes = _files.expand_mentions("@big.log", tmp_path)
    assert notes == ["attached big.log (~49k tokens, only the first 195 KB of 293 KB)"]
    assert text.count("y") == 200_000


def test_footer_fits_and_drops_least_useful(tmp_path: Path):
    agent = _Agent(tmp_path, _reply)
    with create_pipe_input(), create_app_session(output=DummyOutput()):
        ui = _ui(agent)
        ui._width = lambda: 200  # type: ignore[method-assign]
        wide = "".join(t for _, t, *_ in _live.footer(ui))
        assert (
            "p" in wide and "m1" in wide and "localhost:8080" in wide and "ctx 0% of 1.0k" in wide
        )
        ui._width = lambda: 30  # type: ignore[method-assign]
        narrow = "".join(t for _, t, *_ in _live.footer(ui))
        assert len(narrow) <= 30 and "m1" in narrow and "localhost" not in narrow


def test_footer_names_the_session_and_suggests_compact(tmp_path: Path):
    agent = _Agent(tmp_path, _reply)
    with create_pipe_input(), create_app_session(output=DummyOutput()):
        ui = _ui(agent)
        ui._width = lambda: 200  # type: ignore[method-assign]

        def footer() -> str:
            return "".join(t for _, t, *_ in _live.footer(ui))

        assert "bug1" not in footer() and "not saved" not in footer()
        ui.repl.session_path = tmp_path / "bug1.jsonl"
        assert "bug1" in footer()
        ui.repl.session_path, ui.repl.autosave = None, False
        assert "not saved" in footer()
        assert "/compact" not in footer()
        agent._messages = [Message(role="assistant", content="x", usage=Usage(total_tokens=850))]
        assert "ctx 85% of 1.0k \u00b7 /compact" in footer()


def test_helpers():
    assert _run.fmt_tokens(950) == "0.9k"
    assert _run.fmt_tokens(32768) == "32k"
    assert _render.args_summary('{"path": "x", "n": 3}') == "path=x, n=3"
    assert _render.args_summary("not json") == "not json"
    assert _complete.command_hint("/model", "Show or switch: /model <name>.") == "<name>"


@pytest.mark.scenario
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


@pytest.mark.scenario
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


def _asking_ui(agent: Any, commands: dict[str, Any]) -> _tui.ReplUI:
    repl = _run._Repl(agent, profile=None, commands=commands, header=None)
    ui = _tui.ReplUI(repl, fullscreen=True, history=InMemoryHistory())
    repl.ui = ui
    return ui


@pytest.mark.scenario
@pytest.mark.asyncio
async def test_a_question_card_takes_a_choice_or_a_typed_reply(tmp_path: Path):
    answers: list[_widgets.Answer | None] = []
    choices = [("y", "yes"), ("a", "always"), ("n", "no")]

    async def ask(_agent: Any, _arg: str) -> str:
        answers.append(await ui.ask("Write it?", choices, reply=True))
        return "asked"

    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        ui = _asking_ui(_Agent(tmp_path, _reply), {"/ask": ask})
        await _drive(
            ui,
            inp,
            [
                *["/ask\r", 0.1, "x", "\r", "A"],  # x and Enter do nothing; keys ignore case
                *["/ask\r", 0.1, "\t", "no, use b\r"],  # Tab: a typed reply, n included
                *["/ask\r", 0.1, "\t", "abc", "\x1b", 0.6, "n"],  # Esc: back to the keys
                *["/ask\r", 0.1, "\x1b", 0.6],  # Esc on the keys: no answer
            ],
        )
    assert answers == [
        _widgets.Answer("a"),
        _widgets.Answer("reply", "no, use b"),
        _widgets.Answer("n"),
        None,
    ]
    assert ui.buffer.text == ""  # the reply left nothing in the editor


@pytest.mark.scenario
@pytest.mark.asyncio
async def test_questions_asked_together_are_shown_one_at_a_time(tmp_path: Path):
    answers: list[_widgets.Answer | None] = []
    shown: list[str] = []

    async def one(text: str) -> None:
        answers.append(await ui.ask(text))

    async def two(_agent: Any, _arg: str) -> str:
        task = asyncio.gather(one("First?"), one("Second?"))
        await asyncio.sleep(0.05)
        shown.append(ui._question.text if ui._question else "")
        await task
        return "asked"

    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        ui = _asking_ui(_Agent(tmp_path, _reply), {"/two": two})
        await _drive(ui, inp, ["/two\r", 0.1, "y", 0.1, "n"])
    assert shown == ["First?"]
    assert answers == [_widgets.Answer("y"), _widgets.Answer("n")]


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
        compact = _ui_commands.ui_commands(ui)["/compact"]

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
async def test_compact_clips_tool_results_when_the_history_overflows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import importlib

    import httpx

    complete_module = importlib.import_module("coreloop.complete")
    agent = _Agent(tmp_path, _reply)
    big = Message(role="tool", content="x" * 100_000, tool_call_id="c1", name="web_fetch")
    agent._messages = [Message(role="user", content="q"), big]
    agent.llm_timeout = None  # type: ignore[attr-defined]
    agent.served_context_window = None  # unknown: the full request is tried first
    sent: list[list[Message]] = []

    async def fake(messages: list[Message], *_a: Any, **_k: Any) -> Message:
        sent.append(messages)
        if len(sent) == 1:
            request = httpx.Request("POST", "http://x")
            response = httpx.Response(400, request=request)
            raise httpx.HTTPStatusError("HTTP 400", request=request, response=response)
        return Message(role="assistant", content="the summary")

    monkeypatch.setattr(complete_module, "complete", fake)
    with create_pipe_input(), create_app_session(output=DummyOutput()):
        ui = _ui(agent)
        assert "Compacted" in await _ui_commands.ui_commands(ui)["/compact"](agent, "")
    [transcript] = sent[1]  # the history as text, tool outputs clipped
    assert "characters omitted" in (transcript.content or "")
    assert len(transcript.content or "") < 10_000
    assert "the summary" in (agent.messages[0].content or "")


@pytest.mark.scenario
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


@pytest.mark.scenario
@pytest.mark.asyncio
async def test_a_permission_card_shows_the_change_and_maps_the_answer(tmp_path: Path):
    from coreloop.permissions import Decision, Request

    decisions: list[Decision] = []
    request = Request(
        "edit", {"path": "a.py", "old_text": "x = 1", "new_text": "x = 2"}, tmp_path / "a.py"
    )

    async def perm(_agent: Any, _arg: str) -> str:
        decisions.append(await ui.ask_permission(request))
        return "asked"

    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        ui = _asking_ui(_Agent(tmp_path, _reply), {"/perm": perm})
        await _drive(
            ui,
            inp,
            [
                *["/perm\r", 0.1, "y", "/perm\r", 0.1, "a", "/perm\r", 0.1, "n"],
                *["/perm\r", 0.1, "\t", "edit b.py instead\r", "/perm\r", 0.1, "\x1b", 0.6],
            ],
        )
    assert decisions == [
        Decision(True),
        Decision(True, always=True),
        Decision(False),
        Decision(False, reason="edit b.py instead"),
        Decision(False),
    ]
    text = _text(ui)
    assert "-x = 1" in text and "+x = 2" in text


@pytest.mark.skipif(shutil.which("rg") is None, reason="needs ripgrep")
def test_list_files_skips_heavy_dirs_even_when_not_gitignored(tmp_path: Path):
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "dep.js").write_text("", encoding="utf-8")
    (tmp_path / "app.py").write_text("", encoding="utf-8")
    assert _files.list_files(tmp_path) == ["app.py"]
