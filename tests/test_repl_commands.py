"""REPL slash commands without an argument show the current value instead of chatting."""

import os
import re
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, cast

import pytest

from coreloop.cli import _run, _theme
from coreloop.toolset import build_tools
from coreloop.types import Message


class _Agent:
    def __init__(self, root: str) -> None:
        self.messages: list[Message] = []
        self.model = "m"
        self.root = root
        self.system: str | None = None
        self.prompts: list[str] = []
        self.tools: dict[str, Any] = {}
        self.last_run = None

    async def run(self, messages: list[Message]) -> AsyncIterator[Message]:
        self.prompts.append(messages[-1].content or "")
        yield Message(role="tool", name="read", content="abcdefghij")
        yield Message(role="assistant", content="hi")

    def reset(self) -> None:
        self.messages = []


@pytest.mark.asyncio
async def test_bare_model_and_root_are_not_sent_to_the_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    inputs = iter(["/model", " /root ", "/quit"])
    monkeypatch.setattr(_run.typer, "prompt", lambda _label: next(inputs))
    agent = _Agent(str(tmp_path))
    await _run.repl(cast("Any", agent))
    assert agent.prompts == []
    assert agent.model == "m"
    out = capsys.readouterr().out
    assert "Model: m" in out
    assert "Root: " in out


@pytest.mark.asyncio
async def test_new_model_and_root_show_a_status_line(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    inputs = iter(["/new", "/model other", f"/root {tmp_path}", "/model", "/quit"])
    monkeypatch.setattr(_run.typer, "prompt", lambda _label: next(inputs))
    agent = _Agent(str(tmp_path))
    await _run.repl(cast("Any", agent))
    out = capsys.readouterr().out
    assert out.count("model=m  skills=self\n") == 2  # startup header, then after /new
    assert out.count("model=other  skills=self\n") == 2  # after /model other and /root


@pytest.mark.asyncio
async def test_agent_reply_brackets_are_not_markup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    inputs = iter(["hello", "/quit"])
    monkeypatch.setattr(_run.typer, "prompt", lambda _label: next(inputs))
    agent = _Agent(str(tmp_path))

    async def run(messages: list[Message]) -> AsyncIterator[Message]:
        yield Message(role="assistant", content="- [x] done [bold]")

    agent.run = run
    await _run.repl(cast("Any", agent))
    assert "- [x] done [bold]" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_tools_lists_enabled_tools(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    inputs = iter(["/tools", "/quit"])
    monkeypatch.setattr(_run.typer, "prompt", lambda _label: next(inputs))
    agent = _Agent(str(tmp_path))
    agent.tools = {t.name: t for t in build_tools("read,ls", str(tmp_path))}
    await _run.repl(cast("Any", agent))
    assert agent.prompts == []
    out = capsys.readouterr().out
    assert "  read: " in out
    assert "  ls: " in out
    assert "Available (enable with /tools add): ask_user, bash, edit, grep, python, skill," in out


@pytest.mark.asyncio
async def test_tool_result_preview_from_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    inputs = iter(["hello", "/quit"])
    monkeypatch.setattr(_run.typer, "prompt", lambda _label: next(inputs))
    raw = {"config": {"ui": {"core": {"tool_result_preview": 4}}}}
    agent = _Agent(str(tmp_path))
    await _run.repl(cast("Any", agent), profile=raw)
    out = capsys.readouterr().out
    assert "[read] abcd\n" in out


@pytest.mark.asyncio
async def test_custom_commands_add_replace_and_remove(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    inputs = iter(["/hello World", "/model", "/new", "/quit"])
    monkeypatch.setattr(_run.typer, "prompt", lambda _label: next(inputs))
    agent = _Agent(str(tmp_path))

    async def hello(_agent: Any, arg: str) -> str:
        return f"hello {arg}"

    commands = {"/hello": hello, "/model": lambda _a, _arg: "custom model", "/new": None}
    await _run.repl(cast("Any", agent), commands=commands)
    out = capsys.readouterr().out
    assert "hello World" in out
    assert "custom model" in out
    assert "/new" not in out.split("Commands:")[1].splitlines()[0]
    assert "Unknown command: /new." in out  # a removed command is not sent to the model
    assert agent.prompts == []


@pytest.mark.asyncio
async def test_root_rescopes_file_tools_and_keeps_others(tmp_path: Path):
    from coreloop import Agent, tool

    @tool
    def shout(text: str) -> str:
        """Upper-case text."""
        return text.upper()

    first, second = tmp_path / "a", tmp_path / "b"
    first.mkdir()
    second.mkdir()
    (second / "f.txt").write_text("in b")
    agent = Agent(model="m", tools=["read", shout], root=str(first), cache_dir=None)
    root_cmd = _run.builtin_commands()["/root"]
    root_cmd(agent, str(second))
    assert agent.root == str(second)
    assert agent.tools["shout"] is shout
    result = await agent.tools["read"].fn(path="f.txt")
    assert "in b" in str(result)


@pytest.mark.asyncio
async def test_root_updates_default_system_prompt_in_history(tmp_path: Path):
    from coreloop import Agent, default_system
    from coreloop.types import Usage

    first, second = tmp_path / "a", tmp_path / "b"
    first.mkdir()
    second.mkdir()
    tools = build_tools("read,ls", str(first))
    agent = Agent(
        model="m", tools=tools, root=str(first), system=default_system(tools, first), cache_dir=None
    )
    agent.start("hi")
    agent.append(Message(role="assistant", content="hello", usage=Usage()))
    _run.builtin_commands()["/root"](agent, str(second))
    head = agent.messages[0]
    assert head.role == "system"
    assert str(second.resolve()) in (head.content or "")
    assert str(first.resolve()) not in (head.content or "")


def test_root_keeps_custom_system_prompt(tmp_path: Path):
    from coreloop import Agent

    agent = Agent(model="m", tools=["read"], root=str(tmp_path), system="custom", cache_dir=None)
    (tmp_path / "x").mkdir()
    _run.builtin_commands()["/root"](agent, str(tmp_path / "x"))
    assert agent.system == "custom"


def test_root_rejects_missing_directory(tmp_path: Path):
    from coreloop import Agent

    agent = Agent(model="m", tools=["read"], root=str(tmp_path), cache_dir=None)
    out = _run.builtin_commands()["/root"](agent, str(tmp_path / "missing"))
    assert out == f"Not a directory: {tmp_path / 'missing'}"
    assert agent.root == str(tmp_path)


@pytest.mark.asyncio
async def test_failing_command_does_not_end_the_repl_and_slash_is_optional(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    inputs = iter(["/boom", "/one", "/plain x", "/quit"])
    monkeypatch.setattr(_run.typer, "prompt", lambda _label: next(inputs))

    def boom(_agent: Any, _arg: str) -> str:
        raise RuntimeError("oops")

    commands: dict[str, Any] = {"/boom": boom, "/one": lambda _a: "x", "plain": lambda _a, arg: arg}
    agent = _Agent(str(tmp_path))
    await _run.repl(cast("Any", agent), commands=commands)
    out = capsys.readouterr().out
    assert "Error in /boom: RuntimeError: oops" in out
    assert "Error in /one: TypeError" in out
    assert "/plain" in out
    assert agent.prompts == []


@pytest.mark.asyncio
async def test_help_lists_commands_with_docstrings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    inputs = iter(["/help", "/quit"])
    monkeypatch.setattr(_run.typer, "prompt", lambda _label: next(inputs))

    def usage(_agent: Any, _arg: str) -> str:
        """Show token usage.

        More detail that /help leaves out."""
        return ""

    commands: dict[str, Any] = {"/usage": usage, "/bare": lambda _a, _arg: "", "/new": None}
    await _run.repl(cast("Any", _Agent(str(tmp_path))), commands=commands)
    out = capsys.readouterr().out
    assert "/help" in out.split("Commands:")[1].splitlines()[0]
    assert re.search(r"^/quit +End the session \(also /exit, /q\)\.$", out, re.MULTILINE)
    assert re.search(r"^/model +Show the model and the endpoint's models", out, re.MULTILINE)
    assert re.search(r"^/usage +Show token usage\.$", out, re.MULTILINE)
    assert "/bare\n" in out
    assert "More detail" not in out
    assert "Start a new conversation." not in out


def test_header_lists_tools_agents_and_skills_apart(tmp_path: Path):
    from coreloop import tool

    @tool
    def shout(text: str) -> str:
        """Shout."""
        return text.upper()

    home = Path(os.environ["CORELOOP_HOME"]) / "skills"
    home.mkdir(parents=True)
    (home / "greet.md").write_text("---\ndescription: Say hi\n---\nHi.\n", encoding="utf-8")
    agent = _Agent(str(tmp_path))
    agent.tools = {t.name: t for t in build_tools(["read", "subagent", "shout"], tmp_path)}
    header = _run._default_header(cast("Any", agent))
    assert header.plain == (
        f"model=m  tools=read,shout  agents=subagent  skills=self,greet  root={tmp_path.resolve()}"
    )


def test_header_colours_keys_and_skips_highlighting(tmp_path: Path):
    from rich.console import Console

    agent = _Agent(str(tmp_path))
    agent.model = "qwen4-35B"
    header = _run._default_header(cast("Any", agent), "p")
    assert header.plain == "profile=p  model=qwen4-35B  skills=self"
    # no_color=False: Rich otherwise honours a NO_COLOR set in the environment.
    console = Console(force_terminal=True, color_system="truecolor", width=200, no_color=False)
    with console.capture() as cap:
        console.print(header, style=_theme.ACCENT, highlight=False)
    out = cap.get()
    assert "\x1b[38;2;209;154;102mmodel=\x1b[0m\x1b[38;2;97;175;239mqwen4-35B" in out  # key, value
    assert "\x1b[35m" not in out  # no repr highlighting (magenta values)


@pytest.mark.asyncio
async def test_clear_is_an_alias_of_new(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    inputs = iter(["hello", "/clear", "/quit"])
    monkeypatch.setattr(_run.typer, "prompt", lambda _label: next(inputs))
    agent = _Agent(str(tmp_path))
    agent.messages = [Message(role="user", content="old")]
    await _run.repl(cast("Any", agent))
    out = capsys.readouterr().out
    assert agent.messages == []
    assert "Started new conversation." in out
    assert agent.prompts == ["hello"]


@pytest.mark.asyncio
async def test_unknown_command_lists_commands_instead_of_chatting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    existing = tmp_path / "notes"
    existing.mkdir()
    inputs = iter(["/bogus", "/etc/hosts", "/bogus please", "/quit"])
    monkeypatch.setattr(_run.typer, "prompt", lambda _label: next(inputs))
    agent = _Agent(str(tmp_path))
    await _run.repl(cast("Any", agent))
    out = capsys.readouterr().out
    assert "Unknown command: /bogus. Commands: /quit  /new  /model" in out
    # A path or a sentence still goes to the model.
    assert agent.prompts == ["/etc/hosts", "/bogus please"]


@pytest.mark.asyncio
async def test_lone_word_naming_an_existing_path_goes_to_the_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    exists = _run.Path.exists  # other paths (the config file) keep their real answer
    monkeypatch.setattr(
        _run.Path, "exists", lambda self: str(self) in ("/tmp", "\\tmp") or exists(self)
    )
    inputs = iter(["/tmp", "/quit"])
    monkeypatch.setattr(_run.typer, "prompt", lambda _label: next(inputs))
    agent = _Agent(str(tmp_path))
    await _run.repl(cast("Any", agent))
    assert agent.prompts == ["/tmp"]


def test_command_output_styles_names_labels_values_and_warnings():
    def spans(line: str) -> list[tuple[str, str]]:
        t = _run._style_line(line)
        return [(t.plain[s.start : s.end], str(s.style)) for s in t.spans]

    name = f"bold {_theme.ACCENT}"
    assert spans("/help   List commands.") == [("/help", name)]
    assert spans("  read: Use this to read.") == [("read", name)]
    assert spans("Model: m  (/model <name> to change)") == [
        ("Model:", _theme.KEY),
        ("  (/model <name> to change)", _theme.DIM),
    ]
    assert str(_run._style_line("Not a directory: D:/nope").style) == _theme.WARN
    assert spans("Started new conversation.") == [("Started new conversation.", _theme.KEY)]


@pytest.mark.asyncio
async def test_failed_root_change_does_not_reprint_the_status_line(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    inputs = iter([f"/root {tmp_path / 'missing'}", "/quit"])
    monkeypatch.setattr(_run.typer, "prompt", lambda _label: next(inputs))
    agent = _Agent(str(tmp_path))
    await _run.repl(cast("Any", agent))
    out = capsys.readouterr().out
    assert "Not a directory:" in out
    assert out.count("model=m") == 1  # the startup header only


def test_redirected_output_is_utf8(monkeypatch: pytest.MonkeyPatch):
    import io

    from coreloop import cli

    raw = io.BytesIO()
    out = io.TextIOWrapper(raw, encoding="cp1252")  # a pipe on Windows
    monkeypatch.setattr(cli.sys, "stdout", out)
    cli._utf8_output()
    text = "check " + chr(0x2713) + " " + chr(0x2014) + " " + chr(0x4E2D)
    print(text)
    out.flush()
    assert raw.getvalue().decode("utf-8").strip() == text


def test_redirected_stderr_keeps_its_error_handler(monkeypatch: pytest.MonkeyPatch):
    import io

    from coreloop import cli

    err = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="backslashreplace")
    monkeypatch.setattr(cli.sys, "stderr", err)
    cli._utf8_output()
    assert (err.encoding, err.errors) == ("utf-8", "backslashreplace")
