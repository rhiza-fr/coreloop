"""REPL slash commands without an argument show the current value instead of chatting."""

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, cast

import pytest

from coreloop.cli import _run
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
    assert out.count("model=m\n") == 2  # startup header, then after /new
    assert out.count("model=other\n") == 2  # after /model other and /root; not bare /model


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
    assert "Available (enable with --tools): bash, edit, grep, python, web_fetch," in out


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
    assert agent.prompts == ["/new"]  # removed command goes to the model as text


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
    assert "/quit   End the session (also /exit, /q)." in out
    assert "/model  Show the model, or switch to another: /model <name>." in out
    assert "/usage  Show token usage.\n" in out
    assert "/bare\n" in out
    assert "More detail" not in out
    assert "Start a new conversation." not in out


def test_header_colours_keys_and_skips_highlighting(tmp_path: Path):
    from rich.console import Console

    agent = _Agent(str(tmp_path))
    agent.model = "qwen4-35B"
    header = _run._default_header(cast("Any", agent), "p")
    assert header.plain == "profile=p  model=qwen4-35B"
    console = Console(force_terminal=True, color_system="truecolor", width=200)
    with console.capture() as cap:
        console.print(header, style="cyan", highlight=False)
    out = cap.get()
    assert "\x1b[38;2;176;128;80mmodel=\x1b[0m\x1b[36mqwen4-35B" in out  # orange key, plain value
    assert "\x1b[35m" not in out  # no repr highlighting (magenta values)
