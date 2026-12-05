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
