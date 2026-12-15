"""Ctrl-C ends the CLI with exit code 130 and no traceback."""

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from click import unstyle
from typer.testing import CliRunner

from coreloop.agent import Agent
from coreloop.cli import _run, app
from coreloop.types import Message


async def _interrupted_run(self: Agent, messages: list[Message]) -> AsyncIterator[Message]:
    raise KeyboardInterrupt
    yield  # pragma: no cover  # noqa: V201


@pytest.mark.parametrize("extra", [["-p", "hi"], []])
def test_ctrl_c_mid_run_exits_130(monkeypatch: pytest.MonkeyPatch, extra: list[str]):
    monkeypatch.setattr(Agent, "run", _interrupted_run)
    monkeypatch.setattr(_run.typer, "prompt", lambda _label: "hello")
    result = CliRunner().invoke(app, ["--model", "m", "--no-cache", *extra])
    assert result.exit_code == 130
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "Traceback" not in result.output


def test_cli_errors_reports_config_errors_without_traceback(capsys: pytest.CaptureFixture[str]):
    import typer

    from coreloop.cli import cli_errors

    with pytest.raises(typer.Exit) as info, cli_errors():
        raise KeyError("Unknown profile 'x'")
    assert info.value.exit_code == 1
    assert "Error: Unknown profile 'x'\n" in capsys.readouterr().err


def test_cli_errors_names_a_server_that_cannot_be_reached(capsys: pytest.CaptureFixture[str]):
    import httpx
    import typer

    from coreloop.cli import cli_errors

    agent = Agent(model="m", base_url="http://localhost:11434/v1")
    with pytest.raises(typer.Exit), cli_errors(agent):
        raise httpx.ConnectError("All connection attempts failed")
    err = capsys.readouterr().err
    assert "Error: cannot reach http://localhost:11434/v1" in err
    assert "core --profile" in err and "core config add" in err


def test_no_shell_completion_options():
    result = CliRunner().invoke(app, ["--install-completion"])
    assert result.exit_code == 2
    assert "No such option" in result.output


@pytest.mark.parametrize(("args", "expected"), [([], None), (["--inline"], False)])
def test_inline_overrides_the_fullscreen_setting(
    monkeypatch: pytest.MonkeyPatch, args: list[str], expected: bool | None
):
    seen: dict[str, Any] = {}

    async def fake_repl(agent: Any, **kwargs: Any) -> None:
        seen.update(kwargs)

    monkeypatch.setattr("coreloop.cli.repl", fake_repl)
    result = CliRunner().invoke(app, ["--model", "m", "--no-cache", "--tools", "", *args])
    assert result.exit_code == 0, result.output
    assert seen["fullscreen"] is expected


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--json"], "--json needs -p"),
        (["--resume", "a", "--session-id", "b"], "not both"),
        (["-p", "hi", "--session-id", "../up"], "is not a session name"),
        (["-p", "hi", "--session-id", "1"], "a position in the /resume list"),
        (["-p", "hi", "--resume", "no-such-session"], "no saved session 'no-such-session'"),
        (["-p", "-"], "stdin"),
    ],
)
def test_options_that_cannot_work_are_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, args: list[str], message: str
):
    monkeypatch.setenv("CORELOOP_HOME", str(tmp_path))
    result = CliRunner().invoke(app, ["--model", "m", "--no-cache", *args])
    assert result.exit_code == 1
    assert message in result.output


def test_one_shot_turns_continue_a_session(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("CORELOOP_HOME", str(tmp_path))
    sent: list[list[str | None]] = []

    async def run(self: Agent, messages: list[Message]) -> AsyncIterator[Message]:
        self.start(messages)
        sent.append([m.content for m in messages if m.role != "system"])
        if messages[-1].content == "fail":
            raise TimeoutError
        answer = Message(role="assistant", content=f"answer {len(sent)}")
        self.append(answer)
        yield answer

    monkeypatch.setattr(Agent, "run", run)
    base = ["--model", "m", "--no-cache", "--tools", "", "--system", "now"]

    def core(*args: str, stdin: str | None = None) -> Any:
        return CliRunner().invoke(app, [*base, *args], input=stdin)

    first = core("-p", "one", "--session-id", "bug1")
    saved = tmp_path / "sessions" / "bug1.jsonl"
    assert (first.exit_code, first.stdout) == (0, "answer 1\n")
    assert f"New session: {saved}" in first.stderr

    second = core("-p", "-", "--resume", "bug1", stdin="two\nlines \u00e9\n")
    assert (second.exit_code, second.stdout) == (0, "answer 2\n")
    assert sent[-1] == ["one", "answer 1", "two\nlines \u00e9"]

    # A failed turn is saved, and the next prompt replaces the unanswered one.
    assert core("-p", "fail", "--session-id", "bug1").exit_code == 1
    assert "fail" in saved.read_text(encoding="utf-8")
    third = core("-p", "three", "--session-id", "bug1", "--json")
    assert sent[-1] == ["one", "answer 1", "two\nlines \u00e9", "answer 2", "three"]
    assert len(third.stdout.splitlines()) == 2  # only this turn's messages

    core("-p", "alone")
    assert sent[-1] == ["alone"]
    assert list(saved.parent.iterdir()) == [saved]


def test_resume_hint_is_not_wrapped(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    home = tmp_path / ("long-directory-name-" * 5)
    monkeypatch.setenv("CORELOOP_HOME", str(home))
    inputs = iter(["hello", "/quit"])
    monkeypatch.setattr(_run.typer, "prompt", lambda _label: next(inputs))

    async def run(self: Agent, messages: list[Message]) -> AsyncIterator[Message]:
        self.start(messages)
        yield Message(role="assistant", content="done")

    monkeypatch.setattr(Agent, "run", run)
    result = CliRunner().invoke(app, ["--model", "m", "--no-cache"])
    assert result.exit_code == 0, result.output
    (saved,) = (home / "sessions").glob("*.jsonl")
    assert f"Session saved to {saved}" in result.output.splitlines()


def test_help_shows_inline_without_a_value():
    result = CliRunner().invoke(app, ["--help"], env={"COLUMNS": "200"})
    # Typer forces colour under GITHUB_ACTIONS, which splits "--inline" with escape codes.
    line = next(line for line in unstyle(result.output).splitlines() if "--inline" in line)
    assert "bool" not in line
    assert "[config.ui.core] fullscreen" in line


def test_no_fullscreen_option():
    result = CliRunner().invoke(app, ["--fullscreen"])
    assert result.exit_code == 2
    assert "No such option" in result.output


def test_unknown_tool_exits_1(monkeypatch: pytest.MonkeyPatch):
    result = CliRunner().invoke(app, ["--model", "m", "--no-cache", "--tools", "read,nope"])
    assert result.exit_code == 1
    assert "Unknown tool 'nope'" in result.output


def test_empty_tools_flag_disables_profile_tools(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    config = tmp_path / "coreloop.toml"
    config.write_text('[profiles.default]\nmodel = "m"\ntools = "read,ls"\n', encoding="utf-8")
    monkeypatch.setenv("CORELOOP_CONFIG", str(config))
    seen: list[set[str]] = []

    async def run(self: Agent, messages: list[Message]) -> AsyncIterator[Message]:
        seen.append(set(self.tools))
        yield Message(role="assistant", content="done")

    monkeypatch.setattr(Agent, "run", run)
    result = CliRunner().invoke(app, ["--no-cache", "--tools", "", "-p", "hi"])
    assert result.exit_code == 0, result.output
    assert seen == [set()]


def test_plugin_commands_reach_the_core_repl(monkeypatch: pytest.MonkeyPatch):
    from coreloop import cli

    inputs = iter(["/hi there", "/quit"])
    monkeypatch.setattr(_run.typer, "prompt", lambda _label: next(inputs))
    monkeypatch.setitem(cli.commands, "/hi", lambda _agent, arg: f"hi {arg}!")
    result = CliRunner().invoke(app, ["--model", "m", "--no-cache"])
    assert result.exit_code == 0
    assert "/hi" in result.output
    assert "hi there!" in result.output


@pytest.mark.parametrize("extra", [["-p", "hi"], []])
def test_lifespans_wrap_the_run_and_add_tools(monkeypatch: pytest.MonkeyPatch, extra: list[str]):
    from contextlib import asynccontextmanager

    from coreloop import cli
    from coreloop.tool_registry import ToolInfo

    events: list[str] = []
    seen: list[set[str]] = []

    @asynccontextmanager
    async def lifespan(agent: Agent, profile: dict):
        events.append("enter")
        agent.tools["extra"] = ToolInfo("extra", "An extra tool.", {"type": "object"}, str)
        try:
            yield
        finally:
            events.append("exit")

    async def run(self: Agent, messages: list[Message]) -> AsyncIterator[Message]:
        seen.append(set(self.tools))
        assert self.system is not None and "- extra: An extra tool." in self.system
        yield Message(role="assistant", content="done")

    inputs = iter(["hello", "/quit"])
    monkeypatch.setattr(Agent, "run", run)
    monkeypatch.setattr(_run.typer, "prompt", lambda _label: next(inputs))
    monkeypatch.setattr(cli, "lifespans", [lifespan])
    result = CliRunner().invoke(app, ["--model", "m", "--no-cache", "--tools", "ls", *extra])
    assert result.exit_code == 0, result.output
    assert events == ["enter", "exit"]
    assert seen == [{"ls", "extra"}]


def test_lifespan_exits_on_ctrl_c(monkeypatch: pytest.MonkeyPatch):
    from contextlib import asynccontextmanager

    from coreloop import cli

    exited: list[bool] = []

    @asynccontextmanager
    async def lifespan(_agent: Agent, _profile: dict):
        try:
            yield
        finally:
            exited.append(True)

    monkeypatch.setattr(Agent, "run", _interrupted_run)
    monkeypatch.setattr(cli, "lifespans", [lifespan])
    result = CliRunner().invoke(app, ["--model", "m", "--no-cache", "-p", "hi"])
    assert result.exit_code == 130
    assert exited == [True]
