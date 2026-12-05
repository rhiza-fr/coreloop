"""Ctrl-C ends the CLI with exit code 130 and no traceback."""

from collections.abc import AsyncIterator

import pytest
from typer.testing import CliRunner

from coreloop.agent import Agent
from coreloop.cli import _run, app
from coreloop.types import Message


async def _interrupted_run(self: Agent, messages: list[Message]) -> AsyncIterator[Message]:
    raise KeyboardInterrupt
    yield  # pragma: no cover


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


def test_unknown_tool_exits_1(monkeypatch: pytest.MonkeyPatch):
    result = CliRunner().invoke(app, ["--model", "m", "--no-cache", "--tools", "read,nope"])
    assert result.exit_code == 1
    assert "Unknown tool 'nope'" in result.output


def test_plugin_commands_reach_the_core_repl(monkeypatch: pytest.MonkeyPatch):
    from coreloop import cli

    inputs = iter(["/hi there", "/quit"])
    monkeypatch.setattr(_run.typer, "prompt", lambda _label: next(inputs))
    monkeypatch.setitem(cli.commands, "/hi", lambda _agent, arg: f"hi {arg}!")
    result = CliRunner().invoke(app, ["--model", "m", "--no-cache"])
    assert result.exit_code == 0
    assert "/hi" in result.output
    assert "hi there!" in result.output
