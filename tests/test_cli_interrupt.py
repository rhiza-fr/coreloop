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
