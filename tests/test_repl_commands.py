"""REPL slash commands without an argument show the current value instead of chatting."""

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, cast

import pytest

from coreloop.cli import _run
from coreloop.config import AgentConfig
from coreloop.types import Message


class _Agent:
    def __init__(self, root: str) -> None:
        self.messages: list[Message] = []
        self.model = "m"
        self.root = root
        self.prompts: list[str] = []

    async def run(self, messages: list[Message]) -> AsyncIterator[Message]:
        self.prompts.append(messages[-1].content or "")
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
    cfg = AgentConfig(model="m", root=str(tmp_path))
    await _run.repl(cast("Any", agent), cfg, "default", "read", None, 5)
    assert agent.prompts == []
    assert agent.model == "m"
    out = capsys.readouterr().out
    assert "Model: m" in out
    assert "Root: " in out
