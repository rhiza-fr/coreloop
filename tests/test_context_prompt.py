"""The REPL prompt shows context usage as '[used/window] You:'."""

from collections.abc import AsyncIterator
from typing import Any, cast

import pytest

from coreloop.cli import _run
from coreloop.types import Message, Usage


class _Agent:
    def __init__(self, served: int | None = None) -> None:
        self.messages: list[Message] = []
        self.model = "m"
        self.root = "."
        self.system: str | None = None
        self.tools: dict[str, Any] = {}
        self.last_run = None
        self.served_context_window: int | None = None
        self._served = served
        self.probes = 0

    async def discover_context_window(self) -> int | None:
        self.probes += 1
        self.served_context_window = self._served
        return self._served

    async def run(self, messages: list[Message]) -> AsyncIterator[Message]:
        reply = Message(
            role="assistant",
            content="hi",
            usage=Usage(prompt_tokens=1000, completion_tokens=24, total_tokens=1024),
        )
        self.messages = [*messages, reply]
        yield reply

    def reset(self) -> None:
        self.messages = []


@pytest.fixture
def prompts(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Plain-text prompt labels the REPL shows, one per input."""
    import re

    seen: list[str] = []
    inputs = iter(["hello", "/model other", "/quit"])

    def fake_prompt(label: str) -> str:
        seen.append(re.sub(r"\x1b\[[0-9;]*m", "", label))
        return next(inputs)

    monkeypatch.setattr(_run.typer, "prompt", fake_prompt)
    return seen


@pytest.mark.asyncio
async def test_served_window_and_last_reply_usage(prompts: list[str]):
    agent = _Agent(served=65536)
    await _run.repl(cast("Any", agent))
    assert prompts[0] == "[0.0k/64k] You"
    assert prompts[1] == "[1.0k/64k] You"
    assert agent.probes == 2  # once at start, once after /model


@pytest.mark.asyncio
async def test_no_window_known(prompts: list[str]):
    await _run.repl(cast("Any", _Agent()))
    assert prompts[0] == "You"
    assert prompts[1] == "[1.0k] You"


@pytest.mark.asyncio
async def test_usage_is_last_reply_not_run_total(prompts: list[str]):
    """A run with tool turns: only the last reply's usage counts, not the sum."""

    class Tooling(_Agent):
        async def run(self, messages: list[Message]) -> AsyncIterator[Message]:
            turns = [
                Message(role="assistant", usage=Usage(prompt_tokens=900, total_tokens=950)),
                Message(role="tool", content="x", tool_call_id="1"),
                Message(role="assistant", content="hi", usage=Usage(total_tokens=2048)),
            ]
            self.messages = [*messages, *turns]
            yield turns[-1]

    await _run.repl(cast("Any", Tooling(served=8192)))
    assert prompts[1] == "[2.0k/8.0k] You"
