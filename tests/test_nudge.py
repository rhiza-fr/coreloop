"""Tests for the one-shot CLI follow-up prompts after empty or code-only replies."""

from collections.abc import AsyncIterator
from typing import Any

import pytest

import coreloop.agent as agent_mod
from coreloop import Agent, Message
from coreloop.cli._run import _NUDGE_CODE, _NUDGE_EMPTY, once
from coreloop.cli._tools import build_tools
from coreloop.types import Usage


def _script(monkeypatch: pytest.MonkeyPatch, replies: list[str]) -> list[list[Message]]:
    """Make the LLM return *replies* in order; returns the message lists it was sent."""
    seen: list[list[Message]] = []

    async def fake_stream_chat(*, messages: list[Message], **_: Any) -> AsyncIterator[Message]:
        seen.append(list(messages))
        yield Message(role="assistant", content=replies[len(seen) - 1], usage=Usage())

    monkeypatch.setattr(agent_mod, "stream_chat", fake_stream_chat)
    return seen


def _agent(tmp_path, tools: str = "read,write") -> Agent:
    return Agent(model="m", system="s", tools=build_tools(tools, str(tmp_path)), cache_dir=None)


@pytest.mark.asyncio
async def test_empty_then_code_then_done(monkeypatch, tmp_path, capsys):
    seen = _script(monkeypatch, ["", "```python\nx = 1\n```", "Done."])
    await once(_agent(tmp_path), "task")
    assert len(seen) == 3
    assert seen[1][-1].content == _NUDGE_EMPTY
    assert seen[2][-1].content == _NUDGE_CODE
    assert [m.role for m in seen[2]] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert capsys.readouterr().out.strip() == "Done."


@pytest.mark.asyncio
async def test_nudges_are_bounded(monkeypatch, tmp_path):
    seen = _script(monkeypatch, ["", "", "", ""])
    await once(_agent(tmp_path), "task")
    assert len(seen) == 3  # first run plus two nudges


@pytest.mark.asyncio
async def test_no_code_nudge_without_write_tools(monkeypatch, tmp_path):
    seen = _script(monkeypatch, ["```python\nx = 1\n```"])
    await once(_agent(tmp_path, tools="read"), "task")
    assert len(seen) == 1
