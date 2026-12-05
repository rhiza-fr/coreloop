"""Tests for the one-shot CLI follow-up prompts after empty or code-only replies."""

from collections.abc import AsyncIterator
from typing import Any

import pytest

import coreloop.agent as agent_mod
from coreloop import Agent, Message
from coreloop.cli._run import _NUDGE_CODE, _NUDGE_EMPTY, once, turn_limit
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
    assert await once(_agent(tmp_path), "task")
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


@pytest.mark.asyncio
async def test_max_turns_stop_is_reported(monkeypatch, tmp_path, capsys):
    """A run cut short by max_turns says so instead of ending silently."""
    from coreloop import MaxTurnsHook
    from coreloop.types import FunctionCall, ToolCall

    async def fake_stream_chat(**_: Any) -> AsyncIterator[Message]:
        call = ToolCall(id="c", function=FunctionCall(name="read", arguments='{"path": "."}'))
        yield Message(role="assistant", tool_calls=[call], usage=Usage())

    monkeypatch.setattr(agent_mod, "stream_chat", fake_stream_chat)
    agent = _agent(tmp_path)
    agent.hooks = MaxTurnsHook(2)
    assert not await once(agent, "task")
    out = capsys.readouterr()
    assert out.out == ""
    assert "Stopped after 2 turns (max_turns)" in out.err


@pytest.mark.asyncio
async def test_empty_reply_is_reported(monkeypatch, tmp_path, capsys):
    """A run that still ends on an empty reply after the nudges says so."""
    _script(monkeypatch, ["", "", ""])
    assert not await once(_agent(tmp_path), "task")
    assert "empty reply" in capsys.readouterr().err


def test_turn_limit_zero_means_no_limit():
    assert turn_limit(0) is None
    assert turn_limit(-1) is None
    assert turn_limit(5) is not None
