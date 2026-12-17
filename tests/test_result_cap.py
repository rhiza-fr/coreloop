"""The one cap on tool results: sized to the window, cut with a marker, full text kept."""

import pytest

from coreloop import Agent
from coreloop._result_cap import cap_text, result_limit
from coreloop.tool_registry import ToolInfo
from coreloop.types import FunctionCall, ToolCall


def test_limit_scales_with_window():
    assert result_limit(None, 8192) == 1024 * 3
    assert result_limit(None, 65536) == 8192 * 3
    assert result_limit(None, 1_000_000) == 8192 * 3
    assert result_limit(None, None) == 8192 * 3
    assert result_limit(500, 1_000_000) == 1500


def test_short_text_unchanged():
    assert cap_text("abc", 10) == "abc"


def test_middle_keeps_head_and_tail():
    text = "H" * 500 + "M" * 1000 + "T" * 500
    out = cap_text(text, 100)
    assert out.startswith("H" * 60) and out.endswith("T" * 40)
    assert "M" not in out
    assert "of 2,000 chars (~667 tokens)" in out


def test_end_keeps_head_on_a_line_boundary():
    text = "".join(f"line {i}\n" for i in range(1000))
    out = cap_text(text, 100, "end")
    head, marker = out.rsplit("\n[", 1)
    assert head.endswith("\n") and text.startswith(head)
    assert "offset/limit" in marker


@pytest.mark.asyncio
async def test_agent_caps_and_keeps_full_output():
    big = "x" * 100_000
    info = ToolInfo("big", "", {"type": "object", "properties": {}}, lambda: big)
    agent = Agent(model="m", tools=[info], context_window=8192)
    [msg] = await agent.exec_tools([ToolCall(id="c1", function=FunctionCall(name="big"))])
    assert len(msg.content or "") < 3072 + 200  # the limit plus the marker
    assert msg.meta["full_output"] == big


@pytest.mark.asyncio
async def test_small_result_has_no_full_output():
    info = ToolInfo("small", "", {"type": "object", "properties": {}}, lambda: "ok")
    agent = Agent(model="m", tools=[info])
    [msg] = await agent.exec_tools([ToolCall(id="c1", function=FunctionCall(name="small"))])
    assert msg.content == "ok" and "full_output" not in msg.meta
