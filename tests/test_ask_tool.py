"""The ask_user tool: asks through the front end's asker, or says no one can be asked."""

import pytest

from coreloop import build_tools, default_system, make_ask_tool
from coreloop.tools.ask import AskUser
from coreloop.types import ToolError


@pytest.mark.asyncio
async def test_ask_user_passes_question_and_options_and_returns_the_answer():
    asked: list[tuple[str, list[str]]] = []

    async def asker(question: str, options: list[str]) -> str | None:
        asked.append((question, options))
        return options[1] if options else None

    tool = make_ask_tool(asker)
    assert await tool.fn("Which file?", ["a.py", "b.py"]) == "b.py"
    assert "dismissed" in await tool.fn("Anything else?")
    assert asked == [("Which file?", ["a.py", "b.py"]), ("Anything else?", [])]
    assert await tool.fn("Many?", [str(i) for i in range(12)]) == "1"
    assert len(asked[-1][1]) == 9


@pytest.mark.asyncio
async def test_without_an_asker_the_model_decides_itself():
    result = await make_ask_tool().fn("Which file?")
    assert isinstance(result, ToolError) and "decide yourself" in result


def test_built_by_name_found_on_the_agent_and_named_in_the_system_prompt():
    tools = build_tools(["read", "ask_user"])
    agent = type("A", (), {"tools": {t.name: t for t in tools}})()
    owner = AskUser.of(agent)
    assert owner is not None and owner.asker is None
    system = default_system(tools)
    assert "ask_user" in system and "make sense on its own" in system
