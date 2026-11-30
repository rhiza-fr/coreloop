"""Example showing code mode -- the model writes one Python script instead of many
tool calls.

Add the built-in "python" tool (or make_code_tool()) next to other tools. The
script runs in a separate Python process; every other tool is a function in
it, and each call goes back through the agent's normal pipeline, so hooks such
as the policy below still see and can deny every call. Only printed output
returns to the LLM, which keeps large intermediate results out of context.

Not a sandbox: the script itself runs with your privileges. Enable it only
where you would enable bash.

run this with

uv run examples/example20_code_mode.py
"""

import asyncio
from typing import Any

from coreloop import Agent, AgentHooks, Deny, ToolCall, ToolDecision, tool

STOCK = {"apples": 12, "pears": 0, "plums": 7, "figs": 3, "kiwis": 0, "limes": 25}


@tool
async def list_items() -> str:
    """List the item names in the warehouse, comma-separated."""
    return ",".join(STOCK)


@tool
async def stock_level(item: str) -> str:
    """Units in stock for one item."""
    return str(STOCK[item])


class NoLimes(AgentHooks):
    """A policy hook: applies to calls made from scripts too."""

    async def on_before_tool(
        self, agent: Agent, name: str, args: dict[str, Any], call: ToolCall
    ) -> ToolDecision:
        print(f"  [{call.id}] {name}({args})")
        if name == "stock_level" and args.get("item") == "limes":
            return Deny("limes are confidential")
        return None


async def main() -> None:
    agent = Agent(
        model="qwen3.5:9b",
        tools=[list_items, stock_level, "python"],
        hooks=NoLimes(),
        system="Prefer the python tool when a task needs several tool calls.",
    )
    answer = await agent.ask(
        "Which items are out of stock, and what is the total stock of the rest? "
        "Skip any item you are not allowed to see."
    )
    print(answer)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
