"""Example showing tool features: RunContext, ToolResult, sync tools, parallel_safe,
and changing the tool set between turns.

- A parameter annotated RunContext receives the agent, the ToolCall, run_id,
  turn and live usage. It is left out of the schema the LLM sees.
- Returning ToolResult(content, data, is_error) gives the LLM text and your
  code structured data; both land on the tool Message and the ToolEnd event.
- A plain def runs in a worker thread so it does not block the loop.
- @tool(parallel_safe=False) keeps a call from overlapping the agent's other
  unsafe calls.
- agent.tools is a dict: change it in on_before_turn to vary what is offered.

run this with

uv run examples/example17_tool_context.py
"""

import asyncio
import time

from coreloop import Agent, AgentHooks, RunContext, ToolResult, tool

LEDGER: list[str] = []


@tool
def slow_square(n: int) -> str:
    """Square a number (slowly, in a worker thread)."""
    time.sleep(0.2)
    return str(n * n)


@tool(parallel_safe=False)
async def record(entry: str, ctx: RunContext) -> ToolResult:
    """Append an entry to the ledger. Calls never overlap."""
    LEDGER.append(entry)
    return ToolResult(
        content=f"recorded #{len(LEDGER)}",
        data={"entry": entry, "turn": ctx.turn, "call_id": ctx.call.id},
    )


@tool
async def finish(summary: str, ctx: RunContext) -> str:
    """Call when the task is complete."""
    ctx.agent.stop("finished")  # reported as last_run.reason
    return "ok"


class OfferFinishLater(AgentHooks):
    """Only offer the finish tool from turn 2, to show a changing tool set."""

    async def on_before_turn(self, agent: Agent) -> None:
        if agent.turn >= 2:
            agent.tools.setdefault("finish", finish)
        else:
            agent.tools.pop("finish", None)


async def main() -> None:
    agent = Agent(
        model="qwen3.5:9b",
        tools=[slow_square, record],
        hooks=OfferFinishLater(),
        system="Use the tools. When done, call finish.",
    )
    await agent.ask("Square 12 and 13, record both results in the ledger, then finish.")
    for m in agent.messages:
        if m.role == "tool":
            print(f"[{m.name}] {m.content!r} data={m.data} error={m.is_error}")
    print("ledger:", LEDGER)
    if agent.last_run:
        print("ended:", agent.last_run.reason)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
