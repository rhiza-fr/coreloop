"""Example showing subagents -- agents used as tools, and forks driven from code.

Pattern 1: agent.as_tool(name, description) turns an agent into a tool. Each
call runs a fresh fork of it, so parallel calls do not share history. The
child is linked to the caller: its usage is added to the caller's run, its
events carry parent_run_id/depth (in the caller's trace if it has none of its
own), and stop()/abort() on the caller reach it. With schema=..., the tool
result's data is a validated instance.

Pattern 2: agent.fork() gives a child with the same settings and an empty
history; await child.ask(...) runs it from your own code.

Parallelism comes from the agent loop: tool calls in one LLM turn run
concurrently. The caller's tool_timeout bounds each subagent; max_depth (3 by
default) stops runaway recursion.

run this with

uv run examples/example12_subagents.py
"""

import asyncio

from pydantic import BaseModel

from coreloop import Agent, MaxTurnsHook, tool

MODEL = "qwen3.5:9b"


@tool
async def population(city: str) -> str:
    """Population of a city in millions."""
    return {"paris": "2.1", "tokyo": "14.0", "lagos": "15.4"}.get(city.lower(), "unknown")


class Facts(BaseModel):
    city: str
    population_millions: float


async def main() -> None:
    # --- Pattern 1: an agent as a tool, with a structured result ---
    print("=== as_tool ===")
    researcher = Agent(
        model=MODEL,
        system="Answer using the population tool.",
        tools=[population],
    )
    lead = Agent(
        model=MODEL,
        tools=[
            researcher.as_tool(
                "research",
                "Look up one city's population.",
                schema=Facts,
                # Each call runs a fork, and forks do not copy hooks: build them per call.
                hooks=lambda caller: MaxTurnsHook(3),
            )
        ],
        tool_timeout=120.0,  # bounds each subagent call
        system="Delegate lookups to the research tool, one call per city.",
        trace="subagents.jsonl",  # parent and child runs, linked by parent_run_id
    )
    print(await lead.ask("Which is biggest: Paris, Tokyo or Lagos?"))
    for m in lead.messages:
        if m.role == "tool":
            print(f"  [{m.name}] data={m.data!r}")
    if lead.last_run:
        print(f"  usage incl. subagents: {lead.last_run.usage.total_tokens} tokens")

    # --- Pattern 2: fork from code ---
    print("\n=== fork ===")
    summary = await lead.fork(tools=[], system="Be brief.").ask(
        "Summarise in one sentence why cities grow."
    )
    print(summary)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass  # Suppress traceback on Ctrl+C
