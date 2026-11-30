"""Example combining code mode and subagents -- one script fans out to many subagents.

The lead agent has two tools: "python" (code mode) and "research", a subagent
made with as_tool(schema=Facts). Instead of one LLM turn per city, the lead can
write a single script that loops over the cities, calls research(task=...) for
each, parses the JSON it returns, and prints only the ranked result. So:

  - each research call is a fresh, linked subagent with its own tools;
  - every call from the script still passes through the lead's hooks (the
    budget below denies calls after the fifth);
  - the trace records the whole tree: the script's calls get ids <call>:<n>,
    and each subagent's RunStart names that id as parent_call_id;
  - last_run.usage includes the tokens spent by every subagent;
  - only the script's printed output enters the lead's context.

run this with

uv run examples/example21_orchestrator.py
"""

import asyncio
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from coreloop import Agent, AgentHooks, Deny, ToolCall, ToolDecision, read_trace, tool

MODEL = "qwen3.5:9b"
TRACE = Path("example21_trace.jsonl")
CITIES = ["Paris", "Tokyo", "Lagos", "Lima", "Cairo", "Oslo", "Dhaka"]

POPULATION = {"paris": 2.1, "tokyo": 14.0, "lagos": 15.4, "lima": 10.1, "cairo": 10.2,
              "oslo": 0.7, "dhaka": 10.3}  # fmt: skip
AREA_KM2 = {"paris": 105, "tokyo": 2194, "lagos": 1171, "lima": 2672, "cairo": 3085,
            "oslo": 454, "dhaka": 306}  # fmt: skip


@tool
async def population(city: str) -> str:
    """Population of a city in millions."""
    return str(POPULATION.get(city.lower(), "unknown"))


@tool
async def area(city: str) -> str:
    """Area of a city in square kilometres."""
    return str(AREA_KM2.get(city.lower(), "unknown"))


class Facts(BaseModel):
    city: str
    population_millions: float
    area_km2: float


class ResearchBudget(AgentHooks):
    """Deny research calls past a budget -- including calls made from scripts."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.used = 0

    async def on_before_tool(
        self, agent: Agent, name: str, args: dict[str, Any], call: ToolCall
    ) -> ToolDecision:
        if name != "research":
            return None
        self.used += 1
        print(f"  [{call.id}] research({args['task']!r})")
        if self.used > self.limit:
            return Deny(f"research budget of {self.limit} calls used up")
        return None


async def main() -> None:
    TRACE.unlink(missing_ok=True)
    researcher = Agent(
        model=MODEL,
        system="Look up the city's population and area with your tools.",
        tools=[population, area],
    )
    lead = Agent(
        model=MODEL,
        tools=[
            researcher.as_tool(
                "research",
                "Look up one city. Returns JSON: city, population_millions, area_km2.",
                schema=Facts,
            ),
            "python",
        ],
        hooks=ResearchBudget(limit=5),
        system=(
            "Use the python tool to call research once per city in a loop. research "
            "returns a JSON string: parse it with json.loads. A denied call raises "
            "ToolError; catch it and list that city as skipped. Use only research "
            "results, never your own knowledge."
        ),
        trace=TRACE,
    )
    answer = await lead.ask(
        f"Rank these cities by population density (people per km2): {', '.join(CITIES)}. "
        "Do it with one python script, not separate research calls."
    )
    print(f"\n{answer}\n")

    if lead.last_run:
        print(f"lead run: {lead.last_run.reason}, {lead.last_run.usage.total_tokens} tokens "
              "(subagents included)")  # fmt: skip
    runs = [row for row in read_trace(TRACE) if row["kind"] == "run_start"]
    print(f"{TRACE}: {len(runs)} runs")
    for row in runs:
        depth = row.get("depth", 0)
        parent = f" <- call {row['parent_call_id']}" if row.get("parent_call_id") else ""
        print(f"  {'  ' * depth}run {row['run_id'][:8]} depth={depth}{parent}")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
