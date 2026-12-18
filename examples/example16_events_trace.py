"""Example showing the event stream and JSONL tracing.

agent.events() runs the same loop as run() but yields typed events:

  RunStart -> (TurnStart -> Compacted? -> LLMDelta* -> LLMEnd
               -> (ToolStart* -> ToolEnd*)? -> TurnEnd)* -> RunEnd

ToolStart arrives before the tool runs; RunEnd says why the run ended and how
many tokens it used (also kept as agent.last_run). Agent(trace="file.jsonl")
writes every event except the token deltas to a file, and read_trace() loads it.

run this with

uv run examples/example16_events_trace.py
"""

import asyncio
from pathlib import Path

from coreloop import Agent, LLMDelta, MaxTurnsHook, ToolEnd, ToolStart, TurnEnd, read_trace

TRACE = "example16_trace.jsonl"


async def main() -> None:
    Path(TRACE).unlink(missing_ok=True)  # a trace file is appended to
    agent = Agent(
        model="qwen3.5:9b",
        tools=["ls", "grep"],
        root=".",
        hooks=MaxTurnsHook(6),
        trace=TRACE,
    )
    async for ev in agent.events("Find the files under src that define a class named Agent."):
        if isinstance(ev, LLMDelta):
            continue  # token-by-token text; skipped here
        if isinstance(ev, ToolStart):
            print(f"[turn {ev.turn}] -> {ev.call.function.name}({ev.call.function.arguments})")
        elif isinstance(ev, ToolEnd):
            flag = " (error)" if ev.result.is_error else ""
            print(
                f"[turn {ev.turn}] <- {ev.call.function.name}{flag}: {len(ev.result.content or '')} chars"
            )
        elif isinstance(ev, TurnEnd) and ev.done and ev.assistant:
            print(f"\n{ev.assistant.content}\n")

    end = agent.last_run
    if end:
        print(f"run {end.run_id[:8]} ended: {end.reason}, {end.usage.total_tokens} tokens")
    kinds = [row["kind"] for row in read_trace(TRACE)]
    print(f"{TRACE}: {len(kinds)} events, last = {kinds[-1]}")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
