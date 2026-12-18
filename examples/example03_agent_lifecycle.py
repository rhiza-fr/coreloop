"""Example showing agent lifecycle control -- MaxTurnsHook, stop(), and abort().

The agent loop has no built-in turn limit; you control it via:

  MaxTurnsHook(n)  -- stop cleanly after n turns (one LLM call + its tools)
  agent.stop()     -- request a clean exit after the current turn finishes
  agent.abort()    -- cancel immediately (on_after_agent hook is NOT called)
  agent.reset()    -- clear agent.messages and the stop flag (a prompt string
                      always starts fresh)

MaxTurnsHook resets its counter at on_before_agent, so reusing one instance
across multiple run() calls gives each run its own fresh budget.

run this with

uv run examples/example03_agent_lifecycle.py
"""

import asyncio

from coreloop import Agent, AgentHooks, LLMDelta, MaxTurnsHook, Message, ToolStart


class TurnPrinter(AgentHooks):
    """Print lifecycle progress: each turn start and when the agent finishes."""

    async def on_before_turn(self, agent: Agent) -> None:
        print(f"  [turn {agent.turn}] LLM call starting...")

    async def on_after_agent(self, agent: Agent) -> None:
        print(f"  agent finished -- {len(agent.messages)} messages in history")


async def main() -> None:
    # --- MaxTurnsHook: cap at 2 turns ---
    print("=== MaxTurnsHook(2) ===")
    agent = Agent(
        model="qwen3.5:9b",
        tools=["ls"],
        root=".",  # scopes filesystem tools to this directory (default: the current one)
        hooks=MaxTurnsHook(2),  # a single hook, or a list to compose several
    )
    print(await agent.ask("List every file, then summarise the project."))
    if agent.last_run:
        print(f"ended: {agent.last_run.reason}")  # "max_turns" if the cap was hit

    # --- Combining hooks: MaxTurnsHook + TurnPrinter ---
    print("\n=== MaxTurnsHook(3) + TurnPrinter ===")

    # A list of hooks runs them in order: TurnPrinter prints, MaxTurnsHook caps turns.
    agent = Agent(
        model="qwen3.5:9b",
        tools=["ls", "read"],
        root=".",
        hooks=[TurnPrinter(), MaxTurnsHook(3)],
    )
    print(await agent.ask("What does pyproject.toml contain?"))

    # --- Reusing one agent: continue a conversation, or start fresh ---
    print("\n=== continue, then start fresh ===")
    agent = Agent(model="qwen3.5:9b", hooks=TurnPrinter())
    print(f"run 1: {await agent.ask('What is 1 + 1?')}")

    # To continue, pass the history back with the next user message
    follow_up = [*agent.messages, Message(role="user", content="What did I ask you just before?")]
    print(f"run 2 (continued): {await agent.ask(follow_up)}")

    # A prompt string starts a fresh history; model, tools and hooks are kept.
    # agent.reset() clears agent.messages without running anything.
    print(f"run 3 (fresh): {await agent.ask('What did I ask you just before?')}")

    # --- stop(): the turn finishes (its tool results are in the history), then the run ends ---
    print("\n=== stop() ===")
    agent = Agent(model="qwen3.5:9b", tools=["ls"], root=".")
    async for ev in agent.events("List the files here, then describe the project."):
        if isinstance(ev, ToolStart):
            agent.stop("seen_enough")
    if agent.last_run:
        print(f"ended: {agent.last_run.reason}")  # "seen_enough" if a tool was called

    # --- abort(): cancel at once, here as soon as the reply starts ---
    print("\n=== abort() ===")
    agent = Agent(model="qwen3.5:9b")
    async for ev in agent.events("Write a long story."):
        if isinstance(ev, LLMDelta):
            agent.abort()
    if agent.last_run:
        print(f"ended: {agent.last_run.reason}")  # "aborted"


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
