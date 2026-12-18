"""Example showing multi-turn conversation -- reusing message history across runs.

After a run, agent.messages holds the full history: system prompt, all
assistant turns, and all tool results. Pass it, plus the next user message, as
the starting messages of the next run to continue the conversation. A plain
prompt string (agent.ask("...")) always starts a fresh history.

run this with

uv run examples/example02_conversation.py
"""

import asyncio

from coreloop import Agent, Message


async def say(agent: Agent, user_input: str) -> str:
    """Continue the conversation with one user message; return the reply."""
    return await agent.ask([*agent.messages, Message(role="user", content=user_input)])


async def main() -> None:
    agent = Agent(
        model="qwen3.5:9b",
        system="You are a helpful assistant. Keep answers brief.",
        # system= becomes the first message when the history has no system message yet
    )

    # Turn 1 -- agent has no history yet
    reply = await say(agent, "My name is Alice. Remember that.")
    print(f"Turn 1: {reply}")

    # Turn 2 -- agent.messages now contains the first exchange
    reply = await say(agent, "What is my name?")
    print(f"Turn 2: {reply}")

    # Turn 3 -- full history carries forward
    reply = await say(agent, "How many messages have we exchanged so far?")
    print(f"Turn 3: {reply}")

    # agent.messages now holds the full multi-turn history (system + all exchanges)
    print(f"\n{len(agent.messages)} messages in history")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
