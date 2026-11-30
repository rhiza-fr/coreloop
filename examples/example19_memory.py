"""Example showing context management with prepare_messages, Message.meta, and
saving/loading history.

prepare_messages(agent, messages) returns the list actually sent to the LLM;
the stored history stays complete. This hook keeps the system prompt, any
message tagged meta={"pinned": True}, and the last N messages, without
splitting a tool call from its results. save_messages()/load_messages()
persist a conversation as JSONL so it can be resumed later.

run this with

uv run examples/example19_memory.py
"""

import asyncio
from pathlib import Path

from coreloop import Agent, AgentHooks, Message, load_messages, save_messages

HISTORY = Path("example19_history.jsonl")


class KeepLastN(AgentHooks):
    """Send the system prompt, pinned messages, and the last *n* messages."""

    def __init__(self, n: int) -> None:
        self.n = n

    async def prepare_messages(self, agent: Agent, messages: list[Message]) -> list[Message] | None:
        if len(messages) <= self.n + 1:
            return None
        start = len(messages) - self.n
        while start < len(messages) and messages[start].role == "tool":
            start -= 1  # keep tool results with the assistant message that called them
        head = [m for m in messages[:start] if m.role == "system" or m.meta.get("pinned")]
        return head + messages[start:]


async def main() -> None:
    agent = Agent(model="qwen3.5:9b", system="You are terse.", hooks=KeepLastN(4))
    history = load_messages(HISTORY) if HISTORY.exists() else []
    if not history:
        history = [
            Message(role="user", content="My name is Ada. Remember it.", meta={"pinned": True})
        ]
    for question in ["Name three prime numbers.", "Name three colours.", "What is my name?"]:
        await agent.ask([*history, Message(role="user", content=question)])
        history = agent.messages
        print(f"Q: {question}\nA: {history[-1].content}\n")
    save_messages(history, HISTORY)
    print(f"saved {len(history)} messages to {HISTORY}; run again to continue")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
