"""Example showing lifecycle hooks -- tool logging, timing, and usage tracking.

run this with

uv run examples/example08_hooks.py what files are in this project?
"""

import asyncio
import logging
import sys
import time
from typing import Any

from coreloop import Agent, AgentHooks, Message, ToolCall, Usage


class LoggingHook(AgentHooks):
    """Logs at all lifecycle events"""

    def __init__(self) -> None:
        self._log = logging.getLogger("coreloop.hooks")

    async def on_before_agent(self, agent: Agent) -> None:
        """Log the agent's model before the agent run starts."""
        self._log.debug("on_before_agent: model=%s", agent.model)

    async def on_after_agent(self, agent: Agent) -> None:
        """Log the number of messages in the agent's history after the run ends."""
        self._log.debug("on_after_agent: %d messages in history", len(agent.messages))

    async def on_before_turn(self, agent: Agent) -> None:
        """Log the start of a turn."""
        self._log.info("on_before_turn")

    async def on_after_turn(self, agent: Agent) -> None:
        """Log the end of a turn."""
        self._log.info("on_after_turn")

    async def on_before_llm(self, agent: Agent) -> Message | None:
        self._log.debug("on_before_llm: sending %d messages", len(agent.messages))
        return None  # None = proceed with the LLM call as normal

    async def on_after_llm(self, agent: Agent, message: Message) -> Message | None:
        tool_names = [tc.function.name for tc in (message.tool_calls or [])]
        if tool_names:
            self._log.debug("on_after_llm: tool_calls=%s", tool_names)
        else:
            preview = (message.content or "")[:80].replace("\n", " ")
            self._log.debug("on_after_llm: content=%r usage=%s", preview, message.usage)
        return None  # None = keep the LLM response unchanged

    async def on_stream_chunk(self, agent: Agent, chunk: Message) -> None:
        # fires for every partial chunk; log token count when available
        if chunk.usage and chunk.usage.completion_tokens:
            self._log.debug(
                "on_stream_chunk: %d completion tokens so far", chunk.usage.completion_tokens
            )

    async def on_before_tool(
        self, agent: Agent, name: str, args: dict[str, Any], call: ToolCall
    ) -> str | None:
        self._log.debug("on_before_tool: %s(%s)", name, args)
        return None  # None = execute the tool normally

    async def on_after_tool(
        self, agent: Agent, name: str, args: dict[str, Any], result: str, call: ToolCall
    ) -> str | None:
        self._log.debug("on_after_tool: %s -> %s", name, result[:120].replace("\n", " "))
        return None  # None = keep the tool result unchanged


class TimingHook(AgentHooks):
    def __init__(self) -> None:
        self._start = 0.0

    async def on_before_agent(self, agent: Agent) -> None:
        self._start = time.perf_counter()

    async def on_after_agent(self, agent: Agent) -> None:
        print(f"finished in {time.perf_counter() - self._start:.2f}s")


class UsageHook(AgentHooks):
    """Keeps track of LLM Call usage"""

    def __init__(self) -> None:
        self._usage = Usage()
        self._calls = 0

    async def on_after_llm(self, agent: Agent, message: Message) -> Message | None:
        self._calls += 1
        if message.usage:
            self._usage.prompt_tokens += message.usage.prompt_tokens
            self._usage.completion_tokens += message.usage.completion_tokens
            self._usage.total_tokens += message.usage.total_tokens
        return None  # None = don't modify the LLM response -- we're just observing usage

    async def on_after_agent(self, agent: Agent) -> None:
        print(
            f"LLM calls: {self._calls} | "
            f"prompt={self._usage.prompt_tokens} "
            f"completion={self._usage.completion_tokens} "
            f"total={self._usage.total_tokens} tokens"
        )


async def main(prompt: str) -> None:
    # Library loggers stay at WARNING; only this example's hook output is shown at DEBUG.
    logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(name)s: %(message)s")
    logging.getLogger("coreloop.hooks").setLevel(logging.DEBUG)
    agent = Agent(
        model="qwen3.5:9b",
        tools=["ls", "read", "grep"],
        root=".",
        # A list composes hooks in order; each one sees every event.
        hooks=[LoggingHook(), TimingHook(), UsageHook()],
    )

    print(await agent.ask(prompt))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python example08_hooks.py <prompt>", file=sys.stderr)
        sys.exit(1)
    try:
        asyncio.run(main(" ".join(sys.argv[1:])))
    except KeyboardInterrupt:
        pass
