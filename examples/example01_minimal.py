"""Minimal example -- the simplest possible agent run.

run this with

uv run examples/example01_minimal.py what is your name?
"""

import asyncio
import sys

from coreloop import Agent


async def main(prompt: str) -> None:
    agent = Agent(
        model="qwen3.5:9b",
        # No base_url -> defaults to http://localhost:11434/v1 (Ollama)
    )

    # ask() runs the loop and returns the final answer; see example 6 for streaming
    print(await agent.ask(prompt))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python example01_minimal.py <prompt>", file=sys.stderr)
        sys.exit(1)
    try:
        asyncio.run(main(" ".join(sys.argv[1:])))
    except KeyboardInterrupt:
        pass
