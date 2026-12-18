"""Example: use the tools of an MCP server.

connect() starts each server (or reaches it over HTTP), keeps the sessions open for
the async with block, and yields the server's tools as ordinary coreloop tools named
<server>__<tool>. This one launches the reference time server with uvx.

In the core CLI, configure servers instead of writing code (see docs/tools.md, MCP servers):

    [config.mcp.servers.time]
    command = "uvx"
    args = ["mcp-server-time"]

run this with

uv run --extra mcp examples/example24_mcp.py
"""

import asyncio

from coreloop import Agent
from coreloop.mcp import connect

SERVERS = {"time": {"command": "uvx", "args": ["mcp-server-time"]}}


async def main() -> None:
    async with connect(SERVERS) as tools:
        print("tools:", ", ".join(t.name for t in tools))
        # The default profile in ~/.coreloop/config.toml supplies the model and base_url.
        agent = Agent.from_profile(
            "default", tools=tools, system="Answer briefly, using the tools for facts."
        )
        print(await agent.ask("What time is it in Tokyo right now?"))


if __name__ == "__main__":
    asyncio.run(main())
