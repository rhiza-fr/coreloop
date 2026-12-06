"""A small stdio MCP server for tests (run as a script)."""

import os
import sys
from typing import TypedDict

from mcp.server import MCPServer

server = MCPServer("test")


class Sum(TypedDict):
    sum: int


@server.tool()
def echo(text: str) -> str:
    """Return the text unchanged."""
    return text


@server.tool()
def add(a: int, b: int) -> Sum:
    """Add two numbers."""
    return Sum(sum=a + b)


@server.tool()
def fail() -> str:
    """Always fails."""
    raise RuntimeError("boom")


@server.tool()
def crash() -> str:
    """Exit the server process."""
    os._exit(1)


if __name__ == "__main__":
    if sys.argv[1:2] == ["http"]:  # mcp_test_server.py http PORT
        server.run("streamable-http", port=int(sys.argv[2]))
    else:
        server.run()
