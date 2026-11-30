"""Integration tests using httpx.MockTransport to simulate the API."""

import json

import httpx
import pytest

from coreloop import Agent, Message, tool
from coreloop._api_client import stream_chat
from coreloop.types import FunctionCall, ToolCall, _dump_messages

# -- SSE helpers ------------------------------------------------


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"


def _content_chunk(content: str, finish: bool = False) -> str:
    return _sse(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": content} if content else {},
                    "finish_reason": "stop" if finish else None,
                }
            ],
        }
    )


def _tool_call_chunks(name: str, args: str, call_id: str = "call_1") -> list[str]:
    return [
        _sse(
            {
                "id": "chatcmpl-2",
                "object": "chat.completion.chunk",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": call_id,
                                    "type": "function",
                                    "function": {"name": name, "arguments": ""},
                                }
                            ],
                        },
                        "finish_reason": None,
                    }
                ],
            }
        ),
        _sse(
            {
                "id": "chatcmpl-2",
                "object": "chat.completion.chunk",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": None,
                                    "type": None,
                                    "function": {"name": None, "arguments": args},
                                }
                            ],
                        },
                        "finish_reason": None,
                    }
                ],
            }
        ),
        _sse(
            {
                "id": "chatcmpl-2",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            }
        ),
    ]


def _done() -> str:
    return "data: [DONE]\n\n"


def _mock_client(*sse_lines: str) -> httpx.AsyncClient:
    """Create an AsyncClient backed by MockTransport that serves SSE lines."""

    async def handler(request: httpx.Request) -> httpx.Response:
        body = "".join(sse_lines).encode()
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream", "content-length": str(len(body))},
            content=body,
        )

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


# -- Client tests -----------------------------------------------


@pytest.mark.asyncio
async def test_stream_chat_text():
    """Simple text response yields progressive content, then final message."""
    lines = [_content_chunk("Hello", finish=False), _content_chunk(" world", finish=True), _done()]
    client = _mock_client(*lines)

    collected: list[Message] = []
    async for msg in stream_chat(
        base_url="http://test",
        api_key=None,
        model="m",
        messages=[Message(role="user", content="hi")],
        client=client,
    ):
        collected.append(msg)

    assert len(collected) >= 2  # progressive + final
    final = collected[-1]
    assert final.role == "assistant"
    assert final.content == "Hello world"
    assert final.tool_calls is None


@pytest.mark.asyncio
async def test_stream_chat_tool_calls():
    """Tool-call response yields a message with tool_calls populated."""
    lines = _tool_call_chunks("read", '{"path":"test.txt"}') + [_done()]
    client = _mock_client(*lines)

    collected: list[Message] = []
    async for msg in stream_chat(
        base_url="http://test",
        api_key=None,
        model="m",
        messages=[Message(role="user", content="read file")],
        client=client,
    ):
        collected.append(msg)

    final = collected[-1]
    assert final.role == "assistant"
    assert final.tool_calls is not None
    assert len(final.tool_calls) == 1
    assert final.tool_calls[0].function.name == "read"
    assert json.loads(final.tool_calls[0].function.arguments) == {"path": "test.txt"}


# -- Agent tests ------------------------------------------------


def test_agent_construct():
    """Agent constructs with stopped=False; stop() sets stopped=True."""
    agent = Agent(model="qwen3.5:9b")
    assert not agent.stopped

    agent.stop()
    assert agent.stopped


@pytest.mark.asyncio
async def test_registered_tool_executes():
    """A globally registered @tool is looked up by name and run via run_tool."""
    from coreloop._tool_execution import run_tool
    from coreloop.tool_registry import get_tool

    @tool(allow_override=True)
    async def read(path: str) -> str:
        return f"contents of {path}"

    info = get_tool("read")
    assert info is not None
    result = await run_tool(info, {"path": "foo.txt"}, timeout=5.0)
    assert result.content == "contents of foo.txt"


# -- Serialization test -----------------------------------------


def test_dump_messages():
    """_dump_messages produces correct dict format."""
    msgs = [
        Message(role="system", content="You are helpful."),
        Message(role="user", content="Hi"),
    ]
    dumped = _dump_messages(msgs)
    assert dumped == [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hi"},
    ]

    # With tool message
    msgs.append(Message(role="tool", content="result", tool_call_id="c1", name="read"))
    dumped = _dump_messages(msgs)
    assert dumped[2] == {"role": "tool", "content": "result", "tool_call_id": "c1", "name": "read"}


def test_dump_messages_empty_content():
    """A message with no content and no tool calls is sent with content "".

    Ollama's OpenAI endpoint returns 400 when content is missing and there
    are no tool calls (e.g. a thinking-only or truncated assistant turn).
    """
    dumped = _dump_messages([Message(role="assistant", content=None)])
    assert dumped == [{"role": "assistant", "content": ""}]

    # Tool-call turns keep content omitted, which the API accepts.
    tc = ToolCall(id="c1", function=FunctionCall(name="read", arguments="{}"))
    dumped = _dump_messages([Message(role="assistant", content=None, tool_calls=[tc])])
    assert "content" not in dumped[0]
