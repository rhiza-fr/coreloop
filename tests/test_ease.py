"""Tests for request retries, the opt-in cache default, and saving/loading history."""

import json
from pathlib import Path

import httpx
import pytest

from coreloop import (
    Agent,
    AgentConfig,
    ImagePart,
    Message,
    _api_client,
    load_messages,
    save_messages,
)
from coreloop._api_client import stream_chat
from coreloop.types import FunctionCall, ToolCall

_SSE = (
    "data: "
    + json.dumps({"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]})
    + "\n\ndata: [DONE]\n\n"
)


def _client(responses: list[httpx.Response | Exception]) -> tuple[httpx.AsyncClient, list[int]]:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        r = responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    return httpx.AsyncClient(transport=httpx.MockTransport(handler)), calls


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record retry delays instead of sleeping."""
    delays: list[float] = []

    async def fake_sleep(d: float) -> None:
        delays.append(d)

    monkeypatch.setattr(_api_client.asyncio, "sleep", fake_sleep)
    return delays


async def _final(client: httpx.AsyncClient, retries: int) -> Message:
    msgs = [
        m
        async for m in stream_chat(
            base_url="http://x/v1",
            api_key=None,
            model="m",
            messages=[Message(role="user", content="hi")],
            client=client,
            retries=retries,
        )
    ]
    return msgs[-1]


def _ok() -> httpx.Response:
    return httpx.Response(200, text=_SSE, headers={"content-type": "text/event-stream"})


@pytest.mark.asyncio
async def test_retries_5xx_then_succeeds(sleeps: list[float]):
    client, calls = _client([httpx.Response(503), httpx.Response(502), _ok()])
    assert (await _final(client, retries=2)).content == "ok"
    assert len(calls) == 3
    assert sleeps == [1.0, 2.0]


@pytest.mark.asyncio
async def test_retry_after_header_is_honoured(sleeps: list[float]):
    client, _ = _client([httpx.Response(429, headers={"retry-after": "7"}), _ok()])
    await _final(client, retries=1)
    assert sleeps == [7.0]


@pytest.mark.asyncio
async def test_connect_errors_are_retried(sleeps: list[float]):
    client, calls = _client([httpx.ConnectError("refused"), _ok()])
    assert (await _final(client, retries=1)).content == "ok"
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_client_errors_are_not_retried(sleeps: list[float]):
    client, calls = _client([httpx.Response(400, text="bad request"), _ok()])
    with pytest.raises(httpx.HTTPStatusError, match="HTTP 400"):
        await _final(client, retries=3)
    assert len(calls) == 1 and sleeps == []


@pytest.mark.asyncio
async def test_retries_exhausted_raises(sleeps: list[float]):
    client, calls = _client([httpx.Response(500), httpx.Response(500)])
    with pytest.raises(httpx.HTTPStatusError, match="HTTP 500"):
        await _final(client, retries=1)
    assert len(calls) == 2


def test_agent_cache_is_opt_in(tmp_path: Path):
    assert Agent(model="m")._cache is None
    assert AgentConfig(model="m").cache_dir is None
    assert Agent(model="m", cache_dir=tmp_path)._cache is not None
    assert Agent(model="m").max_retries == 2


def test_save_and_load_messages_round_trip(tmp_path: Path):
    history = [
        Message(role="system", content="sys"),
        Message(
            role="user",
            content="look",
            attachments=[ImagePart.from_url("https://x/y.png")],
            meta={"pinned": True},
        ),
        Message(
            role="assistant",
            tool_calls=[ToolCall(id="c1", function=FunctionCall(name="t", arguments="{}"))],
        ),
        Message(
            role="tool", content="r", tool_call_id="c1", name="t", data={"n": 1}, is_error=True
        ),
    ]
    path = tmp_path / "sub" / "history.jsonl"
    save_messages(history, path)
    assert load_messages(path) == history


def test_make_cache_expands_user(monkeypatch, tmp_path):
    """cache_dir="~/..." lands in the home directory, not a literal "~" folder."""
    from coreloop._cache import make_cache

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    cache = make_cache("~/llm-cache")
    try:
        assert (tmp_path / "llm-cache").is_dir()
    finally:
        cache.close()


def test_failed_save_keeps_the_previous_file(tmp_path):
    path = tmp_path / "chat.jsonl"
    save_messages([Message(role="user", content="kept")], path)

    def messages():
        yield Message(role="user", content="new")
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError):
        save_messages(messages(), path)
    assert [m.content for m in load_messages(path)] == ["kept"]
    assert list(tmp_path.iterdir()) == [path]
