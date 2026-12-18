"""Context window discovery: llama.cpp /props, Ollama /api/show, and Agent.discover_context_window."""

import httpx
import pytest

from coreloop import Agent
from coreloop._api_client import discover_context_window


def _client(routes: dict[tuple[str, str], object]) -> httpx.AsyncClient:
    """A client answering (method, path) from *routes* with JSON; anything else is a 404."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = routes.get((request.method, request.url.path))
        return httpx.Response(404) if body is None else httpx.Response(200, json=body)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


LLAMA_CPP = {("GET", "/props"): {"default_generation_settings": {"n_ctx": 65536}}}
OLLAMA = {("POST", "/api/show"): {"serving_context_length": 8192}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("routes", "base_url", "expected"),
    [
        (LLAMA_CPP, "http://srv:8080/v1", 65536),
        (LLAMA_CPP, "http://srv:8080", 65536),
        (OLLAMA, "http://srv:11434/v1/", 8192),
        ({}, "https://api.openai.com/v1", None),
        ({("GET", "/props"): {"default_generation_settings": {}}}, "http://srv/v1", None),
    ],
    ids=["llama.cpp", "llama.cpp-no-v1", "ollama", "openai", "no-n_ctx"],
)
async def test_discover(routes: dict, base_url: str, expected: int | None):
    async with _client(routes) as client:
        assert await discover_context_window(base_url, model="m", client=client) == expected


@pytest.mark.asyncio
async def test_ollama_show_names_the_model():
    seen: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.content)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        await discover_context_window("http://srv/v1", model="qwen3.5:9b", client=client)
    assert seen[-1] == b'{"model":"qwen3.5:9b"}'


@pytest.mark.asyncio
async def test_unreachable_server_is_none():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        assert await discover_context_window("http://srv/v1", client=client) is None


@pytest.mark.asyncio
async def test_slow_server_is_cut_off():
    import asyncio

    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        assert await discover_context_window("http://srv/v1", timeout=0.05, client=client) is None


@pytest.mark.asyncio
async def test_agent_records_served_window(monkeypatch: pytest.MonkeyPatch):
    async def fake(*_a: object, **_k: object) -> int:
        return 65536

    monkeypatch.setattr("coreloop.agent.discover_context_window", fake)
    agent = Agent(model="m", base_url="http://srv/v1")
    assert agent.served_context_window is None
    assert await agent.discover_context_window() == 65536
    assert agent.served_context_window == 65536
    assert agent.fork().served_context_window == 65536
    assert agent.fork(model="other").served_context_window is None


@pytest.mark.asyncio
async def test_configured_window_wins(monkeypatch: pytest.MonkeyPatch):
    async def fake(*_a: object, **_k: object) -> int:
        raise AssertionError("server asked")

    monkeypatch.setattr("coreloop.agent.discover_context_window", fake)
    agent = Agent(model="m", base_url="http://srv/v1", context_window=1_000_000)
    assert agent.served_context_window == 1_000_000
    assert await agent.discover_context_window() == 1_000_000
    assert agent.fork(model="other").served_context_window == 1_000_000


@pytest.mark.asyncio
async def test_invalid_url_gives_none():
    assert await discover_context_window("http://srv:port/v1") is None
