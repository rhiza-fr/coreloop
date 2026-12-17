"""Tests for make_web_tools: ImportError fallback, web_search, and web_fetch."""

import sys
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from coreloop.web_tools import make_web_tools


def _mock_client(*, json=None, text=None, headers=None, raise_for_status=None):
    """Return an AsyncClient context-manager mock."""
    response = AsyncMock()
    response.headers = headers or {}
    if json is not None:
        response.json = MagicMock(return_value=json)
    if text is not None:
        response.text = text
    response.raise_for_status = MagicMock(side_effect=raise_for_status)
    client = AsyncMock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=None)
    client.get = AsyncMock(return_value=response)
    return client


def _fetch_client(body: str | bytes, status: int = 200):
    """Return an AsyncClient factory whose requests all answer *body*."""
    real = httpx.AsyncClient
    transport = httpx.MockTransport(lambda _: httpx.Response(status, content=body))
    return lambda **kw: real(transport=transport, **kw)


# -- ImportError when html_to_markdown is absent --------------------------------


def test_make_web_tools_raises_import_error_without_html_to_markdown():
    with (
        patch.dict(sys.modules, {"html_to_markdown": None}),
        pytest.raises(ImportError, match="html-to-markdown"),
    ):
        make_web_tools()


# -- make_web_tools returns two ToolInfo objects --------------------------------


def test_make_web_tools_returns_two_tools():
    tools = make_web_tools()
    assert len(tools) == 2
    assert {t.name for t in tools} == {"web_search", "web_fetch"}


# -- web_search -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_web_search_returns_no_results():
    client = _mock_client(json={"results": []})
    with patch("coreloop.web_tools.httpx.AsyncClient", return_value=client):
        tool = next(
            t for t in make_web_tools(searxng_url="http://localhost:8080") if t.name == "web_search"
        )
        result = await tool.fn(query="test")
    assert result == "No results found."


@pytest.mark.asyncio
async def test_web_search_formats_results():
    client = _mock_client(
        json={
            "results": [
                {
                    "title": "Example",
                    "url": "https://example.com",
                    "content": "A snippet.",
                    "publishedDate": "2024-01-01",
                }
            ]
        }
    )
    with patch("coreloop.web_tools.httpx.AsyncClient", return_value=client):
        tool = next(
            t for t in make_web_tools(searxng_url="http://localhost:8080") if t.name == "web_search"
        )
        result = await tool.fn(query="test")
    assert "Example" in result
    assert "https://example.com" in result
    assert "A snippet." in result
    assert "2024-01-01" in result


@pytest.mark.asyncio
async def test_web_search_returns_error_on_exception():
    with patch("coreloop.web_tools.httpx.AsyncClient", side_effect=RuntimeError("network down")):
        tool = next(
            t for t in make_web_tools(searxng_url="http://localhost:8080") if t.name == "web_search"
        )
        result = await tool.fn(query="test")
    assert result.startswith("Error:")
    assert "network down" in result


@pytest.mark.asyncio
async def test_web_search_appends_config_hint_for_searxng_error():
    tool = next(t for t in make_web_tools(searxng_url=None) if t.name == "web_search")
    with patch.dict("os.environ", {"SEARXNG_URL": ""}):
        result = await tool.fn(query="test")
    assert ".coreloop/config.toml" in result


# -- web_fetch ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_web_fetch_returns_content():
    with patch("coreloop.web_tools.httpx.AsyncClient", _fetch_client("<h1>Hello world</h1>")):
        tool = next(t for t in make_web_tools() if t.name == "web_fetch")
        result = await tool.fn(url="https://example.com")
    assert "Hello world" in result


@pytest.mark.asyncio
async def test_web_fetch_respects_max_chars():
    with patch("coreloop.web_tools.httpx.AsyncClient", _fetch_client("<p>" + "x" * 500 + "</p>")):
        tool = next(t for t in make_web_tools(max_chars=100) if t.name == "web_fetch")
        result = await tool.fn(url="https://example.com")
    assert result.startswith("x" * 100)
    assert "more characters" in result
    assert "offset=100" in result


@pytest.mark.asyncio
async def test_web_fetch_default_cap_fits_the_context_window():
    ctx = MagicMock()
    ctx.agent.served_context_window = 400  # cap: 100 chars
    with patch("coreloop.web_tools.httpx.AsyncClient", _fetch_client("<p>" + "x" * 500 + "</p>")):
        tool = next(t for t in make_web_tools() if t.name == "web_fetch")
        result = await tool.fn(url="https://example.com", ctx=ctx)
    assert result.startswith("x" * 100) and "offset=100" in result


@pytest.mark.asyncio
async def test_web_fetch_offset_pages_through_a_long_page():
    with patch("coreloop.web_tools.httpx.AsyncClient", _fetch_client("<p>" + "x" * 500 + "</p>")):
        tool = next(t for t in make_web_tools(max_chars=100) if t.name == "web_fetch")
        result = await tool.fn(url="https://example.com", offset=500)
    assert result == "\n"  # past the text: just the conversion's trailing newline, no tail marker


@pytest.mark.asyncio
async def test_web_fetch_limit_below_max_chars():
    with patch("coreloop.web_tools.httpx.AsyncClient", _fetch_client("<p>" + "x" * 500 + "</p>")):
        tool = next(t for t in make_web_tools(max_chars=100) if t.name == "web_fetch")
        result = await tool.fn(url="https://example.com", offset=10, limit=20)
    assert result.startswith("x" * 20)
    assert "offset=30" in result


@pytest.mark.asyncio
async def test_web_fetch_limit_is_clamped_to_max_chars():
    with patch("coreloop.web_tools.httpx.AsyncClient", _fetch_client("<p>" + "x" * 500 + "</p>")):
        tool = next(t for t in make_web_tools(max_chars=100) if t.name == "web_fetch")
        result = await tool.fn(url="https://example.com", limit=1_000_000)
    assert result.startswith("x" * 100)


@pytest.mark.asyncio
async def test_web_fetch_returns_error_on_exception():
    with patch("coreloop.web_tools.httpx.AsyncClient", side_effect=RuntimeError("timeout")):
        tool = next(t for t in make_web_tools() if t.name == "web_fetch")
        result = await tool.fn(url="https://example.com")
    assert result.startswith("Error:")
    assert "timeout" in result


@pytest.mark.asyncio
async def test_web_fetch_caps_a_body_without_content_length():
    async def endless():
        while True:
            yield b"x" * 65536

    real = httpx.AsyncClient
    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=endless()))
    with patch(
        "coreloop.web_tools.httpx.AsyncClient", lambda **kw: real(transport=transport, **kw)
    ):
        tool = next(t for t in make_web_tools(max_chars=2_000_000) if t.name == "web_fetch")
        result = await tool.fn(url="https://example.com", extract_mode="raw")
    assert len(result) == 1_000_000


@pytest.mark.asyncio
async def test_web_fetch_reports_http_errors():
    with patch("coreloop.web_tools.httpx.AsyncClient", _fetch_client("gone", status=404)):
        tool = next(t for t in make_web_tools() if t.name == "web_fetch")
        result = await tool.fn(url="https://example.com")
    assert result.startswith("Error:") and "404" in result


def test_the_bundled_config_keeps_the_context_window_cap_of_web_fetch():
    """An explicit max_chars turns off the cap at a quarter of the context window."""
    import tomllib
    from pathlib import Path

    import coreloop

    bundled = Path(coreloop.__file__).parent / ".coreloop.toml"
    config = tomllib.loads(bundled.read_text(encoding="utf-8"))
    assert "max_chars" not in config["config"]["tool"].get("web_fetch", {})
