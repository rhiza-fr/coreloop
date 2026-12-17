"""Optional web tools: ``web_search`` and ``web_fetch``.

Requires the ``web`` extra: ``pip install coreloop[web]``
"""

import html as _html
import os
import re
from typing import Literal

import httpx

from .tool_registry import RunContext, ToolInfo
from .tools._shared import _fail, _make_tool_info

_DEFAULT_TIMEOUT = 15.0
_MAX_CONTENT_BYTES = 1_000_000
_MAX_MARKDOWN_CHARS = 100_000
_MAX_RAW_CHARS = 50_000


def _searxng_base(override: str | None) -> str:
    url = override or os.environ.get("SEARXNG_URL", "")
    if not url:
        raise RuntimeError("SearXNG URL not configured (set SEARXNG_URL env var)")
    return url.rstrip("/")


def _metadata(html_content: str) -> str:
    meta: dict[str, str] = {}
    if m := re.search(r"<title[^>]*>(.*?)</title>", html_content, re.IGNORECASE | re.DOTALL):
        meta["title"] = _html.unescape(m.group(1).strip())
    if m := re.search(
        r'<meta[^>]*name=["\']description["\'][^>]*content=["\']([^"\']*)["\']',
        html_content,
        re.IGNORECASE,
    ):
        meta["description"] = _html.unescape(m.group(1).strip())
    for prop, value in re.findall(
        r'<meta[^>]*property=["\']og:(\w+)["\'][^>]*content=["\']([^"\']*)["\']',
        html_content,
        re.IGNORECASE,
    ):
        meta[f"og_{prop}"] = _html.unescape(value.strip())
    return "\n".join(f"{k}: {v}" for k, v in meta.items())


def make_web_tools(searxng_url: str | None = None, max_chars: int | None = None) -> list[ToolInfo]:
    """Build web search and fetch tools.

    Parameters
    ----------
    searxng_url:
        Base URL of your SearXNG instance. Falls back to ``SEARXNG_URL`` env var.
    max_chars:
        Cap on the text ``web_fetch`` returns. Default: 100 000 chars for markdown,
        50 000 for raw, and at most one char per four tokens of the context window
        the server reports (16 000 chars for 64k), since link-heavy pages run near
        one char per token.
    """
    try:
        from html_to_markdown import convert as _convert
    except ImportError as exc:
        raise ImportError(
            "Web tools require 'html-to-markdown'. Install with: pip install coreloop[web]"
        ) from exc

    async def web_search(
        query: str,
        max_results: int = 5,
        domain_filter: str | None = None,
        recency: Literal["all_time", "day", "week", "month", "year"] = "all_time",
    ) -> str:
        """Use this to find information on the web. Returns titles, URLs, and snippets for relevant pages.

        Parameters
        ----------
        query:
            Search query string.
        max_results:
            Maximum number of results to return.
        domain_filter:
            Restrict results to a specific domain (e.g. ``"github.com"``).
        recency:
            Time filter: ``all_time``, ``day``, ``week``, ``month``, or ``year``.
        """
        try:
            base = _searxng_base(searxng_url)
            q = f"site:{domain_filter} {query}" if domain_filter else query
            params: dict[str, str | int] = {"q": q, "format": "json", "categories": "general"}
            if recency != "all_time":
                params["time_range"] = recency
            async with httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT) as client:
                r = await client.get(f"{base}/search", params=params)
                r.raise_for_status()
                data = r.json()
        except Exception as exc:  # noqa: BLE001 -- any search failure becomes a tool error string
            msg = str(exc)
            if "SearXNG URL not configured" in msg:
                msg += " or set [config.tool.web_search] url in ~/.coreloop/config.toml"
            return _fail(f"Error: {msg}")

        results = data.get("results", [])[:max_results]
        if not results:
            return "No results found."

        lines: list[str] = []
        for item in results:
            lines.append(f"**{item.get('title', '')}**")
            lines.append(item.get("url", ""))
            if snippet := item.get("content", ""):
                lines.append(snippet)
            if date := item.get("publishedDate"):
                lines.append(f"Published: {date}")
            lines.append("")
        return "\n".join(lines).rstrip()

    async def web_fetch(
        url: str,
        extract_mode: Literal["markdown", "raw", "metadata"] = "markdown",
        offset: int = 0,
        limit: int | None = None,
        ctx: RunContext = None,  # ty: ignore[invalid-parameter-default]
    ) -> str:
        """Use this to read a specific web page when you already have its URL. Long pages are cut off at max_chars; use offset to page through the rest.

        Parameters
        ----------
        url:
            HTTP/HTTPS URL to fetch.
        extract_mode:
            How to extract content: ``markdown`` (default), ``raw`` (HTML), or ``metadata``
            (only the title, description and ``og:`` tags).
        offset:
            Character offset to start returning content from, for paging through long pages.
        limit:
            Maximum number of characters to return. Defaults to the configured max_chars.
        """
        try:
            async with (
                httpx.AsyncClient(
                    timeout=_DEFAULT_TIMEOUT,
                    follow_redirects=True,
                    headers={"User-Agent": "coreloop/web (https://github.com/rhiza-fr/coreloop)"},
                ) as client,
                client.stream("GET", url) as r,
            ):
                r.raise_for_status()
                body = bytearray()
                async for chunk in r.aiter_bytes():
                    body += chunk
                    if len(body) >= _MAX_CONTENT_BYTES:  # also without content-length
                        break
                page_html = body[:_MAX_CONTENT_BYTES].decode(r.encoding or "utf-8", "replace")
        except Exception as exc:  # noqa: BLE001 -- any fetch failure becomes a tool error string
            return _fail(f"Error: {exc}")

        cap = limit if limit is not None else (max_chars or _MAX_MARKDOWN_CHARS)
        if extract_mode == "raw":
            text, default_cap = page_html, max_chars or _MAX_RAW_CHARS
        elif extract_mode == "metadata":
            return _metadata(page_html)
        else:
            text, default_cap = _convert(page_html).content or "", max_chars or _MAX_MARKDOWN_CHARS
        window = ctx.agent.served_context_window if ctx is not None else None
        if max_chars is None and window:
            default_cap = min(default_cap, window // 4)  # keep one page from filling the context
        cap = min(cap, default_cap)  # a limit above the configured max is clamped
        start = max(0, offset)
        page = text[start : start + cap]
        if len(text) > start + len(page):
            page += f"\n\n[... {len(text) - start - len(page)} more characters; call again with offset={start + len(page)}]"
        return page

    fetch = _make_tool_info(web_fetch, truncate="end")
    cap = (
        f"{max_chars}"
        if max_chars
        else f"{_MAX_MARKDOWN_CHARS} ({_MAX_RAW_CHARS} for raw), less for a small context window"
    )
    fetch.parameters["properties"]["limit"]["description"] = (
        f"Maximum number of characters to return (default and at most {cap})."
    )
    return [_make_tool_info(web_search, truncate="end"), fetch]
