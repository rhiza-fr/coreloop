"""HTTP streaming client and the pluggable :class:`Backend` seam.

A *backend* owns everything provider-specific: the endpoint path, auth headers,
request-body shape (message + tool serialization), and the wire-stream parser
that turns raw response lines into canonical ``Message`` objects.  ``stream_chat``
is the shared shell around any backend -- it owns the httpx connection, response
caching, timing, and HTTP error handling.

Only one backend ships today (:class:`OpenAIBackend`, OpenAI-compatible chat
completions).  Adding another provider means implementing the ``Backend``
methods; nothing else in the agent loop needs to change.

Note: Ollama via the OpenAI endpoint does not stream thinking models. They
arrive at the end.
"""

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Any, Protocol

import httpx
from pydantic import BaseModel

from ._cache import request_key
from .structured import to_strict_schema
from .tool_registry import ToolInfo
from .types import FunctionCall, Message, ToolCall, Usage, _dump_messages

logger = logging.getLogger("coreloop.api")


class Backend(Protocol):
    """Provider-specific request shaping and stream parsing.

    Implement these methods to add a provider. The agent loop and
    ``stream_chat`` shell are backend-agnostic.
    """

    def endpoint(self, base_url: str) -> str:
        """Return the full URL to POST to."""
        ...

    def headers(self, api_key: str | None) -> dict[str, str]:
        """Return request headers (content type, accept, auth)."""
        ...

    def build_body(
        self,
        model: str,
        messages: list[Message],
        tools: list[ToolInfo] | None,
        extra: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Serialize canonical messages + tools into the provider's request body."""
        ...

    def response_format(self, schema: type[BaseModel]) -> dict[str, Any]:
        """Return body fields that constrain output to *schema*, or {} if unsupported."""
        ...

    def parse_stream(
        self, resp: httpx.Response, model: str, usage: Usage | None
    ) -> AsyncIterator[Message]:
        """Parse the streaming response into progressively richer ``Message`` objects.

        Yields ``partial=True`` messages as content/reasoning stream in, and
        exactly one final ``partial=False`` message (with ``usage`` populated)
        at the end. ``duration`` is left unset -- the shell attaches wall-clock
        timing. If *usage* is given, token counts are accumulated into it.
        """
        ...


def _tool_schemas(tools: list[ToolInfo] | None) -> list[dict[str, Any]] | None:
    """Wrap tools in the OpenAI ``{type: function, function: {...}}`` schema."""
    if not tools:
        return None
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            },
        }
        for t in tools
    ]


class OpenAIBackend:
    """OpenAI-compatible chat-completions backend (the default)."""

    _CHAT_PATH = "/chat/completions"
    _PROTECTED = frozenset({"model", "messages", "stream", "tools", "stream_options"})

    def endpoint(self, base_url: str) -> str:
        """Return the full chat-completions URL for the given base URL."""
        return f"{base_url.rstrip('/')}{self._CHAT_PATH}"

    def headers(self, api_key: str | None) -> dict[str, str]:
        """Return content-type, accept, and optional Bearer auth headers."""
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def build_body(
        self,
        model: str,
        messages: list[Message],
        tools: list[ToolInfo] | None,
        extra: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Serialize messages and tools into an OpenAI-compatible request body."""
        body: dict[str, Any] = {
            "model": model,
            "messages": _dump_messages(messages),
            "stream": True,
        }
        schemas = _tool_schemas(tools)
        if schemas:
            body["tools"] = schemas
        body["stream_options"] = {"include_usage": True}
        if extra:
            for k, v in extra.items():
                if k not in self._PROTECTED:
                    body[k] = v
        return body

    def response_format(self, schema: type[BaseModel]) -> dict[str, Any]:
        """Return the ``response_format`` body fragment constraining output to *schema*."""
        return {
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "strict": True,
                    "schema": to_strict_schema(schema),
                },
            }
        }

    async def parse_stream(
        self, resp: httpx.Response, model: str, usage: Usage | None
    ) -> AsyncIterator[Message]:
        """Parse an OpenAI SSE stream into progressive then final Message objects."""
        accumulated_content: str | None = ""
        accumulated_reasoning: str | None = ""
        accumulated_tool_calls: list[ToolCall] | None = None
        # For incremental tool-call building: index -> partial ToolCall
        partials: dict[int, dict[str, Any]] = {}
        captured_usage: Usage | None = None
        # Assembled on finish_reason; held until [DONE] so usage chunk can arrive first
        pending_message: Message | None = None

        async for line in resp.aiter_lines():
            line = line.strip()
            if not line or not line.startswith("data: "):
                continue
            payload = line.removeprefix("data: ")
            if payload == "[DONE]":
                break

            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                continue

            # --- usage (arrives in a separate no-choices chunk after finish_reason) ---
            if chunk.get("usage"):
                u = chunk["usage"]
                pt = u.get("prompt_tokens", 0)
                ct = u.get("completion_tokens", 0)
                tt = u.get("total_tokens", 0)
                captured_usage = Usage(prompt_tokens=pt, completion_tokens=ct, total_tokens=tt)
                if usage is not None:
                    usage.prompt_tokens += pt
                    usage.completion_tokens += ct
                    usage.total_tokens += tt

            choices = chunk.get("choices", [])
            if not choices:
                continue

            delta = choices[0].get("delta", {})
            finish_reason = choices[0].get("finish_reason")

            # --- reasoning delta (thinking tokens, streamed as partials) ---
            reasoning_delta = delta.get("reasoning") or delta.get("reasoning_content")
            if reasoning_delta:
                accumulated_reasoning = (accumulated_reasoning or "") + reasoning_delta
                yield Message(
                    role="assistant",
                    content=accumulated_content or None,
                    reasoning=accumulated_reasoning,
                    partial=True,
                    model=model,
                )

            # --- content delta ---
            if delta.get("content"):
                accumulated_content = (accumulated_content or "") + delta["content"]
                yield Message(
                    role="assistant",
                    content=accumulated_content,
                    reasoning=accumulated_reasoning or None,
                    partial=True,
                    model=model,
                )

            # --- tool call deltas ---
            raw_tool_calls = delta.get("tool_calls")
            if raw_tool_calls:
                if accumulated_tool_calls is None:
                    accumulated_tool_calls = []
                for tc_delta in raw_tool_calls:
                    idx = tc_delta.get("index", 0)
                    partial = partials.setdefault(
                        idx,
                        {
                            "id": "",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    if tc_delta.get("id"):
                        partial["id"] = tc_delta["id"]
                    if "function" in tc_delta:
                        fn = tc_delta["function"]
                        if fn.get("name"):
                            partial["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            partial["function"]["arguments"] += fn["arguments"]

            # --- assemble on finish, but keep reading for the usage chunk ---
            if finish_reason:
                if partials:
                    accumulated_tool_calls = _assemble_tool_calls(partials)
                    partials.clear()
                pending_message = Message(
                    role="assistant",
                    content=accumulated_content or None,
                    tool_calls=accumulated_tool_calls,
                    reasoning=accumulated_reasoning or None,
                    model=model,
                )

        if pending_message is not None:
            yield _promote_reasoning(pending_message.model_copy(update={"usage": captured_usage}))
        else:
            if partials:  # the stream ended without a finish_reason; keep its tool calls
                accumulated_tool_calls = _assemble_tool_calls(partials)
            yield _promote_reasoning(
                Message(
                    role="assistant",
                    content=accumulated_content or None,
                    tool_calls=accumulated_tool_calls,
                    reasoning=accumulated_reasoning or None,
                    usage=captured_usage,
                    model=model,
                )
            )


def _assemble_tool_calls(partials: dict[int, dict[str, Any]]) -> list[ToolCall]:
    """Build ToolCalls from streamed tool-call fragments, in index order."""
    return [
        ToolCall(
            id=p["id"],
            type=p["type"],
            function=FunctionCall(name=p["function"]["name"], arguments=p["function"]["arguments"]),
        )
        for _idx, p in sorted(partials.items())
    ]


def _promote_reasoning(msg: Message) -> Message:
    """Use the reasoning as content when a final message has neither content nor tool calls.

    Some models (qwen3.5 on Ollama) now and then stream their whole answer as reasoning.
    The message is tagged ``meta["content_from_reasoning"] = True``.
    """
    if msg.content or msg.tool_calls or not msg.reasoning:
        return msg
    return msg.model_copy(
        update={"content": msg.reasoning, "meta": {**msg.meta, "content_from_reasoning": True}}
    )


_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
_RETRY_BASE_DELAY = 1.0
_RETRY_MAX_DELAY = 30.0


def _retry_delay(attempt: int, resp: httpx.Response | None) -> float:
    """Seconds to wait before retry *attempt* (0-based): Retry-After if given, else 1, 2, 4..."""
    if resp is not None:
        try:
            return min(float(resp.headers.get("retry-after", "")), _RETRY_MAX_DELAY)
        except ValueError:
            pass
    return min(_RETRY_BASE_DELAY * 2**attempt, _RETRY_MAX_DELAY)


OPENAI_BACKEND: Backend = OpenAIBackend()
"""The default backend: OpenAI-compatible chat completions."""


def _base_server_url(base_url: str) -> str:
    """The server root behind an OpenAI base URL: *base_url* without a trailing ``/v1``."""
    return base_url.rstrip("/").removesuffix("/v1")


def _positive_int(resp: httpx.Response, *keys: str) -> int | None:
    """The positive int at *keys* in a 200 JSON response, else None."""
    if resp.status_code != 200:
        return None
    try:
        node: Any = resp.json()
    except ValueError:
        return None
    for key in keys:
        node = node.get(key) if isinstance(node, dict) else None
    return node if isinstance(node, int) and node > 0 else None


async def discover_context_window(
    base_url: str,
    *,
    api_key: str | None = None,
    model: str | None = None,
    timeout: float = 3.0,
    client: httpx.AsyncClient | None = None,
) -> int | None:
    """The context window (tokens) the server runs *model* with, or None if it does not say.

    Understands llama.cpp (``GET <root>/props``, ``default_generation_settings.n_ctx``)
    and Ollama (``POST <root>/api/show``, ``serving_context_length``: the window a
    request without ``num_ctx`` gets, which is every request on its OpenAI endpoint).
    ``<root>`` is *base_url* without a trailing ``/v1``. The whole probe is bounded by
    *timeout*; it never raises.
    """
    root = _base_server_url(base_url)
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    owned = client is None
    client = client or httpx.AsyncClient(timeout=httpx.Timeout(timeout))
    n_ctx: int | None = None
    try:
        async with asyncio.timeout(timeout):
            resp = await client.get(f"{root}/props", headers=headers)
            n_ctx = _positive_int(resp, "default_generation_settings", "n_ctx")
            if n_ctx is None and model:
                resp = await client.post(f"{root}/api/show", json={"model": model}, headers=headers)
                n_ctx = _positive_int(resp, "serving_context_length")
    except (httpx.HTTPError, httpx.InvalidURL, TimeoutError) as exc:
        logger.debug("Context window probe of %s failed: %s", root, exc)
    finally:
        if owned:
            await client.aclose()
    return n_ctx


async def list_models(
    base_url: str,
    *,
    api_key: str | None = None,
    timeout: float = 5.0,
    client: httpx.AsyncClient | None = None,
) -> list[str]:
    """The model ids the endpoint serves (``GET <base_url>/models``), sorted.

    Returns ``[]`` when the server does not answer within *timeout* or does not
    list models; it never raises.
    """
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    owned = client is None
    client = client or httpx.AsyncClient(timeout=httpx.Timeout(timeout))
    try:
        async with asyncio.timeout(timeout):
            resp = await client.get(f"{base_url.rstrip('/')}/models", headers=headers)
        if resp.status_code != 200:
            return []
        data = resp.json().get("data")
    except (
        httpx.HTTPError,
        httpx.InvalidURL,
        TimeoutError,
        ValueError,
        AttributeError,
    ) as exc:
        logger.debug("Model list of %s failed: %s", base_url, exc)
        return []
    finally:
        if owned:
            await client.aclose()
    if not isinstance(data, list):
        return []
    return sorted({m["id"] for m in data if isinstance(m, dict) and isinstance(m.get("id"), str)})


async def stream_chat(
    *,
    base_url: str,
    api_key: str | None,
    model: str,
    messages: list[Message],
    tools: list[ToolInfo] | None = None,
    schema: type[BaseModel] | None = None,
    timeout: float = 60.0,
    client: httpx.AsyncClient | None = None,
    llm_extra_body: dict[str, Any] | None = None,
    usage: Usage | None = None,
    cache: Any = None,
    backend: Backend = OPENAI_BACKEND,
    retries: int = 0,
) -> AsyncIterator[Message]:
    """Stream chat completion chunks from *backend*, yielding ``Message`` objects.

    The shared shell around any :class:`Backend`: builds the request body,
    serves/stores cached responses, manages the httpx connection, attaches
    wall-clock ``duration`` to the final message, and raises on HTTP errors.

    With *schema*, the backend's ``response_format`` fields are merged into the
    body after ``build_body``, so the cache key covers the schema too.

    With *retries*, a request that fails before streaming starts (HTTP 429,
    500, 502, 503, 504, or a connection error) is retried up to that many times,
    waiting for Retry-After or 1, 2, 4... seconds (capped at 30). Failures after
    the first chunk are not retried.

    Yields progressively richer *assistant* ``Message`` objects. The last yielded
    message for a turn has either ``content`` set **or** ``tool_calls`` populated
    (or both), plus ``usage`` and ``duration``.
    """
    body = backend.build_body(model, messages, tools, llm_extra_body)
    if schema is not None:
        body.update(backend.response_format(schema))

    cache_key: str | None = None
    if cache is not None:
        cache_key = request_key(base_url, body)
        cached = cache.get(cache_key)
        if cached is not None:
            logger.debug("Cache hit for model=%s messages=%d", model, len(messages))
            yield Message.model_validate_json(cached)
            return

    url = backend.endpoint(base_url)
    headers = backend.headers(api_key)

    _owned = client is None
    _session = client or httpx.AsyncClient(timeout=httpx.Timeout(timeout))
    _t0 = time.perf_counter()
    logger.info("POST %s model=%s messages=%d", url, model, len(messages))
    try:
        final: Message | None = None
        attempt = 0
        while True:
            try:
                async with _session.stream("POST", url, headers=headers, json=body) as resp:
                    if resp.status_code < 400:
                        async for chunk in backend.parse_stream(resp, model, usage):
                            if chunk.partial:
                                yield chunk
                            else:
                                final = chunk
                        break
                    await resp.aread()
                    if resp.status_code not in _RETRY_STATUSES or attempt >= retries:
                        detail = resp.text[:500]
                        msg = f"HTTP {resp.status_code} from {url}"
                        if detail:
                            msg += f": {detail}"
                        raise httpx.HTTPStatusError(msg, request=resp.request, response=resp)
                    delay = _retry_delay(attempt, resp)
                    reason = f"HTTP {resp.status_code}"
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                if attempt >= retries:
                    raise
                delay = _retry_delay(attempt, None)
                reason = type(exc).__name__
            attempt += 1
            logger.warning("%s from %s; retry %d/%d in %.1fs", reason, url, attempt, retries, delay)
            await asyncio.sleep(delay)

        if final is None:
            return
        _duration = time.perf_counter() - _t0
        final = final.model_copy(update={"duration": _duration})
        logger.debug("Response from %s in %.2fs -- usage: %s", model, _duration, final.usage)
        if cache is not None and cache_key is not None:
            cache.set(cache_key, final.model_dump_json())
        yield final
    finally:
        if _owned:
            await _session.aclose()
