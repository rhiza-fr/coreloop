"""Message and tool-call type models matching OpenAI's chat format."""

import base64
import mimetypes
import os
import tempfile
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

type Role = Literal["system", "user", "assistant", "tool"]


class Usage(BaseModel):
    """Token usage reported by the model."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class FunctionCall(BaseModel):
    """A function call inside a tool call."""

    name: str = ""
    arguments: str = ""


class ToolCall(BaseModel):
    """A tool call emitted by the assistant."""

    id: str
    type: str = "function"
    function: FunctionCall


class ToolResult(BaseModel):
    """What a tool may return instead of a plain string.

    *content* is what the LLM sees; *data* is structured output for code (kept on
    the tool message, never sent); *is_error* marks a failure without relying on
    an "Error:" prefix.
    """

    content: str
    data: Any = None
    is_error: bool = False


class ToolError(str):
    """A str a tool returns to report its own failure: the result gets is_error set.

    The built-in tools use it so failures stay plain strings for direct callers.
    """


class ImageUrl(BaseModel):
    """An image reference: an http(s) URL or a ``data:`` URI."""

    url: str
    detail: Literal["auto", "low", "high"] | None = None


class ImagePart(BaseModel):
    """An image segment of multi-part message content (OpenAI ``image_url`` shape)."""

    type: Literal["image_url"] = "image_url"
    image_url: ImageUrl

    @classmethod
    def from_url(
        cls, url: str, detail: Literal["auto", "low", "high"] | None = None
    ) -> "ImagePart":
        """Reference an image by URL (or an existing ``data:`` URI)."""
        return cls(image_url=ImageUrl(url=url, detail=detail))

    @classmethod
    def from_path(
        cls, path: str | Path, detail: Literal["auto", "low", "high"] | None = None
    ) -> "ImagePart":
        """Embed a local image file as a base64 ``data:`` URI."""
        p = Path(path)
        mime = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        data = base64.b64encode(p.read_bytes()).decode("ascii")
        return cls.from_url(f"data:{mime};base64,{data}", detail)


class Message(BaseModel):
    """A single message in the conversation, OpenAI-compatible shape.

    Usage:
        Message(role="user", content="Hello")
        Message(role="assistant", content=None, tool_calls=[...])
        Message(role="tool", content="result", tool_call_id="...", name="read")
        Message(role="user", content="What is this?",
                attachments=[ImagePart.from_path("cat.png")])

    ``attachments`` carries non-text input (images). When set, the message is
    sent as multi-part content: the text of ``content`` first, then each attachment.

    ``reasoning`` is a streaming-only field used by thinking models (Qwen3,
    DeepSeek).  It is **not** included in the conversation history sent
    back to the API (``_dump_messages`` omits it).

    On tool messages, ``is_error`` and ``data`` come from the tool's ``ToolResult``
    (errors from validation, timeouts and exceptions set ``is_error`` too). Neither
    is sent to the API.

    ``meta`` is free-form application data (tags, provenance, "pinned", ...)
    for hooks and memory policies. Like ``reasoning``, it is never sent to the API.

    ``partial`` is True for incremental content delta messages emitted while
    the LLM is still generating.  The final assembled message for a turn has
    ``partial=False``.  Consumers that only want complete messages should skip
    messages where ``partial is True``.
    """

    role: Role
    content: str | None = None
    attachments: list[ImagePart] | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None
    name: str | None = None
    reasoning: str | None = None
    partial: bool = False
    usage: Usage | None = None
    duration: float | None = None
    model: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    meta: dict[str, Any] = Field(default_factory=dict)
    is_error: bool = False
    data: Any = None


def save_messages(messages: Iterable[Message], path: str | Path) -> None:
    """Write *messages* to *path* as JSONL (one message per line), replacing the file.

    Everything round-trips through ``load_messages`` except tool ``data`` that is
    not JSON-serialisable, which is saved as its ``repr``. The file is replaced only
    once everything is written, so an interrupted save keeps the previous one.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=p.parent, delete=False, suffix=".tmp"
    ) as f:
        tmp = Path(f.name)
        try:
            for m in messages:
                f.write(m.model_dump_json(exclude_none=True, fallback=repr) + "\n")
            f.close()
            os.replace(tmp, p)
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise


def load_messages(path: str | Path) -> list[Message]:
    """Read messages written by ``save_messages``."""
    with Path(path).open(encoding="utf-8") as f:
        return [Message.model_validate_json(line) for line in f if line.strip()]


def _dump_messages(messages: list[Message]) -> list[dict]:
    """Serialize messages to the dict format the API expects."""
    result: list[dict] = []
    for m in messages:
        d: dict = {"role": m.role}
        if m.attachments:
            text = [{"type": "text", "text": m.content}] if m.content else []
            d["content"] = text + [a.model_dump(exclude_none=True) for a in m.attachments]
        elif m.content is not None:
            d["content"] = m.content
        elif not m.tool_calls:
            # OpenAI-compatible servers (e.g. Ollama) reject a message with
            # neither content nor tool_calls, so send an empty string.
            d["content"] = ""
        if m.tool_calls:
            d["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": tc.type,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in m.tool_calls
            ]
        if m.tool_call_id is not None:
            d["tool_call_id"] = m.tool_call_id
        if m.name is not None:
            d["name"] = m.name
        result.append(d)
    return result
