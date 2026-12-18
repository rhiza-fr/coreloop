"""Compaction: replace the history with a summary to free context.

``Agent.compact()`` is the manual path (the REPL's ``/compact``); the agent compacts on its own
before an LLM call when the next request would pass ``window - reserve`` or ``compact_at``
(``Agent(auto_compact=True)``, the default; off when the window is unknown).

The summary request is the unchanged history plus the summary prompt as the last user
message, with the agent's tools and extra body, so the server reuses its cached prompt.
When that would not fit the window, or the server rejects it (HTTP 400), the history is
sent as a text transcript instead, degraded oldest exchange first (``transcript()``).

The new history is the system message, the pinned messages (``meta["pinned"]``, loaded
skills and the skill text of ``meta["skill"]`` messages), and one user message holding the summary, the files the edit and write tools
changed, and, mid-run, the task in the user's words. The replaced messages stay on the
summary message as ``meta["compacted"]`` (never sent), so the session file keeps them.
"""

import json
import logging
from typing import TYPE_CHECKING

import httpx

from ._result_cap import CHARS_PER_TOKEN
from .types import Message, Usage

if TYPE_CHECKING:
    from .agent import Agent
    from .tool_registry import ToolInfo

logger = logging.getLogger("coreloop.agent")

HEADINGS = ("Goal", "Constraints", "Progress", "Key Decisions", "Files", "Next Steps")
_CLIP = 2000  # chars a tool output keeps at ladder level 1
_ACK = "Understood. I have the context; go on."


class CompactionError(Exception):
    """Compaction could not free enough context; the history is unchanged."""


def reserve_for(window: int, reserve: int | None = None) -> int:
    """Tokens kept free for the reply and the summary: *reserve*, else
    ``clamp(window // 5, 1024, 16384)``."""
    return reserve if reserve is not None else max(1024, min(window // 5, 16384))


def compact_limit(window: int | None, reserve: int | None, compact_at: int | None) -> int | None:
    """Tokens the next request may reach before compacting; None when nothing bounds it."""
    limits = [window - reserve_for(window, reserve)] if window else []
    if compact_at:
        limits.append(compact_at)
    return min(limits) if limits else None


def _tokens(chars: int) -> int:
    return -(-chars // CHARS_PER_TOKEN)


def _message_chars(m: Message) -> int:
    n = len(m.content or "")
    for tc in m.tool_calls or []:
        n += len(tc.function.name) + len(tc.function.arguments)
    return n + 8  # role and framing


def estimate_tokens(messages: list[Message], tools: "list[ToolInfo] | None" = None) -> int:
    """A cautious token estimate (3 chars per token) of *messages* and the *tools* schemas."""
    chars = sum(_message_chars(m) for m in messages)
    for t in tools or []:
        chars += len(t.name) + len(t.description) + len(json.dumps(t.parameters))
    return _tokens(chars)


def edited_files(history: list[Message]) -> list[str]:
    """Paths the edit and write tools changed, in order of first change, including those
    an earlier compaction recorded. Changes made through bash or python are not known."""
    succeeded = {m.tool_call_id for m in history if m.role == "tool" and not m.is_error}
    paths: dict[str, None] = {}
    for m in history:
        for path in m.meta.get("edited_files", []):
            paths[path] = None
        for call in m.tool_calls or []:
            if call.function.name not in ("edit", "write") or call.id not in succeeded:
                continue
            try:
                path = json.loads(call.function.arguments).get("path")
            except (ValueError, AttributeError):
                continue
            if isinstance(path, str):
                paths[path] = None
    return list(paths)


def summary_prompt(words: int, *, update: bool, focus: str | None = None) -> str:
    """The request for a summary of at most *words* words with the ``HEADINGS``."""
    start = (
        "The conversation starts with an earlier summary. Update it: keep what still holds, "
        "add what happened since, and drop what is finished or no longer true."
        if update
        else "Summarise this conversation so that the work can continue from the summary alone."
    )
    headings = "\n".join(f"## {h}" for h in HEADINGS)
    text = (
        f"{start} Use exactly these headings:\n\n{headings}\n\n"
        "Rules:\n"
        "- Carry forward user requests that are still unanswered, in the user's exact words.\n"
        "- Keep the workflow state: whether changes are uncommitted, committed, pushed or "
        "merged.\n"
        "- Under Progress, list only what the transcript shows was done. Work that is planned, "
        "started or promised but not shown as finished goes under Next Steps.\n"
        "- Keep exact names: files, functions, commands, error messages.\n"
        "- Leave out instruction files, the environment and skill text: they are added back "
        "separately.\n"
        "- Do not mention the summary process. Do not call tools.\n"
        f"- At most {words} words; shorter is better."
    )
    if focus:
        text += f"\n\nFocus on: {focus}"
    return text


def missing_headings(summary: str) -> list[str]:
    """The ``HEADINGS`` that *summary* lacks (as ``## Heading`` lines)."""
    lines = {line.strip().lstrip("#").strip().lower() for line in summary.splitlines()}
    return [h for h in HEADINGS if h.lower() not in lines]


def _clip(text: str, limit: int = _CLIP) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}[... {len(text) - limit} characters omitted ...]{text[-half:]}"


def _render(m: Message, level: int) -> list[str]:
    """*m* as transcript lines at *level*: 0 whole, 1 tool outputs clipped, 2 outputs
    removed and inputs clipped, 3 user text only."""
    if m.role == "user":
        return [f"[User]: {m.content or ''}"]
    if level >= 3:
        return []
    lines = []
    if m.role == "assistant":
        if m.content:
            lines.append(f"[Assistant]: {m.content if level < 2 else _clip(m.content)}")
        for tc in m.tool_calls or []:
            args = tc.function.arguments if level < 2 else _clip(tc.function.arguments, 200)
            lines.append(f"[Assistant tool call]: {tc.function.name}({args})")
    elif m.role == "tool" and level < 2:
        label = "[Tool error]" if m.is_error else "[Tool result]"
        lines.append(f"{label}: {m.content or '' if level == 0 else _clip(m.content or '')}")
    return lines


def _exchanges(messages: list[Message]) -> list[list[Message]]:
    """*messages* split before each user message."""
    out: list[list[Message]] = []
    for m in messages:
        if m.role == "user" or not out:
            out.append([])
        out[-1].append(m)
    return out


def transcript(messages: list[Message], budget_chars: int) -> str:
    """*messages* (no system message) as text of at most about *budget_chars* chars.

    Every exchange is rendered at every level (0 whole, 1 tool outputs clipped, 2 outputs
    removed, 3 user text only, 4 omitted); levels rise oldest exchange first, so each
    exchange reaches a level before any reaches the next. The newest exchange is never
    omitted; if it alone is too long, the text is clipped in the middle.
    """
    exchanges = _exchanges(messages)
    rendered = [
        ["\n".join(line for m in ex for line in _render(m, lvl)) for lvl in range(4)] + [""]
        for ex in exchanges
    ]
    levels = [0] * len(exchanges)

    def text() -> str:
        omitted = sum(1 for lvl in levels if lvl == 4)
        parts = [r[lvl] for r, lvl in zip(rendered, levels, strict=True) if lvl < 4 and r[lvl]]
        head = [f"[{omitted} older exchanges omitted]"] if omitted else []
        return "\n\n".join(head + parts)

    for level in range(1, 5):
        if len(text()) <= budget_chars:
            break
        for i in range(len(exchanges)):
            if level == 4 and i == len(exchanges) - 1:
                break  # the newest exchange is never omitted
            levels[i] = level
            if len(text()) <= budget_chars:
                break
    return _clip(text(), budget_chars)


_SKILL_END = "\n</skill>"


def _split_skill(m: Message) -> tuple[str, str]:
    """A skill command's message (``meta["skill"]``) as the ``<skill>`` block and the
    request after it."""
    text = m.content or ""
    end = text.find(_SKILL_END)
    if end < 0:
        return text, ""
    end += len(_SKILL_END)
    return text[:end], text[end:].strip()


def _pinned(messages: list[Message]) -> list[Message]:
    """Messages compaction keeps verbatim: ``meta["pinned"]`` ones and loaded skills (the
    ``skill`` tool's results, and the ``<skill>`` block of a skill command, as user
    messages)."""
    kept = []
    for m in messages:
        if m.meta.get("summary"):
            continue
        if m.role == "user" and m.meta.get("skill") and not m.meta.get("pinned"):
            kept.append(Message(role="user", content=_split_skill(m)[0], meta={"pinned": True}))
        elif m.meta.get("pinned") and m.role != "tool":
            kept.append(m)
        elif (m.meta.get("pinned") or m.name == "skill") and m.role == "tool" and not m.is_error:
            kept.append(Message(role="user", content=m.content, meta={"pinned": True}))
    return kept


def _task(messages: list[Message]) -> str | None:
    """The newest user message that is neither a summary nor pinned (of a skill command,
    the request after the pinned skill text)."""
    for m in reversed(messages):
        if m.role == "user" and not m.meta.get("summary") and not m.meta.get("pinned"):
            if m.meta.get("skill"):
                return _split_skill(m)[1] or f"/{m.meta['skill']} (the skill above)"
            return m.content
    return None


def _words(window: int | None, reserve: int | None) -> int:
    room = reserve_for(window, reserve) if window else 16384
    return max(200, min(room // 3, 1200))


async def _ask(agent: "Agent", messages: list[Message], tools: bool, usage: Usage) -> str:
    from .complete import complete  # complete imports agent, which imports this module

    reply = await complete(
        messages,
        model=agent.model,
        base_url=agent.base_url,
        api_key=agent.api_key,
        timeout=agent.llm_timeout,
        llm_extra_body=agent.llm_extra_body,
        usage=usage,
        cache_dir=None,
        backend=agent.backend,
        retries=agent.max_retries,
        tools=list(agent.tools.values()) if tools else None,
    )
    return (reply.content or "").strip()


async def summarise(agent: "Agent", focus: str | None, usage: Usage) -> str:
    """The model's summary of *agent*'s history, nudged once for missing headings. An empty
    reply (a tool call) is asked again without tools, as a transcript; raises
    ``CompactionError`` when that is empty too."""
    window = agent.served_context_window
    history = [m for m in agent.messages if m.role != "system"]
    update = any(m.meta.get("summary") for m in history)
    words = _words(window, agent.compact_reserve)
    prompt = summary_prompt(words, update=update, focus=focus)
    # Tokens the request may take: the window less the prompt and the summary (2 per word).
    room = max(window - _tokens(len(prompt)) - 2 * words, 512) if window else None
    fits = room is None or estimate_tokens(agent.messages, list(agent.tools.values())) <= room
    request: list[Message] = []
    tools = fits
    if fits:
        request = [*agent.messages, Message(role="user", content=prompt)]
        try:
            summary = await _ask(agent, request, True, usage)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 400:
                raise
            logger.info("Summary request rejected (400); sending a transcript instead")
            summary = ""
        if not summary:
            fits = tools = False
    if not fits:
        budget = (room if room is not None else 32768) * CHARS_PER_TOKEN
        text = transcript(history, budget)
        request = [Message(role="user", content=f"<transcript>\n{text}\n</transcript>\n\n{prompt}")]
        summary = await _ask(agent, request, False, usage)
    if not summary:
        raise CompactionError("the model returned no summary")
    if missing := missing_headings(summary):
        nudge = (
            f"The summary is missing these headings: {', '.join(missing)}. Write the whole "
            "summary again with all of them."
        )
        retry = [
            *request,
            Message(role="assistant", content=summary),
            Message(role="user", content=nudge),
        ]
        summary = await _ask(agent, retry, tools, usage) or summary
    return summary


def compacted_history(messages: list[Message], summary: str) -> list[Message]:
    """The history that replaces *messages*: system message, pinned messages, the summary
    (with the changed files and, mid-run, the task), and an acknowledgement when the last
    message was a final reply. An acknowledgement also follows each pinned user message,
    since strict chat templates reject two user messages in a row."""
    system = [m for m in messages[:1] if m.role == "system"]
    rest = messages[len(system) :]
    files = edited_files(rest)
    text = f"Summary of the conversation so far:\n\n{summary}"
    if files:
        text += "\n\nFiles changed with edit or write: " + ", ".join(files)
    last = rest[-1] if rest else None
    between = last is None or (last.role == "assistant" and not last.tool_calls)
    if not between and (task := _task(rest)):
        text += (
            f"\n\nThe task in progress, in the user's words:\n\n{task}\n\nContinue from Next Steps."
        )
    meta = {
        "summary": True,
        "edited_files": files,
        "compacted": [m.model_dump(mode="json", exclude_none=True, fallback=repr) for m in rest],
    }
    new = system
    for m in [*_pinned(rest), Message(role="user", content=text, meta=meta)]:
        if m.role == "user" and new and new[-1].role == "user":
            new.append(Message(role="assistant", content=_ACK))
        new.append(m)
    if between:
        new.append(Message(role="assistant", content=_ACK))
    return new


__all__ = [
    "HEADINGS",
    "CompactionError",
    "compact_limit",
    "compacted_history",
    "edited_files",
    "estimate_tokens",
    "missing_headings",
    "reserve_for",
    "summarise",
    "summary_prompt",
    "transcript",
]
