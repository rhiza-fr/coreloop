"""Slash commands that need the terminal UI: /hotkeys, /copy, /retry, /compact, /recap."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import httpx
from rich.markdown import Markdown
from rich.table import Table
from rich.text import Text

from ..types import Message
from ._keys import HOTKEYS
from ._recap import RECAP_PROMPT, recap_rows
from ._run import fmt_tokens
from ._theme import KEY

if TYPE_CHECKING:
    from ._tui import ReplUI


def ui_commands(ui: ReplUI) -> dict[str, Callable[..., Any]]:
    """Commands that need the terminal UI: /hotkeys, /copy, /retry, /compact, /recap."""

    def hotkeys(_agent: Any, _arg: str) -> str:
        """List the keyboard shortcuts."""
        width = max(len(k) for k, _ in HOTKEYS)
        return "\n".join(f"  {k + ':':<{width + 1}} {v}" for k, v in HOTKEYS)

    def copy(_agent: Any, _arg: str) -> str:
        """Copy the last reply to the clipboard."""
        if not ui._last_reply:
            return "Nothing to copy yet."
        ui.copy(ui._last_reply)
        return f"Copied the last reply ({len(ui._last_reply)} chars)."

    async def retry(agent: Any, _arg: str) -> str | None:
        """Send the last message again (drops the reply it got)."""
        messages = agent.messages
        idx = next(
            (i for i in range(len(messages) - 1, -1, -1) if messages[i].role == "user"), None
        )
        if idx is None:
            return "Nothing to retry."
        await ui.run_agent(messages[: idx + 1])
        return None

    async def compact(agent: Any, arg: str) -> str:
        """Summarise the conversation to free context: /compact [focus]."""
        history = [m for m in agent.messages if m.role != "system"]
        if not history:
            return "Nothing to compact."
        before = ui.context_used()
        ask = (
            "Summarise this conversation so it can continue from the summary alone: the "
            "goal, decisions, files and facts found, work done, and what is left. Be concise. "
            "Do not call tools."
        )
        if arg:
            ask += f" Focus on: {arg}"
        try:
            reply = await ui.side_call([*agent.messages, Message(role="user", content=ask)])
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 400:
                raise
            # Likely over the context window (a huge tool result): clip tool results and retry.
            clipped = [_clip(m) for m in agent.messages]
            reply = await ui.side_call([*clipped, Message(role="user", content=ask)])
        if reply is None:
            return "Compact interrupted; the history is unchanged."
        summary = (reply.content or "").strip()
        if not summary:
            return "Compact failed: the model returned no summary; the history is unchanged."
        agent.start(
            [
                Message(role="user", content=f"Summary of our conversation so far:\n\n{summary}"),
                Message(role="assistant", content="Understood. I have the context; go on."),
            ]
        )
        ui.print(Markdown(summary))
        return f"Compacted {fmt_tokens(before)} tokens of history into a summary."

    async def recap(agent: Any, _arg: str) -> str | None:
        """Say where the conversation stands: goal, done, open question, next step."""
        from ._run import answered

        history = answered(agent.messages)
        if not any(m.role == "assistant" for m in history):
            return "Nothing to recap."
        reply = await ui.side_call([*history, Message(role="user", content=RECAP_PROMPT)])
        if reply is None:
            return "Recap interrupted."
        rows = recap_rows(reply.content or "", history)
        if not rows:
            return "Recap failed: the model did not write one."
        ui.recap.suggestion = dict(rows).get("Next", "")
        table = Table.grid(padding=(0, 2))
        table.add_column(style=KEY, no_wrap=True)
        table.add_column(overflow="fold")
        for label, value in rows:
            table.add_row(label, Text(value))
        ui.print(table)
        return None

    return {
        "/hotkeys": hotkeys,
        "/copy": copy,
        "/retry": retry,
        "/compact": compact,
        "/recap": recap,
    }


_CLIP_CHARS = 2000


def _clip(m: Message) -> Message:
    """*m* with a tool result cut to its first _CLIP_CHARS chars, for a /compact retry."""
    text = m.content if isinstance(m.content, str) else ""
    if m.role != "tool" or len(text) <= _CLIP_CHARS:
        return m
    cut = f"{text[:_CLIP_CHARS]}\n[... {len(text) - _CLIP_CHARS} more characters cut for /compact]"
    return m.model_copy(update={"content": cut})
