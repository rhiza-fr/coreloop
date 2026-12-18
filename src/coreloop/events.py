"""Typed events describing a run, and a JSONL trace writer.

``Agent.events()`` yields these; ``Agent.run()`` is the same stream reduced to
messages. Every event carries the ``run_id`` (set by ``Agent.start()``), the
``turn`` index (0 before the first turn), the agent's ``depth`` (0 for the top
agent, 1 for its subagents, ...) and a timestamp.

    RunStart -> (TurnStart -> Compacted? -> LLMDelta* -> LLMEnd
                 -> (ToolStart* -> ToolEnd*)? -> TurnEnd)* -> RunEnd

``RunStart`` and ``RunEnd`` bracket ``run()``/``events()`` only; ``step()`` emits the
turn events. A run that raises still writes a ``RunEnd`` (reason "error") to the
trace before the exception propagates.
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .types import Message, ToolCall, Usage


class _Event(BaseModel):
    run_id: str
    turn: int = 0
    depth: int = 0
    time: datetime = Field(default_factory=lambda: datetime.now(UTC))


class RunStart(_Event):
    """A run began. For a subagent, *parent_run_id* and *parent_call_id* name the
    run and tool call that started it."""

    kind: Literal["run_start"] = "run_start"
    model: str
    parent_run_id: str | None = None
    parent_call_id: str | None = None


class TurnStart(_Event):
    """A turn (one LLM call plus its tools) began."""

    kind: Literal["turn_start"] = "turn_start"


class LLMDelta(_Event):
    """A partial, progressively built assistant message (``message.partial`` is True)."""

    kind: Literal["llm_delta"] = "llm_delta"
    message: Message


class LLMEnd(_Event):
    """The assembled assistant message, after on_after_llm (as stored in history)."""

    kind: Literal["llm_end"] = "llm_end"
    message: Message


class ToolStart(_Event):
    """A tool call is about to run (before on_before_tool). *prepared* marks a call
    the harness made before the first turn (a subagent's template), not the model."""

    kind: Literal["tool_start"] = "tool_start"
    call: ToolCall
    prepared: bool = False


class ToolEnd(_Event):
    """A tool call finished; *result* is the tool message appended to history."""

    kind: Literal["tool_end"] = "tool_end"
    call: ToolCall
    result: Message
    prepared: bool = False


class TurnEnd(_Event):
    """A turn ended. *assistant* is the message stored in history (after
    on_after_llm), None if the turn was stopped mid-stream."""

    kind: Literal["turn_end"] = "turn_end"
    assistant: Message | None
    done: bool


class Compacted(_Event):
    """The history was replaced by a summary to free context. *reason*: "auto" (the
    next request would pass the compaction limit) or "manual" (``Agent.compact()``).
    Token counts are estimates."""

    kind: Literal["compacted"] = "compacted"
    reason: str
    tokens_before: int
    tokens_after: int
    summary: str


class RunEnd(_Event):
    """A run ended.

    *reason*: "done" (the LLM answered without tool calls), "aborted",
    "error", "cancelled" (cancelled from outside), "context_full" (compaction could not
    free enough context; *error* says why), or the reason given to ``stop()`` ("stopped"
    by default, "max_turns" from MaxTurnsHook). *usage* sums the LLM calls of this run.
    """

    kind: Literal["run_end"] = "run_end"
    reason: str
    usage: Usage
    error: str | None = None


type Event = (
    RunStart | TurnStart | LLMDelta | LLMEnd | ToolStart | ToolEnd | TurnEnd | Compacted | RunEnd
)


class JsonlTrace:
    """Append events to a JSONL file, one JSON object per line.

    ``LLMDelta`` events are skipped unless *deltas* is True (they repeat the
    whole message so far on every token).
    """

    def __init__(self, path: str | Path, *, deltas: bool = False) -> None:
        self.path = Path(path)
        self.deltas = deltas

    def __call__(self, event: Event) -> None:
        """Write *event* (synchronously; one short append per event)."""
        if isinstance(event, LLMDelta) and not self.deltas:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = event.model_dump_json(exclude_none=True, fallback=repr)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def read_trace(path: str | Path) -> list[dict]:
    """Load a JSONL trace as a list of dicts (for inspection and tests)."""
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
