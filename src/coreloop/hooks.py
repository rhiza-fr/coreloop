"""AgentHooks -- lifecycle callbacks for the agent loop.

Hooks fire in this order during a single agent.run() call:

    on_before_agent(agent)

    for each turn:
        on_before_turn(agent)           # brackets the full LLM + tool cycle

        on_before_llm(agent) -> Message | None
            # Return a Message to inject as the response (LLM call is skipped).
            # Return None to call the LLM normally.
        prepare_messages(agent, messages) -> list[Message] | None
            # Only when the LLM is actually called. Return the list to send
            # instead of the history; the stored history is not changed.
        <LLM streams response>
            on_stream_chunk(agent, chunk) -> None
                # Called for each partial Message chunk as it arrives from the
                # LLM stream.  chunk.partial is True.  Return value is ignored.
                # Use for progress display, token counting, or early abort.
        on_after_llm(agent, message) -> Message | None
            # Return a Message to replace what gets appended to conversation
            # history.  Return None to use the message as-is.
            # Note: the streamed content has already been yielded to the
            # caller -- the replacement only affects conversation history.

        if the LLM requested tool calls:
            for each tool (in parallel):
                on_before_tool(agent, name, args, call) -> ToolDecision
                    # None: run the tool. str or ToolResult: inject it as the
                    # result (tool is skipped). Deny(reason): refuse the call. Rewrite(args):
                    # run the tool with these arguments instead.
                <tool executes>
                on_after_tool(agent, name, args, result, call) -> str | ToolResult | None
                    # Return a str or ToolResult to replace the result in history.
                    # Return None to use the result as-is.

        on_after_turn(agent)            # fires every turn, with or without tools

    on_after_agent(agent)
    # NOT called after agent.abort() -- only after natural end or stop().

Agent.step() fires the per-turn hooks only; on_before_agent/on_after_agent
bracket run().

Pass a list to Agent(hooks=[...]) to compose several hooks (see HookChain).

Error handling: hook exceptions are logged and swallowed, so a buggy observer
cannot crash the agent, except that:

- an exception in on_before_tool denies that tool call (fail-closed), so a
  broken policy hook never lets a call through;
- every exception from a hook class with ``critical = True`` is re-raised as
  ``HookError``, which propagates out of run();
- a hook may raise ``HookError`` itself to end the run with an error.

To request a clean exit from inside a hook, call agent.stop().
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from .types import ToolResult

if TYPE_CHECKING:
    from .agent import Agent
    from .types import Message, ToolCall

logger = logging.getLogger("coreloop.hooks")


class HookError(Exception):
    """Raised by or for a hook to end the run. Never swallowed by the agent."""


@dataclass(frozen=True)
class Deny:
    """on_before_tool decision: skip the tool and report *reason* to the LLM."""

    reason: str = "denied by hook"


@dataclass(frozen=True)
class Rewrite:
    """on_before_tool decision: run the tool with *args* instead of the LLM's."""

    args: dict[str, Any]


type ToolDecision = str | ToolResult | Deny | Rewrite | None


class AgentHooks:
    """Base class for agent lifecycle callbacks. All methods are no-ops by default.

    Set ``critical = True`` on a subclass to make its exceptions end the run
    (as ``HookError``) instead of being logged and swallowed.
    """

    critical: ClassVar[bool] = False

    async def on_before_agent(self, agent: Agent) -> None:
        """Called once at the start of agent.run(), before any LLM call."""

    async def on_after_agent(self, agent: Agent) -> None:
        """Called when the agent finishes cleanly (natural end or stop()).
        Not called after agent.abort()."""

    async def on_before_llm(self, agent: Agent) -> Message | None:
        """Called before each LLM API call.

        Return a Message to inject as the response (LLM call is skipped).
        Return None to proceed normally.
        """
        return None

    async def prepare_messages(self, agent: Agent, messages: list[Message]) -> list[Message] | None:
        """Called before each real LLM call with a copy of the history.

        Return the list of messages to send instead (truncated, summarised,
        with injected context, ...). The stored history is not changed, so
        build new Message objects rather than mutating the ones given. Return
        None to send the history as-is. Not called when on_before_llm injects
        a response.
        """
        return None

    async def on_after_llm(self, agent: Agent, message: Message) -> Message | None:
        """Called after each LLM API call with the assembled response message.

        Return a Message to replace the message before it is appended to
        conversation history.  Return None to use the message as-is.
        """
        return None

    async def on_before_tool(
        self, agent: Agent, name: str, args: dict[str, Any], call: ToolCall
    ) -> ToolDecision:
        """Called before a tool executes.

        *call* is the LLM's ToolCall; use ``call.id`` to correlate with
        on_after_tool when tools run in parallel.

        Return None to run the tool, a str or ``ToolResult`` to inject as the
        result (the tool is skipped), ``Deny(reason)`` to refuse the call, or ``Rewrite(args)``
        to run it with different arguments (validated against the schema).
        """
        return None

    async def on_after_tool(
        self, agent: Agent, name: str, args: dict[str, Any], result: str, call: ToolCall
    ) -> str | ToolResult | None:
        """Called after a tool executes (or is injected or denied) with its result.

        *result* is the text the LLM will see; *args* are the arguments the tool
        ran with (after any Rewrite). Return a str (keeps the original
        ``is_error``/``data``) or a ``ToolResult`` to replace the result in
        history.  Return None to use the result as-is.
        """
        return None

    async def on_stream_chunk(self, agent: Agent, chunk: Message) -> None:
        """Called for each partial chunk as it arrives from the LLM stream.

        ``chunk.partial`` is always ``True``.  The return value is ignored.
        Use this for real-time progress display, per-token logging, or calling
        ``agent.stop()`` to abort the stream early.
        """

    async def on_before_turn(self, agent: Agent) -> None:
        """Called at the start of each turn, before the LLM call."""

    async def on_after_turn(self, agent: Agent) -> None:
        """Called at the end of each turn, after tools (if any). Fires every turn."""


class HookChain(AgentHooks):
    """Run several hooks in order. Built by ``Agent(hooks=[...])``.

    - Notifications (before/after agent and turn, on_stream_chunk) reach every hook.
    - on_before_llm: the first hook returning a Message wins; later ones are skipped.
    - on_after_llm, on_after_tool, prepare_messages: a pipeline; each hook sees
      the previous hook's replacement.
    - on_before_tool: ``Rewrite`` updates the arguments the next hook sees; the
      first str or ``Deny`` ends the chain.

    Each hook is isolated: one failing hook does not skip the ones after it,
    except in on_before_tool, where a failure denies the call.
    """

    def __init__(self, hooks: Sequence[AgentHooks]) -> None:
        self.hooks = list(hooks)

    async def _notify(self, method: str, *args: Any) -> None:
        for h in self.hooks:
            await _safe_hook(h, method, *args)

    async def on_before_agent(self, agent: Agent) -> None:
        """Notify every hook."""
        await self._notify("on_before_agent", agent)

    async def on_after_agent(self, agent: Agent) -> None:
        """Notify every hook."""
        await self._notify("on_after_agent", agent)

    async def on_before_turn(self, agent: Agent) -> None:
        """Notify every hook."""
        await self._notify("on_before_turn", agent)

    async def on_after_turn(self, agent: Agent) -> None:
        """Notify every hook."""
        await self._notify("on_after_turn", agent)

    async def on_stream_chunk(self, agent: Agent, chunk: Message) -> None:
        """Notify every hook."""
        await self._notify("on_stream_chunk", agent, chunk)

    async def on_before_llm(self, agent: Agent) -> Message | None:
        """Return the first injected Message, or None."""
        for h in self.hooks:
            injected = await _safe_hook(h, "on_before_llm", agent)
            if injected is not None:
                return injected
        return None

    async def on_after_llm(self, agent: Agent, message: Message) -> Message | None:
        """Pipe the message through every hook."""
        current: Message | None = None
        for h in self.hooks:
            r = await _safe_hook(h, "on_after_llm", agent, message if current is None else current)
            if r is not None:
                current = r
        return current

    async def prepare_messages(self, agent: Agent, messages: list[Message]) -> list[Message] | None:
        """Pipe the message list through every hook."""
        current: list[Message] | None = None
        for h in self.hooks:
            view = messages if current is None else current
            r = await _safe_hook(h, "prepare_messages", agent, view)
            if r is not None:
                current = r
        return current

    async def on_before_tool(
        self, agent: Agent, name: str, args: dict[str, Any], call: ToolCall
    ) -> ToolDecision:
        """Apply rewrites in order; the first str or Deny wins."""
        rewritten: dict[str, Any] | None = None
        for h in self.hooks:
            current = args if rewritten is None else rewritten
            d = await _safe_hook(h, "on_before_tool", agent, name, current, call)
            if isinstance(d, Rewrite):
                rewritten = d.args
            elif d is not None:
                return d
        return None if rewritten is None else Rewrite(rewritten)

    async def on_after_tool(
        self, agent: Agent, name: str, args: dict[str, Any], result: str, call: ToolCall
    ) -> str | ToolResult | None:
        """Pipe the result through every hook."""
        current: str | ToolResult | None = None
        for h in self.hooks:
            text = result if current is None else _content(current)
            r = await _safe_hook(h, "on_after_tool", agent, name, args, text, call)
            if r is not None:
                current = r
        return current


class MaxTurnsHook(AgentHooks):
    """Stop the agent after *n* turns within a single ``run()``.

    A "turn" is one LLM call plus any tool calls it triggered.  The counter
    resets at the start of every ``run()`` (in ``on_before_agent``), so the
    limit is per-run: reusing one hook instance across multiple runs gives
    each run its own fresh budget rather than draining a shared one.

    This is the implementation behind the CLI's ``--max-turns`` flag.
    """

    def __init__(self, n: int) -> None:
        self._n = n
        self._turns = 0

    async def on_before_agent(self, agent: Agent) -> None:
        """Reset the turn counter at the start of each run."""
        self._turns = 0

    async def on_after_turn(self, agent: Agent) -> None:
        """Increment the counter and stop the agent when the budget is exhausted."""
        self._turns += 1
        if self._turns >= self._n:
            agent.stop("max_turns")


def _content(value: str | ToolResult) -> str:
    return value.content if isinstance(value, ToolResult) else value


def as_hooks(hooks: AgentHooks | Sequence[AgentHooks | None] | None) -> AgentHooks:
    """Normalise a ``hooks`` argument: None, one hook, or a list (-> HookChain).

    None entries in a list are dropped, so optional hooks can be written inline.
    """
    if hooks is None:
        return AgentHooks()
    if isinstance(hooks, AgentHooks):
        return hooks
    return HookChain([h for h in hooks if h is not None])


def find_hook[H: AgentHooks](hooks: AgentHooks | None, kind: type[H]) -> H | None:
    """The first hook of type *kind* in *hooks*, looking inside chains, or None."""
    todo: list[AgentHooks | None] = [hooks]
    while todo:
        h = todo.pop(0)
        if isinstance(h, kind):
            return h
        if isinstance(h, HookChain):
            todo[:0] = h.hooks
    return None


async def _safe_hook(hooks: AgentHooks, method: str, *args: Any) -> Any:
    """Call a hook method, logging and swallowing exceptions except as documented.

    ``HookError`` always propagates; any exception from a ``critical`` hook is
    re-raised as ``HookError``; a failing on_before_tool returns a ``Deny``.
    """
    try:
        return await getattr(hooks, method)(*args)
    except HookError:
        raise
    except Exception as exc:  # a broken hook must not abort the agent
        hook_name = f"{type(hooks).__name__}.{method}"
        if getattr(hooks, "critical", False):
            raise HookError(
                f"critical hook {hook_name} raised {type(exc).__name__}: {exc}"
            ) from exc
        logger.warning("Hook %s raised %s: %s", hook_name, type(exc).__name__, exc)
        if method == "on_before_tool":
            return Deny(f"hook {hook_name} failed: {exc}")
        return None
