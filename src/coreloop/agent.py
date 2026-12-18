"""The Agent -- orchestrates the LLM loop with tool execution."""

import asyncio
import logging
import sys
import uuid
import weakref
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, overload

from pydantic import BaseModel

if TYPE_CHECKING:
    from .config import AgentConfig

from ._api_client import (
    OPENAI_BACKEND,
    Backend,
    discover_context_window,
    list_models,
    stream_chat,
)
from ._cache import make_cache
from ._result_cap import cap_text, result_limit
from ._tool_execution import exec_tool
from .compact import CompactionError, compact_limit, compacted_history, estimate_tokens, summarise
from .events import (
    Compacted,
    Event,
    JsonlTrace,
    LLMDelta,
    LLMEnd,
    RunEnd,
    RunStart,
    ToolEnd,
    ToolStart,
    TurnEnd,
    TurnStart,
)
from .hooks import AgentHooks, HookChain, _safe_hook, as_hooks
from .tool_registry import RunContext, ToolInfo
from .toolset import build_tools
from .types import Message, ToolCall, ToolResult, Usage

logger = logging.getLogger("coreloop.agent")

_DEFAULT_CACHE_DIR = Path.home() / ".cache" / "coreloop-llm-cache"

_SCHEMA_PROMPT = (
    "Give your final answer to the task above as JSON matching the required schema. "
    "Use only information from this conversation."
)


def _add_usage(dst: Usage, src: Usage) -> None:
    dst.prompt_tokens += src.prompt_tokens
    dst.completion_tokens += src.completion_tokens
    dst.total_tokens += src.total_tokens


def _as_messages(prompt: "str | list[Message]") -> list[Message]:
    return [Message(role="user", content=prompt)] if isinstance(prompt, str) else list(prompt)


def _tool_message(tc: ToolCall, result: ToolResult, duration: float | None = None) -> Message:
    return Message(
        role="tool",
        content=result.content,
        tool_call_id=tc.id,
        name=tc.function.name,
        duration=duration,
        is_error=result.is_error,
        data=result.data,
    )


def _resolve_tools(
    tools: "Sequence[str | ToolInfo]", root: str | Path | None
) -> dict[str, ToolInfo]:
    """Resolve names and ``ToolInfo`` objects with ``build_tools`` (factory defaults)."""
    return {t.name: t for t in build_tools(tools, root)}


async def delegate(
    child: "Agent",
    task: str,
    ctx: RunContext,
    *,
    schema: type[BaseModel] | None = None,
    max_depth: int = 3,
    hooks: "Callable[[Agent], AgentHooks | Sequence[AgentHooks | None] | None] | None" = None,
    prepare: "Callable[[str, Agent], list[Message]] | None" = None,
) -> ToolResult:
    """Run *child* on *task* as a subagent of the agent calling the tool (``ctx``).

    What ``Agent.as_tool()`` tools do on each call, for tools that build their child
    themselves: links *child* to the caller and its call, gives it the caller's trace
    sink when it has none, sets ``hooks(caller)``, starts it on ``prepare(task,
    caller)`` (default: the task alone), adds its usage to the caller's run, and
    returns its answer. Past *max_depth* levels it returns an error result instead.
    """
    parent = ctx.agent
    if parent.depth >= max_depth:
        return ToolResult(
            content=f"Error: subagent depth limit ({max_depth}) reached; do this task yourself.",
            is_error=True,
        )
    if parent.stopped:  # e.g. a call that waited for a slot while the caller was stopped
        return ToolResult(
            content=f"Error: subagent not started: the caller was {parent.stop_reason}.",
            is_error=True,
        )
    child._link(parent, ctx.call.id)
    if child.trace is None:  # keep the subagent tree in the caller's trace
        child.trace = parent.trace
    if hooks is not None:
        child.hooks = as_hooks(hooks(parent))
    prompt: str | list[Message] = prepare(task, parent) if prepare is not None else task
    try:
        answer = await child.ask(prompt, schema=schema)
    finally:  # also when the call times out, which cancels the child
        end = child.last_run
        if end is not None:
            _add_usage(ctx.usage, end.usage)
    failed = end is None or end.reason in ("error", "cancelled", "aborted", "context_full")
    if isinstance(answer, BaseModel):
        return ToolResult(content=answer.model_dump_json(), data=answer, is_error=failed)
    if not answer and end is not None and end.reason != "done":
        why = f"{end.reason}: {end.error}" if end.error else end.reason
        answer = f"(no answer; the subagent's run ended with {why})"
    return ToolResult(content=answer or "(no answer)", is_error=failed)


@dataclass
class Turn:
    """One LLM call plus the tool calls it triggered, as returned by ``Agent.step()``."""

    assistant: Message | None = None
    """The assistant message appended to history; None if the turn was stopped."""
    tool_results: list[Message] = field(default_factory=list)

    @property
    def done(self) -> bool:
        """True when the LLM made no tool calls, or the turn was stopped."""
        return self.assistant is None or not self.assistant.tool_calls


class Agent:
    """A minimal agent that calls an LLM, executes tools, and loops.

    Usage::

        agent = Agent(
            model="gpt-4o-mini",
            base_url="https://api.openai.com/v1",
            api_key=os.environ["OPENAI_API_KEY"],
            system="You are a helpful assistant.",
            llm_timeout=30,
        )

        async for msg in agent.run([Message(role="user", content="Hello!")]):
            print(msg)

    After ``run()`` completes (or is stopped), the full message history --
    including system prompt, assistant responses, and tool results -- is
    available via ``agent.messages``.  You can copy it to a new agent to
    restart::

        # agent.messages contains every message the LLM saw
        new_agent = Agent(model="better-model", ...)
        async for msg in new_agent.run(agent.messages):
            ...

    The agent core has no built-in turn limit; to bound a run, attach a hook
    that calls ``agent.stop()`` (see ``MaxTurnsHook`` in the examples).
    """

    def __init__(
        self,
        model: str,
        *,
        # Endpoint
        base_url: str = "http://localhost:11434/v1",
        api_key: str | None = None,
        backend: Backend | None = None,
        llm_extra_body: dict[str, Any] | None = None,
        context_window: int | None = None,
        max_result_tokens: int | None = None,
        auto_compact: bool = True,
        compact_reserve: int | None = None,
        compact_at: int | None = None,
        # Prompt, tools and hooks
        system: str | None = None,
        system_nonce: bool = False,
        tools: Sequence[str | ToolInfo] | None = None,
        root: str | Path | None = None,
        hooks: AgentHooks | Sequence[AgentHooks | None] | None = None,
        # Timeouts and retries
        llm_timeout: float = 300.0,
        http_request_timeout: float = 300.0,
        tool_timeout: float = 360.0,
        max_retries: int = 2,
        # Cache and trace
        cache_dir: Path | str | None = None,
        trace: str | Path | Callable[[Event], None] | None = None,
    ) -> None:
        # Public -- safe to read/write between runs
        self.model = model
        self._system = system  # property: setting it also updates history
        self.root = root
        self.system_nonce = system_nonce
        self.http_request_timeout = http_request_timeout
        self.tool_timeout = tool_timeout
        self.llm_timeout = llm_timeout
        self.hooks = as_hooks(hooks)
        self.llm_extra_body = llm_extra_body
        # Configured context window (tokens): wins over what the server reports, for
        # endpoints that do not say (hosted APIs).
        self.context_window = context_window
        # Context window (tokens) for the current model: context_window, else what the
        # server reported (discover_context_window()).
        self.served_context_window: int | None = context_window
        # Tokens one tool result may add to the history; None: min(window // 8, 8192).
        self.max_result_tokens = max_result_tokens
        # Compaction (coreloop.compact): before an LLM call whose request would pass
        # window - reserve (default clamp(window // 5, 1024, 16384)) or compact_at tokens.
        self.auto_compact = auto_compact
        self.compact_reserve = compact_reserve
        self.compact_at = compact_at
        # (prompt_tokens, messages sent) of the last LLM call that reported usage.
        self._measured: tuple[int, int] | None = None
        self._stop_error: str | None = None
        # Retries for requests that fail before streaming (429/5xx, connection errors).
        self.max_retries = max_retries
        self.backend = backend if backend is not None else OPENAI_BACKEND
        # Event sink: a JSONL path, or any callable taking an Event.
        self.trace: Callable[[Event], None] | None = (
            JsonlTrace(trace) if isinstance(trace, (str, Path)) else trace
        )
        self._cache = make_cache(cache_dir) if cache_dir is not None else None

        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._messages: list[Message] = []

        # Resolve names ('read', 'web_search', a registered @tool) and ToolInfo
        # objects into this agent's tool set. The agent only has the tools listed
        # here -- there is no implicit inclusion of the global registry. Public and
        # mutable: change it between turns (e.g. in on_before_turn) to vary the
        # tools offered to the LLM.
        self.tools: dict[str, ToolInfo] = _resolve_tools(tools, root) if tools else {}
        # Serialises tools with parallel_safe=False.
        self._serial_lock = asyncio.Lock()

        self._stop_event = asyncio.Event()
        self._current_task: asyncio.Task[None] | None = None
        self._aborted = False
        # Last message produced by the current LLM turn; set in _stream_llm_response.
        self._llm_last_chunk: Message | None = None
        self._run_id = ""
        self._turn_index = 0
        self._run_usage = Usage()
        self._stop_reason: str | None = None
        self._end: RunEnd | None = None
        self._cancel_requested = False
        # Subagent links: set by fork() / as_tool(); used for events and stop/abort.
        self.depth = 0
        self._parent: Agent | None = None
        self._parent_call_id: str | None = None
        self._children: weakref.WeakSet[Agent] = weakref.WeakSet()

    @classmethod
    def from_profile(
        cls,
        name: str = "default",
        *,
        config_path: "str | Path | None" = None,
        hooks: AgentHooks | Sequence[AgentHooks | None] | None = None,
        tools: "str | Sequence[str | ToolInfo] | None" = None,
        backend: Backend | None = None,
        **overrides: Any,
    ) -> "Agent":
        """Create an Agent from a named profile in .coreloop.toml, as ``core`` does.

        *overrides* replace ``AgentConfig`` fields (``model=``, ``root=``, ``system=``, ...)
        before tools are built, so file tools are scoped to an overridden ``root``.
        Setting ``agent.root`` afterwards does not rescope tools that are already built.

        Imports the profile's ``plugins`` modules, builds *tools* (default: the
        profile's ``tools``) with its ``[config.tool.*]`` settings, and, when the
        profile sets no ``system`` and there are tools, uses ``default_system()``.
        config_path overrides the default config file location
        ($CORELOOP_CONFIG, else ~/.coreloop/config.toml, else the bundled default).
        """
        import dataclasses

        from .profiles import load_profile, resolve_profile
        from .toolset import default_system, load_plugins

        raw = load_profile(name, config_path=config_path)
        load_plugins(raw.get("plugins"))
        cfg = dataclasses.replace(resolve_profile(name, config_path=config_path), **overrides)
        built = build_tools(tools if tools is not None else cfg.tools, cfg.root, raw)
        if cfg.system is None and built:
            cfg.system = default_system(built, cfg.root)
        return cls.from_config(cfg, hooks=hooks, tools=built, backend=backend)

    @classmethod
    def from_config(
        cls,
        cfg: "AgentConfig",
        *,
        hooks: AgentHooks | Sequence[AgentHooks | None] | None = None,
        tools: "Sequence[str | ToolInfo] | None" = None,
        backend: Backend | None = None,
    ) -> "Agent":
        """Create an Agent from an AgentConfig.

        Equivalent to ``Agent(**dataclasses.asdict(cfg), hooks=hooks)``.
        Pass ``tools`` to override with pre-built ``ToolInfo`` objects (e.g.
        root-scoped instances that cannot be expressed as plain names in config).
        ``backend`` and ``hooks`` are stateful runtime objects, kept out of
        ``AgentConfig`` and passed here instead.
        """
        import dataclasses

        kwargs = dataclasses.asdict(cfg)
        if tools is not None:
            kwargs["tools"] = tools
        return cls(**kwargs, hooks=hooks, backend=backend)

    # -- public API ------------------------------------------------

    @property
    def messages(self) -> list[Message]:
        """The message history from the last ``run()`` call (shallow copy)."""
        return list(self._messages)

    @property
    def system(self) -> str | None:
        """The system prompt, inserted at the start of a run's history if it has none."""
        return self._system

    @system.setter
    def system(self, value: str | None) -> None:
        """Set the system prompt. A continued conversation sees the new one: the system
        message at the start of the stored history is replaced (keeping a run nonce)."""
        self._system = value
        head = self._messages[0] if self._messages else None
        if value is None or head is None or head.role != "system":
            return
        content = head.content or ""
        nonce = content[: content.index("\n") + 1] if content.startswith("[run:") else ""
        self._messages[0] = head.model_copy(update={"content": nonce + value})

    @property
    def base_url(self) -> str:
        """The API base URL (settable between runs, e.g. to switch endpoints)."""
        return self._base_url

    @base_url.setter
    def base_url(self, value: str) -> None:
        self._base_url = value.rstrip("/")

    @property
    def api_key(self) -> str | None:
        """The API key sent as a bearer token (settable between runs)."""
        return self._api_key

    @api_key.setter
    def api_key(self, value: str | None) -> None:
        self._api_key = value

    async def list_models(self) -> list[str]:
        """The model ids the endpoint serves (``GET <base_url>/models``); ``[]`` if it
        does not say. Never raises."""
        return await list_models(self._base_url, api_key=self._api_key)

    def reset(self) -> None:
        """Clear message history and reset the stop flag."""
        self._messages.clear()
        self._stop_event.clear()

    def stop(self, reason: str = "stopped") -> None:
        """Signal the agent to finish the current turn and stop cleanly.

        Safe to call from inside a tool or hook -- sets the stop flag without
        cancelling the task, so the current turn completes normally and
        ``on_after_agent`` is called before the loop exits. *reason* is
        reported as ``stop_reason`` and in the ``RunEnd`` event; the first
        reason given wins.
        """
        if self._stop_reason is None:
            self._stop_reason = reason
        self._stop_event.set()
        for child in self._running_children():
            child.stop(reason)

    def abort(self) -> None:
        """Halt immediately, abandoning in-flight tools.

        Cancels the current task. ``on_after_agent`` is NOT called. Use ``stop()``
        for a clean exit.
        """
        self._aborted = True
        self._stop_reason = "aborted"
        self._stop_event.set()
        for child in self._running_children():
            child.abort()
        if self._current_task is not None and not self._current_task.done():
            self._cancel_requested = self._current_task.cancel()

    @property
    def stopped(self) -> bool:
        """Whether stop() or abort() has been called."""
        return self._stop_event.is_set()

    @property
    def stop_reason(self) -> str | None:
        """The reason given to stop() ("aborted" after abort()); None if not stopped."""
        return self._stop_reason if self._stop_event.is_set() else None

    @property
    def turn(self) -> int:
        """Index of the current or last turn (1-based; 0 before the first)."""
        return self._turn_index

    @property
    def run_usage(self) -> Usage:
        """Live token usage of the current run (the object, not a copy)."""
        return self._run_usage

    def add_tools(self, *tools: str | ToolInfo) -> None:
        """Add tools by name or ToolInfo, resolved like the constructor's ``tools``.

        Remove one with ``agent.tools.pop(name)``.
        """
        self.tools.update(_resolve_tools(tools, self.root))

    async def discover_context_window(self) -> int | None:
        """Ask the server which context window it runs this model with.

        Sets and returns ``served_context_window`` (None when the server does not
        say; llama.cpp and Ollama do). A configured ``context_window`` is returned
        without asking. Never raises.
        """
        if self.context_window is not None:
            self.served_context_window = self.context_window
            return self.context_window
        n_ctx = await discover_context_window(
            self._base_url, api_key=self._api_key, model=self.model
        )
        self.served_context_window = n_ctx
        return n_ctx

    def context_tokens(self) -> int:
        """Estimated tokens of the next request: the last measured prompt plus the
        messages added since (3 chars per token), else an estimate of all of it."""
        if self._measured is not None and self._measured[1] <= len(self._messages):
            tokens, n = self._measured
            return tokens + estimate_tokens(self._messages[n:])
        return estimate_tokens(self._messages, self._all_tools())

    async def compact(self, focus: str | None = None) -> Compacted:
        """Replace the history with a summary the model writes (see ``coreloop.compact``).

        *focus* is added to the summary request. Returns the ``Compacted`` event (also
        sent to the trace). Raises ``CompactionError`` when there is nothing to compact
        or the model returns no summary; the history is then unchanged.
        """
        if not any(m.role != "system" for m in self._messages):
            raise CompactionError("nothing to compact")
        return await self._compact("manual", focus, None)

    async def _compact(self, reason: str, focus: str | None, limit: int | None) -> Compacted:
        before = self.context_tokens()
        summary = await summarise(self, focus, self._run_usage)
        new = compacted_history(self._messages, summary)
        after = estimate_tokens(new, self._all_tools())
        if limit is not None and after > limit:
            raise CompactionError(
                f"{after} tokens after compacting, over the limit of {limit}; the system "
                "prompt, tool schemas and pinned messages take most of the window"
            )
        self._messages = new
        self._measured = None
        logger.info("Compacted %d tokens of history into %d (%s)", before, after, reason)
        return self._emit(
            Compacted(
                run_id=self._run_id,
                turn=self._turn_index,
                reason=reason,
                tokens_before=before,
                tokens_after=after,
                summary=summary,
            )
        )

    @property
    def run_id(self) -> str:
        """Id of the current or last run (set by ``start()``); tags every event."""
        return self._run_id

    @property
    def last_run(self) -> RunEnd | None:
        """The ``RunEnd`` of the last ``run()``/``events()``: reason, usage, error."""
        return self._end

    def start(self, messages: str | list[Message]) -> None:
        """Load *messages* (or a prompt string) as the history and prepare a run,
        without calling the LLM.

        Clears the stop flag, inserts the system prompt (and nonce) as ``run()``
        does. Use before driving the loop yourself with ``step()`` or
        ``call_llm()`` / ``exec_tools()``.
        """
        self._stop_event.clear()
        self._aborted = False
        self._cancel_requested = False
        self._stop_reason = None
        self._run_id = uuid.uuid4().hex
        self._turn_index = 0
        self._run_usage = Usage()
        self._stop_error = None
        old, self._messages = self._messages, _as_messages(messages)
        if self._measured is not None:
            n = self._measured[1]
            if len(self._messages) < n or any(
                a is not b for a, b in zip(old[:n], self._messages[:n], strict=False)
            ):
                self._measured = None  # a different history: the measurement no longer applies

        if self.system and not (self._messages and self._messages[0].role == "system"):
            self._messages.insert(0, Message(role="system", content=self.system))

        # Prepend a per-run nonce to the system prompt so each run has a unique
        # prefix. This defeats Ollama's cross-request prompt-cache reuse (slot
        # selection by longest-common-prefix similarity), which can corrupt KV
        # state across independent requests that share a system prompt. The
        # nonce is constant within a run, so intra-conversation caching is kept.
        if (
            self.system_nonce
            and self._messages
            and self._messages[0].role == "system"
            and not (self._messages[0].content or "").startswith("[run:")  # continued run
        ):
            sys0 = self._messages[0]
            nonce = f"[run:{uuid.uuid4().hex}]\n"
            self._messages[0] = sys0.model_copy(update={"content": nonce + (sys0.content or "")})

    def append(self, *messages: Message) -> None:
        """Append messages to the history (e.g. a user reply between steps)."""
        self._messages.extend(messages)

    async def run(
        self,
        messages: str | list[Message],
        *,
        usage: Usage | None = None,
    ) -> AsyncIterator[Message]:
        """Run the agent loop, yielding messages as they are produced.

        The loop:
          1. Sends the message history to the LLM (streaming).
          2. If the LLM returns tool calls, executes each (with timeout).
          3. Appends results and repeats.
          4. Stops when the LLM returns a non-tool-call response.

        This is ``events()`` reduced to messages, and ``events()`` is ``start()``
        followed by ``step()`` until a turn is done or the agent is stopped.
        Write that loop yourself to decide between turns.

        Streaming notes:
          - Intermediate content delta messages have ``partial=True``.
          - The final assembled message for each LLM turn has ``partial=False``.
          - Tool result messages always have ``partial=False``.
        """
        async for ev in self.events(messages, usage=usage):
            if isinstance(ev, (LLMDelta, LLMEnd)):
                yield ev.message
            elif isinstance(ev, ToolEnd):
                yield ev.result

    async def events(
        self,
        messages: str | list[Message],
        *,
        usage: Usage | None = None,
    ) -> AsyncIterator[Event]:
        """Run the agent loop, yielding typed events (see ``coreloop.events``).

        Same loop and hooks as ``run()``, plus ``ToolStart`` before tools run,
        turn boundaries, and a final ``RunEnd`` with the end reason and usage
        (also kept as ``last_run``). Events also go to ``trace`` if set.

        Prepared assistant messages in *messages* (``meta["prepared"]``, tool calls
        the harness wrote, such as a subagent's template) whose calls
        have no results yet run first, in order, each followed by its results, with
        the tool hooks, at turn 0 and with ``prepared=True`` on their
        events; a failed call whose id is in ``meta["optional"]`` is dropped with its
        result.
        """
        self.start(messages)
        self._end = None
        self._current_task = asyncio.current_task()

        logger.debug("Agent.run starting: model=%s base_url=%s", self.model, self._base_url)
        yield self._emit(
            RunStart(
                run_id=self._run_id,
                model=self.model,
                parent_run_id=self._parent.run_id if self._parent is not None else None,
                parent_call_id=self._parent_call_id,
            )
        )
        await _safe_hook(self.hooks, "on_before_agent", self)
        reason = "done"
        try:
            async for ev in self._run_prepared():
                yield ev
            while True:
                if self._stop_event.is_set():
                    reason = self._stop_reason or "stopped"
                    break
                turn = Turn()
                async for ev in self._turn(usage, turn):
                    yield ev
                if turn.done:
                    if turn.assistant is None:
                        reason = self._stop_reason or "stopped"
                    break
        except asyncio.CancelledError:
            if not self._stop_event.is_set():
                self._finish("cancelled")
                raise
            reason = self._stop_reason or "stopped"  # abort() -- swallow
        except Exception as exc:
            self._finish("error", f"{type(exc).__name__}: {exc}")
            raise
        finally:
            if not self._aborted:
                await _safe_hook(self.hooks, "on_after_agent", self)
            await self._release_task()
        yield self._finish(reason)

    @overload
    async def ask(
        self, prompt: str | list[Message], *, schema: None = None, usage: Usage | None = None
    ) -> str: ...

    @overload
    async def ask[T: BaseModel](
        self, prompt: str | list[Message], *, schema: type[T], usage: Usage | None = None
    ) -> T: ...

    async def ask[T: BaseModel](
        self,
        prompt: str | list[Message],
        *,
        schema: type[T] | None = None,
        usage: Usage | None = None,
    ) -> str | T:
        """Run the full loop on *prompt* and return the answer.

        Without *schema*: the text of the run's final assistant reply ("" if the run
        ended without one: on tool calls, the turn limit or a stop).
        With *schema*: one extra LLM call, constrained to the schema, turns the
        conversation into a validated instance (its usage is added to
        ``last_run.usage``). Validation errors propagate.
        """
        async for _ in self.events(prompt, usage=usage):
            pass
        if schema is None:
            last = self._messages[-1] if self._messages else None
            return (last.content or "") if last and last.role == "assistant" else ""
        from .complete import complete  # complete imports this module

        extra = Usage()
        result = await complete(
            [*self._messages, Message(role="user", content=_SCHEMA_PROMPT)],
            model=self.model,
            base_url=self._base_url,
            api_key=self._api_key,
            schema=schema,
            timeout=self.llm_timeout,
            llm_extra_body=self.llm_extra_body,
            usage=extra,
            cache_dir=None,
            backend=self.backend,
            retries=self.max_retries,
        )
        for dst in (self._run_usage, usage, self._end.usage if self._end else None):
            if dst is not None:
                _add_usage(dst, extra)
        return result

    def add_hook(self, hook: AgentHooks) -> None:
        """Add *hook* after the agent's other hooks; it applies from the next hook call.

        For plugins and front ends that extend an agent they did not build (from a
        lifespan, a command or a tool). Find a hook again with
        ``coreloop.hooks.find_hook(agent.hooks, Kind)``.
        """
        if isinstance(self.hooks, HookChain):
            self.hooks.hooks.append(hook)
        elif type(self.hooks) is AgentHooks:  # the no-op default
            self.hooks = hook
        else:
            self.hooks = HookChain([self.hooks, hook])

    def fork(self, **overrides: Any) -> "Agent":
        """A child agent with this agent's settings and an empty history.

        Copies model, endpoint, key, system prompt, tools, root, timeouts,
        ``llm_extra_body``, backend, cache and trace sink; hooks are not copied
        (they hold per-run state) unless passed. Any constructor argument can be
        overridden. The child is linked to this agent: its events carry
        ``parent_run_id`` and ``depth``, and ``stop()``/``abort()`` on this
        agent reach it while it runs.
        """
        child = self._spawn(**overrides)
        child._link(self)
        return child

    def as_tool(
        self,
        name: str,
        description: str,
        *,
        schema: type[BaseModel] | None = None,
        max_depth: int = 3,
        hooks: "Callable[[Agent], AgentHooks | Sequence[AgentHooks | None] | None] | None" = None,
        prepare: "Callable[[str, Agent], list[Message]] | None" = None,
    ) -> ToolInfo:
        """Expose this agent as a tool that runs a fresh copy of it per call.

        The tool takes one ``task`` string. Each call forks this agent (so
        parallel calls do not share history), links the child to the calling
        agent and call, runs ``ask(task, schema=schema)``, and adds the child's
        usage to the caller's run. With *schema*, the result's ``data`` is the
        validated instance. Without its own trace sink, the child writes to the
        caller's. Calls deeper than *max_depth* levels return an error result
        instead of running. The caller's ``tool_timeout`` bounds the child.

        *hooks(caller)* builds each child's hooks (hooks hold per-run state, so
        they are not shared between calls); pass the caller's ``Permissions``
        on here to apply its rules to the child. *prepare(task, caller)* returns
        the messages the child starts with instead of the bare task, to give it
        context (files, a template, part of the caller's history).
        """
        template = self

        async def run_subagent(task: str, ctx: RunContext) -> ToolResult:
            return await delegate(
                template._spawn(),
                task,
                ctx,
                schema=schema,
                max_depth=max_depth,
                hooks=hooks,
                prepare=prepare,
            )

        return ToolInfo(
            name=name,
            description=description,
            parameters={
                "type": "object",
                "properties": {"task": {"type": "string", "description": "The task to delegate."}},
                "required": ["task"],
            },
            fn=run_subagent,
            context_param="ctx",
        )

    async def step(self, *, usage: Usage | None = None) -> Turn:
        """Run one turn on the current history: one LLM call plus its tool calls.

        Fires the per-turn hooks (not on_before_agent/on_after_agent). Call
        ``start()`` first. Returns the ``Turn``; ``turn.done`` is True when the
        LLM made no tool calls or the turn was stopped. ``abort()`` ends the
        step early and returns what was completed.
        """
        turn = Turn()
        async for _ in self._guarded(self._turn(usage, turn)):
            pass
        return turn

    async def call_llm(self, *, usage: Usage | None = None) -> Message | None:
        """One LLM call on the current history, without running tools.

        Fires the LLM hooks, appends the assistant message to the history and
        returns it; None if stopped mid-stream. If it has tool calls, every
        call needs a tool result in the history before the next LLM call:
        pass them to ``exec_tools()`` or append ``role="tool"`` messages.
        """
        async for _ in self._guarded(self._stream_llm_response(usage)):
            pass
        return self._accept_llm_result()

    async def exec_tools(self, calls: Sequence[ToolCall]) -> list[Message]:
        """Execute *calls* (in parallel, with tool hooks) and append their results."""
        results: list[Message] = []
        async for ev in self._guarded(self._run_tools(calls)):
            if isinstance(ev, ToolEnd):
                results.append(ev.result)
        return results

    # -- tool registry ---------------------------------------------

    def _all_tools(self) -> list[ToolInfo]:
        return list(self.tools.values())

    def _resolve_tool(self, name: str) -> ToolInfo | None:
        return self.tools.get(name)

    # -- loop helpers ----------------------------------------------

    def _emit[E: Event](self, event: E) -> E:
        """Tag *event* with this agent's depth and send it to the trace sink (failures
        are logged, never raised)."""
        event.depth = self.depth
        if self.trace is not None:
            try:
                self.trace(event)
            except Exception as exc:  # noqa: BLE001 -- a broken trace sink must not abort the agent
                logger.warning("Trace sink raised %s: %s", type(exc).__name__, exc)
        return event

    def _finish(self, reason: str, error: str | None = None) -> RunEnd:
        """Record and emit the RunEnd for this run."""
        self._end = RunEnd(
            run_id=self._run_id,
            turn=self._turn_index,
            reason=reason,
            usage=self._run_usage.model_copy(),
            error=error if error is not None else self._stop_error,
        )
        return self._emit(self._end)

    def _spawn(self, **overrides: Any) -> "Agent":
        kwargs: dict[str, Any] = {
            "model": self.model,
            "base_url": self._base_url,
            "api_key": self._api_key,
            "system": self.system,
            "tools": list(self.tools.values()),
            "root": self.root,
            "http_request_timeout": self.http_request_timeout,
            "tool_timeout": self.tool_timeout,
            "llm_timeout": self.llm_timeout,
            "llm_extra_body": self.llm_extra_body,
            "context_window": self.context_window,
            "max_result_tokens": self.max_result_tokens,
            "auto_compact": self.auto_compact,
            "compact_reserve": self.compact_reserve,
            "compact_at": self.compact_at,
            "cache_dir": None,
            "backend": self.backend,
            "system_nonce": self.system_nonce,
            "trace": self.trace,
            "max_retries": self.max_retries,
        }
        kwargs.update(overrides)
        child = Agent(**kwargs)
        if "cache_dir" not in overrides:
            child._cache = self._cache
        if "model" not in overrides and "base_url" not in overrides:
            child.served_context_window = self.served_context_window
        return child

    def _link(self, parent: "Agent", call_id: str | None = None) -> None:
        self._parent = parent
        self._parent_call_id = call_id
        self.depth = parent.depth + 1
        parent._children.add(self)

    def _running_children(self) -> list["Agent"]:
        return [c for c in self._children if c._current_task is not None]

    async def _release_task(self) -> None:
        """Forget the current task and withdraw abort()'s cancel request.

        abort() cancels the task; when the loop swallows that (or ends before the
        cancel is delivered), uncancel it so it does not leak into the caller.
        Before Python 3.13, uncancel() leaves an undelivered cancel pending, so
        absorb it here with one checkpoint.
        """
        task = self._current_task
        withdraw = self._cancel_requested and task is not None and task.cancelling() > 0
        self._cancel_requested = False
        self._current_task = None
        if not withdraw or task is None:
            return
        task.uncancel()
        if sys.version_info < (3, 13):
            try:
                await asyncio.sleep(0)
            except asyncio.CancelledError:
                pass

    async def _guarded(self, gen: AsyncIterator[Event]) -> AsyncIterator[Event]:
        """Drive *gen* as the current task so abort() can cancel it; swallow that cancel."""
        self._current_task = asyncio.current_task()
        try:
            async for ev in gen:
                yield ev
        except asyncio.CancelledError:
            if not self._aborted:
                raise
        finally:
            await self._release_task()

    async def _turn(self, usage: Usage | None, turn: Turn) -> AsyncIterator[Event]:
        """One turn, streamed; fills *turn* as it goes."""
        self._turn_index += 1
        yield self._emit(TurnStart(run_id=self._run_id, turn=self._turn_index))
        await _safe_hook(self.hooks, "on_before_turn", self)
        limit = compact_limit(self.served_context_window, self.compact_reserve, self.compact_at)
        if self.auto_compact and limit is not None and self.context_tokens() > limit:
            try:
                yield await self._compact("auto", None, limit)
            except CompactionError as exc:
                self._stop_error = f"context full: {exc}"
                self.stop("context_full")
        if not self._stop_event.is_set():
            async for ev in self._stream_llm_response(usage):
                yield ev
        turn.assistant = self._accept_llm_result()
        if turn.assistant is not None and turn.assistant.tool_calls:
            logger.debug(
                "LLM requested %d tool call(s): %s",
                len(turn.assistant.tool_calls),
                [tc.function.name for tc in turn.assistant.tool_calls],
            )
            async for ev in self._run_tools(turn.assistant.tool_calls):
                if isinstance(ev, ToolEnd):
                    turn.tool_results.append(ev.result)
                yield ev
        elif turn.assistant is not None:
            logger.debug("LLM finished without tool calls")
        await _safe_hook(self.hooks, "on_after_turn", self)
        yield self._emit(
            TurnEnd(
                run_id=self._run_id,
                turn=self._turn_index,
                assistant=turn.assistant,
                done=turn.done,
            )
        )

    def _accept_llm_result(self) -> Message | None:
        """Append the last LLM message to the history unless the turn was stopped."""
        if self._stop_event.is_set() or self._llm_last_chunk is None:
            return None
        self._messages.append(self._llm_last_chunk)
        return self._llm_last_chunk

    async def _run_prepared(self) -> AsyncIterator[Event]:
        """Run the calls of prepared assistant messages that have no results yet, in
        order, putting each one's results right after it."""
        i = 0
        while i < len(self._messages):
            msg = self._messages[i]
            i += 1
            if msg.role != "assistant" or not msg.tool_calls or not msg.meta.get("prepared"):
                continue
            if i < len(self._messages) and self._messages[i].role == "tool":
                continue  # already answered
            rest = self._messages[i:]
            del self._messages[i:]
            try:
                async for ev in self._run_tools(msg.tool_calls, prepared=True):
                    yield ev
                self._drop_failed_optional(i - 1)
            finally:
                i = len(self._messages)
                self._messages.extend(rest)

    def _drop_failed_optional(self, at: int) -> None:
        """Drop the failed optional calls (``meta["optional"]``) of the prepared message
        at *at*, which ends the history, and their results."""
        last = self._messages[at]
        optional = set(last.meta.get("optional", ()))
        results = self._messages[at + 1 :]
        failed = {m.tool_call_id for m in results if m.is_error and m.tool_call_id in optional}
        if not failed:
            return
        kept = [tc for tc in last.tool_calls or [] if tc.id not in failed]
        head = (
            [last.model_copy(update={"tool_calls": kept or None})] if kept or last.content else []
        )
        self._messages[at:] = head + [m for m in results if m.tool_call_id not in failed]

    async def _run_tools(
        self, calls: Sequence[ToolCall], *, prepared: bool = False
    ) -> AsyncIterator[Event]:
        turn = self._turn_index
        for tc in calls:
            yield self._emit(ToolStart(run_id=self._run_id, turn=turn, call=tc, prepared=prepared))
        tasks = [asyncio.ensure_future(exec_tool(tc, self)) for tc in calls]
        try:
            results = await asyncio.gather(*tasks)
        except BaseException:
            # A call raised (HookError) or the run was cancelled: stop the other
            # calls and wait for their cleanup, so none runs on holding the
            # serial lock or a subprocess.
            for t in tasks:
                t.cancel()
            outcomes = await asyncio.gather(*tasks, return_exceptions=True)
            # Answer every call: APIs reject a history with unanswered tool calls.
            for tc, outcome in zip(calls, outcomes, strict=True):
                if isinstance(outcome, BaseException):
                    cut = ToolResult(content="Error: interrupted before it finished", is_error=True)
                    self._messages.append(_tool_message(tc, cut))
                else:
                    self._messages.append(_tool_message(*outcome))
            raise
        limit = result_limit(self.max_result_tokens, self.served_context_window)
        for tc, result, tool_duration in results:
            tool_msg = _tool_message(tc, result, tool_duration)
            info = self._resolve_tool(tc.function.name)
            capped = cap_text(tool_msg.content or "", limit, info.truncate if info else "middle")
            if capped != tool_msg.content:
                tool_msg.meta["full_output"] = tool_msg.content
                tool_msg.content = capped
            self._messages.append(tool_msg)
            yield self._emit(
                ToolEnd(run_id=self._run_id, turn=turn, call=tc, result=tool_msg, prepared=prepared)
            )

    async def _stream_llm_response(self, usage: Usage | None) -> AsyncIterator[Event]:
        self._llm_last_chunk = None
        injected = await _safe_hook(self.hooks, "on_before_llm", self)
        if injected is not None:
            replacement = await _safe_hook(self.hooks, "on_after_llm", self, injected)
            self._llm_last_chunk = injected if replacement is None else replacement
            yield self._emit(
                LLMEnd(run_id=self._run_id, turn=self._turn_index, message=self._llm_last_chunk)
            )
            return
        view = await _safe_hook(self.hooks, "prepare_messages", self, list(self._messages))
        sent = len(self._messages)
        try:
            async with asyncio.timeout(self.llm_timeout):
                async for chunk in stream_chat(
                    base_url=self._base_url,
                    api_key=self._api_key,
                    model=self.model,
                    messages=self._messages if view is None else view,
                    tools=self._all_tools() or None,
                    timeout=self.http_request_timeout,
                    llm_extra_body=self.llm_extra_body,
                    usage=usage,
                    cache=self._cache,
                    backend=self.backend,
                    retries=self.max_retries,
                ):
                    if self._stop_event.is_set():
                        return
                    self._llm_last_chunk = chunk
                    if chunk.partial:
                        await _safe_hook(self.hooks, "on_stream_chunk", self, chunk)
                        yield self._emit(
                            LLMDelta(run_id=self._run_id, turn=self._turn_index, message=chunk)
                        )
                    else:
                        if chunk.usage is not None:
                            if chunk.usage.prompt_tokens:
                                self._measured = (chunk.usage.prompt_tokens, sent)
                            self._run_usage.prompt_tokens += chunk.usage.prompt_tokens
                            self._run_usage.completion_tokens += chunk.usage.completion_tokens
                            self._run_usage.total_tokens += chunk.usage.total_tokens
                        replacement = await _safe_hook(self.hooks, "on_after_llm", self, chunk)
                        if replacement is not None:
                            self._llm_last_chunk = replacement
                        yield self._emit(
                            LLMEnd(
                                run_id=self._run_id,
                                turn=self._turn_index,
                                message=self._llm_last_chunk.model_copy(),
                            )
                        )
        except asyncio.CancelledError:
            if self._stop_event.is_set():
                return
            raise
