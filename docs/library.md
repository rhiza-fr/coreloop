# The coreloop library

`coreloop` is an async agent loop for any OpenAI-compatible API. `Agent.run()` sends the
history to the model, runs the tool calls it asks for, and loops until it answers without
one, streaming `Message` objects as it goes. Everything around that loop is yours:

- **No hidden prompt.** An `Agent` sends only the system prompt, messages and tools you
  give it. `default_system()` is there if you want `core`'s short coding prompt.
- **Observe and intercept** every stage with [hooks](#hooks), or read
  [typed events and JSONL traces](#events-and-tracing).
- **Control the loop**: [stop, abort, or drive it turn by turn](#driving-the-loop-yourself).
- **Compose**: [custom tools](#custom-tools), [agents as tools](#subagents),
  [MCP servers](tools.md#mcp-servers), [code mode](tools.md#code-mode),
  [structured output](#structured-output).

The `core` CLI is built from these pieces; see [cli.md](cli.md). Built-in tools are in
[tools.md](tools.md).

## Contents

- [Quick start](#quick-start)
- [`Agent`](#agent) · [Driving the loop yourself](#driving-the-loop-yourself)
- [Custom tools](#custom-tools)
- [Hooks](#hooks) · [Permissions](#permissions)
- [Events and tracing](#events-and-tracing) · [Compaction](#compaction)
- [Subagents](#subagents)
- [Structured output](#structured-output)
- [Images](#images) · [`Message`](#message) · [Saving history](#saving-history)
- [Profiles and `AgentConfig`](#profiles-and-agentconfig)
- [Logging](#logging) · [Caching](#caching) · [Retries](#retries)

## Quick start

```python
import asyncio
from coreloop import Agent, Message

agent = Agent(
    model="gpt-5-mini",
    base_url="https://api.openai.com/v1",
    api_key="sk-...",
    tools=["read", "ls", "grep"],
    root="/tmp/sandbox",
)


async def main():
    async for msg in agent.run([Message(role="user", content="What files are here?")]):
        if msg.role == "assistant" and not msg.partial and msg.content:
            print(msg.content)


asyncio.run(main())
```

Or load settings from a named profile in `~/.coreloop/config.toml` (see [Profiles](#profiles-and-agentconfig)):

```python
agent = Agent.from_profile("openai")
```

`ask()` is the short form when you only want the final text:

```python
answer = await agent.ask("What files are here?")
```

## `Agent`

```python
Agent(
    model: str,
    *,
    # Endpoint
    base_url: str = "http://localhost:11434/v1",
    api_key: str | None = None,
    backend: Backend | None = None,       # request/stream format; default OpenAI-compatible
    llm_extra_body: dict | None = None,   # merged into every request body
    context_window: int | None = None,    # tokens; needed for auto-compaction, see Compaction
    max_result_tokens: int | None = None, # cap per tool result; default min(window // 8, 8192); full text in meta
    auto_compact: bool = True,            # see Compaction; needs a known window or compact_at
    compact_reserve: int | None = None,
    compact_at: int | None = None,
    # Prompt, tools and hooks
    system: str | None = None,
    system_nonce: bool = False,           # per-run nonce in the system prompt (defeats Ollama prefix reuse)
    tools: list[str | ToolInfo] | None = None,
    root: str | Path | None = None,       # file and bash tools are scoped to it
    hooks: AgentHooks | list[AgentHooks] | None = None,
    # Timeouts and retries
    llm_timeout: float = 300.0,           # asyncio wall for the entire LLM turn
    http_request_timeout: float = 300.0,  # httpx per-chunk read timeout
    tool_timeout: float = 360.0,          # hard wall per tool call
    max_retries: int = 2,                 # re-send on 429/5xx or connection errors before streaming
    # Cache and trace
    cache_dir: Path | str | None = None,  # opt-in response cache
    trace: str | Path | Callable[[Event], None] | None = None,  # JSONL path or event sink
)
```

`tools` accepts built-in names (`"read"`, `"ls"`, `"edit"`, `"write"`, `"grep"`, `"bash"`,
`"python"`, `"web_search"`, `"web_fetch"`, `"ask_user"`, `"skill"`, `"subagent"`), names of `@tool`-registered functions, or `ToolInfo`
objects. `backend` is an object with the methods of the `Backend` protocol in
`coreloop._api_client` (a private module that may change). File tools are scoped to `root`; an unknown name raises `ValueError`. An agent
has exactly the tools you list — there is no implicit inclusion of the global registry.

`run(messages)` is an async generator. Partial streaming chunks have `partial=True`;
the final assembled message for each LLM turn has `partial=False`. Pass
`usage=Usage()` to accumulate token counts across turns.

| Method / property | Description |
|---|---|
| `run(messages, *, usage=None)` | Run the agent loop, yielding `Message` objects; `messages` may be a prompt string |
| `ask(prompt, *, schema=None, usage=None)` | Run the loop and return the final text (`""` if the run ended without a reply), or a validated `schema` instance |
| `fork(**overrides)` | Child agent with the same settings, empty history, linked to this one |
| `as_tool(name, description, *, schema=None, max_depth=3, hooks=None, prepare=None)` | This agent as a tool; each call runs a fresh fork |
| `events(messages, *, usage=None)` | Same loop, yielding typed events (see [Events and tracing](#events-and-tracing)) |
| `stop(reason="stopped")` | Finish the current turn cleanly, then exit. Safe from a hook or tool. |
| `stop_reason` | Reason given to `stop()` (`"aborted"` after `abort()`), else `None` |
| `last_run` | `RunEnd` of the last `run()`/`events()`: `reason`, `usage`, `error` |
| `run_id` | Id of the current or last run; tags every event |
| `turn` | Index of the current or last turn (1-based) |
| `run_usage` | Live token usage of the current run |
| `tools` | Mutable `dict[str, ToolInfo]` of the tools offered to the LLM |
| `add_tools(*tools)` | Add tools by name or `ToolInfo` |
| `add_hook(hook)` | Add a hook after the agent's other hooks (see [Hooks](#hooks)) |
| `abort()` | Cancel immediately; `on_after_agent` is not called. Tool calls cut off get an error result, so the history can be continued |
| `reset()` | Clear history and stop flag |
| `system` | Settable; also replaces the system message in the stored history |
| `discover_context_window()` | Async: ask the server (llama.cpp, Ollama) for the context window; turns on auto-compaction |
| `compact(focus=None)` | Async: compact the history now (see [Compaction](#compaction)) |
| `stopped` | `True` after `stop()` or `abort()` |
| `base_url`, `api_key` | Settable between runs, e.g. to switch endpoints |
| `list_models()` | Async: the model ids the endpoint serves (`GET /models`) |
| `messages` | Shallow copy of full chat history from the last `run()` |
| `start(messages)` | Load history (adds system prompt) for driving the loop yourself |
| `step(*, usage=None)` | One turn (LLM call + its tools); returns a `Turn` |
| `call_llm(*, usage=None)` | One LLM call; appends and returns the assistant message |
| `exec_tools(calls)` | Run tool calls (with hooks); appends and returns the results |
| `append(*messages)` | Add messages to the history between steps |

### Driving the loop yourself

`run()` is `start()` plus `step()` until a turn is
done. Write the loop to decide between turns (approval, routing, model switching):

```python
agent.start([Message(role="user", content="Fix the failing test")])
while True:
    turn = await agent.step()
    if turn.done or agent.stopped:
        break
    if over_budget():
        agent.model = "cheaper-model"
```

For finer control split a turn: `msg = await agent.call_llm()`, inspect
`msg.tool_calls`, then `await agent.exec_tools(msg.tool_calls)`. Every tool call needs a
result in the history before the next LLM call. `step()` fires the per-turn hooks only;
`on_before_agent`/`on_after_agent` (and so `MaxTurnsHook`'s reset) belong to `run()`.

### Continuing a conversation

Pass `agent.messages` to keep history across runs:

```python
async for msg in agent.run([Message(role="user", content="Hello")]):
    ...

agent.model = "stronger-model"
async for msg in agent.run(agent.messages + [Message(role="user", content="Now do X")]):
    ...
```

## Custom tools

```python
from coreloop import tool


@tool
async def read_env(name: str) -> str:
    """Read an environment variable."""
    import os

    return os.environ.get(name, "(not set)")


# Attach by name or pass the ToolInfo object directly
agent = Agent(model="...", tools=["read_env"])
agent = Agent(model="...", tools=[read_env])  # equivalent
```

`@tool` infers JSON Schema from type annotations (`str`, `int`, `float`, `bool`,
`list[T]`, `dict`, `Optional[T]`, `Literal[...]` as an enum). Unrecognised types fall back to
`string` with a warning. The description is the docstring's first paragraph, and a numpy-style
`Parameters` section describes the arguments. Override name or description:

```python
@tool(name="my_read", description="Read a local file")
async def _impl(path: str) -> str: ...


@tool(allow_override=True)  # re-register if a tool with that name already exists
async def read_env(name: str) -> str: ...
```

The decorated object is both a `ToolInfo` and directly callable (`await my_tool(...)`
works alongside registration).

**Sync tools.** A plain `def` works too; it runs in a daemon thread so it does not block
the loop. On timeout the thread is abandoned, not killed, and does not keep the process from exiting.

**Run context.** Annotate a parameter as `RunContext` to receive the run: it is left out of
the schema and filled in by the agent.

```python
from coreloop import RunContext, ToolResult, tool


@tool
async def search(query: str, ctx: RunContext) -> ToolResult:
    """Search the index."""
    hits = index.search(query)
    if not hits:
        ctx.agent.stop("nothing_found")  # also: ctx.call.id, ctx.run_id, ctx.turn, ctx.usage
    return ToolResult(content=format_hits(hits), data=hits, is_error=not hits)
```

**Structured results.** Return a `ToolResult` instead of a string: `content` is what the
LLM sees, `data` stays on the tool message for your code, and `is_error` flags failure.
Validation errors, timeouts, exceptions and the built-in tools' own failures (such as
`edit` not finding its text) set `is_error` too. Both are on the tool
`Message` and the `ToolEnd` event; neither is sent to the API.

**Concurrency.** Tool calls from one LLM turn run in parallel. Pass
`@tool(parallel_safe=False)` for tools that must not overlap; unsafe calls run one at a
time in call order while safe ones stay parallel. The built-in `edit`, `write`, `bash`,
`ask_user` and `skill` are unsafe.

**Changing the tool set.** `agent.tools` is a plain `dict[str, ToolInfo]`; change it
between turns (for example in `on_before_turn`) to vary what the LLM is offered.
`agent.add_tools("read", my_tool)` resolves names like the constructor does.

Registry helpers:

```python
from coreloop import list_tools, get_tool, clear_registry
from coreloop.tool_registry import unregister

list_tools()  # list[ToolInfo] — all globally registered tools
get_tool("read_env")  # ToolInfo | None
unregister("my_read")  # remove one tool
clear_registry()  # remove all tools (useful in tests)
```

## Hooks

Subclass `AgentHooks` to observe or intercept any stage of the loop:

```python
from coreloop import AgentHooks, MaxTurnsHook


class LogHook(AgentHooks):
    async def on_before_tool(self, agent, name, args, call):
        print(f"→ {name}({args}) [{call.id}]")
        return None  # None = run the tool


agent = Agent(..., hooks=LogHook())
agent = Agent(..., hooks=[LogHook(), MaxTurnsHook(10)])  # a list composes hooks in order
```

Hook firing order per turn:

```
on_before_turn
on_before_llm   → return Message to skip the LLM call entirely
prepare_messages → return list[Message] to send instead of the history (history unchanged)
  <LLM streams>      on_stream_chunk for each partial message
on_after_llm    → return Message to replace before appending to history
  for each tool (in parallel):
    on_before_tool  → str/ToolResult: inject result; Deny(reason): refuse; Rewrite(args): change args
      <tool runs>
    on_after_tool   → return str/ToolResult to replace result in history
on_after_turn
```

`on_before_agent` / `on_after_agent` bracket the entire `run()` call.
`on_after_agent` is **not** called after `abort()`.

With a list of hooks: notifications reach every hook; the first `on_before_llm` injection
wins; `on_after_llm`, `on_after_tool` and `prepare_messages` form a pipeline;
`on_before_tool` applies each `Rewrite` in turn and stops at the first str, `ToolResult` or `Deny`.

Errors: hook exceptions are logged and swallowed, so an observer bug cannot crash the
agent, except that:

- an exception in `on_before_tool` **denies** the call (fail-closed), so a broken policy
  hook never lets a tool run;
- a hook class with `critical = True` has its exceptions re-raised as `HookError`, ending
  the run;
- any hook may raise `HookError` itself to end the run.

`prepare_messages` is the seam for memory and context management (truncation,
summaries, retrieval). `Message.meta` is a free-form dict that is never sent to the
API; use it to tag messages (`pinned`, `source`) for such policies.

`MaxTurnsHook(n)` calls `agent.stop("max_turns")` after `n` turns; the counter resets on each
`run()`, so it enforces a per-run limit, not a lifetime one.

`agent.add_hook(hook)` adds a hook to an agent that already exists, after its other hooks;
plugins use it from a [lifespan](cli.md#plugins-your-own-tools-and-commands), a command or a tool.
`find_hook(agent.hooks, Kind)` (from `coreloop.hooks`) returns the first hook of that type,
looking inside chains, or `None`.

### Permissions

`Permissions` is a hook that allows, asks about or denies each tool call by tool name and
path:

```python
from coreloop import Agent, Permissions
from coreloop.permissions import Decision, Request


async def asker(request: Request) -> Decision:
    answer = input(f"Allow {request.tool} {request.path or ''}? [y/a/n] ")
    return Decision(answer in ("y", "a"), always=answer == "a")


perms = Permissions(
    allow=["edit:docs/*"],
    ask=["edit", "write", "bash"],
    deny=["*:~/.ssh/*"],
    asker=asker,
)
agent = Agent(model="qwen3.5:9b", tools=["read", "edit", "write", "bash"], hooks=perms)
```

A rule is a tool name (`*` and `?` work as in file names), optionally followed by `:` and
a path glob. The path of a call is its `path` argument (`workdir` for `bash`), resolved
against the agent's root; a relative or `~` path in a rule is expanded the same way, and `*`
also matches `/`. A rule with a path never matches a call without one.

Any matching `deny` rule denies the call. Otherwise the most specific matching `allow` or
`ask` rule decides (an exact path beats a glob, a glob beats a bare tool name; on a tie,
`ask` wins), and with no match, `default` (`"allow"`) does. To ask, the hook awaits
`asker(Request)`; the `Decision` allows the call, allows it for the rest of the session
(`always=True` adds an exact `allow` rule), or denies it with a `reason` that the model
reads. With no asker, a call that needs asking is denied. `perms.add("ask", rule)` adds a
rule later; `Permissions.of(agent)` finds the hook in an agent's hooks.

`protect` rules are deny rules checked first. By default (`protect=None`) they cover
`~/.ssh`, `~/.claude` and coreloop's saved sessions for every tool; `protect=[]` drops them.
A protect rule that starts with `!` is an exception to the others (not to `deny` rules): by
default `read`, `ls` and `grep` may reach `skills`, `agents`, `commands`, `output-styles`
and `CLAUDE.md` in `~/.claude`, so an agent can read Claude Code's skills but not write
them. `default_protected()` lists the defaults, to extend them.

A `bash` call is also checked by the paths its command names: `~` and `$HOME`, absolute
paths (on Windows also Git Bash's `/d/...`), and paths with a `..` part. A deny rule
matching any of them denies the call, whether or not the path exists. A path outside the
root asks (a bare `/x/y` only if it or its parent directory exists, so regexes and URL
paths do not), unless an `allow` rule with a path matches it (`allow=["bash"]` alone does
not), so with no asker it is denied. Denials tell the model they are a boundary, not an
error to work around.

Rules decide what to ask about; they are not a sandbox. `bash` and `python` can reach any
file whatever their path argument says, and the command check misses `cd ..`, variables
and `python -c`.

## Events and tracing

`agent.events(messages)` runs the same loop as `run()` and yields typed events, all
tagged with `run_id`, `turn`, `depth` (0 for the top agent, 1 for its subagents, ...) and
`time`:

```
RunStart -> (TurnStart -> Compacted? -> LLMDelta* -> LLMEnd -> (ToolStart* -> ToolEnd*)? -> TurnEnd)* -> RunEnd
```

`ToolStart` arrives before the tool runs; `LLMEnd.message` and `TurnEnd.assistant` are the
message stored in history (after `on_after_llm`), so `run()` yields hook replacements; `RunStart` carries `parent_run_id` and `parent_call_id` for subagents; `RunEnd` carries `reason` (`"done"`, `"max_turns"`,
`"stopped"` or any reason given to `stop()`, `"aborted"`, `"cancelled"`, `"error"`,
`"context_full"`), the run's summed `usage`, and `error`; a `Compacted` event marks a
[compaction](#compaction). `step()` emits the turn events only.

An assistant message in the history whose `meta["prepared"]` is true and whose calls have no
results yet holds tool calls the harness wrote, not the model (a subagent's template):
`events()` runs them first, through the tool hooks, before the first turn. Their `ToolStart`/`ToolEnd` have
`turn=0` and `prepared=True`. A failed call whose id is in `meta["optional"]` is removed
from the history together with its result.

`Agent(trace="run.jsonl")` appends every event except `LLMDelta` to a JSONL file; pass
any callable instead to receive `Event` objects (`trace=events.append`). A run that
raises still writes its `RunEnd` (reason `"error"`) first. A failing sink is logged and
ignored. `read_trace(path)` loads a trace back.

```python
async for ev in agent.events([Message(role="user", content="...")]):
    if ev.kind == "tool_start":
        print("running", ev.call.function.name)
print(agent.last_run.reason, agent.last_run.usage)
```

## Compaction

Compaction needs a limit: the context window or `compact_at`. `core` and config subagents ask
the server for the window. An `Agent` you build does not, so set `context_window` or
`compact_at`, or `await agent.discover_context_window()` once before the first run; otherwise
auto-compaction is off.

Before each turn's LLM call the agent estimates the next request: the last `prompt_tokens` the
server reported plus 3 chars per token for what was added since (`agent.context_tokens()`).
When that passes `window - reserve` or `compact_at`, the history is replaced by a summary
before the call is made. Ollama silently drops the start of an over-long prompt rather
than failing, so the check never waits for an error. `call_llm()` on its own never compacts.

```python
Agent(
    ...,
    context_window=None,  # tokens; else what discover_context_window() found
    auto_compact=True,  # off when neither the window nor compact_at is known
    compact_reserve=None,  # tokens kept free; default clamp(window // 5, 1024, 16384)
    compact_at=None,  # compact at this many tokens even when the window allows more
)
```

All are profile keys too; `compact_at = 200000` keeps a 1M model fast and cheap.

- The summary request is the unchanged history plus the request as the last user
  message, with the agent's tools and extra body, so the server reuses its cached prompt.
  When that would not fit, or the server answers 400, the history goes as a text
  transcript instead: oldest exchanges first, tool outputs are clipped, then dropped, then
  only user text is kept, then the exchange is left out; the newest is never left out.
- The summary has fixed headings (`coreloop.compact.HEADINGS`: Goal, Constraints, Progress,
  Key Decisions, Files, Next Steps); a summary without them gets one nudge. A later
  compaction updates the earlier summary.
- The new history: the system message, messages with `meta["pinned"]` (a subagent's
  context files), loaded skills and the `<skill>` block of a user message with
  `meta["skill"]` (the REPL's `/name` skill commands; the request after the block becomes
  the task), then one user message with the summary, the files
  `edit` and `write` changed, and, mid-run, the task in the user's words. Between prompts
  an assistant acknowledgement follows it.
- The replaced messages stay on the summary message as `meta["compacted"]` (never sent),
  so a saved session keeps everything.
- `Compacted` (`reason` `"auto"` or `"manual"`, `tokens_before`, `tokens_after`, `summary`)
  goes to the trace and `events()`.
- A run whose history does not fit even after compacting (the system prompt and tool
  schemas take most of the window) ends with reason `"context_full"` and an `error` that
  says so; the history is unchanged. So does a model that returns no summary.

`await agent.compact(focus=None)` compacts now and returns the `Compacted` event; it
raises `coreloop.compact.CompactionError` (history unchanged) when there is nothing to compact or no
summary comes back.

## Subagents

`agent.as_tool(name, description)` turns an agent into a tool. Each call runs a fresh fork,
so parallel calls do not share history.

```python
researcher = Agent(model="...", tools=[population], system="Answer using the tool.")
lead = Agent(
    model="...",
    tools=[researcher.as_tool("research", "Look up a city", schema=Facts)],
    trace="run.jsonl",
)
answer = await lead.ask("Which is bigger, Paris or Tokyo?")
```

- The child is linked to the calling agent: its usage is added to the caller's run,
  `stop()`/`abort()` on the caller reach it, its events carry its `depth`, and its
  `RunStart` carries `parent_run_id` and `parent_call_id`. A child without its own trace sink writes to the
  caller's, so one JSONL file holds the whole tree.
- With `schema`, the tool result's `data` is the validated instance and `content` its JSON.
- Calls deeper than `max_depth` (default 3) return an error result instead of running.
- The caller's `tool_timeout` bounds each child, unless the tool sets its own:
  `ToolInfo.timeout` (seconds) overrides the agent's for that tool.
- `hooks=fn(caller)` builds each child's hooks; a child has none otherwise, so pass the
  caller's permissions on: `hooks=lambda caller: Permissions.of(caller)`.
- `prepare=fn(task, caller)` returns the messages the child starts with instead of the bare
  task: files, a template, or part of the caller's history. Include a prepared
  assistant message (see [events](#events-and-tracing)) to have the child make tool calls before its
  first turn.
- `coreloop.agent.delegate(child, task, ctx, ...)` is what each call does, for a tool that
  builds its child itself (another profile, tools chosen per call). The
  `[config.agents.*]` subagents ([tools.md](tools.md#subagents)) are built this way.
- `build_tools()` turns a name from a profile's `[config.agents]` (merged with
  `[profiles.<name>.config.agents]`) into its tool when you pass the profile:
  `build_tools(["read", "explore"], root, load_profile("work"))`. Without
  `build_tools()`, `coreloop.subagents.make_subagent_tool(name, spec, profile=None)` makes
  one from a table, and `make_adhoc_subagent_tool(settings=None)` makes the built-in
  `subagent` tool (*settings*, a merged profile, sets its `max_parallel`).
- `fork(**overrides)` copies every constructor setting (model, endpoint, tools, timeouts,
  context window and compaction, cache, trace sink, ...) except hooks, which hold per-run state.

`ask(prompt, schema=Model)` runs the full tool loop, then makes one extra LLM call
constrained to the schema and returns a validated instance; that call's usage is added to
`last_run.usage` but is not part of the traced `RunEnd`.

### Subagents in plugins

**Watching the tree.** The trace sink already receives the events of the agent and of every
child that has no sink of its own, each tagged with `depth` and `run_id`. To watch without
replacing a `--trace` file, wrap the sink the agent has:

```python
def watch(agent, on_event):
    """Send every event of *agent* and its subagents to *on_event* too."""
    old = agent.trace

    def sink(event):
        on_event(event)
        if old is not None:
            old(event)

    agent.trace = sink
```

`fork()` copies the sink when it is called, so wrap before forking; `as_tool()` children pick
up the caller's sink at each call.

**An inbox.** To send a running subagent a message, queue it and add it to the history from
`on_before_turn`, which runs before each LLM call:

```python
import asyncio

from coreloop import AgentHooks, Message


class Inbox(AgentHooks):
    def __init__(self):
        self.queue: asyncio.Queue[str] = asyncio.Queue()

    async def on_before_turn(self, agent):
        while not self.queue.empty():
            agent.append(Message(role="user", content=self.queue.get_nowait()))


inbox = Inbox()
child = lead.fork(hooks=inbox)
task = asyncio.create_task(child.ask("Survey the tests"))
inbox.queue.put_nowait("Skip tests/fixtures.")
```

**Background children.** A forked child is linked: `stop()`/`abort()` on the parent reach it
while it runs, also when the parent is between runs. Nothing ends it when the session
ends, so in `core` a plugin cancels its tasks from a [lifespan](cli.md#plugins-your-own-tools-and-commands):

```python
from contextlib import asynccontextmanager

from coreloop.cli import lifespans

background: set[asyncio.Task] = set()


@asynccontextmanager
async def stop_background(agent, profile):
    try:
        yield
    finally:
        for task in background:
            task.cancel()
        await asyncio.gather(*background, return_exceptions=True)


lifespans.append(stop_background)
```

## Structured output

`complete()` is a one-shot call — no tools, no loop. With `schema`, output is constrained
via `response_format: {"type": "json_schema"}` and validated before it is returned.

```python
from pydantic import BaseModel
from coreloop import complete


class Triage(BaseModel):
    category: str
    urgent: bool


result = await complete("Kettle broke again.", model="qwen3:8b", schema=Triage)
# -> Triage(category='...', urgent=True)
```

Without `schema` it returns the final `Message`. `ValidationError` propagates to the
caller, so retry policy stays yours.

`prompt` also accepts a message list, which makes "loop, then extract" compose:

```python
async for _ in agent.run([Message(role="user", content="Check the logs and triage.")]):
    pass

record = await complete(agent.messages, model="qwen3:8b", schema=Triage)
```

It is deliberately not an `Agent` parameter: constrained decoding and tool-calling cannot
coexist in one turn, so the loop stays unconstrained and `complete()` is the terminal
extraction step.

`complete(agent.messages, tools=list(agent.tools.values()), ...)` describes the agent's tools
to the model without running them. The request then starts like the agent's own, so a server
with a prompt cache (llama.cpp) processes only what you added.

## Images

`Message.attachments` takes images, sent as OpenAI-style content parts after the text:

```python
from coreloop import ImagePart, Message

Message(
    role="user", content="What is in this picture?", attachments=[ImagePart.from_path("photo.jpg")]
)  # or ImagePart.from_url(url)
```

The model must support vision. `content` stays a plain string, so code that reads
messages is unaffected.

## `Message`

| Field | Type | Description |
|-------|------|-------------|
| `role` | `Role` | `"user"`, `"assistant"`, `"system"`, `"tool"`; anything else fails validation |
| `content` | `str \| None` | Text content; may be `None` when `tool_calls` is set |
| `attachments` | `list[ImagePart] \| None` | Images, sent as content parts after the text |
| `tool_calls` | `list[ToolCall] \| None` | Tool calls emitted by the assistant |
| `tool_call_id` | `str \| None` | Links a `"tool"` message to its call |
| `name` | `str \| None` | Tool name on `role="tool"` messages |
| `reasoning` | `str \| None` | Thinking-model scratchpad (Qwen3, DeepSeek). Not sent back to the API. A final message with only reasoning (no content, no tool calls) takes it as `content` and gets `meta["content_from_reasoning"] = True`. |
| `partial` | `bool` | `True` for streaming delta chunks |
| `usage` | `Usage \| None` | Token counts from the model |
| `model` | `str \| None` | Model name the request asked for |
| `duration` | `float \| None` | Seconds elapsed for the LLM turn or tool call |
| `timestamp` | `datetime` | UTC creation time |
| `meta` | `dict` | Application data (tags, provenance). Not sent to the API. |
| `is_error` | `bool` | Tool messages: the call failed. Not sent to the API. |
| `data` | `Any` | Tool messages: `ToolResult.data`. Not sent to the API. |

## Saving history

`save_messages(messages, path)` writes a conversation as JSONL and `load_messages(path)`
reads it back, including `meta`, attachments, tool calls and tool `data` (non-JSON data
is saved as its `repr`).

```python
from coreloop import load_messages, save_messages

save_messages(agent.messages, "chat.jsonl")
answer = await agent.ask(load_messages("chat.jsonl") + [Message(role="user", content="Continue.")])
```

## Profiles and `AgentConfig`

`Agent.from_profile("openai")` reads the same `~/.coreloop/config.toml` profiles as `core`; the
file format is described in [cli.md](cli.md#profiles). `{{VAR_NAME}}` in a profile key's string value, in a `[config]` string read with `get_config()` or in an MCP server table is interpolated from the environment; strings inside other tables and lists, such as `llm_extra_body`, are not. A `.env` file in the current directory or a parent is loaded first; variables already set win, and since it may come with a cloned repo it cannot set `CORELOOP_*`, `HERDR_*`, `PYTHON*`, `EDITOR`, `VISUAL`, proxy or CA-bundle variables, or ones that make a shell, git or the loader run code (`BASH*`, `GIT_*`, `LD_*`, `PATH`, `HOME`, ...). `plugins` lists
modules to import before tools are built, so their `@tool` functions can be named in
`tools`. An unknown key logs a warning on `coreloop.profiles` and is ignored. The shipped
`src/coreloop/.coreloop.toml` has `default` (Ollama) and `openai` profiles, and commented-out
ones for OpenRouter, Groq, DeepSeek and Together.

`resolve_profile("openai")` returns that `AgentConfig` without building an agent.
`coreloop.profiles.profile_names()` and `default_profile_name()` read the names from the
config file.

`AgentConfig` is a dataclass mirroring the `Agent` constructor (excluding `hooks` and `backend`). `from_config()` does not load plugins, `[config]`
tool settings, `[config.agents]` subagents or a default system prompt; `from_profile()` does. Use
`dataclasses.replace(cfg, model="other")` to derive variants, or `Agent.from_config(cfg)`
to construct an agent from one.

`await agent.discover_context_window()` asks llama.cpp (`/props`) or Ollama (`/api/show`)
which context window the model is served with and stores it in
`agent.served_context_window` (None when the server does not say). Hosted APIs such as
DeepSeek do not say: set `context_window` (constructor or profile key), which is used
instead of asking.

## Logging

coreloop logs through the standard `logging` module and adds no handlers. Logger names
are stable: `coreloop.agent` (run loop), `coreloop.api` (HTTP requests, retries),
`coreloop.tools` (tool execution), `coreloop.hooks` (swallowed hook errors), `coreloop.mcp`
(MCP sessions), `coreloop.profiles` (unknown profile keys). Configure
them like any other logger:

```python
import logging

logging.basicConfig(level=logging.WARNING)
logging.getLogger("coreloop.api").setLevel(logging.DEBUG)
```

## Caching

`Agent` does not cache by default: an agent with side-effecting tools that replays a
cached response would repeat the same tool calls. Pass `cache_dir` to enable a disk cache
keyed by SHA-256 of (endpoint, model and the rest of the request body), which replays identical requests
without hitting the API (useful in development and tests). Forks share the parent's cache.
`complete()` (no tools) still caches in `~/.cache/coreloop-llm-cache/` by default; pass
`cache_dir=None` to disable it there.

```python
agent = Agent(model="...", cache_dir="~/.cache/coreloop-llm-cache")  # enable
```

## Retries

A request that fails before streaming starts (HTTP 429, 500, 502, 503, 504, or a
failure to connect) is re-sent up to `max_retries` times (default 2), waiting for
`Retry-After` or 1, 2, 4... seconds (capped at 30). Errors after the first streamed chunk
are not retried. `complete(..., retries=n)` does the same.
