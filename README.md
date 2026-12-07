# coreloop

A lightweight async tool-calling agent for any OpenAI-compatible API (via `httpx`).
The core is an async generator loop that streams `Message` objects; you observe and
intercept it via lifecycle hooks. Usable as a library or through a minimal CLI.

The minimal core imposes no forced overhead, so it pairs well with small local
models; early exit via hooks and `stop()` makes high-throughput batch work fast and
keeps token costs down.

Built-in tools: path-scoped `read`, `ls`, `edit`, `write`, `grep`; a `bash` tool with
best-effort guardrails (not a security sandbox — see below); a `python` code-mode tool
(also not a sandbox); optional `web_search`
and `web_fetch` (via the `[web]` extra).

- **Observability** — [hook into every stage of the loop](#hooks) and [read typed events or a JSONL trace](#events-and-tracing): turns, tool calls, end reason, usage
  — examples: [streaming](examples/example6_streaming.py) · [raw message stream](examples/example7_raw_messages.py) · [logging & timing hooks](examples/example8_hooks.py) · [events & trace](examples/example16_events_trace.py)
- **Loop control** — [stop cleanly, abort immediately, inject responses, or drive the loop turn by turn](#agent): `stop()`, `abort()`, `step()`, `on_before_llm`
  — examples: [lifecycle control](examples/example3_agent_lifecycle.py) · [intercept & replace results](examples/example9_intrusive_hooks.py) · [step loop & approval gate](examples/example15_step_loop.py) · [tool policy & fail-closed hooks](examples/example22_policy.py)
- **Extensibility** — [register custom tools with `@tool`](#custom-tools) (async or sync, with run context and structured results) and [use agents as tools](#subagents), [connect MCP servers](#mcp-servers)
  — examples: [custom tools](examples/example5_customtools.py) · [tool context & results](examples/example17_tool_context.py) · [subagents](examples/example12_subagents.py) · [code mode](examples/example20_code_mode.py) · [code mode driving subagents](examples/example21_orchestrator.py) · [CLI plugin: tool + slash command](examples/example23_cli_plugin.py) · [MCP servers](examples/example24_mcp.py)
- **Context and memory** — [shape what the LLM sees with `prepare_messages`](#hooks), [attach images](#images), [save and resume history](#saving-history)
  — examples: [memory & persistence](examples/example19_memory.py) · [images](examples/example18_images.py)

## Install

Requires Python 3.12+.

```bash
pip install coreloop
pip install "coreloop[web]"   # adds web_search and web_fetch
pip install "coreloop[mcp]"   # adds MCP servers as tools
```

## Library quick-start

```python
import asyncio
from coreloop import Agent, Message

agent = Agent(
    model="gpt-4o-mini",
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

Or load settings from a named profile in `~/.coreloop.toml`:

```python
agent = Agent.from_profile("openai")
```

## CLI

`core` is a REPL / one-shot runner with profile support. On first run it copies
the bundled `.coreloop.toml` to `~/.coreloop.toml` — edit that file to set
your default model, tools, and provider credentials.

```bash
# Interactive REPL using the default profile (Ollama)
core

# One-shot with a named profile
core --profile openai -p "Summarise this repo"

# Override model and enable file tools
core --profile openai --model gpt-4o --tools read,ls,grep --root .

# Bypass profiles entirely
core --base-url https://api.openai.com/v1 --api-key $OPENAI_API_KEY --model gpt-4o-mini -p "Hello"

# Enable reasoning
core --think -p "Explain this step by step" --model qwen3-14b
```

| Flag | Default | Description |
|------|---------|-------------|
| **Run** | | |
| `-p, --prompt` | — | Run once and print final response |
| `-s, --system` | — | System prompt |
| `-n, --max-turns` | `0` (no limit) | Maximum loop iterations |
| **Model** | | |
| `--profile` | `default` | Named profile from `~/.coreloop.toml` |
| `-m, --model` | profile value | Model name — overrides profile (`CORELOOP_MODEL`) |
| `--base-url` | profile value | API base URL — overrides profile (`CORELOOP_BASE_URL`) |
| `--api-key` | profile value | API key — overrides profile (`CORELOOP_API_KEY`) |
| `--think/--no-think` | off | Set `reasoning_effort` to `medium` / `none` |
| `-e, --extra` | — | Extra JSON merged into the API request body |
| **Tools** | | |
| `--tools` | profile value | Comma-separated: `read,ls,edit,write,grep,bash,python,web_search,web_fetch`, or a registered `@tool` |
| `--plugin MODULE` | profile `plugins` | Import a module that registers `@tool` functions (repeatable) |
| `-r, --root` | cwd | Allowed root directory for file tools |
| `--searxng-url` | `$SEARXNG_URL` | SearXNG base URL for web tools |
| **Timeouts and cache** | | |
| `-t, --llm-timeout` | profile value | Asyncio wall-clock timeout per LLM turn (seconds) |
| `--http-request-timeout` | profile value | httpx per-chunk read timeout (seconds) |
| `--tool-timeout` | profile value | Hard timeout per tool call (seconds) |
| `--cache-dir` | profile value | LLM response cache directory |
| `--no-cache` | off | Disable response caching |
| **Output** | | |
| `--json` | off | Output all non-partial messages as JSONL |
| `--trace PATH` | — | Append run events (turns, tool calls, end reason, usage) as JSONL |
| `-l, --log-level` | — | Logging level: `DEBUG`, `INFO`, `WARNING`, `ERROR` |
| `-V, --version` | — | Show version and exit |

REPL commands: `/quit` `/exit` `/q` to exit; `/new` to clear history;
`/model <name>` to switch models; `/root <path>` to change the file-tool root;
`/tools` to list the enabled tools and the others `--tools` can enable; `/help` to list
the commands. `/model` and `/root` alone show the current value.

Add your own tools and slash commands to `core` without writing a CLI: put them in a
module and load it with `--plugin mypkg.plugin` (a dotted name on `sys.path` or in the
current directory, or a path to a `.py` file) or a profile key `plugins = ["mypkg.plugin"]`. Tools are opt-in: name them in `--tools` or the profile's
`tools`. Commands appear in the REPL straight away. Full example:
[example23_cli_plugin.py](examples/example23_cli_plugin.py).

A plugin that needs a resource for the whole session (a server connection, a database)
appends a lifespan: an async context manager `core` enters before the run or REPL starts
and exits when it ends, also on Ctrl-C or an error. It gets the agent and the merged
profile, and can add tools to `agent.tools`:

```python
from contextlib import asynccontextmanager

from coreloop import get_config
from coreloop.cli import lifespans

# connect_db and make_query_tool stand for your own code.


@asynccontextmanager
async def database(agent, profile):
    async with connect_db(get_config("db.url", profile)) as db:
        agent.tools["query"] = make_query_tool(db)
        yield


lifespans.append(database)
```

```python
# mypkg/plugin.py
from coreloop import Agent, tool
from coreloop.cli import commands


@tool
def now() -> str:
    """Current local date and time."""
    ...


def usage(agent: Agent, arg: str) -> str:  # return text to print, or None
    """Show token usage of the last run."""  # first line shown by /help
    return f"prompt tokens: {agent.run_usage.prompt_tokens}"


commands["/usage"] = usage
```

A run that stops at `--max-turns` before a final answer, or ends on an empty reply, is
reported (on stderr with `-p`, which then exits 1). There is no turn limit by default; set one
with `-n` or `[config.ui.core] max_turns` to stop a small model that loops on tool calls. A `-p` run
that ends on an empty reply (or, with `write` or `edit` enabled, on a reply holding a code block)
gets up to two follow-up prompts asking for a tool call. `[config.ui.core] tool_result_preview`
sets how many characters of each tool result the REPL shows (default 300). With Ollama, also check
the model's context length: Ollama truncates longer prompts, dropping the oldest messages,
and its `/v1` endpoint ignores per-request `num_ctx`, so set it with
`OLLAMA_CONTEXT_LENGTH` or a Modelfile.

## Building your own CLI

`Agent.from_profile()` builds the agent `core` builds: it imports the profile's `plugins`,
builds the tools with the profile's `[config.tool.*]` settings, and uses
`default_system()` when the profile has tools and no `system`. Keyword overrides replace
`AgentConfig` fields before tools are built; setting `agent.root` afterwards does not
rescope file tools that already exist.

`coreloop.cli` exports the pieces `core` is made of: `once(agent, prompt)` (one-shot,
returns False without a final answer), `repl(agent, commands=...)`, `turn_limit(n)`
(a `MaxTurnsHook`, or None for no limit; None entries in a hooks list are dropped) and
`cli_errors(agent)`, a context manager that turns Ctrl-C, HTTP, timeout and configuration
errors into a message and an exit code.

```python
import asyncio

import typer
from coreloop import Agent
from coreloop.cli import cli_errors, once, repl, turn_limit

app = typer.Typer()


def usage(agent: Agent, arg: str) -> str:  # a slash command: return text to print
    return f"prompt tokens: {agent.run_usage.prompt_tokens}"


@app.command()
def main(prompt: str | None = None, root: str = ".", tools: str = "read,ls,grep") -> None:
    with cli_errors():
        agent = Agent.from_profile("default", tools=tools, hooks=[turn_limit(20)], root=root)
    with cli_errors(agent):
        if prompt:
            if not asyncio.run(once(agent, prompt)):
                raise typer.Exit(1)
        else:
            asyncio.run(repl(agent, commands={"/usage": usage}))
```

`commands` adds to `builtin_commands()` (`/new`, `/model`, `/tools`, `/root`); map a
name to None to remove one. A command may be async, the leading `/` is optional, and a
command that raises prints the error without ending the REPL.

Plugins cover tools and slash commands. To add shell subcommands as well, keep all of
`core`'s options by importing its Typer app and pointing your own entry point at it:

```python
# mypkg/cli.py, with [project.scripts] mycore = "mypkg.cli:app"
from coreloop.cli import app

from . import plugin  # registers its tools and commands, as --plugin would


@app.command()
def stats() -> None: ...
```

The library pieces under both: `load_profile(name)` (the merged profile dict, for
`get_config()`), `build_tools(names, root, profile)`, `default_system(tools, root)` and
`load_plugins(modules)`.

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
`"python"`, `"web_search"`, `"web_fetch"`), names of `@tool`-registered functions, or `ToolInfo`
objects. File tools are scoped to `root`; an unknown name raises `ValueError`. An agent
has exactly the tools you list — there is no implicit inclusion of the global registry.

`run(messages)` is an async generator. Partial streaming chunks have `partial=True`;
the final assembled message for each LLM turn has `partial=False`. Pass
`usage=Usage()` to accumulate token counts across turns.

| Method / property | Description |
|---|---|
| `run(messages, *, usage=None)` | Run the agent loop, yielding `Message` objects; `messages` may be a prompt string |
| `ask(prompt, *, schema=None)` | Run the loop and return the final text, or a validated `schema` instance |
| `fork(**overrides)` | Child agent with the same settings, empty history, linked to this one |
| `as_tool(name, description, *, schema=None, max_depth=3)` | This agent as a tool; each call runs a fresh fork |
| `events(messages, *, usage=None)` | Same loop, yielding typed events (see [Events and tracing](#events-and-tracing)) |
| `stop(reason="stopped")` | Finish the current turn cleanly, then exit. Safe from a hook or tool. |
| `stop_reason` | Reason given to `stop()` (`"aborted"` after `abort()`), else `None` |
| `last_run` | `RunEnd` of the last `run()`/`events()`: `reason`, `usage`, `error` |
| `run_id` | Id of the current or last run; tags every event |
| `turn` | Index of the current or last turn (1-based) |
| `run_usage` | Live token usage of the current run |
| `tools` | Mutable `dict[str, ToolInfo]` of the tools offered to the LLM |
| `add_tools(*tools)` | Add tools by name or `ToolInfo` |
| `abort()` | Cancel immediately; `on_after_agent` is not called |
| `reset()` | Clear history and stop flag |
| `stopped` | `True` after `stop()` or `abort()` |
| `messages` | Shallow copy of full chat history from the last `run()` |
| `start(messages)` | Load history (adds system prompt) for driving the loop yourself |
| `step(*, usage=None)` | One turn (LLM call + its tools); returns a `Turn` |
| `call_llm(*, usage=None)` | One LLM call; appends and returns the assistant message |
| `exec_tools(calls)` | Run tool calls (with hooks); appends and returns the results |
| `append(*messages)` | Add messages to the history between steps |

**Driving the loop yourself** — `run()` is `start()` plus `step()` until a turn is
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

**Restart pattern** — pass `agent.messages` to keep history across runs:

```python
async for msg in agent.run([Message(role="user", content="Hello")]):
    ...

agent.model = "stronger-model"
async for msg in agent.run(agent.messages + [Message(role="user", content="Now do X")]):
    ...
```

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
  `stop()`/`abort()` on the caller reach it, and its `RunStart` carries `depth`,
  `parent_run_id` and `parent_call_id`. A child without its own trace sink writes to the
  caller's, so one JSONL file holds the whole tree.
- With `schema`, the tool result's `data` is the validated instance and `content` its JSON.
- Calls deeper than `max_depth` (default 3) return an error result instead of running.
- The caller's `tool_timeout` bounds each child.
- `fork(**overrides)` copies model, endpoint, key, system prompt, tools, root, timeouts,
  `llm_extra_body`, backend, cache and trace sink, but not hooks (they hold per-run state).

`ask(prompt, schema=Model)` runs the full tool loop, then makes one extra LLM call
constrained to the schema and returns a validated instance; that call's usage is added to
`last_run.usage` but is not part of the traced `RunEnd`.

## Events and tracing

`agent.events(messages)` runs the same loop as `run()` and yields typed events, all
tagged with `run_id`, `turn` and `time`:

```
RunStart -> (TurnStart -> LLMDelta* -> LLMEnd -> (ToolStart* -> ToolEnd*)? -> TurnEnd)* -> RunEnd
```

`ToolStart` arrives before the tool runs; `LLMEnd.message` and `TurnEnd.assistant` are the
message stored in history (after `on_after_llm`), so `run()` yields hook replacements; `RunStart` carries `depth`, `parent_run_id` and `parent_call_id` for subagents; `RunEnd` carries `reason` (`"done"`, `"max_turns"`,
`"stopped"` or any reason given to `stop()`, `"aborted"`, `"cancelled"`, `"error"`),
the run's summed `usage`, and `error`. `step()` emits the turn events only.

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

## Images

`Message.attachments` takes images, sent as OpenAI-style content parts after the text:

```python
from coreloop import ImagePart

Message(
    role="user", content="What is in this picture?", attachments=[ImagePart.from_path("photo.jpg")]
)  # or ImagePart.from_url(url)
```

The model must support vision. `content` stays a plain string, so code that reads
messages is unaffected.

## Code mode

Add the built-in `"python"` tool (or `make_code_tool()`) and the model can write one Python
script instead of many tool calls. Every other tool of the agent is a function in the
script (keyword arguments, returns the result string, raises `ToolError` on failure).
Each call goes back to the parent process and through the normal tool pipeline:
validation, hooks (an `on_before_tool` policy can deny or rewrite it), `parallel_safe` and
timeouts. Nested calls appear in the trace with ids like `call_abc:1`. Only what the
script prints is returned to the LLM, so large intermediate results stay out of context.

```python
agent = Agent(model="...", tools=[list_items, stock_level, "python"], hooks=Policy())
```

`make_code_tool(name="python", tools=None, python=sys.executable, max_chars=20_000)`:
`tools` limits which tools scripts may call. The agent's `tool_timeout` bounds the whole
script, and the process is killed when it expires. Scripts run with `python -I` in the
agent's `root`.

> **`python` is not sandboxed.** The script runs with your user privileges and can read
> and write files, start processes and use the network directly; only calls to the
> agent's tools pass through hooks. Enable it only where you would enable `bash`.

## Built-in tools

All file tools reject path traversal and are scoped to `root`.

| Tool | Description |
|------|-------------|
| `read` | Read a text file; `offset`/`limit` for paging (1-based line numbers) |
| `ls` | List a directory |
| `edit` | Replace an exact string in a file; fails on ambiguous matches; keeps LF or CRLF line endings |
| `write` | Create a file or replace its whole content (atomic); creates parent directories |
| `grep` | Regex search via `rg`, results as `path:line:text`; supports `type`, `after_context`, `files_with_matches` |
| `bash` | Run arbitrary shell commands via `bash -c` (Git Bash on Windows, never WSL); kills the entire process group on timeout |
| `python` | [Code mode](#code-mode): run a Python script in which the agent's other tools are functions |

To extend the bash blocklist, build the tool yourself:
`make_bash_tool(root=".", dangerous_patterns=DEFAULT_DANGEROUS_PATTERNS + [r"\bcurl\b"])`.

> **`bash` is not sandboxed.** It runs whatever the model sends with your full
> user privileges. The `workdir` is scoped to `root`, but a command can still read,
> write, or delete anything your account can reach, and make network calls. The
> dangerous-pattern blocklist (e.g. `rm -rf /`, `mkfs`, fork bombs) is a speed bump
> against obvious accidents, **not** a security boundary — trivial variants slip
> through (`curl … | bash`, `python -c "…"`, unusual flag orders). Only enable
> `bash` for models and prompts you trust, and prefer running in a container or VM.

Web tools require `pip install "coreloop[web]"` and a running
[SearXNG](https://docs.searxng.org/) instance:

```bash
docker run -d -p 8080:8080 searxng/searxng
```

| Tool | Description |
|------|-------------|
| `web_search` | Search via SearXNG; returns titles, URLs, snippets; supports `max_results`, `domain_filter`, `recency` |
| `web_fetch` | Fetch a URL; `extract_mode`: `markdown` (default), `raw`, `metadata`. Output is capped at 100 000 chars (raw: 50 000); `make_web_tools(max_chars=...)` or `[config.tool.web_fetch] max_chars` lowers it for small-context models |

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
`list[T]`, `dict`, `Optional[T]`). Unrecognised types fall back to `string` with a
warning. Override name or description:

```python
@tool(name="my_read", description="Read a local file")
async def _impl(path: str) -> str: ...


@tool(allow_override=True)  # re-register if a tool with that name already exists
async def read_env(name: str) -> str: ...
```

The decorated object is both a `ToolInfo` and directly callable (`await my_tool(...)`
works alongside registration).

**Sync tools.** A plain `def` works too; it runs in a worker thread so it does not block
the loop. On timeout the thread is abandoned, not killed.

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
Validation errors, timeouts and exceptions set `is_error` too. Both are on the tool
`Message` and the `ToolEnd` event; neither is sent to the API.

**Concurrency.** Tool calls from one LLM turn run in parallel. Pass
`@tool(parallel_safe=False)` for tools that must not overlap; unsafe calls run one at a
time in call order while safe ones stay parallel. The built-in `edit`, `write` and
`bash` are unsafe.

**Changing the tool set.** `agent.tools` is a plain `dict[str, ToolInfo]`; change it
between turns (for example in `on_before_turn`) to vary what the LLM is offered.
`agent.add_tools("read", my_tool)` resolves names like the constructor does.

Registry helpers:

```python
from coreloop import list_tools, get_tool, clear_registry

list_tools()  # list[ToolInfo] — all globally registered tools
get_tool("read_env")  # ToolInfo | None
clear_registry()  # remove all tools (useful in tests)
```

## MCP servers

With the `[mcp]` extra, tools of [MCP](https://modelcontextprotocol.io) servers become
ordinary tools: hooks, schema validation, timeouts, tracing, code mode and subagents
treat them like any other. `core` connects the servers in `[config.mcp.servers]` at
start and adds all their tools (no `--tools` needed), named `<server>__<tool>` (other
characters than letters, digits and `_` become `_`):

```toml
[config.mcp.servers.fs]            # stdio: launch a command
command = "npx"
args = ["-y", "@modelcontextprotocol/server-filesystem", "."]
env = { LOG_LEVEL = "warn" }       # optional; also cwd
tools = ["read_file", "list_directory"]  # optional allow-list

[config.mcp.servers.docs]          # Streamable HTTP
url = "https://example.com/mcp"
headers = { Authorization = "Bearer {{DOCS_TOKEN}}" }
```

Put servers under `[profiles.<name>.config.mcp.servers]` to use them in one profile only.
In a library, `connect()` keeps the sessions open for the `async with` block:

```python
from coreloop import Agent
from coreloop.mcp import connect

async with connect({"time": {"command": "uvx", "args": ["mcp-server-time"]}}) as tools:
    agent = Agent(model="qwen3.5:9b", tools=["read", *tools])
    print(await agent.ask("What time is it in Tokyo?"))
```

A result's text parts become the tool result; `structuredContent` goes to
`ToolResult.data`, and images, audio and resource links become a short placeholder such
as `[image: image/png]`. A stdio server's stderr goes to
`~/.cache/coreloop-mcp/<server>.log` (`[config.mcp] log_dir`, or `connect(log_dir=)`).
A server that fails to start or does not list its tools within 60 s (`[config.mcp] timeout`,
or `connect(timeout=)`) raises `ConnectionError` naming it and its log, and `core` exits 1;
so do an unknown setting and an allow-listed tool the server does not have. Calls to a server that has died return an error result; the others keep
working. Only tools are supported: no resources, prompts, sampling or OAuth (use
`headers` for a token).

## Hooks

Subclass `AgentHooks` to observe or intercept any stage of the loop:

```python
from coreloop import AgentHooks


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
`on_before_tool` applies each `Rewrite` in turn and stops at the first str or `Deny`.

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

## Config profiles

`Agent.from_profile("openai")` builds an `AgentConfig` from `~/.coreloop.toml`
(or `$CORELOOP_CONFIG`). Every profile inherits from `[profiles.default]`; named
profiles override individual keys.

```toml
[profiles.default]
base_url = "http://localhost:11434/v1"
model    = "qwen3.5:9b"

[profiles.openai]
base_url = "https://api.openai.com/v1"
api_key  = "{{OPENAI_API_KEY}}"
model    = "gpt-4o-mini"
tools    = ["read", "ls", "grep"]

[profiles.together]
base_url = "https://api.together.xyz/v1"
api_key  = "{{TOGETHER_API_KEY}}"
```

`{{VAR_NAME}}` in any string value is interpolated from the environment. `plugins` lists
modules to import before tools are built, so their `@tool` functions can be named in
`tools`. Unknown keys are silently ignored. The shipped `src/coreloop/.coreloop.toml` includes
pre-configured profiles for Ollama, OpenAI, Groq, DeepSeek, Together, and OpenRouter.

`resolve_profile("openai")` returns that `AgentConfig` without building an agent.

`AgentConfig` is a dataclass mirroring the `Agent` constructor (excluding hooks). Use
`dataclasses.replace(cfg, model="other")` to derive variants, or `Agent.from_config(cfg)`
to construct an agent from one.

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

## `Message`

| Field | Type | Description |
|-------|------|-------------|
| `role` | `Role` | `"user"`, `"assistant"`, `"system"`, `"tool"`; anything else fails validation |
| `content` | `str \| None` | Text content; `None` when `tool_calls` is set |
| `attachments` | `list[ImagePart] \| None` | Images, sent as content parts after the text |
| `tool_calls` | `list[ToolCall] \| None` | Tool calls emitted by the assistant |
| `tool_call_id` | `str \| None` | Links a `"tool"` message to its call |
| `name` | `str \| None` | Tool name on `role="tool"` messages |
| `reasoning` | `str \| None` | Thinking-model scratchpad (Qwen3, DeepSeek). Not sent back to the API. A final message with only reasoning (no content, no tool calls) takes it as `content` and gets `meta["content_from_reasoning"] = True`. |
| `partial` | `bool` | `True` for streaming delta chunks |
| `usage` | `Usage \| None` | Token counts from the model |
| `model` | `str \| None` | Model name reported by the API |
| `duration` | `float \| None` | Seconds elapsed for the LLM turn or tool call |
| `timestamp` | `datetime` | UTC creation time |
| `meta` | `dict` | Application data (tags, provenance). Not sent to the API. |
| `is_error` | `bool` | Tool messages: the call failed. Not sent to the API. |
| `data` | `Any` | Tool messages: `ToolResult.data`. Not sent to the API. |

## Logging

coreloop logs through the standard `logging` module and adds no handlers. Logger names
are stable: `coreloop.agent` (run loop), `coreloop.api` (HTTP requests, retries),
`coreloop.tools` (tool execution), `coreloop.hooks` (swallowed hook errors). Configure
them like any other logger:

```python
logging.basicConfig(level=logging.WARNING)
logging.getLogger("coreloop.api").setLevel(logging.DEBUG)
```

## Caching

`Agent` does not cache by default: an agent with side-effecting tools that replays a
cached response would repeat the same tool calls. Pass `cache_dir` to enable a disk cache
keyed by SHA-256 of (model, messages, tools, extra_body), which replays identical requests
without hitting the API (useful in development and tests). Forks share the parent's cache.
`complete()` (no tools) still caches in `~/.cache/coreloop-llm-cache/` by default; pass
`cache_dir=None` to disable it there.

```python
agent = Agent(model="...", cache_dir="~/.cache/coreloop-llm-cache")  # enable
```

## Retries

A request that fails before streaming starts (HTTP 429, 500, 502, 503, 504, or a
connection error) is re-sent up to `max_retries` times (default 2), waiting for
`Retry-After` or 1, 2, 4... seconds (capped at 30). Errors after the first streamed chunk
are not retried. `complete(..., retries=n)` does the same.

## Saving history

`save_messages(messages, path)` writes a conversation as JSONL and `load_messages(path)`
reads it back, including `meta`, attachments, tool calls and tool `data` (non-JSON data
is saved as its `repr`).

```python
from coreloop import load_messages, save_messages

save_messages(agent.messages, "chat.jsonl")
answer = await agent.ask(load_messages("chat.jsonl") + [Message(role="user", content="Continue.")])
```
