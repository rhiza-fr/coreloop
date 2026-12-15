# Tools

An agent has exactly the tools you give it: `--tools` and the profile's `tools` key in
[`core`](cli.md#tools), the `tools` argument in the [library](library.md#agent). Names
can be the built-ins below, `@tool` functions you register
([library](library.md#custom-tools), [CLI plugins](cli.md#plugins-your-own-tools-and-commands)),
or tools of MCP servers.

## Built-in tools

All file tools reject path traversal and are scoped to `root`.

| Tool | Description |
|------|-------------|
| `read` | Read a text file; `offset`/`limit` for paging (1-based line numbers) |
| `ls` | List a directory |
| `edit` | Replace an exact string in a file; fails on ambiguous matches; keeps LF or CRLF line endings |
| `write` | Create a file or replace its whole content (atomic); creates parent directories |
| `grep` | Regex search via `rg`, skips hidden and `.gitignore`d files, results as `path:line:text` with paths relative to the root; supports `file_type`, `after_context`, `files_with_matches` |
| `bash` | Run arbitrary shell commands via `bash -c` (Git Bash on Windows, never WSL) with an empty stdin; kills the entire process group (Unix) or process tree (Windows) on timeout and returns the output printed so far with the error; returns when the shell exits, even if it left children running |
| `python` | [Code mode](#code-mode): run a Python script in which the agent's other tools are functions |
| `ask_user` | Ask the user a question, with up to 9 options, and wait for the answer. The `core` REPL shows it in a question card; in the library, `make_ask_tool(asker)` with `async def asker(question, options) -> str \| None`. Without an asker the model is told to decide itself |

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
| `web_fetch` | Fetch a URL; `extract_mode`: `markdown` (default), `raw`, `metadata`. Reads at most 1 MB of the page; output is capped at 100 000 chars (raw: 50 000); `make_web_tools(max_chars=...)` or `[config.tool.web_fetch] max_chars` lowers it for small-context models |

To build the tools yourself, for example with other limits:

```python
from coreloop import Agent, make_bash_tool, make_tools, make_web_tools

file_tools = make_tools("/my/project")  # read, ls, edit, write, grep
# More places by absolute path: read_roots for read, ls and grep only; write_roots for all five.
more = make_tools("/my/project", read_roots=["/docs"], write_roots=["/my/notes"])
web_tools = make_web_tools(max_chars=8000)  # web_search, web_fetch
bash = make_bash_tool("/my/project")

agent = Agent(model="qwen3.5:9b", tools=[*file_tools, bash])
```

In `core`, the same limits come from `[config.tool.<name>]` in `~/.coreloop/config.toml`.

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
