# The `core` CLI

`core` is a terminal agent: an interactive REPL, or a one-shot runner with `-p`. It works
with any OpenAI-compatible endpoint (Ollama by default) and keeps its own footprint small:
with no tools it sends no system prompt at all, and with tools its default coding prompt
is about 300 tokens. For the Python API underneath it, see [library.md](library.md).

## Install

```bash
pip install "coreloop[cli]"     # or: uv tool install "coreloop[cli]"
pip install "coreloop[web]"     # adds web_search and web_fetch
pip install "coreloop[mcp]"     # adds MCP servers as tools
```

## First run

On first run `core` copies the bundled `.coreloop.toml` to `~/.coreloop.toml`. Edit that
file to set your default model, tools and provider credentials. The default profile
talks to Ollama at `http://localhost:11434/v1` with `qwen3.5:9b` and the read-only file
tools `read`, `ls` and `grep`, scoped to the current directory. `--tools ""` runs with no
tools (and no system prompt); `--tools read,ls,grep,edit,bash` adds more.

```bash
# Interactive REPL using the default profile (Ollama)
core

# One-shot with a named profile
core --profile openai -p "Summarise this repo"

# Override model and enable file tools
core --profile openai --model gpt-4o --tools read,ls,grep --root .

# Bypass profiles entirely
core --base-url https://api.openai.com/v1 --api-key $OPENAI_API_KEY --model gpt-5-mini -p "Hello"

# Enable reasoning
core --think -p "Explain this step by step" --model qwen3-14b
```

## Profiles

Every profile inherits from `[profiles.default]`; named profiles override individual
keys. `$CORELOOP_CONFIG` points `core` at another file.

```toml
[profiles.default]
base_url = "http://localhost:11434/v1"
model    = "qwen3.5:9b"

[profiles.openai]
base_url = "https://api.openai.com/v1"
api_key  = "{{OPENAI_API_KEY}}"
model    = "gpt-5-mini"
tools    = ["read", "ls", "grep", "edit"]

[profiles.together]
base_url = "https://api.together.xyz/v1"
api_key  = "{{TOGETHER_API_KEY}}"
```

`{{VAR_NAME}}` in any string value is interpolated from the environment. `plugins` lists
modules to import before tools are built, so their `@tool` functions can be named in
`tools`. A key that is neither a profile key nor `config` or `plugins` logs a warning and is
ignored. The shipped `src/coreloop/.coreloop.toml` has `default` (Ollama) and `openai`
profiles, and commented-out ones for OpenRouter, Groq, DeepSeek and Together.

The shipped file documents every profile key and the `[config]` tree (tool limits, MCP
servers, REPL settings). Keys under `[profiles.<name>.config]` override `[config]` for
that profile only.

## Options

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

## REPL commands

REPL commands: `/quit` `/exit` `/q` to exit; `/new` (or `/clear`) to clear history;
`/model <name>` to switch models; `/root <path>` to change the file-tool root;
`/tools` to list the enabled tools and the others `--tools` can enable; `/help` to list
the commands. `/model` and `/root` alone show the current value. A lone `/word` that
names no command (and no existing path) prints the available commands instead of being
sent to the model; `/etc/hosts` or `/bogus please` still go to the model. The prompt shows context
use as `[1.2k/64k] You:`: the last reply's prompt plus completion tokens over the window
the server reports (llama.cpp `/props`, Ollama `/api/show`, asked once per model);
`[1.2k] You:` when the server does not say. The window is set on the server: llama.cpp
`-c`, Ollama a Modelfile `PARAMETER num_ctx` or `OLLAMA_CONTEXT_LENGTH` (its OpenAI
endpoint ignores `num_ctx`).

In a terminal, Enter sends the message and a multi-line paste arrives as one message;
Alt+Enter (or Esc then Enter) inserts a newline, and Up recalls earlier input. With piped
stdin, each line is a message.

## Tools

The bundled default profile enables `read`, `ls` and `grep`; `--tools ""` runs with none.
Choose tools with `--tools` or a profile's `tools` key:

```bash
core --tools read,ls,grep --root .              # read-only file access
core --tools read,ls,edit,write,grep,bash --root .
core --tools read,ls,grep,python --root .       # code mode
```

When tools are enabled and no `--system` is given, `core` uses a short coding-agent
prompt that lists the tools, their rules and the root, and tells the model to read
`CLAUDE.md`/`AGENTS.md`. See [tools.md](tools.md) for each tool, and read the warnings
there before enabling `bash` or `python`: neither is a sandbox.

[MCP servers](tools.md#mcp-servers) listed in `[config.mcp.servers]` are connected at start
and all their tools are added without `--tools`.

## Output, traces and logs

- `-p` prints only the final answer, so `core` composes in shell pipelines.
- `--json` prints every complete message as one JSON line (assistant turns, tool calls,
  tool results), for other programs to read.
- `--trace run.jsonl` appends run events (turns, tool calls, end reason, token usage) as
  JSONL; the format is described in [library.md](library.md#events-and-tracing).
- `-l DEBUG` shows HTTP requests, retries and tool execution.

## Turn limits and small models

A run that stops at `--max-turns` before a final answer, or ends on an empty reply, is
reported (on stderr with `-p`, which then exits 1). There is no turn limit by default; set one
with `-n` or `[config.ui.core] max_turns` to stop a small model that loops on tool calls. A `-p` run
that ends on an empty reply (or, with `write` or `edit` enabled, on a reply holding a code block)
gets up to two follow-up prompts asking for a tool call. `[config.ui.core] tool_result_preview`
sets how many characters of each tool result the REPL shows (default 300). With Ollama, also check
the model's context length: Ollama truncates longer prompts, dropping the oldest messages,
and its `/v1` endpoint ignores per-request `num_ctx`, so set it with
`OLLAMA_CONTEXT_LENGTH` or a Modelfile.

## Plugins: your own tools and commands

Add your own tools and slash commands to `core` without writing a CLI: put them in a
module and load it with `--plugin mypkg.plugin` (a dotted name on `sys.path` or in the
current directory, or a path to a `.py` file) or a profile key `plugins = ["mypkg.plugin"]`. Tools are opt-in: name them in `--tools` or the profile's
`tools`. Commands appear in the REPL straight away. Full example:
[example23_cli_plugin.py](../examples/example23_cli_plugin.py).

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

`commands` adds to `builtin_commands()` (`/new`, `/model`, `/tools`, `/root`, and `/clear` as an alias of
`/new`); map a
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
