# coreloop

A small agent loop for any OpenAI-compatible API (Ollama, OpenAI, OpenRouter, vLLM, ...),
in two forms:

- **`core`**, a terminal agent: an interactive REPL, or one-shot with `-p`.
- **`coreloop`**, the Python library `core` is built from, for building your own agents.

## Why coreloop

- **A small, editable system prompt.** What the model sees is your messages and the
  tools you give it. `core`'s default coding prompt is about 300 tokens, and about
  1,200 with six file and shell tool schemas, so a 9B local model keeps its context for
  your task.
- **Still capable.** File tools scoped to a root, `bash`, MCP servers, web search and
  fetch (`[web]` extra), profiles for any provider, JSON output, JSONL traces of every
  turn and tool call, standard `logging`. In code mode (the `python` tool) the model
  writes one script that calls its other tools, instead of making many separate calls.
- **A flexible library.** Hooks at every stage of the loop, typed events, stop or abort
  cleanly, drive the loop turn by turn, agents as tools, structured output.
- **Few moving parts.** The agent is a single async loop that calls the API directly with
  `httpx`, with no provider SDK. Four runtime dependencies for the library, four more for
  the CLI.

## The `core` CLI

```bash
uv tool install "coreloop[all]"   # or: pip install "coreloop[all]" (CLI, web tools, MCP)

core                                            # REPL with the default profile (Ollama, qwen3.5:9b, read-only file tools)
core -p "Summarise this repo" --tools read,ls,grep --root .
core --profile openai                           # a provider profile from ~/.coreloop/config.toml
core config add local                           # add a profile; Tab-completes the endpoint's models
core update                                     # upgrade, the way it was installed
```

The REPL keeps an editor and a status bar (model, endpoint, context use, tokens) at the
bottom of the terminal while replies stream in above it: `/` opens a command menu,
`@file` attaches a file, `!cmd` runs a shell command, Esc interrupts, and messages typed
while the agent works are queued.

You can extend `core` with files in `~/.coreloop/`:

- a **[profile](https://github.com/rhiza-fr/coreloop/blob/main/docs/cli.md#profiles)** is a named set of model, endpoint and tools in the config file;
- a **[skill](https://github.com/rhiza-fr/coreloop/blob/main/docs/cli.md#skills)** is a Markdown file of instructions for a kind of task, run as `/name`; it can also run commands first and hand the model their output;
- a **[subagent](https://github.com/rhiza-fr/coreloop/blob/main/docs/tools.md#subagents)** is a table in the config file that gives the model a helper with its own model, tools and prompt, optionally with a **[template](https://github.com/rhiza-fr/coreloop/blob/main/docs/tools.md#templates)** that loads its context before it starts;
- a **[plugin](https://github.com/rhiza-fr/coreloop/blob/main/docs/cli.md#plugins-your-own-tools-and-commands)** is a Python module that adds tools and slash commands.

Write them yourself, or have the model do it: type `/self` followed by what you want. It
changes these files, not the installed package, and you approve each edit:

```text
/self write a skill /commit that drafts a commit message from git diff --cached
```

On first run `core` writes `~/.coreloop/config.toml`; edit it to pick your model, provider
and default tools. Everything else, including options and MCP servers, is in
**[docs/cli.md](https://github.com/rhiza-fr/coreloop/blob/main/docs/cli.md)**.

## The library

`pip install coreloop` installs the library alone, without the CLI.

```python
import asyncio

from coreloop import Agent

agent = Agent(model="qwen3.5:9b", tools=["read", "ls", "grep"], root=".")
print(asyncio.run(agent.ask("What does this project do?")))
```

`Agent` defaults to Ollama at `http://localhost:11434/v1`; pass `base_url` and `api_key`
for another provider, or `Agent.from_profile("openai")`. To stream,
iterate over one of these, which run the same loop:

- `agent.run()` yields messages: the reply as it is written, and each tool result. Enough
  for a chat interface.
- `agent.events()` yields everything that happens: the same messages wrapped in typed
  events, plus run and turn boundaries, each tool call before it runs, and the end reason
  and token usage.

The full API is in
**[docs/library.md](https://github.com/rhiza-fr/coreloop/blob/main/docs/library.md)**.

### By task, with examples

- **Observability**
  - [Hooks](https://github.com/rhiza-fr/coreloop/blob/main/docs/library.md#hooks) at every stage of the loop: [logging & timing](https://github.com/rhiza-fr/coreloop/blob/main/examples/example08_hooks.py)
  - [Typed events and JSONL traces](https://github.com/rhiza-fr/coreloop/blob/main/docs/library.md#events-and-tracing): [events & trace](https://github.com/rhiza-fr/coreloop/blob/main/examples/example16_events_trace.py)
  - Streaming: [reply text](https://github.com/rhiza-fr/coreloop/blob/main/examples/example06_streaming.py), [raw messages](https://github.com/rhiza-fr/coreloop/blob/main/examples/example07_raw_messages.py)
- **Loop control**
  - Stop cleanly with `stop()` or immediately with `abort()`: [lifecycle control](https://github.com/rhiza-fr/coreloop/blob/main/examples/example03_agent_lifecycle.py)
  - [Drive the loop turn by turn](https://github.com/rhiza-fr/coreloop/blob/main/docs/library.md#driving-the-loop-yourself) with `step()`: [step loop & approval gate](https://github.com/rhiza-fr/coreloop/blob/main/examples/example15_step_loop.py)
  - Inject or replace responses and tool results from hooks: [intercept & replace](https://github.com/rhiza-fr/coreloop/blob/main/examples/example09_intrusive_hooks.py)
  - Deny tool calls by policy: [tool policy & fail-closed hooks](https://github.com/rhiza-fr/coreloop/blob/main/examples/example22_policy.py)
  - Ask before risky calls with [permission rules](https://github.com/rhiza-fr/coreloop/blob/main/docs/library.md#permissions)
- **Extensibility**
  - [Custom tools with `@tool`](https://github.com/rhiza-fr/coreloop/blob/main/docs/library.md#custom-tools), async or sync: [custom tools](https://github.com/rhiza-fr/coreloop/blob/main/examples/example05_customtools.py), [run context & structured results](https://github.com/rhiza-fr/coreloop/blob/main/examples/example17_tool_context.py)
  - [Agents as tools](https://github.com/rhiza-fr/coreloop/blob/main/docs/library.md#subagents), or [subagents declared in the config](https://github.com/rhiza-fr/coreloop/blob/main/docs/tools.md#subagents): [subagents](https://github.com/rhiza-fr/coreloop/blob/main/examples/example12_subagents.py), [a subagent that starts from a template](https://github.com/rhiza-fr/coreloop/blob/main/examples/example25_templates.py)
  - [Code mode](https://github.com/rhiza-fr/coreloop/blob/main/docs/tools.md#code-mode): [code mode](https://github.com/rhiza-fr/coreloop/blob/main/examples/example20_code_mode.py), [driving subagents](https://github.com/rhiza-fr/coreloop/blob/main/examples/example21_orchestrator.py)
  - [CLI plugins](https://github.com/rhiza-fr/coreloop/blob/main/docs/cli.md#plugins-your-own-tools-and-commands): [tool + slash command](https://github.com/rhiza-fr/coreloop/blob/main/examples/example23_cli_plugin.py)
  - [MCP servers](https://github.com/rhiza-fr/coreloop/blob/main/docs/tools.md#mcp-servers): [MCP client](https://github.com/rhiza-fr/coreloop/blob/main/examples/example24_mcp.py)
- **Context and memory**
  - [Compact the history automatically](https://github.com/rhiza-fr/coreloop/blob/main/docs/library.md#compaction) near the context window
  - Shape what the LLM sees with the `prepare_messages` hook, and [save and resume history](https://github.com/rhiza-fr/coreloop/blob/main/docs/library.md#saving-history): [memory & persistence](https://github.com/rhiza-fr/coreloop/blob/main/examples/example19_memory.py)
  - [Attach images](https://github.com/rhiza-fr/coreloop/blob/main/docs/library.md#images): [images](https://github.com/rhiza-fr/coreloop/blob/main/examples/example18_images.py)

## Documentation

- [docs/cli.md](https://github.com/rhiza-fr/coreloop/blob/main/docs/cli.md): the `core` CLI: options, profiles, REPL commands, skills, plugins,
  building your own CLI.
- [docs/library.md](https://github.com/rhiza-fr/coreloop/blob/main/docs/library.md): `Agent`, custom tools, hooks, events and tracing,
  subagents, structured output, messages, profiles, logging, caching, retries.
- [docs/tools.md](https://github.com/rhiza-fr/coreloop/blob/main/docs/tools.md): built-in tools and their safety limits, code mode, subagents
  and templates, MCP servers.
- [examples/](https://github.com/rhiza-fr/coreloop/tree/main/examples): 25 runnable scripts, from a minimal agent to a subagent with a template.
- [llms.txt](https://github.com/rhiza-fr/coreloop/blob/main/llms.txt): a compact API summary for coding agents.
- [CHANGELOG.md](https://github.com/rhiza-fr/coreloop/blob/main/CHANGELOG.md)

## Safety

`bash` and `python` run with your user privileges and are not sandboxes — see the
warning in [docs/tools.md](https://github.com/rhiza-fr/coreloop/blob/main/docs/tools.md#built-in-tools).
The other file tools are scoped to `root`. `[config.permissions]` makes `core` ask before the tools
you list, or refuse them.

## Install extras

Requires Python 3.12+.

```bash
pip install "coreloop[all]"   # everything below
pip install "coreloop[cli]"   # adds the core CLI (typer, rich, prompt-toolkit, tomlkit)
pip install "coreloop[web]"   # adds web_search and web_fetch
pip install "coreloop[mcp]"   # adds MCP servers as tools
```

## License

MIT
