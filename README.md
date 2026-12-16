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
- **Still capable.** File tools scoped to a root, `bash`, code mode (`python`), web
  search and fetch, MCP servers, profiles for any provider, JSON output, JSONL traces of
  every turn and tool call, standard `logging`.
- **A flexible library.** Hooks at every stage of the loop, typed events, stop or abort
  cleanly, drive the loop turn by turn, agents as tools, structured output.
- **Few moving parts.** One async loop over `httpx`; four runtime dependencies for the
  library, four more for the CLI.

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
while the agent works are queued. `/self add a /time command` has the model extend
coreloop itself with a plugin, a skill or a profile, each change approved by you.

On first run `core` writes `~/.coreloop/config.toml`; edit it to pick your model, provider and
default tools (`read`, `ls` and `grep` to start; `--tools ""` runs with none).
Everything else, including options, profiles, plugins and MCP servers, is in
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
for another provider, or `Agent.from_profile("openai")`. Stream messages with
`agent.run()`, events with `agent.events()`. The full API is in
**[docs/library.md](https://github.com/rhiza-fr/coreloop/blob/main/docs/library.md)**.

### By task, with examples

- **Observability** — [hook into every stage of the loop](https://github.com/rhiza-fr/coreloop/blob/main/docs/library.md#hooks) and [read typed events or a JSONL trace](https://github.com/rhiza-fr/coreloop/blob/main/docs/library.md#events-and-tracing): turns, tool calls, end reason, usage
  — examples: [streaming](https://github.com/rhiza-fr/coreloop/blob/main/examples/example06_streaming.py) · [raw message stream](https://github.com/rhiza-fr/coreloop/blob/main/examples/example07_raw_messages.py) · [logging & timing hooks](https://github.com/rhiza-fr/coreloop/blob/main/examples/example08_hooks.py) · [events & trace](https://github.com/rhiza-fr/coreloop/blob/main/examples/example16_events_trace.py)
- **Loop control** — [stop cleanly, abort immediately, inject responses, or drive the loop turn by turn](https://github.com/rhiza-fr/coreloop/blob/main/docs/library.md#driving-the-loop-yourself): `stop()`, `abort()`, `step()`, `on_before_llm`
  — examples: [lifecycle control](https://github.com/rhiza-fr/coreloop/blob/main/examples/example03_agent_lifecycle.py) · [intercept & replace results](https://github.com/rhiza-fr/coreloop/blob/main/examples/example09_intrusive_hooks.py) · [step loop & approval gate](https://github.com/rhiza-fr/coreloop/blob/main/examples/example15_step_loop.py) · [tool policy & fail-closed hooks](https://github.com/rhiza-fr/coreloop/blob/main/examples/example22_policy.py)
- **Extensibility** — [register custom tools with `@tool`](https://github.com/rhiza-fr/coreloop/blob/main/docs/library.md#custom-tools) (async or sync, with run context and structured results) and [use agents as tools](https://github.com/rhiza-fr/coreloop/blob/main/docs/library.md#subagents), [declare subagents in the config, shared or per profile](https://github.com/rhiza-fr/coreloop/blob/main/docs/tools.md#subagents), [connect MCP servers](https://github.com/rhiza-fr/coreloop/blob/main/docs/tools.md#mcp-servers)
  — examples: [custom tools](https://github.com/rhiza-fr/coreloop/blob/main/examples/example05_customtools.py) · [tool context & results](https://github.com/rhiza-fr/coreloop/blob/main/examples/example17_tool_context.py) · [subagents](https://github.com/rhiza-fr/coreloop/blob/main/examples/example12_subagents.py) · [code mode](https://github.com/rhiza-fr/coreloop/blob/main/examples/example20_code_mode.py) · [code mode driving subagents](https://github.com/rhiza-fr/coreloop/blob/main/examples/example21_orchestrator.py) · [CLI plugin: tool + slash command](https://github.com/rhiza-fr/coreloop/blob/main/examples/example23_cli_plugin.py) · [MCP servers](https://github.com/rhiza-fr/coreloop/blob/main/examples/example24_mcp.py)
- **Context and memory** — [shape what the LLM sees with `prepare_messages`](https://github.com/rhiza-fr/coreloop/blob/main/docs/library.md#hooks), [attach images](https://github.com/rhiza-fr/coreloop/blob/main/docs/library.md#images), [save and resume history](https://github.com/rhiza-fr/coreloop/blob/main/docs/library.md#saving-history)
  — examples: [memory & persistence](https://github.com/rhiza-fr/coreloop/blob/main/examples/example19_memory.py) · [images](https://github.com/rhiza-fr/coreloop/blob/main/examples/example18_images.py)

## Documentation

- [docs/cli.md](https://github.com/rhiza-fr/coreloop/blob/main/docs/cli.md): the `core` CLI: options, profiles, REPL commands, plugins,
  building your own CLI.
- [docs/library.md](https://github.com/rhiza-fr/coreloop/blob/main/docs/library.md): `Agent`, custom tools, hooks, events and tracing,
  subagents, structured output, messages, profiles, logging, caching, retries.
- [docs/tools.md](https://github.com/rhiza-fr/coreloop/blob/main/docs/tools.md): built-in tools and their safety limits, code mode, MCP
  servers.
- [examples/](https://github.com/rhiza-fr/coreloop/tree/main/examples): 24 runnable scripts, from a minimal agent to an MCP client.
- [llms.txt](https://github.com/rhiza-fr/coreloop/blob/main/llms.txt): a compact API summary for coding agents.
- [CHANGELOG.md](https://github.com/rhiza-fr/coreloop/blob/main/CHANGELOG.md)

## Safety

`bash` and `python` run with your user privileges and are not sandboxes — see the
warning in [docs/tools.md](https://github.com/rhiza-fr/coreloop/blob/main/docs/tools.md#built-in-tools).
The other file tools are scoped to `root`.

## Install extras

Requires Python 3.12+.

```bash
pip install "coreloop[all]"   # everything below
pip install "coreloop[cli]"   # adds the core CLI (typer, rich, prompt-toolkit)
pip install "coreloop[web]"   # adds web_search and web_fetch
pip install "coreloop[mcp]"   # adds MCP servers as tools
```

## License

MIT
