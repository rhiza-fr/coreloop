# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

User docs: `README.md` (landing page), `docs/cli.md`, `docs/library.md`, `docs/tools.md`, and `llms.txt` (API summary for agents). Update the one that covers a change.

## Commands

```bash
# Run the CLI (interactive REPL) — model is required
uv run core --model qwen3.5:9b

# Run the CLI with a custom base URL and API key
uv run core --model gpt-5-mini --base-url https://api.openai.com/v1 --api-key $OPENAI_API_KEY

# Run the CLI (one-shot, print final result)
uv run core -p "your prompt here" --model qwen3.5:9b

# Run with file tools enabled
uv run core --tools read,edit,ls,grep --root . --model qwen3.5:9b

# Run with bash tool enabled
uv run core --tools bash --root . --model qwen3.5:9b

# Run with code mode (the model writes Python that calls the other tools)
uv run core --tools read,ls,grep,python --root . --model qwen3.5:9b

# Run with thinking enabled (reasoning_effort=medium)
uv run core -p "your prompt here" --think --model qwen3.5:9b

# Run with a named profile from ~/.coreloop.toml
uv run core --profile openai -p "your prompt here"

# Write run events (turns, tool calls, end reason, usage) as JSONL
uv run core -p "your prompt here" --trace run.jsonl --model qwen3.5:9b

# REPL in a full-screen pane; edit the config; upgrade
uv run core --fullscreen
uv run core config set <profile> <key> <value>
uv run core update --check
```

Testing against a live model: use `--profile qq` (llama.cpp on `localhost:8080` with a good
model). Avoid Ollama with big models, as llama.cpp already uses most of the GPU. Never send
repository files to third-party providers (DeepSeek, OpenAI, ...). Run REPL experiments in a
scratch directory with `CORELOOP_CONFIG` and `CORELOOP_HOME` pointing there, so a model with
write tools or `/self` does not change the repo or `~/.coreloop.toml`. Drive the TUI in a
herdr pane (`herdr pane run/send-text/send-keys/read`); from Git Bash set
`MSYS_NO_PATHCONV=1` or `/` is rewritten to a Windows path.

## Architecture

The library is a minimal, dependency-light agent loop built on top of any OpenAI-compatible API. The main layers:

**`types.py`** — Pydantic models: `Message`, `ToolCall`, `FunctionCall`, `Usage`, `ImagePart`, `ToolResult`. Tool messages carry `is_error` and `data` (from `ToolResult`), never sent to the API. `Message.role` is the `Role` literal (`system`/`user`/`assistant`/`tool`). `Message.attachments` (images) are sent as content parts after the text; `content` stays `str | None`. These mirror the OpenAI chat format closely. `Message.reasoning` is a streaming-only field (for thinking models like DeepSeek/Qwen3) that is deliberately excluded when messages are sent back to the API. `Message.model` carries the model name reported by the API response. `Message.meta` is free-form application data, never sent to the API. `save_messages()`/`load_messages()` persist a history as JSONL.

**`config.py`** — `AgentConfig` dataclass: a portable, serialisable bundle of Agent constructor parameters (`model`, `base_url`, `api_key`, `system`, `tools`, `root`, timeouts, `llm_extra_body`, `cache_dir`, `system_nonce`, `trace`, `max_retries`). Use `Agent.from_config(cfg)` or `dataclasses.replace(cfg, ...)` to derive variants. Hooks are excluded — they are stateful runtime objects.

**`profiles.py`** — Loads `.coreloop.toml` (`$CORELOOP_CONFIG` > `~/.coreloop.toml` > the bundled `src/coreloop/.coreloop.toml` > repo root) and resolves named profiles. Config structure: `[profiles.default]` is the base; `[profiles.<name>]` merges on top; `[config]` is a global settings tree (deep-merged with per-profile `[profiles.<name>.config]`). `{{VAR_NAME}}` in any string value is resolved from the environment. A profile key that is not an `AgentConfig` field, `config` or `plugins` logs a warning on `coreloop.profiles`. The bundled file's `default` profile enables `read`, `ls`, `grep`. A top-level `default_profile` names the profile `core` uses without `--profile` (`default_profile_name()`); `profile_names()` lists them. Call `resolve_profile("name")` → `AgentConfig` (exported from `coreloop`); `load_profile("name")` returns the merged raw dict (with `config` and `plugins`). Call `get_config("tool.read.max_lines", raw)` to read settings from the `[config]` tree.

**`_api_client.py`** — `stream_chat()`: a raw `httpx`-based SSE streaming client that yields progressively built `Message` objects. Handles both text content and incremental tool-call assembly (stitching together streamed `tool_calls` deltas by index). Caches responses by SHA-256 request key when a cache is provided. A final message with only reasoning (no content, no tool calls) takes it as `content`, tagged `meta["content_from_reasoning"]` (qwen3.5 on Ollama sometimes streams its whole answer as reasoning). `list_models(base_url, api_key=)` returns the ids from `GET <base_url>/models` (`[]` on any failure). `discover_context_window(base_url, model=)` asks the server which context window it serves (llama.cpp `GET <root>/props` `default_generation_settings.n_ctx`; Ollama `POST <root>/api/show` `serving_context_length`, what its `/v1` endpoint always uses since that endpoint ignores `num_ctx`), within a 3 s budget, None otherwise. `retries=n` re-sends requests that fail before streaming (429/500/502/503/504, connect errors) with Retry-After or exponential backoff; `Agent.max_retries` (default 2) and `complete(retries=)` pass it through.

**`tool_registry.py`** — `@tool` decorator that registers functions (async, or sync to run in a daemon thread) into a global `_TOOL_REGISTRY`; `@tool(parallel_safe=False)` serialises a tool's calls. Infers JSON Schema parameters from Python type annotations automatically. Defines the `ToolInfo` dataclass (`context_param`, `parallel_safe`) and `RunContext` (agent, call, run_id, turn, live usage), injected into a parameter annotated `RunContext` and left out of the schema. A tool's description comes from `parse_docstring`: the text before its numpy-style sections; `Parameters` entries become property descriptions. Also exposes `get_tool(name)`, `list_tools()`, `clear_registry()`.

**`tools/`** — Built-in file tools (one module each): `read`, `ls`, `edit`, `write`, `grep`. `make_tools(allowed_root)` in `tools/__init__.py` returns those five as a list of `ToolInfo`. `edit`, `write`, and `bash` are `parallel_safe=False`. A built-in tool reports its own failures with `_fail(text)` (`tools/_shared.py`), which returns a `ToolError` (`types.py`, a `str` subclass, so direct callers still get a string); `exec_tool` turns it into a result with `is_error=True`, while command output or file content that merely starts with "Error" is not flagged. All are constructed with closures so the allowed root is captured per-call and path traversal is enforced. `make_grep_tool` wraps `rg` (ripgrep). `make_bash_tool` in `tools/bash.py` runs shell commands via `bash -c` (on Windows Git Bash, never the WSL `System32\bash.exe`) with dangerous-pattern blocking (`DEFAULT_DANGEROUS_PATTERNS`, exported from `coreloop`), working-directory scoping, output truncation, and timeout kill of the process group (Unix) or tree (`taskkill /T`, Windows), returning the output so far with the error; commands get an empty stdin (`DEVNULL`); it returns when the shell exits, so children left running (`cmd &`) do not hold the call; it is built separately (not via `make_tools`) and accepts config parameters (`max_chars`, `default_timeout`, etc.) from `[config.tool.bash]`. `make_code_tool` in `tools/code.py` is code mode (built-in name `"python"`): it runs a script in a `python -I` subprocess where the agent's other tools are stub functions; each call is sent back over a JSON-lines stdin/stdout protocol and executed via `exec_tool` (hooks apply) and traced as nested `ToolStart`/`ToolEnd` with ids `<call>:<n>`; only printed output returns. Not a sandbox. `web_tools.py` provides the optional `make_web_tools` (`web_search`, `web_fetch`) behind the `[web]` extra. Both tools are implemented directly (no third-party wrapper): `web_search` calls the SearXNG JSON API via `httpx`; `web_fetch` fetches with `httpx` and converts HTML to markdown with `html_to_markdown` (Rust-backed, no ML deps). `extract_mode` options: `markdown` (default), `raw`, `metadata`. `make_web_tools(max_chars=)` caps `web_fetch` output (default 100 000 markdown / 50 000 raw; CLI: `[config.tool.web_fetch] max_chars`).

**`toolset.py`** — `build_tools(names, root, profile)`: the one place tool names become `ToolInfo` (used by `Agent`, `Agent.from_profile` and the CLI). Accepts a comma string or a list mixing names and `ToolInfo`; built-ins get `[config.tool.*]` settings from *profile* (only keys present are passed, so factory defaults apply otherwise); other names resolve from the `@tool` registry; unknown names raise `ValueError`. Also `default_system(tools, root)` (lists the tools, their rules, the root; the change-with-tools rule only when a tool can change files, the read-`CLAUDE.md`/`AGENTS.md` rule only when one can read them; with no tools, a short prompt saying so), `load_plugins(modules)` (imports modules so their `@tool` functions and `coreloop.cli.commands` entries register; a dotted name is also looked up in the cwd, which console scripts leave off `sys.path`, and a `.py` path is loaded from file, unless its stem names an already-loaded module; profile key `plugins`), `BUILTIN_TOOL_NAMES`, `FILE_TOOL_NAMES`.

**`_tool_execution.py`** — `exec_tool()`: parses tool-call arguments, runs `on_before_tool`/`on_after_tool` hooks, validates arguments against the tool's JSON Schema, injects `RunContext`, and executes the tool with a timeout (sync tools in a daemon thread, so one abandoned on timeout does not block interpreter exit; `parallel_safe=False` tools under the agent's lock). Always produces a `ToolResult` (`content`, `data`, `is_error`); errors set `is_error`.

**`agent.py`** — `Agent` class: the main loop. Accepts `tools` as a mixed list of tool name strings or `ToolInfo` objects — names are resolved to built-in file tools (scoped to `root`), web tools, bash tool, or globally registered `@tool` functions. Each `run()` call sends the message history → LLM → executes tool calls → loops until the LLM responds without tool calls. Yields `Message` objects as they arrive. `agent.stop(reason)` requests a clean exit after the current turn; `agent.abort()` cancels immediately (and withdraws its cancel when the loop ends, so it does not leak). `events()` yields typed events and `run()` reduces them to messages; `last_run` holds the final `RunEnd`, `run_usage` the live usage, `trace` the event sink. `agent.system` is a property: setting it replaces the system message at the head of stored history (keeping a run nonce), so a continued conversation sees it. `agent.base_url` and `agent.api_key` are settable (the REPL's `/profile` switches endpoints in place); `await agent.list_models()` lists the endpoint's models. `await agent.discover_context_window()` sets `served_context_window`; forks inherit it unless they change model or endpoint. `agent.tools` is a public mutable dict (`add_tools()` resolves names). `run`/`events`/`start` accept a prompt string. `ask(prompt, schema=)` returns the final text or a validated instance (one extra `complete()` call). Subagents: `fork(**overrides)` copies settings (not hooks, not history) and links the child (`depth`, parent run/call id, stop/abort propagate to running children via a `WeakSet`); `as_tool(name, description, schema=, max_depth=)` forks a fresh child per call, falls back to the caller's trace, and adds the child's usage to `ctx.usage`. `events()` is `start(messages)` plus `step()` until `Turn.done`; callers can drive the loop themselves with `start`/`step`/`append`, or split a turn with `call_llm()` and `exec_tools(calls)`. `Agent.from_config(cfg, hooks=...)` is the preferred constructor. `Agent.from_profile(name, tools=, hooks=, **overrides)` builds what `core` builds: loads `plugins`, applies `AgentConfig` overrides, builds tools with the profile settings, and sets `default_system()` when tools are set and `system` is not.

**`events.py`** — Typed run events (`RunStart`, `TurnStart`, `LLMDelta`, `LLMEnd`, `ToolStart`, `ToolEnd`, `TurnEnd`, `RunEnd`), all tagged with `run_id`/`turn`/`time` (`RunStart` also has `depth`, `parent_run_id`, `parent_call_id`), and `JsonlTrace` (the sink behind `Agent(trace=path)`). `Agent.events()` yields them; `run()` reduces them to messages. `LLMEnd` carries the message after `on_after_llm` (what `run()` yields and history stores). `RunEnd.reason` is `done`, `aborted`, `error`, `cancelled`, or the reason given to `stop()` (`MaxTurnsHook` uses `max_turns`).

**`mcp.py`** — MCP client behind the `[mcp]` extra (official `mcp` SDK, `mcp.Client`). `connect(servers, log_dir=, timeout=60)` is an async context manager: it opens a session per server (`command`/`args`/`env`/`cwd` for stdio, stderr to `<log_dir>/<name>.log`; `url`/`headers` for Streamable HTTP), lists tools (paged) within *timeout*, keeps an optional `tools` allow-list (an unknown name, an unknown setting or a duplicate tool name fails), and yields `ToolInfo`s named `<server>__<tool>` (sanitised to Python identifiers so code mode can call them, 64 chars) whose `fn` calls the session. Results map text parts to `content`, `structured_content` to `data`, `is_error` through; other parts become `[image: mime]`-style placeholders. The SDK's anyio task groups wrap exceptions in groups: `connect` re-raises the real one (a body exception, or `ConnectionError` naming the server that failed to start) and logs, not raises, a failure that happens only while closing. `lifespan(agent, profile)` is what `core` enters when `[config.mcp.servers]` is set ({{VAR}} interpolated at any depth; `[config.mcp] log_dir` and `timeout` apply); it adds the tools to `agent.tools`.

**`complete.py`** / **`structured.py`** — `complete()`: one-shot LLM call (no tools, no loop) with optional Pydantic `schema` for constrained, validated output; `structured.py` holds `to_strict_schema`.

**`hooks.py`** — `AgentHooks` base class: lifecycle callbacks (`on_before_agent`, `on_before_turn`, `on_before_llm`, `prepare_messages`, `on_after_llm`, `on_before_tool`, `on_after_tool`, `on_after_turn`, `on_after_agent`). `on_before_tool(agent, name, args, call)` returns a `ToolDecision`: `None`, a `str` or `ToolResult` to inject, `Deny(reason)`, or `Rewrite(args)`; `on_after_tool(agent, name, args, result, call)` may return a `str` (keeps `is_error`/`data`) or a `ToolResult`. `prepare_messages` returns the list to send to the LLM without changing stored history (the memory/context seam). `HookChain` composes a list (`Agent(hooks=[...])`; None entries are dropped). `_safe_hook` swallows exceptions except: `HookError` propagates, `critical = True` hooks re-raise as `HookError`, and a failing `on_before_tool` returns `Deny` (fail-closed). `MaxTurnsHook` calls `agent.stop("max_turns")` after N turns.

**`_cache.py`** — Disk cache (via `diskcache`) for LLM responses, keyed by a SHA-256 of the request. Opt-in for `Agent`/`AgentConfig` (`cache_dir` defaults to `None`; forks share the parent's cache); `complete()` still defaults to `~/.cache/coreloop-llm-cache`.

Logger names are fixed strings, not `__name__`, so they survive module moves: `coreloop.agent`, `coreloop.api` (`_api_client.py`), `coreloop.tools` (`_tool_execution.py`), `coreloop.hooks`, `coreloop.mcp`, `coreloop.profiles`. The library adds no handlers; `_logging.setup_logging` is the CLI's Rich handler.

Per-agent tools (`tools=[...]`) take name-priority over globally registered `@tool` functions. The `cli/` package needs the `[cli]` extra (`typer`, `rich`, `prompt-toolkit`, `tomlkit`; in the dev group) and has its own `src/coreloop/cli/CLAUDE.md`.
