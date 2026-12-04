# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install dependencies
uv sync

# Run tests
uv run pytest

# Run a single test file
uv run pytest tests/test_integration.py

# Run a single test by name
uv run pytest tests/test_integration.py::test_stream_chat_text

# Lint
uv run ruff check .

# Format
uv run ruff format --check .

# Run the CLI (interactive REPL) — model is required
uv run core --model qwen3.5:9b

# Run the CLI with a custom base URL and API key
uv run core --model gpt-4o-mini --base-url https://api.openai.com/v1 --api-key $OPENAI_API_KEY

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

# Run with a named profile from coreloop.toml
uv run core --profile openai -p "your prompt here"

# Write run events (turns, tool calls, end reason, usage) as JSONL
uv run core -p "your prompt here" --trace run.jsonl --model qwen3.5:9b
```

## Architecture

The library is a minimal, dependency-light agent loop built on top of any OpenAI-compatible API. The main layers:

**`types.py`** — Pydantic models: `Message`, `ToolCall`, `FunctionCall`, `Usage`, `ImagePart`, `ToolResult`. Tool messages carry `is_error` and `data` (from `ToolResult`), never sent to the API. `Message.role` is the `Role` literal (`system`/`user`/`assistant`/`tool`). `Message.attachments` (images) are sent as content parts after the text; `content` stays `str | None`. These mirror the OpenAI chat format closely. `Message.reasoning` is a streaming-only field (for thinking models like DeepSeek/Qwen3) that is deliberately excluded when messages are sent back to the API. `Message.model` carries the model name reported by the API response. `Message.meta` is free-form application data, never sent to the API. `save_messages()`/`load_messages()` persist a history as JSONL.

**`config.py`** — `AgentConfig` dataclass: a portable, serialisable bundle of Agent constructor parameters (`model`, `base_url`, `api_key`, `system`, `tools`, `root`, timeouts, `llm_extra_body`, `cache_dir`, `system_nonce`, `trace`, `max_retries`). Use `Agent.from_config(cfg)` or `dataclasses.replace(cfg, ...)` to derive variants. Hooks are excluded — they are stateful runtime objects.

**`profiles.py`** — Loads `coreloop.toml` (env var > `~/.coreloop.toml` > package-local > repo root) and resolves named profiles. Config structure: `[profiles.default]` is the base; `[profiles.<name>]` merges on top; `[config]` is a global settings tree (deep-merged with per-profile `[profiles.<name>.config]`). `{{VAR_NAME}}` in any string value is resolved from the environment. Call `resolve_profile("name")` → `AgentConfig`. Call `get_config("tool.read.max_lines", raw)` to read settings from the `[config]` tree.

**`_api_client.py`** — `stream_chat()`: a raw `httpx`-based SSE streaming client that yields progressively built `Message` objects. Handles both text content and incremental tool-call assembly (stitching together streamed `tool_calls` deltas by index). Caches responses by SHA-256 request key when a cache is provided. A final message with only reasoning (no content, no tool calls) takes it as `content`, tagged `meta["content_from_reasoning"]` (qwen3.5 on Ollama sometimes streams its whole answer as reasoning). `retries=n` re-sends requests that fail before streaming (429/500/502/503/504, connect errors) with Retry-After or exponential backoff; `Agent.max_retries` (default 2) and `complete(retries=)` pass it through.

**`tool_registry.py`** — `@tool` decorator that registers functions (async, or sync to run in a worker thread) into a global `_TOOL_REGISTRY`; `@tool(parallel_safe=False)` serialises a tool's calls. Infers JSON Schema parameters from Python type annotations automatically. Defines the `ToolInfo` dataclass (`context_param`, `parallel_safe`) and `RunContext` (agent, call, run_id, turn, live usage), injected into a parameter annotated `RunContext` and left out of the schema. Also exposes `get_tool(name)`, `list_tools()`, `clear_registry()`.

**`tools/`** — Built-in file tools (one module each): `read`, `ls`, `edit`, `grep`. `make_tools(allowed_root)` in `tools/__init__.py` returns those four as a list of `ToolInfo`. `edit` and `bash` are `parallel_safe=False`. All are constructed with closures so the allowed root is captured per-call and path traversal is enforced. `make_grep_tool` wraps `rg` (ripgrep). `make_bash_tool` in `tools/bash.py` runs shell commands via `bash -c` with dangerous-pattern blocking, working-directory scoping, output truncation, and timeout/process-group kill; it is built separately (not via `make_tools`) and accepts config parameters (`max_chars`, `default_timeout`, etc.) from `[config.tool.bash]`. `make_code_tool` in `tools/code.py` is code mode (built-in name `"python"`): it runs a script in a `python -I` subprocess where the agent's other tools are stub functions; each call is sent back over a JSON-lines stdin/stdout protocol and executed via `exec_tool` (hooks apply) and traced as nested `ToolStart`/`ToolEnd` with ids `<call>:<n>`; only printed output returns. Not a sandbox. `web_tools.py` provides the optional `make_web_tools` (`web_search`, `web_fetch`) behind the `[web]` extra. Both tools are implemented directly (no third-party wrapper): `web_search` calls the SearXNG JSON API via `httpx`; `web_fetch` fetches with `httpx` and converts HTML to markdown with `html_to_markdown` (Rust-backed, no ML deps). `extract_mode` options: `markdown` (default), `raw`, `metadata`. `make_web_tools(max_chars=)` caps `web_fetch` output (default 100 000 markdown / 50 000 raw; CLI: `[config.tool.web_fetch] max_chars`).

**`_tool_execution.py`** — `exec_tool()`: parses tool-call arguments, runs `on_before_tool`/`on_after_tool` hooks, validates arguments against the tool's JSON Schema, injects `RunContext`, and executes the tool with a timeout (sync tools in a worker thread; `parallel_safe=False` tools under the agent's lock). Always produces a `ToolResult` (`content`, `data`, `is_error`); errors set `is_error`.

**`agent.py`** — `Agent` class: the main loop. Accepts `tools` as a mixed list of tool name strings or `ToolInfo` objects — names are resolved to built-in file tools (scoped to `root`), web tools, bash tool, or globally registered `@tool` functions. Each `run()` call sends the message history → LLM → executes tool calls → loops until the LLM responds without tool calls. Yields `Message` objects as they arrive. `agent.stop(reason)` requests a clean exit after the current turn; `agent.abort()` cancels immediately (and withdraws its cancel when the loop ends, so it does not leak). `events()` yields typed events and `run()` reduces them to messages; `last_run` holds the final `RunEnd`, `run_usage` the live usage, `trace` the event sink. `agent.tools` is a public mutable dict (`add_tools()` resolves names). `run`/`events`/`start` accept a prompt string. `ask(prompt, schema=)` returns the final text or a validated instance (one extra `complete()` call). Subagents: `fork(**overrides)` copies settings (not hooks, not history) and links the child (`depth`, parent run/call id, stop/abort propagate to running children via a `WeakSet`); `as_tool(name, description, schema=, max_depth=)` forks a fresh child per call, falls back to the caller's trace, and adds the child's usage to `ctx.usage`. `events()` is `start(messages)` plus `step()` until `Turn.done`; callers can drive the loop themselves with `start`/`step`/`append`, or split a turn with `call_llm()` and `exec_tools(calls)`. `Agent.from_config(cfg, hooks=...)` is the preferred constructor.

**`events.py`** — Typed run events (`RunStart`, `TurnStart`, `LLMDelta`, `LLMEnd`, `ToolStart`, `ToolEnd`, `TurnEnd`, `RunEnd`), all tagged with `run_id`/`turn`/`time` (`RunStart` also has `depth`, `parent_run_id`, `parent_call_id`), and `JsonlTrace` (the sink behind `Agent(trace=path)`). `Agent.events()` yields them; `run()` reduces them to messages. `LLMEnd` carries the message after `on_after_llm` (what `run()` yields and history stores). `RunEnd.reason` is `done`, `aborted`, `error`, `cancelled`, or the reason given to `stop()` (`MaxTurnsHook` uses `max_turns`).

**`complete.py`** / **`structured.py`** — `complete()`: one-shot LLM call (no tools, no loop) with optional Pydantic `schema` for constrained, validated output; `structured.py` holds `to_strict_schema`.

**`hooks.py`** — `AgentHooks` base class: lifecycle callbacks (`on_before_agent`, `on_before_turn`, `on_before_llm`, `prepare_messages`, `on_after_llm`, `on_before_tool`, `on_after_tool`, `on_after_turn`, `on_after_agent`). `on_before_tool(agent, name, args, call)` returns a `ToolDecision`: `None`, a `str` or `ToolResult` to inject, `Deny(reason)`, or `Rewrite(args)`; `on_after_tool(agent, name, args, result, call)` may return a `str` (keeps `is_error`/`data`) or a `ToolResult`. `prepare_messages` returns the list to send to the LLM without changing stored history (the memory/context seam). `HookChain` composes a list (`Agent(hooks=[...])`). `_safe_hook` swallows exceptions except: `HookError` propagates, `critical = True` hooks re-raise as `HookError`, and a failing `on_before_tool` returns `Deny` (fail-closed). `MaxTurnsHook` calls `agent.stop("max_turns")` after N turns.

**`_cache.py`** — Disk cache (via `diskcache`) for LLM responses, keyed by a SHA-256 of the request. Opt-in for `Agent`/`AgentConfig` (`cache_dir` defaults to `None`; forks share the parent's cache); `complete()` still defaults to `~/.cache/coreloop-llm-cache`.

**`cli/`** — Typer CLI (`core`), split across four modules:
- `cli/__init__.py` — `app = Typer(...)` and the `main()` callback; reads `~/.coreloop.toml` via `resolve_profile()` / `_load_merged_profile()`, applies CLI flag overrides, then dispatches to `once()` or `repl()`.
- `cli/_tools.py` — `build_tools()`: constructs pre-scoped `ToolInfo` objects (file tools, bash, web) from a comma-separated name string and profile config; bash is built with `[config.tool.bash]` settings.
- `cli/_run.py` — `once()` (one-shot `-p` mode), `repl()` (interactive loop with `/new`, `/model`, `/root`, `/tools` commands), and `print_http_error()` display helper.
- `cli/_herdr.py` — herdr pane state reporting (`report("idle"|"working")`, `release()`) via `$HERDR_BIN_PATH`. No-op unless `HERDR_ENV=1`. Uses fire-and-forget `subprocess.Popen` because `repl()` blocks the event loop in `typer.prompt`. Only `repl()` reports; `-p` mode does not.

**`__init__.py`** — Public API exports: `Agent`, `Turn`, `save_messages`, `load_messages`, `RunContext`, `ToolResult`, `Event` and the event classes, `JsonlTrace`, `read_trace`, `ImagePart`, `ImageUrl`, `Role`, `AgentConfig`, `AgentHooks`, `HookChain`, `HookError`, `Deny`, `Rewrite`, `ToolDecision`, `MaxTurnsHook`, `Message`, `ToolCall`, `FunctionCall`, `Usage`, `ToolInfo`, `tool`, `get_tool`, `list_tools`, `clear_registry`, `make_tools`, `make_bash_tool`, `make_code_tool`, `make_grep_tool`, `make_web_tools`, `complete`, `to_strict_schema`.

### Tool registration

Two ways to provide tools to `Agent`:

1. **Global registry** via `@tool` decorator — auto-discovered by all `Agent` instances when referenced by name.
2. **Per-agent tools** via `tools=[...]` constructor arg — accepts tool name strings (`"read"`, `"grep"`, `"bash"`) or `ToolInfo` objects. Name strings are resolved lazily to built-in tools scoped to `root`.

When both exist, per-agent tools take name-priority over global ones.

### Provider configuration

`coreloop.toml` uses `[profiles.<name>]` sections (inheriting from `[profiles.default]`) and a `[config]` tree for app/tool settings. Read by `profiles.py` with priority `$CORELOOP_CONFIG` > `~/.coreloop.toml` > package-local > repo root. String values support `{{VAR_NAME}}` env var interpolation.
