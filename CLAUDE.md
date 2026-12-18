# CLAUDE.md

Guidance for Claude Code in this repository. User docs: `README.md`, `docs/cli.md`, `docs/library.md`, `docs/tools.md`, and `llms.txt` (API summary for agents); update the one that covers a change. The API details live there and in docstrings, not here.

## Commands

```bash
uv run pytest                      # tests (quick: skips the REPL scenarios and MCP; parallel, -n0 for pdb)
uv run pytest -m scenario          # REPL scenarios (~45 s); run after changing cli/
uv run pytest -m mcp               # MCP against a real server (~1 min); run after changing mcp.py
uv run ty check                    # types (mcp import errors without the [mcp] extra are expected)
uv run core --profile qq           # REPL against the local llama.cpp model
uv run core -p "prompt" --tools read,ls,grep --root . --trace run.jsonl --profile qq
```

## REPL behaviour tests

`tests/test_scenarios.py` states what the REPL does as scenarios: keystrokes in, what the user sees out, run through `repl()` in inline and full-screen mode, and for commands also with piped stdin (`tests/_tui_harness.py`). They are marked `scenario` and left out of a plain `uv run pytest`; CI runs them separately. Every row of the key and command tables in `docs/cli.md` must have a scenario (the coverage test runs in the quick suite). For a REPL bug or feature, write the failing scenario first.

## Live testing

- Use `--profile qq` (llama.cpp on `localhost:8080`). Avoid Ollama with big models: llama.cpp already uses most of the GPU.
- Never send repository files to third-party providers (DeepSeek, OpenAI, ...).
- Run REPL experiments in a scratch directory with `CORELOOP_CONFIG` and `CORELOOP_HOME` pointing there, so a model with write tools or `/self` does not change the repo or `~/.coreloop/config.toml`.
- Drive the TUI in a herdr pane (`herdr pane run/send-text/send-keys/read`); from Git Bash set `MSYS_NO_PATHCONV=1` or `/` is rewritten to a Windows path.

## Architecture

A minimal, dependency-light agent loop over any OpenAI-compatible API.

- `types.py`: Pydantic `Message` and friends, mirroring the OpenAI chat format. `reasoning`, `meta`, and tool `is_error`/`data` are never sent to the API.
- `config.py`: `AgentConfig`, the serialisable bundle of `Agent` parameters (hooks excluded).
- `profiles.py`: loads `.coreloop.toml` (`$CORELOOP_CONFIG` > `$CORELOOP_HOME/config.toml` (default `~/.coreloop`) > bundled `src/coreloop/.coreloop.toml`); `[profiles.default]` is the base, named profiles merge on top, `[config]` is the settings tree, `{{VAR}}` reads the environment.
- `_api_client.py`: raw `httpx` SSE client (`stream_chat`), tool-call delta stitching, retries, `list_models`, `discover_context_window`.
- `tool_registry.py`: `@tool`, `ToolInfo`, `RunContext`; schemas from type annotations, descriptions from numpy docstrings.
- `tools/`: built-ins (`read`, `ls`, `edit`, `write`, `grep`, `bash`, `python` code mode, `ask_user` whose `AskUser.asker` the front end sets, `skill` whose `SkillLoader.opener` the front end sets; skill discovery lives in `tools/skill.py`). Closures capture the root and enforce it. Built-ins report failures with `_fail()` (a `ToolError`); output that merely starts with "Error" is not flagged. `bash` on Windows is Git Bash, never WSL `System32\bash.exe`. Code mode is not a sandbox.
- `web_tools.py` (`[web]` extra), `mcp.py` (`[mcp]` extra): optional tool sources.
- `toolset.py`: `build_tools()` is the one place names become `ToolInfo` (built-ins, then the profile's `[config.agents.*]` subagents, then `@tool`); also `default_system()`, `load_plugins()`.
- `subagents.py`: `[config.agents.<name>]` tables as tools; each call builds a child (own profile, tools, system, context files, permissions: the caller's by default, its deny rules always) and runs it through `agent.delegate()`. `make_adhoc_subagent_tool()` is the built-in `subagent`: the model's call is the spec (tools a subset of the caller's, a profile name only, caller's permissions plus `deny`, `tool.subagent.max_parallel` per agent).
- `templates.py`: parses and renders context templates (`## user` / `## assistant` sections, `- TOOL: ARGS` call lines, placeholders) for `[config.agents.*]` `template` keys and template skills. Values in a `bash` command are always shell-quoted.
- `_tool_execution.py`: `exec_tool()` runs hooks, validates arguments, injects `RunContext`, applies the timeout; always returns a `ToolResult`.
- `agent.py`: `Agent`, the loop. `events()` is `start()` plus `step()` until done; `run()` reduces events to messages. Also `fork`/`as_tool` subagents (`delegate()` links, hooks, prepares and runs one child), `stop`/`abort`, `from_config`/`from_profile`.
- `events.py`: typed run events and `JsonlTrace`.
- `permissions.py`: `Permissions`, the hook that allows, asks or denies tool calls by `tool[:path-glob]` rules; the front end supplies the `asker`. `protect` deny rules (default `~/.ssh`, `~/.claude`, sessions) come first; `bash` is also checked by the paths in its command (`command_paths()`), outside the root asks. Denials end with `BOUNDARY`. Not a sandbox.
- `hooks.py`: `AgentHooks`, `HookChain`, `MaxTurnsHook`. Hook exceptions are swallowed except `HookError` and `critical` hooks; a failing `on_before_tool` denies (fail-closed).
- `complete.py` / `structured.py`: one-shot `complete()` with optional validated schema output.
- `_cache.py`: opt-in disk cache keyed by a SHA-256 of the request.
- `_result_cap.py`: the one cap on tool results (`max_result_tokens`), applied in `Agent._run_tools`; full text in `meta["full_output"]`.
- `compact.py`: compaction (limits, summary request with one nudge, transcript ladder, new history); `Agent._turn()` triggers it, `Agent.compact()` is the manual path.

Conventions:

- Logger names are fixed strings (`coreloop.agent`, `coreloop.api`, `coreloop.tools`, `coreloop.hooks`, `coreloop.mcp`, `coreloop.profiles`), not `__name__`. The library adds no handlers.
- An agent has only the tools it was given; when a name is resolved, built-ins win over globally registered `@tool` functions.
- `cli/` needs the `[cli]` extra and has its own `src/coreloop/cli/CLAUDE.md`.
