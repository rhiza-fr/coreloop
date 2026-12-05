# cli/

**`cli/`** — Typer CLI (`core`), split across four modules:
- `cli/__init__.py` — `app = Typer(...)` and the `main()` callback; reads `~/.coreloop.toml` via `resolve_profile()` / `_load_merged_profile()`, applies CLI flag overrides, then dispatches to `once()` or `repl()`.
- `cli/_tools.py` — `build_tools()`: constructs pre-scoped `ToolInfo` objects (file tools, bash, web) from a comma-separated name string and profile config; bash is built with `[config.tool.bash]` settings.
- `cli/_run.py` — `once()` (one-shot `-p` mode), `repl()` (interactive loop with `/new`, `/model`, `/root`, `/tools` commands), and `print_http_error()` display helper. `end_note()` reports a run that ended without a final answer (`max_turns`, another stop reason, an empty reply), on stderr in `-p` mode (where `once()` then returns False and `core` exits 1) and in yellow in the REPL; `timeout_message()` tells `llm_timeout` (asyncio `TimeoutError`) from `http_request_timeout` (`httpx.TimeoutException`).
- `cli/_herdr.py` — herdr pane state reporting (`report("idle"|"working")`, `release()`) via `$HERDR_BIN_PATH`. No-op unless `HERDR_ENV=1`. Uses fire-and-forget `subprocess.Popen` because `repl()` blocks the event loop in `typer.prompt`. Only `repl()` reports; `-p` mode does not.
