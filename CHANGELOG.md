# Changelog

## [Unreleased]

## [0.6.0] — 2026-12-18

### Added

- **Bash path checks.** `Permissions` (below) also checks the paths a `bash` command names
  (`~`, `$HOME`, absolute paths, Git Bash `/d/...`, `..`). Deny rules apply to them, and a
  path outside the root asks unless an `allow` rule with a path covers it, so `core -p`
  declines it. New `protect` rules, deny rules for every tool, cover `~/.ssh`, `~/.claude`
  and coreloop's saved sessions by default (`[config.permissions] protect = []` turns them
  off); `!` entries are exceptions, and by default `read`, `ls` and `grep` may still
  reach Claude Code's skills, agents, commands, output styles and `CLAUDE.md`. Denials and out-of-root errors tell the model they are a boundary, not an error
  to work around. A heuristic, not a sandbox: `cd ..` or a variable gets past it.
- **Subagents.** A `[config.agents.<name>]` table declares a subagent; naming it in a
  profile's `tools` gives the model a tool that hands it a task. The table sets its
  profile (model), tools, system prompt, context files, permissions, turn limit and timeout;
  each call starts a fresh agent in the same root, with the caller's permissions by default
  and its deny rules always. A profile adds subagents of its own, or changes shared ones,
  under `[profiles.<name>.config.agents]`. The built-in `subagent` tool lets the model
  design a one-off child in the call, limited to its own tools and the config's profiles,
  at most `[config.tool.subagent] max_parallel` (4) at once. Its permission cards
  name it; under `/self` a changed
  table takes effect at once. See docs/tools.md#subagents.
- **Subagent templates.** `template` in a `[config.agents.<name>]` table is the
  subagent's starting history, inline or in a Markdown file: `## user` and
  `## assistant` sections, and tool calls as `- TOOL: ARGS` lines (a skill, `git diff`, a
  file) that the harness runs before the first turn, so the subagent starts with that
  context instead of spending turns fetching it. The calls run through the child's hooks
  and show in traces as `prepared`. TOML frontmatter gives the tool named arguments
  (strings or string arrays, optionally optional) instead of one `task`; `{{name}}`
  fills them, and `{{env:VAR}}` and `{{coreloop:name}}` work too. In a `bash` command each value
  is quoted as one shell argument (a placeholder inside quotes is an error), and `each = true` makes one call per item. In the library, prepared
  assistant messages (`meta["prepared"]`) can sit anywhere in a starting history.
- **Template skills.** A skill with `## assistant` call lines runs them when you type its
  `/command`: the model gets the skill, the calls' results and the next `## user`
  section in one request. `{{args}}` is the command's text, and `{{coreloop:name}}` works
  as in subagent templates. A project's template skill
  asks before its calls run.
- **`/tools add` and `/tools remove`** change the session's tools without restarting
  (`/tools add bash,edit`, `/tools remove grep`); Tab completes the names. `/new` now
  removes the tools skills added during the conversation and keeps the profile's and the
  ones you added with `/tools add`.
- **Automatic compaction.** Before an LLM call that would outgrow the context window, the
  history is replaced by a summary the model writes, and the run goes on. Loaded skills, a
  subagent's context files and the current task are kept, and the replaced messages stay in
  the saved session. It works in the REPL, `core -p`, subagents and the library
  (`Agent.compact()`, the `Compacted` event); in the library, set `context_window` or
  `compact_at`, or call `discover_context_window()`, to turn it on. Profile keys: `auto_compact`,
  `compact_reserve` and `compact_at`. A run that does not fit even then ends with reason
  `"context_full"`.
- **`context_window`** (profile key or `Agent` argument) gives the window of an endpoint that
  does not report one, such as a hosted API.
- **Subagents at a glance.** Each running subagent has one live row in the REPL (name, calls,
  time, last call); its reply then shows with its stats, and Ctrl+O shows its calls.
  `[config.ui.core] subagents = "calls"` prints every call instead. Runs of `read`, `grep`
  and `ls` calls fold into one `explored` line.
- **The model sees your skills.** A built-in `skill` tool (add `"skill"` to a profile's
  `tools`; the bundled default profile has it) lists the skills in its description; in the
  REPL loading one returns the text `/name` sends and adds the same tools after asking you,
  each shown as `+ grep (from skill review)`.
- **Tools, agents and skills apart.** The header shows `tools=`, `agents=` and `skills=`,
  each with its own command: `/tools` (with where each tool comes from: built-in, plugin,
  mcp), `/agents` (enabled subagents, the `[config.agents]` tables with their settings, and
  the file that defines them) and `/skills` (each skill's file, source and tools, the skills
  hidden by one of the same name or named like a command, and the folders searched).
- **`ask_user` tool.** The model asks you a question, with options when there are a few
  clear answers, and waits. In the REPL it appears in the question card: a number picks an
  option, Tab types your own answer. The default system prompt also asks for questions that
  make sense on their own. In the library: `make_ask_tool(asker)`.
- **Permissions.** `[config.permissions]` lists tools, or tools on paths, to `ask` about,
  `allow` or `deny` (`ask = ["edit", "write", "bash"]`). The REPL shows the diff, content or
  command and asks: yes, always for this session, no, or a reply that tells the model what
  to do instead. `/profile` switches to the new profile's rules. `-p` declines what would ask. In the library, `Permissions` is the hook,
  with an `asker` you supply.
- **`/recap`** says where the conversation stands: goal, what is done, decisions, the open
  question, a suggested next message and the files edited. It does not change the history.
- **A recap panel.** After a run that used tools, the same recap appears above the editor
  once you have been idle for 3 seconds, and Tab puts the suggested message in the editor.
  It is left out while you have not given a task. Typing cancels it, Esc hides it. Only with an endpoint on your machine or network;
  `[config.ui.core] auto_recap = false` turns it off. Resuming a session shows it too.
- **`/context`** shows what fills the context: system prompt, tool schemas, your messages,
  replies, tool results, and the three largest messages.
- **Context in view.** Each run's end line says how much it added to the context
  (`+3.2k ctx`); a tool result of a tenth of the window or more is flagged; from 80% the
  footer's context turns amber and adds `/compact`; the footer names the session (or says
  `not saved`).
- **`web_fetch` pages** through long pages with `offset` and `limit`.
- **Drag to copy.** In full screen, dragging over the conversation selects text and copies it.
- **Library:** `ToolInfo.timeout` overrides the agent's `tool_timeout` for one tool, and
  `ToolInfo.truncate` chooses which part of a long result is kept.
- **Library:** `complete(tools=...)` describes tools to the model without running them, so a
  request built from `agent.messages` can reuse the server's prompt cache.
- **Library, for subagent plugins:** every event carries `depth` (0 for the top agent), so
  a trace sink can place each event in the tree; `agent.add_hook(hook)` adds a hook to an
  agent that already exists, and `coreloop.hooks.find_hook(hooks, Kind)` finds one inside
  chains. `docs/library.md` adds recipes for watching the tree, an inbox for a running
  subagent, and cancelling background subagents when `core` exits.

### Changed

- **`core` now always applies permission rules (may break `-p` scripts).** Even without a
  `[config.permissions]` table, every tool is denied `~/.ssh`, `~/.claude` (except its skills,
  agents, commands, output styles and `CLAUDE.md`) and coreloop's sessions, and a `bash` command
  that names a path outside the root needs a yes, which `-p` cannot give. Allow paths with
  `[config.permissions] allow = ["bash:D:/tmp/*"]`, and drop the denies with `protect = []`.
- **Existing config files keep their old values.** `core` copied the bundled config on first
  run, so a config from 0.5 still has `max_chars` limits for `bash` and `grep`, reads 100 lines at
  a time, and has no `skill` tool. Remove those `max_chars` lines, set
  `[config.tool.read] max_lines = 200` and add `"skill"` to `tools` to get the new defaults.
- **`.env` is read from the directory `core` runs in (or a parent; breaking if you relied on
  the old place).** It was looked for next to the installed package, so only a source
  checkout found one. Since it may come with a cloned repo, it can no longer set
  `CORELOOP_*`, `HERDR_*`, `PYTHON*`, `EDITOR`, `VISUAL`, proxy or CA-bundle variables, or
  ones that make a shell, git or the loader run code (`BASH*`, `GIT_*`, `LD_*`, `PATH`,
  `HOME`, ...); set those in your shell. Variables already set win.
- **`read` returns up to 200 lines per call** (was 100).
- **The default system prompt** gives the date and operating system, and names `CLAUDE.md` and
  `AGENTS.md` only when they exist.
- **Every tool result is capped in one place**, also those of MCP, plugin and subagent tools:
  `max_result_tokens`, by default an eighth of the context window and at most 8192 tokens. A
  cut result says so and asks the model for a narrower call; the full text stays in the
  session. `bash`, `grep` and `python` have no `max_chars` default of their own any more
  (`make_tools(search_max_chars=)` defaults to `None`).
- **`/self` uses the file tools.** It lets `read`, `ls`, `grep`, `edit` and `write` reach
  the config file, `~/.coreloop/plugins/` and `~/.coreloop/skills/` (and coreloop's source,
  read-only), and every change there asks you. A config edit that is not valid TOML or
  adds a literal API key is undone; a plugin loads and a skill becomes a command as soon as
  it is written. The `coreloop_extensions` tool is gone (breaking for a skill or profile that
  names it), and `coreloop_config` only shows the
  config and picks the default profile.
- **Library:** `make_tools()` and `build_tools()` take `read_roots` and `write_roots`:
  more directories or files the file tools accept by absolute path.
- **Questions from `core` appear in a card** above the editor with their choices; a card
  can also take a typed reply (Tab). Questions asked at the same time are shown one by one.
- **The config moved to `~/.coreloop/config.toml`**, next to sessions, plugins and skills,
  so `CORELOOP_HOME` moves all of them (the response cache and MCP logs stay in `~/.cache`). An existing `~/.coreloop.toml` is still
  used until `~/.coreloop/config.toml` exists; move it when you no longer run an older `core`.
  `core` says so on each run while it reads the old file, and names the file it creates on
  first run.
- **A server that cannot be reached is named**, with what to do next (start it, pick another
  profile, or `core config add`) and where the profiles are, in the REPL and with `-p`.
  `/model` says when the endpoint lists no models. An unset `{{VAR}}` says how to fix it.
- **`@path` says what it did.** Each attached file is listed with its rough token cost and
  says when it was cut at 200 KB; a file mention that cannot be attached says why. Names
  with spaces work as `@"my notes.txt"`, and completion quotes them (they used to be
  dropped silently).
- **`/compact`** sends the session's tools too, so llama.cpp reuses its cached prompt instead
  of processing the whole conversation again.

### Fixed

- **A large web page no longer locks the session.** `web_fetch` returns at most a
  quarter of the served context window in chars by default (16 000 for 64k tokens; an
  explicit `max_chars` still wins), and `/compact` summarises a shortened transcript
  when the history no longer fits the window, so it can recover a session every request
  failed in.
- **`[config.tool.bash] dangerous_patterns`** was documented but ignored; it now replaces the
  built-in block list.
- **Project skills** in `.coreloop/skills/` are found in the current directory without `--root`.
- **`core config edit`** creates the config file when there is none, like the other commands.
- **Redirected output on Windows is UTF-8**, so `core -p` no longer fails on characters the
  console code page lacks.
- **`Agent.ask()`** returns `""` when the run ends without a reply (on tool calls, the turn
  limit or a stop); it used to return an earlier turn's answer.
- **`web_fetch`** reads at most 1 MB of a page, also when the server sends no
  `Content-Length`; a larger page is cut instead of refused.
- **`@path` completion** skips `node_modules`, `.venv` and similar directories even when
  they are not gitignored.

## [0.5.0] — 2026-12-14

### Added

- **An `all` extra.** `uv tool install "coreloop[all]"` installs the CLI, the web tools
  and MCP support in one go; the README and `docs/cli.md` now lead with it.

- **A new terminal UI for the `core` REPL.** The editor and a footer status bar stay at
  the bottom of the terminal while the conversation prints above them: profile, model,
  endpoint, thinking effort, context use and session tokens in the footer; replies
  stream in and render as Markdown; tool calls show as one line with a collapsed
  preview of the result (Ctrl+O expands it); thinking shows as a one-line note
  (Ctrl+T shows it). The agent runs while the editor stays live: messages sent while it
  works are queued, and Esc interrupts it. `[config.ui.core]
  fullscreen = true` keeps the conversation in a scrollable pane instead, and `--inline`
  overrides it for one run.

- **A slash-command menu.** Typing `/` lists the commands with argument hints and
  descriptions, showing the current value for those that change one. Arguments complete:
  `/model` from the endpoint's model list, `/profile`, `/root`, `/think`.

- **New REPL commands and input forms:** `/profile` (switch to another profile's
  endpoint, model, tools and settings, keeping history and the root), `/think` (reasoning effort; Shift+Tab cycles it), `/resume`
  and `/rename` (conversations in `~/.coreloop/sessions/`), `/retry`, `/compact` (replace
  the history with a summary), `/usage`, `/system`, `/copy`, `/config`, `/hotkeys`.
  `/model` without a name lists the endpoint's models. `@path` attaches a file under the
  root; `!cmd` runs a shell command and gives its output to the model with the next
  message, `!!cmd` only shows it. Input history persists in `~/.coreloop/history`.

- **Sessions are saved automatically, and `core --resume` continues one.** The
  conversation is saved to `~/.coreloop/sessions/` after each run, with a hint on exit naming
  the `core --resume` command that continues it. A resumed session is saved back to its own
  file. With `[config.ui.core] autosave = false` only named or resumed sessions are saved.

- **One-shot runs can continue a conversation.** `core -p "..." --session-id NAME` starts or
  continues a named session, and `core -p "..." --resume NAME` continues one, so a script or
  another LLM can drive `core` turn by turn. `core -p -` reads the prompt from stdin.

- **Skills.** Markdown files in `~/.coreloop/skills/` or a project's `.coreloop/skills/`
  become slash commands that send their instructions to the model, optionally adding
  tools. The bundled `/self` skill lets the model change coreloop itself: its config
  (`coreloop_config`) and its plugins and skills (`coreloop_extensions`). Every change is
  shown and needs your `y`; a plugin it writes is loaded at once (written again, it is
  reloaded) and added to the default profile's `plugins`. A skill cannot take a REPL
  command's name, and a project's skill asks before it adds tools.

- **`core config`** shows and edits `~/.coreloop.toml` from the shell, keeping comments:
  `show`, `set`, `unset`, `add` (interactive, with model completion from the endpoint),
  `remove`, `use`, `models`, `edit`, `path`. A top-level `default_profile` picks the
  profile `core` uses without `--profile`.

- **`core update`** upgrades coreloop the way it was installed (uv tool, pipx or pip,
  keeping the extras); `--check` only reports, `--yes` skips the question.

- **Library:** `Agent.base_url` and `Agent.api_key` are settable, `Agent.list_models()`
  and `coreloop._api_client.list_models()` read `GET /models`,
  `tool_registry.unregister()` removes a registered tool, and
  `profiles.default_profile_name()` / `profile_names()` read the config file. A REPL
  command may return `coreloop.cli.Prompt` to send text to the model.

### Changed

- The `cli` extra adds `tomlkit`, for editing the config file without losing comments.
  Without it `core` still runs; only `core config` asks for it.
- With `$CORELOOP_CONFIG` set, `core` no longer copies that file to `~/.coreloop.toml`.
- `core --json` without `-p` is an error; it was ignored.
- `/root` accepts `~` paths.
- `make_bash_tool` accepts fractional timeouts (`float` instead of `int`).

### Removed

- **`core --install-completion` and `--show-completion`.** The PowerShell script they
  installed could leave `_CORE_COMPLETE` set in the shell, so that `core` printed its
  options instead of running. `core --help` lists the options. If you installed it,
  delete the `core` completion block from your shell's profile.

### Fixed

- **No more two user messages in a row.** After an HTTP error, a timeout or an
  interrupt, the history ended with a user message the model never answered, and the
  next message was appended after it; strict chat templates (Mistral, Gemma) reject
  that. Both REPLs now replace the unanswered message when a new one is sent; `/retry`
  still resends it.

- **Interrupting a running tool no longer breaks the conversation.** `abort()` (Esc in the
  REPL) during a tool call left the call without a result in the history, and strict APIs
  reject every later request with that history. Each cut-off call now gets an error result
  saying it was interrupted; calls that had finished keep theirs.

- **An interrupted `save_messages()` keeps the previous file.** It writes a temporary file
  and then replaces the old one, instead of truncating it first.

- **An invalid base URL no longer raises from `discover_context_window()`**, which is
  documented never to raise.

- **`/config edit` and `core config edit` work over SSH.** They fell back to notepad,
  which cannot open there. Over SSH the default is now the first of `edit`, `nano`,
  `nvim`, `vim` on the PATH, else `vi`. The editor is resolved on the PATH, so `.cmd`
  editors such as `code` start on Windows, and an editor that fails to start prints a
  hint to set `EDITOR` instead of a raw `FileNotFoundError`.

## [0.4.1] — 2026-12-11

### Changed

- **A multi-line paste in the `core` REPL is one message.** Input in a terminal now goes
  through `prompt_toolkit` (new dependency of the `cli` extra): a pasted block keeps its
  newlines instead of sending each line as its own prompt, Alt+Enter inserts a newline,
  and Up recalls earlier input. Piped stdin still reads one message per line.

- **A `bash` timeout keeps the output printed so far.** The error now ends with
  `Output before the timeout:` and what the command printed, so the model can see where
  it stuck instead of only that it did.

- **`/clear` starts a new conversation in the `core` REPL**, like `/new`.

- **A mistyped REPL command is not sent to the model.** A lone `/word` that names no
  command (and no existing path) prints the available commands. Input with a space or a
  second `/`, such as `/etc/hosts`, is still a prompt.

- **REPL command output has colour structure.** Command and tool names stand out, labels
  and values use the status line's colours, hints are grey, and errors such as
  `Not a directory` are yellow, instead of the whole block in one magenta.

### Fixed

- **A failed `/root` no longer reprints the status line**, as if the root had changed.

- **`core --tools ""` runs with no tools again.** An empty `--tools` was taken as
  "not given", so the profile's tools were used.

## [0.4.0] — 2026-12-10

### Breaking

- **The `core` CLI is behind the `cli` extra.** `typer` and `rich` are no longer installed
  with the library: install `coreloop[cli]` (or `uv tool install "coreloop[cli]"`) for
  `core`. Without it, `core` exits with that hint.

### Added

- **The REPL prompt shows context usage** as `[used/window] You:`: used is the last
  reply's prompt plus completion tokens, window is what the server serves the model with.
  `Agent.discover_context_window()` asks llama.cpp (`/props`) or Ollama (`/api/show`)
  and stores it in `served_context_window` (None for other servers); forks inherit it
  unless they change model or endpoint. `coreloop._api_client.discover_context_window()`
  is the standalone probe. The REPL header colours its keys and `repl(header=)` accepts a
  Rich `Text`.

### Changed

- **The bundled default profile enables `read`, `ls` and `grep`**, so a first `core` run
  is an agent rather than a plain chat. `--tools ""` runs with none. Only new
  `~/.coreloop.toml` files get it.
- The bundled `.coreloop.toml` keeps `default` and `openai` (now `gpt-5-mini`); the
  Groq, DeepSeek, Together and OpenRouter profiles are commented-out templates.
- **An unknown profile key logs a warning** (logger `coreloop.profiles`) instead of being
  ignored silently, so a typo such as `tool_timout` shows up.
- **`grep` prints match paths relative to the root** (`src/pkg/mod.py:13:...`, `/`
  separators) instead of repeating the absolute path on every line, and a single-file
  search also prints `path:line:text`. Code that parses `grep` output sees the new format.
- **Tool descriptions and the default system prompt are precise.** Descriptions state
  output formats and the configured limits; `default_system()` gives a short prompt with
  no tools, and adds the change-with-tools and read-`CLAUDE.md` rules only when a tool
  can change or read files. `bash` gives commands an empty stdin.
- Examples 1 to 9 are renamed with a zero-padded number (`example01_minimal.py`) so they
  sort in order.

### Fixed

- **Built-in tool failures set `is_error`.** `read`, `ls`, `edit`, `write`, `grep`, `bash`,
  `web_search` and `web_fetch` returned their own errors (`Error: old_text not found ...`)
  as plain text, so `ToolEnd.result.is_error` and `ToolResult.is_error` were `False` and
  hooks or event consumers had to match on the text. They now return `ToolError`
  (`coreloop.types`, a `str` subclass), so called directly they still return a `str`.

- **`bash` no longer hangs on children it leaves running.** The call returns when the
  shell exits, so `server &` no longer holds it until the child exits or `tool_timeout`.
  On Windows a timeout kills the whole process tree (`taskkill /T`); before, it killed
  only Git Bash's launcher and waited for the command to finish anyway.
- **A sync tool that times out no longer blocks exit.** Sync tools run in daemon threads;
  an abandoned `asyncio.to_thread` worker held up `asyncio.run` until it returned.
- **Code mode accepts tool calls and output over 64 KiB** (asyncio's default line limit),
  such as `write` with a large file.
- **A `HookError` in one parallel tool call cancels the others** instead of leaving them
  running, holding the serial lock or a subprocess.

### Documentation

- README is now a short landing page (why coreloop, CLI and library quick starts, feature
  map). The reference moved to `docs/cli.md` (the `core` CLI), `docs/library.md` (the
  Python API) and `docs/tools.md` (built-in tools, code mode, MCP servers).
- `llms.txt` follows the llms.txt format (summary, links to the docs) and its API summary
  is brought up to date (MCP, code mode, `ask()`, subagents, hook decisions).

## [0.3.0] — 2026-12-07

### Breaking

- **`core -p` exits with code 1 when the run ends without a final answer** (`max_turns`,
  another stop reason, or an empty reply after the follow-up prompts). It used to exit 0.
- **`[config.ui.ma]` is no longer read.** `core` takes `max_turns` only from
  `[config.ui.core]`; rename the section in `~/.coreloop.toml` if yours still uses `ui.ma`.
- **Tool arguments are checked against the tool's JSON Schema** (`type`, `enum`, array
  `items`) before the tool runs. A mismatch is an error result for the model, such as
  `argument 'x' must be integer, got string`, instead of reaching the tool with the wrong
  type. An integer sent as `3.0` is accepted and passed as `3`.
- **`Agent` and `AgentConfig` take every argument after `model` by keyword**, and their
  parameters are grouped: endpoint, prompt/tools/hooks, timeouts and retries, cache and trace.
  `Agent("m", url)` must become `Agent("m", base_url=url)`.

### Changed

- **The default system prompt tells the agent to read `CLAUDE.md` / `AGENTS.md`** when they
  exist in the project, so it picks up the repo's commands and conventions.
- **Setting `Agent.system` replaces the system message in stored history**, so a continued
  conversation sees the new prompt. `/root` uses it: it rebuilds the root-scoped tools in
  place, rejects a missing directory and regenerates the default system prompt.
- **`coreloop.__version__` comes from the package metadata** (`0+unknown` in an uninstalled
  source tree) instead of a second copy of the version.
- **Logger names are fixed**: `coreloop.agent`, `coreloop.api`, `coreloop.tools`,
  `coreloop.hooks`, `coreloop.mcp`. A `None` entry in a hooks list is dropped.
- **`core` has no turn limit by default.** `--max-turns` / `[config.ui.core] max_turns`
  defaulted to 20, which cut long explorations short; the default is now 0 (no limit).
- **`grep` results carry line numbers** (`path:line:text`), so the model can pass the line to
  `read`'s `offset`.
- **`core --help` groups options by purpose**: Run (`-p`, `-s`, `-n`), Model (profile, endpoint,
  `--think`, `--extra`), Tools, Timeouts and cache, Output. The README flag table follows the
  same groups and lists `--log-level` and `--version`.
- **REPL slash command output prints in its own style** (magenta) so it stands apart from the
  conversation.
- **The REPL reprints its status line** (`model=... tools=... root=...`) after `/new`,
  `/model <name>` and `/root <path>`.
- **Your input at the REPL prompt is bold green**, apart from agent replies (default colour),
  tool calls (yellow) and tool results (grey).
- GitHub workflows use Node 24 actions: `actions/checkout@v7`, `actions/setup-python@v7`,
  `actions/upload-artifact@v7`, `actions/download-artifact@v8` and `astral-sh/setup-uv@v7`;
  the publish workflow no longer needs `FORCE_JAVASCRIPT_ACTIONS_TO_NODE24`. The Gitea workflow
  uses `actions/checkout@v7` too.

### Added

- **MCP servers as tools** (`[mcp]` extra): `core` connects the servers in
  `[config.mcp.servers]` (stdio `command` or Streamable HTTP `url`) and adds their tools as
  `<server>__<tool>`; libraries use `coreloop.mcp.connect()`.
- **Plugin lifespans**: `coreloop.cli.lifespans` takes async context managers that `core`
  wraps around the run or REPL, for resources a plugin holds for the whole session.
- **CLI plugins**: `core --plugin mod` (repeatable) and the profile key `plugins` import
  modules whose `@tool` functions can then be named in `--tools`. A plugin is a dotted name
  (also found in the current directory) or a path to a `.py` file, and can add REPL slash
  commands through `coreloop.cli.commands` (entries override built-ins; None removes one).
  See `examples/example23_cli_plugin.py`.
- **`/help` REPL command**: lists every command with the first line of its docstring. A
  command that raises prints the error instead of ending the session.
- **Building blocks for your own CLI**: `coreloop.cli` exports `once`, `repl`,
  `builtin_commands`, `cli_errors` and `turn_limit`. `coreloop.toolset` (`build_tools`,
  `default_system`, `load_plugins`) turns tool names into tools for `Agent`, `core` and the
  new `Agent.from_profile(name, tools=, hooks=, **overrides)`, which builds the agent `core`
  builds. `resolve_profile`, `load_profile`, `get_config` and `DEFAULT_DANGEROUS_PATTERNS`
  are exported from `coreloop`.
- **`/tools` REPL command**: lists the enabled tools with their descriptions and the other
  names `--tools` accepts.
- **`[config.ui.core] tool_result_preview`** sets how many characters of each tool result the
  REPL shows (default 300). The key was in the bundled config but never read.
- **`write` tool**: writes a whole file atomically, creating it or replacing it. Small models
  often fail to reproduce `old_text` exactly; `edit` now points them to `write` when they try
  an empty `old_text` on an existing file.
- **Default system prompt for CLI runs with tools.** When neither `--system` nor the profile
  sets one, `core` sends a short prompt listing the enabled tools and rules for using them
  (`write` for short files, exact `old_text` for `edit`, `bash` to check work, changes only
  through tool calls). Before this, CLI runs sent no system message at all.
- **Follow-up prompts in one-shot runs (`-p`).** A run that ends on an empty reply (usually a
  malformed tool call the server dropped) or, with `write` or `edit` enabled, on a reply
  containing a code block gets up to two follow-up prompts asking for a valid tool call.
  Continued runs keep their system-prompt nonce instead of stacking a second one.

### Fixed

- **`core` no longer ends a run silently.** A run cut short by `--max-turns` (then 20 by default,
  easily reached when exploring a codebase) or ending on an empty reply now says so: on stderr
  with `-p`, in yellow in the REPL. Before, it printed nothing.
- **Tool calls are kept when a stream ends without a `finish_reason`.** They were dropped,
  so the run ended as if the model had answered with an empty reply.
- **Tool arguments that are not a JSON object** (`[]`, `null`, a string) are an error result
  for the model instead of an exception that ended the run.
- **An optional tool argument sent as `null` gets its default.** It was passed as `None`,
  so for example `read(path, limit=null)` failed.
- **`edit` keeps line endings.** On Windows it rewrote LF files as CRLF; CRLF files now stay
  CRLF and match an `old_text` written with `\n`. Files it creates get `new_text` unchanged.
- **`cache_dir` expands `~`**; `cache_dir="~/.cache/..."` created a folder named `~`.
- **`core` reports an `llm_timeout` expiry** as an error instead of crashing with a
  traceback, and names the right setting for each timeout (`--llm-timeout` for the whole
  reply, `--http-request-timeout` for a stalled read).
- **Docs**: `write` and `python` are listed with the built-in tools; the config file is
  `.coreloop.toml`; llms.txt matches the current hook signatures, `cache_dir` default and
  `make_tools` arguments. The bundled config gives the Together, Groq, OpenRouter and DeepSeek
  profiles a model (they inherited `qwen3.5:9b`) and lists `[config.tool.python]`.
- **The `bash` tool runs Git Bash on Windows, never WSL.** `bash` on `PATH` is often
  `System32\bash.exe` or the WindowsApps alias, which start WSL instead of Git Bash; those are
  skipped in favour of Git for Windows.
- **Ctrl-C exits `core` cleanly.** At the REPL prompt it quits like `/quit`; during a run it
  exits with code 130. It used to print `Aborted.` and exit with code 1.
- **`/model` and `/root` without an argument** show the current value instead of being sent
  to the model as chat.
- **The REPL shows tool names on tool results** again (`[read] ...`); Rich took `[read]` as
  markup and dropped it.
- **Agent replies in the REPL keep square brackets** (`- [x] done`); Rich took them as markup
  and dropped them or applied them as styles.
- **Tool descriptions sent to the model are clean.** A tool's description is now the dedented,
  unwrapped text before its numpy-style sections; it used to be the whole docstring, with
  `Parameters` and `----------` blocks and their indentation. Text from the `Parameters`
  section goes into each JSON Schema property's `description` instead (`parse_docstring`).
  The `bash` description no longer mentions internals such as the agent-level `tool_timeout`.
- **`edit` and `write` agree on when to use `write`.** `write` is for creating a file or
  replacing a short file's whole content; `edit` is for small changes to long files and points
  to `write` for new files. Before, `edit` told the model to create files with an empty
  `old_text`, contradicting the default system prompt. Empty `old_text` still creates a file.

## [0.2.0] — 2026-11-30

### Breaking

- `Message.role` is now `Literal["system", "user", "assistant", "tool"]`; other values fail
  validation.
- The built-in `edit` and `bash` tools are `parallel_safe=False`: several calls in one turn now
  run one at a time instead of concurrently.
- `MaxTurnsHook` stops with reason `"max_turns"` (`agent.stop_reason`), not a bare `stop()`.
- `on_before_tool` and `on_after_tool` take a trailing `call: ToolCall` argument
  (`on_before_tool(agent, name, args, call)`, `on_after_tool(agent, name, args, result, call)`),
  so parallel calls can be correlated by `call.id`. Add the parameter to existing hooks.
- A hook that raises in `on_before_tool` now denies the tool call instead of letting it run.
- `Agent` and `AgentConfig` no longer cache LLM responses by default (`cache_dir=None`);
  pass `cache_dir` to enable. `complete()` still caches by default.

### Added

- **Hook composition**: `Agent(hooks=[a, b, ...])` runs hooks in order via `HookChain`.
- **Tool decisions**: `on_before_tool` may return `Deny(reason)` or `Rewrite(args)` besides
  an injected str.
- **Fail-closed hooks**: `HookError` always propagates out of `run()`; a hook class with
  `critical = True` has its exceptions re-raised as `HookError`.
- **Step API**: `Agent.start()`, `step()` (returns a `Turn`), `call_llm()`, `exec_tools()`
  and `append()` let code drive the loop turn by turn. `run()` is built on them.
- **`prepare_messages` hook**: replaces what is sent to the LLM without changing stored
  history, for truncation, summaries and retrieval.
- **`Message.meta`**: free-form dict for application data; never sent to the API.
- **Event stream**: `Agent.events()` yields typed events (`RunStart`, `TurnStart`, `LLMDelta`,
  `LLMEnd`, `ToolStart`, `ToolEnd`, `TurnEnd`, `RunEnd`) tagged with `run_id` and turn index.
  `run()` is built on it and yields the same messages as before. `LLMEnd` carries the message
  after `on_after_llm`, the same message stored in history.
- **End reason and usage**: `RunEnd` and `agent.last_run` report why a run ended and its summed
  token usage; `stop(reason)` sets a custom reason; `agent.stop_reason`, `agent.run_id`.
- **Tracing**: `Agent(trace="run.jsonl")` (or any callable) receives every event; CLI `--trace PATH`;
  `AgentConfig.trace` and profile key `trace`; `read_trace()` loads a trace.
- **Run context**: a tool parameter annotated `RunContext` receives the agent, the `ToolCall`,
  `run_id`, `turn` and the run's live usage; it is left out of the tool schema.
- **Sync tools**: plain `def` tools run in a worker thread.
- **`parallel_safe`**: `@tool(parallel_safe=False)` serialises a tool's calls within an agent.
- **`ToolResult`**: tools (and `on_before_tool`/`on_after_tool` hooks) may return
  `ToolResult(content, data, is_error)`; tool messages carry `is_error` and `data`, which are
  never sent to the API. Validation errors, timeouts and exceptions set `is_error`.
- **Mutable tool set**: `agent.tools` is a public dict; `agent.add_tools()`; `agent.turn`,
  `agent.run_usage`.
- **Images**: `Message.attachments` with `ImagePart.from_path()` / `from_url()`, sent as content parts.
- **Subagents**: `agent.fork(**overrides)` (same settings, empty history, linked child) and
  `agent.as_tool(name, description, schema=, max_depth=3)` (a fresh fork per call). Children
  roll their usage into the caller's run, receive the caller's `stop()`/`abort()`, and log
  `RunStart.depth`, `parent_run_id` and `parent_call_id` (into the caller's trace when they
  have none of their own).
- **Code mode**: the built-in `"python"` tool / `make_code_tool()` runs a model-written script in a
  subprocess where the agent's other tools are functions; each call goes back through the
  agent's tool pipeline (hooks apply) and is traced. Not a sandbox. CLI `--tools python`.
- **`agent.ask(prompt, schema=None)`**: run the loop and return the final text, or a validated
  schema instance via one extra constrained call.
- `run()`, `events()` and `start()` accept a prompt string.
- **Retries**: requests that fail before streaming (HTTP 429/500/502/503/504, connection errors)
  are re-sent with Retry-After or exponential backoff; `Agent(max_retries=2)`,
  `AgentConfig.max_retries`, `complete(retries=2)`.
- **History persistence**: `save_messages()` / `load_messages()` (JSONL).
- `make_web_tools(max_chars=)` caps `web_fetch` output (CLI: `[config.tool.web_fetch] max_chars`).
- Examples 15-22: step loop and approval gate, events and tracing, tool context and results,
  images, memory with `prepare_messages` and saved history, code mode, code mode driving
  subagents, and tool policy (`Rewrite`, `Deny`, cached results, a `critical` audit hook).
  Example 12 (subagents) is rewritten around `fork()` and `as_tool()`.
- **herdr support** — when the interactive REPL runs inside a [herdr](https://herdr.dev) pane
  (`HERDR_ENV=1`), it reports its state through `$HERDR_BIN_PATH`: `idle` at the prompt,
  `working` during a turn, and releases the pane on exit (including Ctrl+C mid-turn). Reports
  are fire-and-forget and failures are ignored. Outside herdr nothing happens. One-shot `-p`
  mode does not report, and no resume command is sent yet.

### Fixed

- `abort()` no longer leaks its cancellation into the caller when the loop ends before the
  cancel is delivered (for example, abort from a hook with no await after it), on Python 3.12
  as well as 3.13+.
- herdr reports no longer share a `--seq` when sent within one clock tick (Windows before
  Python 3.13), which made herdr drop the later report.

### Changed

- CI runs the test suite on Python 3.12, 3.13 and 3.14.
- Package metadata: new description and keywords, a Changelog URL, and no deprecated license
  classifier (`license = "MIT"` covers it, PEP 639).
- A final assistant message with only reasoning (no content, no tool calls) takes the reasoning
  as `content`, tagged `meta["content_from_reasoning"]`. qwen3.5 on Ollama sometimes streams its
  whole answer as reasoning, which left `run()` with no answer.
- Examples 1-3, 5 and 8-10 use prompt strings and `ask()` instead of filtering `run()` output;
  example 2 shows continuing a conversation by passing `agent.messages` back. Example 13 caps
  `web_fetch` at 8 000 chars so pages fit a small model's context.
- `tests/test_ollama_integration.py` reads its endpoint from `CORELOOP_TEST_OLLAMA_URL`.
- pytest sets `asyncio_default_fixture_loop_scope`, silencing pytest-asyncio's deprecation
  warning.

## [0.1.6] — 2026-10-12

### Changed

- Refreshed the lock file: `pydantic` 2.14.1, `pydantic-core` 2.50.1, `html-to-markdown`
  3.17.2, `typer` 0.27.3, `ruff` 0.17.0, plus patch bumps to `anyio`, `coverage`, `idna`,
  `iniconfig` and `python-dotenv`. Tests, `ruff check` and `ty check` pass unchanged.
- Reformatted `src` and `tests` with ruff 0.17's formatter (no behaviour change).

### Fixed

- CLI help text referred to the old tool name `ma`; it now says `coreloop`.

## [0.1.5] — 2026-08-28

### Fixed

- **`to_strict_schema()` deleted fields named `title` or `default`** — the rewrite
  recursed over every dict value, so those names were stripped as keywords wherever they
  appeared, including inside `properties`. The field vanished from `properties` but stayed
  in `required`, producing a schema no output could satisfy. Recursion now descends into
  the *values* of name-keyed maps (`properties`, `$defs`, `definitions`,
  `patternProperties`), so a user's field names are never treated as keywords.
- **`read` and `edit` no longer block the event loop** — their `open()` calls now run via
  `asyncio.to_thread`.

### Changed

- Cleared all `ruff check` findings across `src` and `tests`: import sorting,
  `typing.AsyncIterator` → `collections.abc`, `asyncio.TimeoutError` → `TimeoutError`, and
  `"k" in d and d["k"]` → `d.get("k")`. The catch-alls in `exec_tool`, `_safe_hook`, the
  web tools, and `_resolve_safe` are deliberate isolation boundaries and are suppressed
  with a stated reason rather than rewritten.

## [0.1.4] — 2026-08-27

### Added

- **Structured output** — `complete()`: a one-shot, tool-free call that constrains the
  model with `response_format: {"type": "json_schema"}` and returns a validated Pydantic
  instance. Accepts `str | list[Message]`, so "run the loop, then extract" composes from
  `agent.messages` with no new `Agent` API.
- `to_strict_schema()` — rewrites a Pydantic JSON Schema into the strict-legal shape
  (`additionalProperties: false`, every property required, `title`/`default` stripped).
- `stream_chat(..., schema=...)` — merges the backend's `response_format` fields into the
  request body after `build_body`, so the response cache key covers the schema.
- **`on_stream_chunk` hook** — fires for each partial `Message` as it arrives from the
  LLM stream. For progress display, per-token logging, or an early `agent.stop()`.
- **`system_nonce`** on `Agent` / `AgentConfig` — prepends a per-run nonce to the system
  prompt, defeating Ollama's cross-request prompt-cache slot reuse. Constant within a run,
  so intra-conversation caching is kept.

### Changed

- **`Backend` gains `response_format(schema)`** — breaking for external backend
  implementations. `OpenAIBackend` implements it; providers without `response_format`
  return `{}`.
- **`edit` drops `line_hint`** — an ambiguous `old_text` now asks for a longer, unique
  excerpt instead of a line number. Breaking for callers that passed `line_hint`.
- Profiles accept `tools` as a comma-separated string, not just a list.
- Tool-call logging moved from `info` to `debug`.
- `__version__` now tracks `pyproject.toml` (was stuck at `"0.1.0"`).

### Fixed

- `web_fetch` no longer raises when the HTML-to-markdown conversion yields empty content.
- **`tests/test_ollama_integration.py` was uncollectable** — the Ollama availability check
  used Python 2 `except A, B:` syntax, a `SyntaxError` that broke the whole module on
  import. The integration suite never ran on 0.1.3.
- **Multi-turn integration test replayed streaming deltas** — `test_multi_turn_conversation`
  rebuilt turn 2 from the raw `run()` output, which includes `partial=True` chunks. A
  reasoning-only delta has `content=None` and no `tool_calls`, which Ollama rejects with
  `invalid message content type: <nil>`. It now builds the next turn from `agent.messages`.
- Test-suite runtime cut — `sleep 5` shortened to `sleep 2` in the bash timeout tests, and
  the `rg` timeout test no longer sleeps 10s draining an already-killed process.

## [0.1.3] — 2026-06-03

### Changed

- **Web tools rewritten inline** — removed the `pvl-webtools[markdown]` dependency (which pulled in `onnxruntime` via `markitdown`). `web_search` now calls the SearXNG JSON API directly via `httpx`; `web_fetch` converts HTML to markdown using the Rust-backed `html-to-markdown` library. The `extract_mode: article` option is dropped; `markdown` (default) and `raw` remain.
- **Widened Python compatibility** — minimum version lowered from 3.14 to 3.12, adding support for 3.12 and 3.13.
- **Hardened path checks** — tightened the path-traversal validation in file tools.

### Added

- `llms.txt` — machine-readable project summary for LLM-assisted tooling.
