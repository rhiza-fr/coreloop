# The `core` CLI

`core` is a terminal agent: an interactive REPL, or a one-shot runner with `-p`. It works
with any OpenAI-compatible endpoint (Ollama by default) and keeps its own footprint small:
with no tools it sends no system prompt at all, and with tools its default coding prompt
is about 300 tokens. For the Python API underneath it, see [library.md](library.md).

## Install

```bash
uv tool install "coreloop[all]"  # or: pip install "coreloop[all]"; cli, web and mcp together
pip install "coreloop[cli]"     # the CLI alone
pip install "coreloop[web]"     # adds web_search and web_fetch
pip install "coreloop[mcp]"     # adds MCP servers as tools
```

## First run

On first run `core` copies the bundled `.coreloop.toml` to `~/.coreloop/config.toml` and says so. Edit that
file to set your default model, tools and provider credentials. The default profile
talks to Ollama at `http://localhost:11434/v1` with `qwen3.5:9b`, the read-only file
tools `read`, `ls` and `grep`, scoped to the current directory, and the `skill` tool. `--tools ""` runs with no
tools (and no system prompt); `--tools read,ls,grep,edit,bash` adds more. With
`$CORELOOP_CONFIG` set, `core` uses that file and does not create `~/.coreloop/config.toml`. A
`~/.coreloop.toml` from coreloop 0.5 or earlier is still read while the new file does not exist.
When the profile's server cannot be reached, `core` names
the URL and suggests starting it, `/profile NAME` or `core --profile NAME`, or `core config add`.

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

`{{VAR_NAME}}` in a profile key's string value (`api_key`, `base_url`, ...), a `[config]` setting or an MCP server table is interpolated from the environment; strings inside other tables and lists, such as `llm_extra_body`, are not. A `.env` file in the current directory or a parent is loaded first; variables already set win, and since it may come with a cloned repo it cannot set `CORELOOP_*`, `HERDR_*`, `PYTHON*`, `EDITOR`, `VISUAL`, proxy or CA-bundle variables, or ones that make a shell, git or the loader run code (`BASH*`, `GIT_*`, `LD_*`, `PATH`, `HOME`, ...). `plugins` lists
modules to import before tools are built, so their `@tool` functions can be named in
`tools`. A key that is neither a profile key nor `config` or `plugins` logs a warning and is
ignored. The shipped `src/coreloop/.coreloop.toml` has `default` (Ollama) and `openai`
profiles, and commented-out ones for OpenRouter, Groq, DeepSeek and Together.

The shipped file documents the profile keys and the `[config]` tree (tool limits, MCP
servers, REPL settings). Keys under `[profiles.<name>.config]` override `[config]` for
that profile only.

## Options

| Flag | Default | Description |
|------|---------|-------------|
| **Run** | | |
| `-p, --prompt` | — | Run once and print final response (`-`: read the prompt from stdin) |
| `-s, --system` | — | System prompt |
| `-n, --max-turns` | `[config.ui.core] max_turns` (0, no limit) | Maximum loop iterations |
| **Model** | | |
| `--profile` | `default_profile`, else `default` | Named profile from `~/.coreloop/config.toml` |
| `-m, --model` | profile value | Model name — overrides profile (`CORELOOP_MODEL`) |
| `--base-url` | profile value | API base URL — overrides profile (`CORELOOP_BASE_URL`) |
| `--api-key` | profile value | API key — overrides profile (`CORELOOP_API_KEY`) |
| `--think/--no-think` | profile value | Set `reasoning_effort` to `medium` / `none`; replaces the profile's `llm_extra_body` |
| `-e, --extra` | profile value | Extra JSON merged into the API request body; replaces the profile's `llm_extra_body` |
| **Tools** | | |
| `--tools` | profile value | Comma-separated: `read,ls,edit,write,grep,bash,python,web_search,web_fetch,ask_user,skill,subagent`, a `[config.agents]` subagent, or a registered `@tool`; `""` for none |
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
| `--inline` | off | REPL in the terminal's scrollback, even if `[config.ui.core] fullscreen = true` |
| `--resume SESSION` | — | Continue a saved session: a number (1 = newest, as `/resume` lists), name, or path |
| `--session-id NAME` | — | Continue the session with this name, or start it |
| `--json` | off | With `-p`: print every message as JSONL |
| `--trace PATH` | — | Append run events (turns, tool calls, end reason, usage) as JSONL |
| `-l, --log-level` | — | Logging level: `DEBUG`, `INFO`, `WARNING`, `ERROR` |
| `-V, --version` | — | Show version and exit |

## The REPL

In a terminal, `core` keeps an input editor at the bottom of the screen, between two
rules, with a footer status bar under it: profile, model, endpoint host, thinking
effort, context use (`ctx 12% of 64k`, from the window the server reports or the profile's `context_window`; from 80% it
turns amber and adds `/compact`), the session's prompt and completion tokens, the
session's name (`not saved` when autosave is off and the session has no name), and the
file-tool root. Narrow terminals drop the least useful parts first. The conversation prints above the editor into the
terminal's own scrollback, so it can be scrolled and copied as usual; with
`[config.ui.core] fullscreen = true` it stays in a pane instead, scrolled with PgUp/PgDn
and the mouse wheel (`--inline` overrides the setting for one run). Drag over the pane
to select text: releasing copies it as plain text (OSC 52, and `clip`/`pbcopy`/`wl-copy`). With piped stdin,
`core` reads one message per line and prints plain text; `!cmd` and `@path` are then sent as typed,
and `/copy`, `/retry`, `/compact`, `/recap` and `/hotkeys` are not available.

Replies stream in as they are written and are rendered as Markdown when complete. Tool
calls show as `● read(path=...)` with the first lines of their result; Ctrl+O expands
or collapses tool output. Two or more `read`, `grep` and `ls` calls in a row fold into one
line, `● explored  read ×4 · grep ×2` with the files and patterns they looked at; Ctrl+O
shows each call. A model's thinking shows as a one-line note
(`∴ thought for 12s`); Ctrl+T shows it in full. Inline, output already printed stays in
the scrollback, so Ctrl+O and Ctrl+T print the latest message's cut tool output and
thinking again in full. Each run ends with a grey line of time,
turns, tokens, tokens per second and how much the run added to the context (`+3.2k ctx`).
A tool result that takes a tenth of the context window or more gets an amber line under
it (`large result: 36,000 chars`). `/context` shows where the
context goes.

The conversation is saved after each run to `~/.coreloop/sessions/<date>-<time>.jsonl`,
and on exit `core` prints how to continue it (`core --resume 20261214-153012`). A resumed
session is saved back to its own file. `/rename bug1` names the session, so that
`core --resume bug1` finds it; `core --session-id bug1` starts with that name, or continues
the session if it exists. With `[config.ui.core] autosave = false` only sessions you resumed
or named are saved.

The agent runs while the editor stays live: a message sent while it works is queued
and sent when it finishes, and Esc interrupts it (keeping what had streamed).

After a run that used tools, once you have been idle for 3 seconds, the model writes a short
recap above the editor: the goal, what is done, the question it is waiting on and the files
edited. The next message it suggests is the grey text in the editor: Tab puts it there for you
to edit or send. When you have not given a task yet, there is no recap. Typing cancels a recap
that is being written, and Esc hides it. Resuming a session
(`/resume` or `core --resume`) shows a recap of it too. It is never
part of the conversation the model sees. This happens only with an endpoint on your machine or
network; elsewhere, ask with `/recap`. `[config.ui.core] auto_recap = false` turns it off.

When `core` needs your answer (a `/self` change, a project skill that adds tools), a
question card appears above the editor with its choices, such as `y yes` and `n no`.
With the `ask_user` tool enabled (`--tools read,ask_user`, or a profile's `tools`), the
model asks its questions the same way: its options get the keys `1` to `9`, Tab types your
own answer, and a question without options takes the typed answer at once. The question
and your answer stay in the transcript.
Only those keys answer it; Enter does not, so a key pressed just as the card appears
changes nothing. Where a card offers `tab reply`, Tab lets you type an answer instead and
Enter sends it; Esc goes back to the choices. Esc on the choices, or Ctrl+C, cancels.

| Key | Action |
|-----|--------|
| Enter | send (queued while the agent works) |
| Alt+Enter, Ctrl+J, `\` then Enter | new line; a paste keeps its newlines as one message |
| Tab | complete a `/command`, its argument, or an `@file`; on an empty line, take the suggested message |
| Up / Down | earlier input (prefix search); history is kept in `~/.coreloop/history` |
| Esc | interrupt the agent, or hide the recap |
| Ctrl+C | interrupt, else clear the input; twice on empty input quits |
| Ctrl+D | quit (on empty input) |
| Shift+Tab | cycle thinking effort: none, low, medium, high |
| Ctrl+O / Ctrl+T | expand tool output / show thinking |
| Ctrl+L | redraw the screen |

Typing `/` opens a menu of commands, each with its argument hint and description;
commands that change something show the current value first (the model, the root, the
thinking effort, context use). Arguments complete too: `/model ` lists the models the
endpoint serves (`GET /models`), `/profile ` the profiles, `/root ` directories,
`/think ` the efforts, `/tools ` `add` and `remove` and then the tool names.

- `!cmd` runs a shell command in the root (Git Bash on Windows) and shows its output,
  which goes to the model with your next message (its first 20,000 characters); `!!cmd` only
  shows it. A command is stopped after 120 s.
- `@path` attaches a file under the root to the message (`@` completes file names,
  using `rg --files` so `.gitignore` applies); a name with spaces is quoted,
  `@"my notes.txt"`. Each attached file is listed with its rough token cost, and files
  over 200 KB say they were cut. A mention that looks like a file (a `/` or an extension)
  but cannot be attached says why: no such file, a directory, or outside the root. Other
  `@words` are left alone.

### Commands

| Command | Action |
|---------|--------|
| `/help` | list commands |
| `/model [name]` | show the model and the endpoint's models, or switch |
| `/profile [name]` | list profiles, or switch to one: model, endpoint, key, timeouts, extra body, system prompt, tools and plugins; history and root are kept, so are MCP tools, tools of plugins loaded in the session and a `/think` effort the profile does not set. Built-in tools become the new profile's list, so ones from `/tools add`, skills or `/self` go |
| `/think [effort]` | show or set `reasoning_effort` (`none`, `low`, `medium`, `high`) |
| `/tools [add, remove names]` | list the enabled tools, each with where it comes from, and the others you can enable; `/tools add bash,edit` and `/tools remove grep` change them for the rest of the session |
| `/agents` | list the enabled subagents and the `[config.agents]` ones, with their settings and the file that defines them |
| `/skills` | list the skills with their files, sources and the tools they add, and the ones not loaded (hidden by one of the same name, or named like a command) |
| `/root [path]` | show or change the file-tool root |
| `/new` (`/clear`) | start a new conversation (the old one is autosaved), without the tools skills added |
| `/resume [n, name or path]` | list saved sessions, or continue one (the current one is saved first) |
| `/rename [name]` | show the session's file, or name the session |
| `/retry` | send the last message again, also one that failed (a new message replaces it instead) |
| `/compact [focus]` | replace the history with a summary the model writes, to free context (`Agent.compact()`: fixed headings, loaded skills and pinned context kept, the transcript ladder when the history does not fit); the session also compacts on its own near the window, see [compaction](library.md#compaction) |
| `/recap` | say where the conversation stands: goal, what is done, decisions, the open question, files edited, a next step; the history is unchanged |
| `/usage` | context use and the last run's tokens |
| `/context` | what fills the context: system prompt, tool schemas, your messages, replies and tool results, and the three largest messages (estimated from their sizes) |
| `/system` | show the system prompt |
| `/copy` | copy the last reply to the clipboard (OSC 52, and `clip`/`pbcopy`/`wl-copy`) |
| `/config [edit, use <p>, show <p>]` | the config file and profiles; `edit` opens `$EDITOR` |
| `/hotkeys` | the keyboard shortcuts |
| `/self [request]` | have the model change coreloop's own config, plugins and skills (see [Skills](#skills)) |
| `/quit` (`/exit`, `/q`) | end the session |

A lone `/word` that names no command (and no existing path) prints the available
commands instead of being sent to the model; `/etc/hosts` or `/bogus please` still go to
the model. For a hosted API that does not report its context window, set the profile key
`context_window`. For local servers the window is set on the server: llama.cpp `-c`, Ollama a Modelfile
`PARAMETER num_ctx` or `OLLAMA_CONTEXT_LENGTH` (its OpenAI endpoint ignores `num_ctx`).

## Skills

A skill is instructions for a kind of task: a Markdown file, `<name>/SKILL.md` or
`<name>.md`, in `~/.coreloop/skills/` or a project's `.coreloop/skills/` (under `--root`, else the
current directory; it wins on a name clash). You run one with `/name`; the model loads one with its `skill` tool. Both
of you see the same skills: the header lists them (`skills=`), the `skill` tool's
description lists each name and description, and `/skills` shows each file, where it comes
from, the tools it adds, and any skill not loaded (hidden by one of the same name in a
later folder, or named like a REPL command).
Frontmatter is optional:

```markdown
---
name: review
description: Review the uncommitted changes
tools: read, grep, bash
---
Review the uncommitted changes in {coreloop:root}. Run `git diff` first. Report only
real problems, most severe first, with file and line.
```

`/review focus on error handling` adds the listed `tools` to the session if they are
missing, then sends the body followed by the request. `{coreloop:root}`,
`{coreloop:model}`, `{coreloop:profile}`, `{coreloop:home}`, `{coreloop:config_path}`,
`{coreloop:version}`, `{coreloop:package_dir}` and `{coreloop:tools}` are filled in. A skill cannot take the name of a REPL command (`/model`, `/help`, ...).
A project's skill comes with the repository, so you may not have written it: when you run
one that would add tools, `core` asks you first. When the model loads any skill that
would add tools, `core` always asks. Each tool a
skill adds is shown as `+ grep (from /review)` or `+ grep (from skill review)` and stays
until `/new`, which removes it; `/tools add grep` keeps it for the rest of the session.

A skill can also be a [template](tools.md#templates): after its first part, `## assistant`
sections hold call lines that `core` runs when you type the command, so the model starts
with their results instead of spending turns fetching them:

```markdown
---
description: Review the uncommitted changes
tools: read, bash
---
Review the uncommitted changes for {{args}}. Report only real problems, with file and line.

## assistant

- bash: git diff --stat && git diff -U1
- read: { path = "AGENTS.md", optional = true }

## user

The diff is above. Give your findings.
```

`/review error handling` sends the first part as the skill, then the prepared calls and
their results, then the next `## user` section, all in one request. `{{args}}` is the text
after the command; a skill that does not use it gets the
request appended, as other skills do. `{{coreloop:name}}` and `{{env:VAR}}` work too. In a
`bash` command every value is shell-quoted, so write placeholders outside quotes. A
call to a tool the session lacks, or to one that runs a subagent, stops the command; a project's template skill asks before
its calls run. When the model loads such a skill with its `skill` tool, it gets the text,
call lines included, and nothing runs.

`skill` is a tool like any other: the model has it when it is in the profile's `tools`
(or `--tools`). The bundled default profile has it; add `"skill"` to your own profiles.
Without it `/skills` says the model cannot load skills. Outside the REPL (`core -p`, the
library, a subagent) loading a skill returns its text but adds no tools: it names the
ones the session lacks.

The bundled `/self` skill teaches the model how coreloop is configured and extended. It
gives the model the file tools (`read`, `ls`, `grep`, `edit`, `write`) and lets them
reach coreloop's own files by absolute path: the config file, `~/.coreloop/plugins/` and
`~/.coreloop/skills/` to change, and coreloop's installed source to read only. Every edit
or write there shows the diff or content and needs a `y` from you, even where your
permission rules allow edits. An edit that leaves the config invalid TOML, or adds a literal API
key, is undone (use a `{{VAR}}` reference); `read` shows literal keys as `***`. A plugin
it writes is imported at once (its commands work straight away, its tools are enabled
for the session) and added to `[profiles.default] plugins`; a skill it writes is a
command at once. `coreloop_config` shows the config with secrets hidden and picks the
default profile. `/root`, `/profile` and `/new` keep this access for the rest of the session;
`/new` removes `coreloop_config` and the file tools `/self` added.

```text
/self add a /time command that prints the local date and time
/self make a profile "groq" for llama-3.3-70b-versatile using GROQ_API_KEY
/self write a skill /commit that drafts a commit message from git diff --cached
```

`CORELOOP_HOME` moves `~/.coreloop` (config, history, sessions, plugins, skills).

## `core config`

`core config` edits `~/.coreloop/config.toml` (or `$CORELOOP_CONFIG`) in place, keeping its
comments and layout:

```bash
core config                                   # file, default profile, each profile's model and endpoint
core config show work                         # a profile's own keys (secrets hidden); --merged for the effective ones
core config set work model qwen3:14b          # values are TOML: 120, true, ["read","ls"], or a plain string
core config set work config.tool.read.max_lines 200
core config unset work llm_timeout
core config add groq --base-url https://api.groq.com/openai/v1 --api-key-env GROQ_API_KEY --model llama-3.3-70b-versatile
core config add local                         # in a terminal: asks for the URL and key variable, Tab-completes the model
core config use work                          # core without --profile now uses work
core config models work                       # the models work's endpoint serves
core config remove work                       # asks first; --yes skips the question
core config path                              # where the file is
core config edit                              # open in $VISUAL / $EDITOR
```

`core config use NAME` writes a top-level `default_profile = "NAME"`; `--profile`
overrides it. Before `~/.coreloop/config.toml` exists, the first edit creates it from the
bundled config, so the default profile and settings are kept.

`core config edit` and `/config edit` open `$VISUAL` or `$EDITOR`. Without either,
they use notepad on a local Windows desktop; over SSH (or off Windows) they use the
first of `edit`, `nano`, `nvim`, `vim` on the PATH (only `nano` off Windows), else `vi`.

## `core update`

`core update` checks PyPI for a newer release and upgrades the way coreloop was
installed: `uv tool upgrade coreloop`, `pipx upgrade coreloop`, or `pip install --upgrade
"coreloop[cli]"` (plus `web` and `mcp` when installed) in the running environment, so new
dependencies of the extras come too. It asks first (`--yes` skips the question);
`--check` only reports. An editable install from a checkout is left alone, with a note
to update the checkout.

## Tools

The bundled default profile enables `read`, `ls`, `grep` and `skill`; `--tools ""` runs with none.
Choose tools with `--tools` or a profile's `tools` key, and in the REPL with `/tools add` and
`/tools remove`:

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

Subagents declared in `[config.agents.<name>]` and named in `tools`, and children of the
`subagent` tool (see [tools.md](tools.md#subagents)), each get a row above the editor while
they run: `◌ worker ·   7 calls ·  42s · bash(...)`, their name, calls so far, time and
latest call. A finished one shows `● worker · done` with its time stopped until the results
of parallel calls come back. Its reply then shows as the result of the call that started it, with a
`↳ 9 calls · 61s · 12k tok` line; Ctrl+O shows its calls there (full screen). Set
`[config.ui.core] subagents = "calls"` to print every call instead: a `▸ name task` line,
then each call indented, with the name again when parallel subagents take turns. A
permission card for a subagent's call names it: `Allow read src/x.py (for explore)?`; once
answered, the question and the answer stay in the transcript.

Tools run without asking unless `[config.permissions]` says otherwise:

```toml
[config.permissions]
ask = ["edit", "write", "bash"]       # show the change and ask first
allow = ["edit:docs/*"]               # a path glob is more specific than a bare tool name
deny = ["*:~/.ssh/*"]                 # never, whatever else matches
default = "allow"                     # calls no rule matches
# protect = []                        # drop the built-in denies (~/.ssh, ~/.claude, sessions)
#                                     # "!read:~/x/*" is an exception to them
```

A `bash` command that names a path outside the root (`~/x`, `/d/other`, `../x`) asks
first, unless an `allow` rule with a path such as `"bash:D:/tmp/*"` covers it.

The REPL shows what the call would do (the diff of an edit, the content of a write, the
command) and asks in a card: `y` runs it, `a` runs it and allows that tool on that path
for the rest of the session (a call without a path, such as most `bash` commands: that tool,
though a more specific `ask` rule, a `deny` rule or a path outside the root still applies), `n` declines, and Tab lets you tell the model what to do
instead. With `-p` nobody can answer, so a call that would ask is declined. The rules
(see [Permissions](library.md#permissions)) choose what to ask about; they do not make
`bash` or `python` a sandbox.

## Output, traces and logs

- `-p` prints only the final answer, so `core` composes in shell pipelines.
- `-p ... --json` prints every complete message as one JSON line (prompt, assistant turns,
  tool calls, tool results), for other programs to read.
- `--trace run.jsonl` appends run events (turns, tool calls, end reason, token usage) as
  JSONL; the format is described in [library.md](library.md#events-and-tracing). It works with `-p` and in the
  REPL, and is a log for inspection, not a conversation: `--resume` cannot read it.
- A saved session holds only the messages, in the format `--json` prints, so `--resume` can
  continue it. The REPL saves one after each run; `-p` only with `--session-id` or `--resume`.

## Driving core from a script or another LLM

Each `core -p` call is one turn. Name a session to continue it in the next call:

```bash
core -p "Find the bug in parser.py" --session-id bug1 --tools read,grep --root .
core -p "Now write a test for it"   --resume bug1 --tools read,grep,write --root .
git diff | core -p - --resume bug1       # the prompt from stdin: long or multi-line text
```

- stdout is only the final answer. `New session: ...` or `Resumed ...`, warnings and errors go
  to stderr. Add `--json` to get the turn's messages, tool results included, as JSON lines.
- The exit code is 1 when there is no final answer. The turn is saved anyway: after
  `--max-turns`, `core -p "continue" --resume bug1` goes on.
- `--session-id NAME` continues the session if it exists, so it can be the same on every
  call; `--resume NAME` fails if it does not.
- Only the conversation is saved. Pass `--profile`, `--tools` and `--root` on each call.
- `-p` never asks before it runs a tool: limit it with `--tools`, and note that `--root` does
  not confine `bash` and `python`.
- Do not run two turns of the same session at once: the last to finish overwrites the other.
- `-l DEBUG` shows HTTP requests, retries and tool execution.

## Turn limits and small models

A run that stops at `--max-turns` before a final answer, or ends on an empty reply, is
reported (on stderr with `-p`, which then exits 1). There is no turn limit by default; set one
with `-n` or `[config.ui.core] max_turns` to stop a small model that loops on tool calls. A `-p` run
that ends on an empty reply (or, with `write` or `edit` enabled, on a reply holding a code block)
gets up to two follow-up prompts asking for a tool call. `[config.ui.core] tool_result_preview`
sets how many characters of each tool result the REPL shows collapsed (default 300, at most three lines). With Ollama, also check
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


def tokens(agent: Agent, arg: str) -> str:  # return text to print, or None
    """Show token usage of the last run."""  # first line shown by /help and the / menu
    return f"prompt tokens: {agent.run_usage.prompt_tokens}"


commands["/tokens"] = tokens
```

A plugin that needs a resource for the whole session (a server connection, a database)
appends a lifespan: an async context manager `core` enters before the run or REPL starts
and exits when it ends, also on Ctrl-C or an error. It gets the agent and the merged
profile, and can add tools to `agent.tools` and hooks with `agent.add_hook(hook)`:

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

`Agent.from_profile()` builds the agent `core` builds, except for what the front end adds: the
`Permissions` hook, the turn limit and MCP servers. It imports the profile's `plugins`,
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
from coreloop import Agent, Permissions, get_config, load_profile
from coreloop.cli import cli_errors, once, repl, turn_limit

app = typer.Typer()


def usage(agent: Agent, arg: str) -> str:  # a slash command: return text to print
    return f"prompt tokens: {agent.run_usage.prompt_tokens}"


@app.command()
def main(prompt: str | None = None, root: str = ".", tools: str = "read,ls,grep") -> None:
    with cli_errors():
        rules = Permissions.from_config(get_config("permissions", load_profile("default")))
        hooks = [turn_limit(20), rules]
        agent = Agent.from_profile("default", tools=tools, hooks=hooks, root=root)
    with cli_errors(agent):
        if prompt:
            if not asyncio.run(once(agent, prompt)):
                raise typer.Exit(1)
        else:
            asyncio.run(repl(agent, commands={"/usage": usage}))
```

`commands` adds to `builtin_commands()` (`/new`, `/model`, `/tools`, `/root`, `/think`, `/usage`,
`/context`, `/system`, and `/clear` as an alias of `/new`), and `repl()` adds `/help`, `/resume`,
`/rename`, `/agents`, `/skills`, a command per skill, in a terminal the editor's own (`/copy`, `/retry`,
`/compact`, `/recap`, `/hotkeys`), `/tools add` and `/tools remove`, and makes `/new` remove the tools skills added; map a name to None to remove one. A command may be async, the leading `/` is optional, and a command that raises prints the
error without ending the REPL. A command that returns `Prompt("...")` (from `coreloop.cli`)
sends that text to the model as if typed; skills are commands of this kind. Pass
`repl(..., profile_name="default")` to add `/profile` and `/config`.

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
