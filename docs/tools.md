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
| `subagent` | Hand a task to a one-off [subagent](#subagents) the model designs in the call |
| `ask_user` | Ask the user a question, with up to 9 options, and wait for the answer. The `core` REPL shows it in a question card; in the library, `make_ask_tool(asker)` with `async def asker(question, options) -> str \| None`. Without an asker the model is told to decide itself |
| `skill` | Load a skill by name: the instructions in `<name>/SKILL.md` or `<name>.md` from the bundled skills, `~/.coreloop/skills/` and `<root>/.coreloop/skills/`. The description lists them. The `core` REPL also adds the tools a skill names, after asking you; elsewhere the text notes the tools the session lacks. Library: `make_skill_tool(root)`, `SkillLoader.of(agent).opener` |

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
| `web_fetch` | Fetch a URL; `extract_mode`: `markdown` (default), `raw`, `metadata`. Reads at most 1 MB of the page; output is capped at 100 000 chars (raw: 50 000), and by default at a quarter of the served context window in chars (16 000 for 64k tokens), with a `[... N more characters; call again with offset=...]` tail; `offset`/`limit` page through long pages (`limit` cannot exceed the cap); `make_web_tools(max_chars=...)` or `[config.tool.web_fetch] max_chars` lowers it for small-context models |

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

## Subagents

A `[config.agents.<name>]` table declares a subagent. Listing its name in a profile's
`tools` (or `--tools`) gives the model a tool of that name that hands a task to a fresh
agent and returns its final reply (the name may not be a built-in tool's):

```toml
[profiles.default]
tools = ["read", "ls", "grep", "edit", "write", "bash", "explore"]

[config.agents.explore]
description = "Search the code base read-only and answer with file:line findings"
profile = "qq"                     # model, endpoint and key (default: the caller's)
tools = ["read", "ls", "grep"]     # default: that profile's tools, else the caller's
system = "..."                     # default: that profile's, else a prompt for these tools
context = ["docs/cli.md"]          # files under the root, sent with the task
params = { criteria = "The acceptance criteria" }      # the tool's arguments (default: task)
preload = [{ tool = "bash", command = "git diff" }]  # calls made before its first turn
template = "templates/explore.md"  # or: its starting history from a file (see below)
permissions = { deny = ["bash"] }  # default: the caller's rules
max_turns = 20                     # default: no limit
timeout = 1800                     # seconds per call (default: the caller's tool_timeout)
```

Only `description` is required; another key is an error. Each call builds a new agent
from the table, so calls share nothing, and parallel calls run side by side. The child:

- works in the caller's root and starts with an empty history: the task (after the
  `context` files) is all it knows of the conversation, so the tool tells the model to
  write a task that stands on its own;
- gets a line in its system prompt saying it is a subagent whose final reply is all the
  caller sees (unless `system` is set);
- uses the caller's `Permissions` hook, the same object, so an "always" answer holds for
  both. With its own `permissions` table its rules replace the caller's, except that
  the caller's `deny` rules still apply and its questions go to the same asker;
- writes its events to the caller's trace sink, tagged with `depth`, which is how
  `core` shows its work and how a `--trace` file holds the whole tree;
- adds its token usage to the caller's run; Esc (`abort()`) stops it too.

A subagent may list another subagent in its `tools`, down to three levels; deeper
calls get an error result.

### Preloaded calls

`preload` lists tool calls the harness makes for the child before its first LLM call, so
it does not spend turns fetching context that was predictable:

```toml
[config.agents.reviewer]
description = "Review the uncommitted diff"
tools = ["read", "grep", "bash", "skill"]
preload = [
  { tool = "skill", name = "py-review" },
  { tool = "bash", command = "git status --short" },
  { tool = "bash", command = "git diff" },
  { tool = "read", path = "AGENTS.md", optional = true },
]
```

Each entry names a `tool` (one of the child's `tools` when the table lists them); its
other keys are the call's arguments, and `{{task}}` in a string argument is replaced by
the task (or `{{name}}` by a parameter, see below). In a `bash` call's `command` each
value is quoted as one shell argument, since the values come from a model. The child starts with the task, then one assistant message holding all the
calls, then their results, as if the model had made the calls itself in parallel; it can
make them again. The calls go through the child's hooks: permissions, validation,
timeouts and the tools' output limits apply, and in `core -p` a call that would ask is
declined. A failed call leaves its error in place, so the model sees why; with
`optional = true` a failed call is dropped with its result. Preloaded calls are not turns
(`max_turns` does not count them); their events carry `prepared: true`. Say in the
`system` prompt that the context is already there, or a small model fetches it again.
See [design-context-templates.md](design-context-templates.md) for where this is going.

### Parameters

By default the tool takes one `task` string. `params` replaces it with named arguments, so
the caller passes structured input instead of prose:

```toml
[config.agents.reviewer]
description = "Review the uncommitted diff against the criteria"
tools = ["read", "grep", "bash", "skill"]
params = { request = "The user's request", criteria = "The numbered acceptance criteria", files = { description = "Files the change added or changed", type = "array", optional = true } }
preload = [
  { tool = "bash", command = "git diff" },
  { tool = "read", path = "{{files}}", each = true, optional = true },
]
```

A parameter maps its name to a description (a required string), or to a table with
`description`, `type` (`"string"`, the default, or `"array"` of strings) and
`optional = true`. The child's task message lists each given parameter under its name
(an array one item per line). In `preload`, `{{name}}` fills a parameter, and `each = true`
makes one call per item of the one array parameter the call names (none when it is
empty or not given). A preload naming an unknown parameter is an error when the config
loads.

### Templates

`template` names a Markdown file (relative to the config file's directory) written as the
message history the child starts with. It replaces `params`, `preload` and `context`:

```markdown
---
system = "You review changes. The diff and files are already loaded."
[params]
criteria = "The numbered acceptance criteria"
files = { description = "Files the change touched", type = "array", optional = true }
---
## user

Review the uncommitted change in {{coreloop:root}} against:

{{criteria}}

## assistant

- skill: py-review
- bash: git diff
- read: { path = "{{files}}", each = true, optional = true }

## user

The diff and the touched files are above. Give your verdict.
```

The frontmatter, between `---` lines, is TOML: `params` (as in a table) and `system`
(used when the table sets none). Each `## user` or `## assistant` heading starts a
message; text before the first heading is a user message. In an assistant section, each
`- TOOL: ARGS` line is a call the harness makes, as `preload` does: `ARGS` is a TOML
inline table (with `each` and `optional`) or a bare string for the tool's one required
argument. Calls in one section share one assistant message; their results follow it, and
the next message comes after them. Other text in an assistant section is fixed assistant
text. Placeholders: `{{name}}` for a parameter, `{{env:VAR}}` and `{{coreloop:name}}`
(`root`, `model`, `version`, `home`, `tools`, `package_dir`). The file is read again at
each call. A template that uses an unknown parameter, or never uses one of its
parameters (`task` when it has none), is an error when the config loads.

**Filtering output.** Prepared results go into the child's context in full, so trim verbose
commands with a pipeline in a `bash` call; only the filtered output reaches the child:

```markdown
## assistant

- bash: git diff --stat && git diff -U1 -- '*.py'
- bash: set -o pipefail; uv run pytest -q 2>&1 | tail -25
- bash: jq -c '.items[] | {id, status}' build.json
- bash: sed -n '1,80p' {{file}}
```

Parameters stay quoted as single shell arguments inside a pipeline. A pipeline's exit code is
its last command's, so add `set -o pipefail;` when a failure should show as a failed call.
`read` and `skill` calls cannot be filtered; use a `bash` command instead (`sed -n`, `head`)
when their output is too long. On Windows the `bash` tool is Git Bash, so `jq` and friends
must be on its PATH.

### Subagents for one profile

`[config.agents]` is part of the `[config]` tree, so a profile can add subagents of its
own and change shared ones under `[profiles.<name>.config.agents]`. The profile's table is
merged key by key over the shared one:

```toml
[profiles.work]
tools = ["read", "ls", "grep", "explore", "audit"]

[profiles.work.config.agents.explore]   # only for work: replaces description, keeps the rest
description = "Search the work repo read-only and answer with file:line findings"

[profiles.work.config.agents.audit]     # only work has this subagent
description = "Check a change against the team's checklist"
tools = ["read", "grep"]
context = ["docs/checklist.md"]
```

A profile still has to name the subagent in its `tools`; another profile that names
`audit` gets an error, as for any unknown tool. `/agents` lists the tables the current
profile sees.

In code, `Agent.as_tool()` does the same for an agent you build
([library.md](library.md#subagents)).

### subagent: subagents the model designs

With the built-in `subagent` tool the model writes the table itself, for a one-off task:
`subagent(name, task, tools=None, system=None, profile=None, deny=None)`. It is a child like
the ones above, with these limits:

- `tools` must be some of the caller's own tools (default: all of them), so a child
  never has a tool its caller lacks;
- `profile` must name a profile in the config (another model); an endpoint or key is
  refused;
- the caller's permissions always apply; `deny` only adds deny rules for the child;
- the depth limit of three levels holds;
- at most `[config.tool.subagent] max_parallel` children (default 4) of one agent run at
  once; further calls wait for a free slot.

`core` shows such a child under the name the model gave it. In [code mode](#code-mode)
`subagent` is a function like any other tool, for loops over many tasks. Use `subagent` for
one-offs and a `[config.agents]` table for anything you repeat: a tuned table beats a
system prompt a small model improvises. Under `/self`, a change to a `[config.agents]`
table takes effect at once: its tool is added, rebuilt or removed for the session.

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
