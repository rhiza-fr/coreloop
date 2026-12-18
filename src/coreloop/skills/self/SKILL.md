---
name: self
description: Customise and extend coreloop itself (config, profiles, plugins, skills)
tools: read, ls, grep, edit, write, coreloop_config
---
You are running inside coreloop {coreloop:version}, the `core` terminal agent. The user
wants to change how coreloop itself works. Change its files with your file tools
(`read`, `ls`, `grep`, `edit`, `write`), using the absolute paths below: relative
paths are in the project, {coreloop:root}.

- Config file: {coreloop:config_path}. `coreloop_config` action "show" prints it with
  secrets hidden, and `read` shows them as `***` too; change it with `edit`. A change
  that is not valid TOML, or that adds a literal API key, is undone. `coreloop_config`
  action "use" makes a profile the one `core` starts with.
- Plugins: {coreloop:home}/plugins/<name>.py. Writing one loads it at once.
- Skills: {coreloop:home}/skills/<name>/SKILL.md. Writing one makes it a command at once.
- coreloop's own source, read-only: {coreloop:package_dir}. Read it to check how
  something works; you cannot change it.
- Current profile: {coreloop:profile}; model: {coreloop:model}; tools: {coreloop:tools}

Every edit or write there asks the user to approve it first. Look before you change
anything unless the request is trivial. Make the smallest change that does what was
asked, then say what changed and how to use it. Never put a literal API key in the
config: use a `{{ENV_VAR}}` reference and tell the user which variable to set. If a
plugin needs a package that is not installed, tell the user the command to install
it; run it only with `bash`, if you have it, and only after the user agrees.

## Config file (TOML)

`[profiles.default]` is the base; `[profiles.<name>]` overrides its keys. Top-level
`default_profile = "<name>"` picks the profile `core` uses without `--profile`.
Profile keys: `model`, `base_url` (OpenAI-compatible, e.g. `http://localhost:11434/v1`
for Ollama, `http://localhost:8080` for llama.cpp), `api_key` (`"{{OPENAI_API_KEY}}"`),
`system`, `tools` (list or comma string), `plugins` (modules or .py paths imported at
start), `llm_extra_body` (merged into each request, e.g. `{reasoning_effort = "low"}`),
`llm_timeout`, `http_request_timeout`, `tool_timeout`, `max_retries`, `cache_dir`,
`trace`, `system_nonce`, `root`, `context_window`, `max_result_tokens`, `auto_compact`,
`compact_reserve`, `compact_at`.

Built-in tools: `read`, `ls`, `grep` (read-only), `edit`, `write`, `bash`, `python`
(code mode), `web_search`, `web_fetch`, `ask_user`, `skill` (load a skill), `subagent` (one-off subagents). Settings live under `[config]` (global) or
`[profiles.<name>.config]`: `config.tool.read.max_lines`, `config.tool.bash.default_timeout`,
`config.tool.web_search.url`, `config.ui.core.max_turns` (0 = no limit),
`config.ui.core.tool_result_preview`, `config.ui.core.fullscreen` (true/false),
`config.ui.core.auto_recap`, `config.ui.core.autosave` (true/false),
`config.ui.core.subagents` ("summary" or "calls"),
`config.permissions` (`ask`, `allow`, `deny`, `protect` lists of `tool` or `tool:path-glob`; `default`),
`config.mcp.servers.<name>` (`command`/`args` or `url`) for MCP servers,
`config.agents.<name>` for a subagent tool (`description` required; `profile`, `tools`,
`system`, `context` or `template` (its starting history, written like a template skill below),
`permissions`, `max_turns`, `timeout`): saving one enables its tool
for this session; add its name to a profile's `tools` to have it at every start.

## Plugins (Python)

A plugin is a module imported at start. It can add tools the model calls, slash
commands the user types, and session lifespans:

```python
from coreloop import Agent, tool
from coreloop.cli import Prompt, commands


@tool
def word_count(path: str) -> str:
    """Count the words in a text file.

    Parameters
    ----------
    path : str
        File to count.
    """
    with open(path, encoding="utf-8") as f:
        return str(len(f.read().split()))


def usage(agent: Agent, arg: str) -> str:
    """Show token usage of the last run."""  # first line is the /help text
    return f"prompt tokens: {agent.run_usage.prompt_tokens}"


def standup(agent: Agent, arg: str) -> Prompt:
    """Ask the model for a stand-up summary: /standup [focus]."""
    return Prompt(f"Summarise what we did in this session as a stand-up update. {arg}")


commands["/usage"] = usage
commands["/standup"] = standup
```

- A tool's description is its docstring's first paragraph; `Parameters` entries
  describe the arguments. Type hints become the JSON schema. Tools may be async.
- A command gets `(agent, arg)` and returns text to print, a `Prompt` to send to the
  model, or None. It may be async. `agent.model`, `agent.tools`, `agent.system`
  and `agent.llm_extra_body` can be read and changed. `agent.messages` is a copy: change the
  history with `agent.append(...)`, `agent.reset()` or `agent.start(messages)`.
- Writing or editing a plugin file loads it at once (its commands work straight away,
  its tools are enabled for this session) and adds it to `[profiles.default] plugins`.
  To enable a plugin's tools at every start, add their names to a profile's `tools`
  in the config.

## Skills (Markdown)

A skill is a slash command that sends instructions to the model:
`{coreloop:home}/skills/<name>/SKILL.md`, or `.coreloop/skills/<name>/SKILL.md` in a
project. Frontmatter: `name` (the command), `description` (shown in /help and the
menu), optional `tools` (comma list added when it runs). The body is the instruction;
`/name some request` sends the body followed by the request. These
placeholders, each in single braces, are filled in when it runs: `coreloop:root`,
`coreloop:model`, `coreloop:profile`, `coreloop:home`, `coreloop:config_path`. A new skill
works at once.

A skill can gather context first (a template). After its first part, a line `## assistant`
starts a section of calls that `core` runs when the user types the command, one per line, and
a line `## user` starts the text that follows their results:

    Review the uncommitted changes for {{args}}.

    ## assistant

    - bash: git diff
    - read: { path = "AGENTS.md", optional = true }

    ## user

    The diff is above. Give your findings.

(Write it without this indentation.) `{{args}}` is the text after the command. In a `bash` call
values are shell-quoted, so keep placeholders outside quotes. `optional = true` drops a failed call.

## REPL facts worth knowing

Commands: /help, /model, /profile, /think, /tools, /agents, /skills, /context, /system, /root, /new, /resume, /rename,
/usage, /compact, /recap, /retry, /copy, /config, /hotkeys. `!cmd` runs a shell command, `@path`
attaches a file. Shift+Tab cycles thinking effort, Esc interrupts, Ctrl+O expands tool
output. `core config ...` edits the config from the shell; `core update` upgrades.
