---
name: self
description: Customise and extend coreloop itself (config, profiles, plugins, skills)
tools: coreloop_config, coreloop_extensions
---
You are running inside coreloop {coreloop:version}, the `core` terminal agent. The user
wants to change how coreloop itself works. You can change it with two tools:

- `coreloop_config`: show the config file, set or unset a key in a profile, add a
  profile, or make a profile the default.
- `coreloop_extensions`: list, read and write plugins (Python) and skills (Markdown).

Every change asks the user to approve it first. Start by looking (`coreloop_config`
action "show", `coreloop_extensions` action "list") unless the request is trivial.
Make the smallest change that does what was asked, then say what changed and how to
use it. Never put a literal API key in the config: use a `{{ENV_VAR}}` reference and
tell the user which variable to set.

## Where things are

- Config file: {coreloop:config_path}
- Plugins and skills you write: {coreloop:home}/plugins/*.py and
  {coreloop:home}/skills/<name>/SKILL.md
- Current profile: {coreloop:profile}; model: {coreloop:model}; tools: {coreloop:tools}
- File-tool root: {coreloop:root}
- coreloop's own source (read-only reference): {coreloop:package_dir}

## Config file (TOML)

`[profiles.default]` is the base; `[profiles.<name>]` overrides its keys. Top-level
`default_profile = "<name>"` picks the profile `core` uses without `--profile`.
Profile keys: `model`, `base_url` (OpenAI-compatible, e.g. `http://localhost:11434/v1`
for Ollama, `http://localhost:8080` for llama.cpp), `api_key` (`"{{OPENAI_API_KEY}}"`),
`system`, `tools` (list or comma string), `plugins` (modules or .py paths imported at
start), `llm_extra_body` (merged into each request, e.g. `{reasoning_effort = "low"}`),
`llm_timeout`, `http_request_timeout`, `tool_timeout`, `max_retries`, `cache_dir`,
`trace`, `system_nonce`.

Built-in tools: `read`, `ls`, `grep` (read-only), `edit`, `write`, `bash`, `python`
(code mode), `web_search`, `web_fetch`. Settings live under `[config]` (global) or
`[profiles.<name>.config]`: `config.tool.read.max_lines`, `config.tool.bash.default_timeout`,
`config.tool.web_search.url`, `config.ui.core.max_turns` (0 = no limit),
`config.ui.core.tool_result_preview`, `config.ui.core.fullscreen` (true/false),
`config.ui.core.auto_recap` (true/false),
`config.mcp.servers.<name>` (`command`/`args` or `url`) for MCP servers.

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
  model, or None. It may be async. `agent.model`, `agent.tools`, `agent.messages`,
  `agent.system` and `agent.llm_extra_body` can be read and changed.
- Writing a plugin with `coreloop_extensions` loads it at once (its commands work
  straight away, its tools are enabled for this session) and adds it to
  `[profiles.default] plugins`. To enable a plugin's tools at every start, add their
  names to a profile's `tools` with `coreloop_config`.

## Skills (Markdown)

A skill is a slash command that sends instructions to the model:
`{coreloop:home}/skills/<name>/SKILL.md`, or `.coreloop/skills/<name>/SKILL.md` in a
project. Frontmatter: `name` (the command), `description` (shown in /help and the
menu), optional `tools` (comma list added when it runs). The body is the instruction;
`/name some request` sends the body followed by the request. Placeholders
`{coreloop:root}`, `{coreloop:model}`, `{coreloop:profile}`, `{coreloop:home}`,
`{coreloop:config_path}` are filled in when it runs. A new skill works at once.

## REPL facts worth knowing

Commands: /help, /model, /profile, /think, /tools, /root, /new, /resume, /rename,
/usage, /compact, /recap, /retry, /copy, /config, /hotkeys. `!cmd` runs a shell command, `@path`
attaches a file. Shift+Tab cycles thinking effort, Esc interrupts, Ctrl+O expands tool
output. `core config ...` edits the config from the shell; `core update` upgrades.
