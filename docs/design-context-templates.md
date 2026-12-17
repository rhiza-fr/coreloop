# Context templates (design)

Status (2026-12-17, branch `feat/context-templates`): steps 1 and 2 done and folded into
`template`; step 3 done except inline `{{!`cmd`}}`; step 4 done for skills typed as
`/commands` only. Not built yet: inline commands, `required`, the total budget,
project-template trust, profile templates, skills loaded by the model. Sections below mark
these "(not built yet)". See docs/tools.md#templates for the shipped syntax. First written
2026-12-16 on `feat/subagents`.

A context template describes how an agent's conversation starts: the messages it begins
with, the values filled into them, and the tool calls the harness makes on the agent's
behalf before the first LLM call. The aim is to stop paying for turns in which a model
fetches context that was predictable before it started.

## Why

An agent that starts with only a task spends its first turns gathering context. Each of
those turns is a full LLM round trip that resends the whole conversation so far. When the
context is predictable, the harness can gather it once and hand it over.

Traces of the `pydev` profile (a lead with `worker`, `tester` and `reviewer` subagents,
local Qwen4 35B-A3B, three small tasks in a test repository) show how much of a subagent's
work is this gathering, counted as the turns before its first edit, or before its verdict
for the reviewer:

| Agent | Runs | Turns per run | Gathering turns | Share of its tokens |
|---|---|---|---|---|
| reviewer | 5 | 6.0 | 5.0 | 76% |
| tester | 15 | 8.2 | 3.0 | 21% |
| worker | 10 | 12.6 | 2.0 | 7% |

The gathering calls were nearly the same in every run:

- reviewer: load the `py-review` skill, `git status --short`, `git diff`, read new files;
- tester: load the `py-tests` skill, read the changed source, `ls tests`, read the test file;
- worker: read `AGENTS.md`, then the files the task names.

`py-cq-agent`'s `cqa run` shows the effect: its task message is a cq issue that already
contains the relevant source lines, so its system prompt can say "you can edit straight
away" and "do not re-read the file". These are small samples; the first implementation
step exists to measure the saving before the rest is built.

Before this work a `[config.agents.<name>]` table could only add static files
(`context = [...]`). It could not run a command, load a skill or make a tool call before
the agent started.

## Model

A template compiles to a list of entries, rendered in order when the agent starts:

- **text** for a user (or assistant) message, with placeholders filled in;
- **calls**: tool calls the harness makes. Each call becomes an assistant message holding
  the `tool_call`, followed by the tool's result, exactly as if the model had made it.
  Consecutive calls share one assistant message, as parallel calls do.

The result is an ordinary message history. The model can call the same tools again; the
prepared results are only a head start. The existing `context` files are a special case:
one `read` call per file.

## Syntax

Templates are Markdown, like skills: frontmatter for settings and parameters, the body for
the messages. The body is written as the message history the agent will start with: one
`## user` or `## assistant` heading per message, in order, so the file reads like the
conversation the model sees. Short templates can also be written inline in a
`[config.agents]` table.

```markdown
---
[params]
criteria = "The numbered acceptance criteria"
files = { description = "Files the change touched", type = "array" }
---
## user

Review the uncommitted change against these criteria:

{{criteria}}

Branch: {{!`git branch --show-current`}}

## assistant

- skill: py-review
- bash: git status --short
- bash: git diff
- read: { path = "{{files}}", each = true }

## user

The diff and the touched files are above. Give your verdict.
```

The `Branch:` line uses an inline command, which is not built yet; the rest runs today.

The harness turns this into: a user message, an assistant message holding four tool calls,
four tool results (written by the harness, never by the template), and a second user
message. The model's first turn comes after that.

### Placeholders

| Form | Value |
|---|---|
| `{{key}}` | a template parameter |
| `{{env:VAR}}` | an environment variable |
| `{{coreloop:name}}` | coreloop's own values: `root`, `model`, `profile`, `home`, `config_path`, `version`, `tools` |
| `{{!`command`}}` | the output of a shell command, inline (not built yet) |
| `{{{{` | a literal `{{` |

New templates use the namespaced forms. The older `{{VAR}}` (environment) in profiles and
`{coreloop:name}` in skills keep working where they work today.

### Messages and calls

- `## user` starts a user message; its text, with placeholders filled in, is the message.
- `## assistant` starts an assistant message. Its text, if any, is fixed assistant text
  (for example a few-shot answer). Its list items are tool calls the harness makes, in
  parallel, sharing that one message as parallel calls do.
- A call is `- TOOL: ARGS`. `ARGS` is a TOML inline table of the JSON arguments
  (`{ path = "x", limit = 200 }`), or a bare string for the tool's one required parameter
  (`bash: git diff`). Two keys are the harness's, not the tool's: `each = true` makes one
  call per item of a list parameter, and `optional = true` drops the call and its result
  when it fails (see Failures). The frontmatter is TOML too, as in the config.
- There is no `## tool` heading: a tool result must follow the assistant message that
  made the call, so the template names the call and the harness writes the result.
- The system prompt stays in the agent's settings (or the frontmatter), not in the body.
- Text before the first heading is one user message, so a template that is only a
  prompt needs no heading.

## Semantics

**When it runs.** At each start of the agent: each subagent call and each skill typed as a
`/command`; also (not built yet) each start of a profile's session and each load of a skill
by the model. Nothing is cached between starts.

**Order of evaluation.** Parameters first, then inline commands (not built yet), then
calls, top to bottom. Calls with no text between them run in parallel and share one assistant message.

**Parameters.** A template's `params` become the subagent tool's schema, so the lead passes
`criteria` and `files` as structured arguments instead of prose in `task`. A template
without `params` takes `task`, as subagents do today. A list parameter used in a call
attribute with `each` makes one call per item; this is the only loop.

**Shell injection.** Parameter values come from a model. In a `bash` call's `command`, and
(not built yet) inside `{{!`...`}}`, a parameter is quoted as one shell argument, as
coreloop's own `$` does, never spliced in as shell syntax. Other call arguments reach the
tool as JSON and never pass through a shell.

**Execution path.** Calls, and (not built yet) inline commands, run through `exec_tool()`
with the agent's hooks: permissions, validation, timeouts and output limits apply as they
do for the model's own calls. An inline command runs as the `bash` tool would, even when the agent has
no `bash` tool, so its permission rules (`deny`, `ask`) still apply.

**Trust.** A template in the user's config or `~/.coreloop` is the user's and runs without
asking, subject to permission rules. A template from a project's `.coreloop/` came with
the repository: its commands and calls ask first, as a project skill does before adding
tools (not built yet: project template calls run without asking). In `core -p`, a call that would ask is declined.

**Failures.** By default a failed call or command inserts its error (and exit code) where
its result would be, so the model sees why. `optional` drops the call and its result
instead (for example `AGENTS.md` when there is none). `required` (not built yet) stops the
start of the agent with an error result for the caller.

**Size.** Each tool's own limits apply (`[config.tool.bash] max_chars` and so on), plus
(not built yet) a total budget for the prepared part, past which results are cut with a note saying so.

**Prompt cache.** A local server reuses the cached prefix of a prompt. Templates should put
what is stable (fixed text, skills, files that rarely change) before what changes on every
call (`git diff`, the task). The system prompt gets no inline commands.

**Honesty of the history.** The assistant message that holds prepared calls was not
written by the model. It carries generated call ids and no reasoning; coreloop never
invents reasoning. Providers that sign the model's reasoning may reject this when the
prepared message is the last assistant turn: with extended thinking on, Anthropic expects
the assistant turn the model continues from tool results to start with a thinking block.
A template that ends its calls with a `## user` message avoids it, since the model then
starts a new turn. Untested; see "To test".

**Tracing.** Prepared calls emit `ToolStart`/`ToolEnd` with `prepared: true`, so traces,
`/usage` and evaluations can tell them from the model's own calls, and the REPL can show
them dimmed under the agent's task line.

## Where templates apply

1. `[config.agents.<name>]` subagents: a `template` key (a file or the text itself).
2. The `subagent` tool: a template name the model may pick, never a template the model
   writes (it would run commands without review). (Not built yet.)
3. Profiles: the top agent's starting history. (Not built yet.)
4. Skills: a skill with calls gathers its context when it is loaded, before the model
   sees it. (Built for skills typed as `/commands`; not yet when the model loads one.) Claude Code's `!`command`` in slash commands is the text-only form of this.

## Plan

Each step is measured on the `pydev` tasks against the previous one. The first plan was
to stop where the saving does not hold; steps 3 and 4 went ahead for other reasons (see
Results).

1. (done, superseded by `template`) **`preload` in agent tables.** A list of calls, inline
   TOML, `{{task}}` only, results as one synthetic assistant message. Measure the reviewer
   and the tester. The `preload` key no longer exists: an inline `template` does this.
2. (done, now template frontmatter) **Parameters.** `params` become the subagent tool's schema; `{{key}}` and `each`.
3. (done but inline commands) **Markdown templates** with inline commands, shared with skills; the namespaced
   placeholders.
4. (skills as `/commands` done) **Profiles and skills** use the same templates.

## Results so far

Measured on the `pydev` tasks (numbers in `evals/pydev/README.md`):

- Step 1 holds: the reviewer used 75% fewer tokens per call and the tester 36% fewer;
  whole tasks about 30% fewer, all runs still passing.
- Step 2 shows no saving: the lead fills the parameters, but leaves optional ones out,
  and the runs varied more than they gained. It stays for structured input.
- Steps 3 and 4 go ahead anyway (decided 2026-12-17): a template written as the starting
  message history is worth having for clarity and reuse, not only for tokens.

## Next (handoff, 2026-12-17)

Branch `feat/context-templates` (from `feat/subagents`, itself not merged into `main`), not
pushed. Done: `params`/`each` (b6ea4f2), templates for `[config.agents]` (33e1b23),
filtering docs (76172ef), template skills run as `/commands` (bb520ac), `preload` and
`params` superseded by inline `template` text (6a9be37), and a subagent template refused
when it calls `subagent` or a `[config.agents]` subagent. Prepared calls may sit anywhere
in a starting history (`Agent._run_prepared`); the shared code is `coreloop/templates.py`.

To build, in this order:

1. **Trust for project templates** (before merging): calls from a project's `.coreloop/`
   ask first; declined in `-p`. Today they run without asking, under the permission rules.
2. **Inline `{{!`cmd`}}`** in message text (skills and subagent templates): run through
   `exec_tool()` as the `bash` tool would, with the agent's hooks; parameters quoted.
3. **Skills loaded by the model** (`skill` tool): append a prepared assistant message
   after the `skill` result so its calls run before the next LLM call. Today the model
   gets the call lines as text and nothing runs.
4. **Profile templates**: a profile's starting history at session start and `/new`;
   only `{{env:}}` and `{{coreloop:}}`. Decide whether `-p` gets it.
5. **A total budget** for the prepared part, past which results are cut with a note.
6. **`required`** on a call: a failure stops the agent's start with an error for the caller.

To test:

- Template skill in the TUI (inline and full screen) in a herdr pane: only piped stdin
  and scenarios have run it so far. Check how prepared calls display.
- `/agents` with a `template` table; `/self` editing a `template` key (the file is read
  at each call, the key is checked on reload).
- Re-measure pydev with the reviewer and tester as templates, with filtered output
  (`pytest -q | tail`, `git diff -U1`), against the step 1 numbers.
- A model with a strict chat template (Mistral) on `user` right after `tool`.
- Anthropic with extended thinking, a template whose calls are last (see "Honesty of the
  history").

## Decided

- One mechanism: `template` is a Markdown file or, when the string has a line break, the
  template itself. `preload` and `params` (steps 1 and 2) were folded into it on
  2026-12-17, before any release.
- Prepared results do not count against `max_turns`: they run at turn 0.
- Templates are a quickstart, not orchestration (2026-12-17): a subagent template cannot
  call `subagent`, a `[config.agents]` subagent or any other tool that runs an agent.
  `check_spec` refuses the names when the config loads, and the tool refuses any agent tool
  again at each call, since the file is read at each call and `/self` can add agents.

## Open questions

- Should `each` stay the only loop? Anything beyond it can be a `bash` command in
  `{{!`...`}}`.