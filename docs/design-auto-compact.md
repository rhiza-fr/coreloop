# Design: auto-compaction

Status: implemented 2026-12-17 (`compact.py`). Settings are profile keys (`auto_compact`,
`compact_reserve`, `compact_at`) rather than `[config.compact]`. This is the design as first written; where it differs, the code
and [library.md](library.md#compaction) are right. Not built: an `AutoCompact` hook (it is part of
`Agent._turn()`, set by `Agent` arguments), a separate summary `profile`, a token cap on the
summary request (the prompt asks for a length), a log warning for an unknown window, and a
compaction marker in the session file (the old messages are in the summary message's
`meta["compacted"]`). `max_tokens` below became `compact_at`. Sources: `D:/ai/harness_research/SUMMARY.md` (gaps 1, 2, 6),
`cross-cutting.md` section 3.

## Goal

Keep a run going when the history nears the context window, from an 8k Ollama `num_ctx` through
64k local models to 1M hosted ones, without the user typing `/compact`.

## Decisions

- **Library, not CLI.** `agent.compact(focus=None)` and an `AutoCompact` hook live in the library
  (new `compact.py`). `/compact`, `-p`, subagents and library users share them. Children inherit the
  hook and compact against their own window.
- **Fires mid-run.** Checked before every LLM call (in `_turn()` and after `_run_prepared()`), not
  only between prompts.
- **Trigger.** `used > window - reserve`, or `used > max_tokens` when a cap is set (cost and speed
  on 1M models). `used` = the last measured `prompt_tokens` plus an estimate (chars / 3) for the
  messages added since; chars / 3 for everything when the server reports no usage. Ollama silently
  drops the front of an over-long prompt instead of failing, so the decision is made on the estimate
  before sending, never on an error.
- **Reserve** scales with the window: `clamp(window // 5, 1024, 16384)`: 1.6k at 8k, 12.8k at 64k,
  16k at 1M. It must hold the summary's output, which is capped at the reserve.
- **Unknown window: off.** No `context_window` and a silent server means no auto-compaction, one
  warning in the log.
- **Summary call** reuses the cached prefix: the unchanged history, with the tools and extra body,
  plus the summary request as the last user message (what `/compact` already does). Same model;
  `[config.compact] profile` may name a cheaper one.
- **Template.** Goal, Constraints, Progress, Key Decisions, Files, Next Steps. Carry forward
  unanswered user requests in their exact wording; keep workflow state (uncommitted, committed,
  pushed). One nudge when a heading is missing. A later compaction updates the previous summary
  rather than summarising it.
- **Brutal.** The new history is `[system, summary (user), ack (assistant)]`. Mid-run the summary
  message also holds the current task verbatim and "continue from Next Steps". No verbatim tail.
- **Re-injected, not summarised:** template `context` files, enabled skill bodies, paths of edited
  files (`edited_files()`, computed in code). Tools added by skills stay (unlike `/new`).
- **Overflow ladder.** When the estimate says the summary request does not fit (or the server
  answers 400), send a text transcript instead, degraded oldest-first so every exchange reaches a
  level before any reaches the next: whole, tool outputs clipped to 2000 chars (head and tail),
  outputs dropped, user text only, omitted (with an `[N older exchanges omitted]` note). The newest
  exchange is never omitted. Replaces today's single clip-and-retry.
- **Failure.** Empty summary after the nudge, or still over the trigger right after compacting
  (thrashing): end the run with reason `context_full` and an error naming the fixed overhead
  (system prompt, tool schemas, context files: see `/context`). History unchanged. Esc during
  compaction aborts the run, history unchanged.
- **History kept.** The session file keeps everything, with a compaction marker; only what follows
  the marker is sent. `/resume` and transcripts show the whole session.
- **Visible.** A `Compacted` event (tokens before and after, reason `auto` | `manual`, summary).
  TUI: one line `Compacted 812k -> 6k tokens`, Ctrl+O shows the summary. `-p`: the line on stderr.
- **Config.** `[config.compact]` `auto` (default true when the window is known), `reserve`,
  `max_tokens`, `profile`; overridable per profile.
- **Deferred:** background precompute (summarise early, swap late); llama.cpp serves one slot.

## Small windows

At 8k the fixed overhead (system prompt, tool schemas) can be 3-4k, and one `bash` result (10 000
chars, about 2.5k tokens) is a third of the window. The pre-call check plus the ladder recovers from
one large result; it cannot recover when the overhead alone exceeds `window - reserve`, which ends
in `context_full`. A single result cap at `exec_tool` scaled to the window (gap 3) is the fix for
the second case and makes the first cheaper.

## Order and settings

- The result cap (gap 3) lands first: `_result_cap.py`, applied in `Agent._run_tools`. No
  spill files: the full text stays in `meta["full_output"]`; the marker tells the model to make
  a narrower call.
- The DeepSeek profiles get `max_tokens = 200000` under `[profiles.<p>.config.compact]`.
