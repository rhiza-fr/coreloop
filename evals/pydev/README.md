# pydev evaluation

Scenarios and a runner for comparing coreloop agent profiles (`pydev`, `pydev-solo`, or
any other) on small Python tasks, scored by hidden tests the agents never see. Used for
the 2026-12-16 pydev evaluation and the context-templates work
(`docs/design-context-templates.md`).

- `template/`: the `ledger` package every run starts from.
- `tasks.json`: the prompts. `t1` fixes `between()` and extends `parse_amount()`, `t2` adds
  `from_csv()` and `balance_by_category()`, `t3` adds a `python -m ledger summary` command.
  `tester` and `worker` are tasks for one subagent on a broken tree.
- `hidden/`: the hidden tests per task.
- `fixtures/`: `broken_core.py` (two real bugs and two ruff issues) and `failing_tests.py`
  (a tester's tests that fail on it).

```
uv run python evals/pydev/run.py t1 --profile pydev --runs 2
uv run python evals/pydev/run.py tester --profile pydev
uv run python evals/pydev/run.py worker --profile pydev --dry-run
```

Runs need the llama.cpp server of the profile and `cq` on PATH. Each run copies
`~/.coreloop`'s config and skills into its own `CORELOOP_HOME`, so the real config is
never changed. Output goes to `D:/tmp/pydev-eval/<timestamp>/` (`--out` to change):
per run the repo, the trace and `result.json`.

Results on 2026-12-16 (local qwen4 35B-A3B), all runs passing the hidden tests:

| Run | Time | Tokens | Peak context (lead / largest subagent) |
|---|---|---|---|
| t1 pydev | 111 s | 94k | 4.9k / 4.9k |
| t1 pydev-solo | 53 to 169 s | 70k to 170k | 7.5k to 12.3k |
| t2 pydev | 110 s | 95k | 4.4k / 5.4k |
| t2 pydev-solo | 90 s | 149k | 11.9k |
| t3 pydev | 286 s | 345k | 7.7k / 12.5k |
| t3 pydev-solo | 289 s | 391k | 23.5k |

## preload (context templates step 1), 2026-12-16

`pydev` against a copy of the config with `preload` added (made by a scratch script, not
kept): reviewer `skill py-review`, `git status --short`, `git diff`; tester `skill
py-tests`, the same two git commands, `ls tests`; worker `read AGENTS.md` (optional). Each
system prompt says the context is already loaded. t1 and t2, two runs each (plus one
extra baseline t1, as a baseline run stopped on an untracked `uv.lock`, since fixed in
`make_repo`). Every run passed the hidden tests. Mean per subagent call:

| Agent | Baseline calls, turns, tokens | Preload calls, turns, tokens |
|---|---|---|
| reviewer | 6, 7.7, 42.5k | 5, 2.2, 10.8k (-75%) |
| tester | 6, 12.3, 85.1k | 5, 8.4, 54.1k (-36%) |
| worker | 6, 12.7, 82.4k | 5, 11.4, 61.7k (noise: one max_turns run each) |

Whole task, tokens and time: t1 194k / 265 s to 132k / 167 s; t2 225k to 149k for the
clean runs, 880k to 418k for the runs with a worker hitting `max_turns`. Traces: `D:/tmp/ctx-tpl/`.

## params (context templates step 2), 2026-12-16

Step 1 (the installed config, now with `preload`) against a copy where the reviewer takes
`request`, `criteria` and an optional `files` array (each file preloaded with `each`) and
the tester takes `criteria`. t1 and t2, two runs each, all passing the hidden tests. The
lead used the parameters every time, but passed `files` only in t1.

| Agent | Step 1 calls, turns, tokens | Step 2 calls, turns, tokens |
|---|---|---|
| reviewer | 4, 3.5, 17.5k | 7, 5.1, 33.4k |
| tester | 4, 9.8, 59.0k | 6, 8.0, 53.1k |

Whole task: t1 115k to 161k, t2 181k to 339k (step 2 runs had more review rounds, and
one reviewer hit `max_turns` testing behaviour with bash). No saving: step 2 is kept as
a feature for structured input, not applied to the installed config.

## templates (context templates steps 3 and 4), 2026-12-17

The installed config, now with `template` in place of `preload` (same calls), against a copy
whose reviewer and tester templates run `git diff -U1` instead of `git diff`. t1 and t2,
two runs each, all passing the hidden tests with ruff clean. Mean per subagent call:

| Agent | Templates calls, turns, tokens | `-U1` calls, turns, tokens |
|---|---|---|
| reviewer | 5, 3.0, 16.9k | 5, 4.0, 21.1k |
| tester | 5, 8.0, 45.3k | 8, 6.5, 41.3k |
| worker | 5, 8.4, 39.0k | 6, 8.7, 36.1k |

Whole task, tokens and time: templates t1 175k / 200 s and 211k / 253 s (two review
rounds), t2 139k / 150 s and 134k / 137 s; `-U1` t1 404k / 400 s (two worker and four tester
rounds) and 180k / 204 s, t2 158k / 142 s and 146k / 142 s. Templates hold the step 1
saving against the baseline (t1 194k / 265 s, t2 225k); the spread comes from the number of
worker, tester and review rounds the lead runs. `-U1` saves nothing on diffs this small and
is not applied. Traces: `D:/tmp/ctx-tpl2/`.
