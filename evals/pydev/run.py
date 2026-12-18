"""Evaluate coreloop agent profiles on small Python tasks with hidden tests.

Task mode (t1, t2, t3): copy template/ into a fresh git repo, run
"core -p TASK --profile P", then score it: hidden tests, the repo's own tests,
ruff, commits made, files left uncommitted, and per-agent turns and tokens from
the trace.

Agent mode (tester, worker): run one subagent of a profile on its own against a
fixture: template/ with fixtures/broken_core.py as an uncommitted change (and,
for the worker, fixtures/failing_tests.py as the tester's tests). The agent's
table under [profiles.P.config.agents] becomes a standalone profile.

Each run gets its own CORELOOP_HOME, a copy of ~/.coreloop's config and skills,
so the real config is never changed. Needs the local llama.cpp server and cq.

    uv run python evals/pydev/run.py t1 --profile pydev --runs 2
    uv run python evals/pydev/run.py t3 --profile pydev-solo
    uv run python evals/pydev/run.py tester --profile pydev
    uv run python evals/pydev/run.py worker --profile pydev --dry-run
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import tomllib
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE = Path(sys.executable).parent / ("core.exe" if os.name == "nt" else "core")
USER_HOME = Path(os.environ.get("CORELOOP_HOME", Path.home() / ".coreloop"))


def sh(
    cmd: list[str], cwd: Path, env: dict | None = None, timeout: float = 600
) -> subprocess.CompletedProcess:
    env = {**os.environ, **(env or {})}
    env.pop("VIRTUAL_ENV", None)  # the project's own venv, not coreloop's
    return subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def last_line(text: str) -> str:
    lines = [line for line in text.strip().splitlines() if line.strip()]
    return lines[-1] if lines else ""


def make_repo(dest: Path, agent: str | None) -> None:
    shutil.copytree(HERE / "template", dest)
    if sh(["uv", "sync", "-q"], dest).returncode:  # before the commit, so uv.lock is in it
        sys.exit(f"uv sync failed in {dest}")
    for args in (
        ["init", "-q"],
        ["config", "user.name", "eval"],
        ["config", "user.email", "eval@local"],
        ["add", "-A"],
        ["commit", "-qm", "Initial ledger"],
    ):
        sh(["git", *args], dest)
    if agent:
        shutil.copy(HERE / "fixtures" / "broken_core.py", dest / "src" / "ledger" / "core.py")
    if agent == "worker":
        shutil.copy(HERE / "fixtures" / "failing_tests.py", dest / "tests" / "test_core.py")


def make_home(home: Path, profile: str, agent: str | None) -> str:
    """Copy the user's config and skills; for an agent, add it as profile eval-<agent>."""
    home.mkdir(parents=True)
    if (USER_HOME / "skills").exists():
        shutil.copytree(USER_HOME / "skills", home / "skills")
    text = (USER_HOME / "config.toml").read_text(encoding="utf-8")
    if not agent:
        (home / "config.toml").write_text(text, encoding="utf-8")
        return profile
    raw = tomllib.loads(text)
    prof = raw["profiles"][profile]
    spec = prof.get("config", {}).get("agents", {}).get(agent) or raw.get("config", {}).get(
        "agents", {}
    ).get(agent)
    if not spec:
        sys.exit(f"profile {profile} has no subagent {agent}")
    name = f"eval-{agent}"
    lines = [
        f"\n[profiles.{name}]",
        f"base_url = {json.dumps(prof['base_url'])}",
        f"model = {json.dumps(prof['model'])}",
        f"tools = {json.dumps(spec.get('tools', []))}",
        f"system = {json.dumps(spec.get('system', ''))}",
    ]
    if spec.get("max_turns"):
        lines.append(f"[profiles.{name}.config.ui.core]\nmax_turns = {int(spec['max_turns'])}")
    (home / "config.toml").write_text(text + "\n" + "\n".join(lines) + "\n", encoding="utf-8")
    return name


def agent_stats(trace: Path) -> list[dict]:
    """Per agent run: turns, tokens, peak prompt tokens, end reason."""
    events = [
        json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    names = {
        e["call"]["id"]: e["call"]["function"]["name"] for e in events if e["kind"] == "tool_start"
    }
    runs: dict[str, dict] = {}
    for e in events:
        if e["kind"] == "run_start":
            runs[e["run_id"]] = {
                "agent": names.get(e.get("parent_call_id"), "top"),
                "turns": 0,
                "tokens": 0,
                "peak": 0,
            }
        run = runs.get(e["run_id"])
        if run and e["kind"] == "turn_end":
            usage = (e.get("assistant") or {}).get("usage") or {}
            run["turns"] += 1
            run["tokens"] += usage.get("total_tokens", 0)
            run["peak"] = max(run["peak"], usage.get("prompt_tokens", 0))
        if run and e["kind"] == "run_end":
            run["reason"] = e["reason"]
    return list(runs.values())


def run_once(kind: str, profile: str, n: int, out: Path, dry: bool) -> dict:
    tasks = json.loads((HERE / "tasks.json").read_text(encoding="utf-8"))
    agent = kind if kind in ("tester", "worker") else None
    work = out / f"{profile}-{kind}-{n}"
    repo, home, trace = work / "repo", work / "home", work / "trace.jsonl"
    make_repo(repo, agent)
    used = make_home(home, profile, agent)
    prompt = tasks[kind]
    if agent:
        pyproject = (repo / "pyproject.toml").read_text(encoding="utf-8")
        prompt = f'Context:\n\n<file path="pyproject.toml">\n{pyproject}\n</file>\n\nTask: {prompt}'
    env = {
        "CORELOOP_HOME": str(home),
        "CORELOOP_CONFIG": str(home / "config.toml"),
        "NO_COLOR": "1",
    }
    t0 = time.monotonic()
    reply = ""
    if not dry:
        res = sh(
            [
                str(CORE),
                "-p",
                prompt,
                "--profile",
                used,
                "--root",
                str(repo),
                "--trace",
                str(trace),
            ],
            repo,
            env,
            timeout=2400,
        )
        reply = res.stdout.strip()[-1500:]
    seconds = round(time.monotonic() - t0)
    hidden = HERE / "hidden" / f"test_{'t1' if agent else kind}.py"
    pytest = ["uv", "run", "pytest", "-q", "--tb=no", "-p", "no:cacheprovider"]
    result = {
        "kind": kind,
        "profile": profile,
        "n": n,
        "seconds": seconds,
        "dir": str(work),
        # -c and --rootdir: the hidden test lives in coreloop's tree, whose pytest config must not apply.
        "hidden": last_line(
            sh([*pytest, "-c", "pyproject.toml", "--rootdir", ".", str(hidden)], repo).stdout
        ),
        "own": last_line(sh(pytest, repo).stdout),
        "ruff": last_line(
            sh(["uv", "run", "ruff", "check", "--output-format", "concise", "."], repo).stdout
        ),
        "commits": len(sh(["git", "log", "--oneline"], repo).stdout.strip().splitlines()) - 1,
        "uncommitted": sh(["git", "status", "--short"], repo).stdout.strip().splitlines(),
        "agents": agent_stats(trace) if trace.exists() else [],
        "reply": reply,
    }
    if agent == "tester":
        result["src_changed"] = (repo / "src/ledger/core.py").read_text(encoding="utf-8") != (
            HERE / "fixtures/broken_core.py"
        ).read_text(encoding="utf-8")
    if agent == "worker":
        result["tests_changed"] = (repo / "tests/test_core.py").read_text(encoding="utf-8") != (
            HERE / "fixtures/failing_tests.py"
        ).read_text(encoding="utf-8")
    (work / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("kind", choices=["t1", "t2", "t3", "tester", "worker"])
    p.add_argument("--profile", default="pydev")
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--out", default="D:/tmp/pydev-eval/" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    p.add_argument(
        "--dry-run", action="store_true", help="Set up and score without running the agent"
    )
    args = p.parse_args()
    out = Path(args.out)
    for n in range(1, args.runs + 1):
        r = run_once(args.kind, args.profile, n, out, args.dry_run)
        total = sum(a["tokens"] for a in r["agents"])
        peak = max((a["peak"] for a in r["agents"]), default=0)
        print(
            f"{args.profile} {args.kind} #{n}: {r['seconds']}s hidden [{r['hidden']}] own [{r['own']}] "
            f"ruff [{r['ruff']}] commits {r['commits']} tokens {total} peak {peak}"
        )
        for a in r["agents"]:
            print(
                f"    {a['agent']:<9} turns {a['turns']:>3} tokens {a['tokens']:>7} peak {a['peak']:>6} {a.get('reason', '')}"
            )
    print(f"results: {out}")


if __name__ == "__main__":
    main()
