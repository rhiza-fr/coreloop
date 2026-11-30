"""Example showing tool policy hooks -- rewrite, deny, answer from cache, fail closed.

on_before_tool returns a ToolDecision:

  None            run the tool as called
  Rewrite(args)   run it with these arguments instead (validated against the schema)
  Deny(reason)    skip it; the LLM gets an error result
  str/ToolResult  skip it; the LLM gets this result

Hooks fail safe by default: an exception in a hook is logged and ignored, and
one raised in on_before_tool denies the call. For a hook that must not be
skipped, such as an audit log, set critical = True: its exceptions end the run
with HookError. Raising HookError yourself does the same from any hook.

The agent works in a throwaway directory, so its edits are harmless.

run this with

uv run examples/example22_policy.py
"""

import asyncio
import json
import tempfile
from pathlib import Path
from typing import Any

from coreloop import (
    Agent,
    AgentHooks,
    Deny,
    HookError,
    Rewrite,
    ToolCall,
    ToolDecision,
    ToolResult,
)

MODEL = "qwen3.5:9b"
MAX_LINES = 40


class Guard(AgentHooks):
    """Cap read sizes, allow edits to notes.md only, and answer repeated reads from a cache."""

    def __init__(self) -> None:
        self.cache: dict[str, str] = {}

    async def on_before_tool(
        self, agent: Agent, name: str, args: dict[str, Any], call: ToolCall
    ) -> ToolDecision:
        if name == "edit":
            if Path(args["path"]).name != "notes.md":
                print(f"  deny    edit {args['path']}")
                return Deny("only notes.md may be edited")
            self.cache.clear()  # files may change
            return None
        if name == "read":
            capped = {**args, "limit": min(args.get("limit") or MAX_LINES, MAX_LINES)}
            key = json.dumps([name, capped], sort_keys=True)
            if key in self.cache:
                print(f"  cached  read {capped}")
                return ToolResult(content=self.cache[key], data={"cached": True})
            if capped != args:
                print(f"  rewrite read {args} -> {capped}")
                return Rewrite(capped)
        return None

    async def on_after_tool(
        self, agent: Agent, name: str, args: dict[str, Any], result: str, call: ToolCall
    ) -> str | ToolResult | None:
        if name == "read":  # args are the ones the tool ran with, after Rewrite
            self.cache[json.dumps([name, args], sort_keys=True)] = result
        return None


class Audit(AgentHooks):
    """Log every tool call before it runs. critical: if logging fails, the run must end."""

    critical = True

    def __init__(self, path: Path) -> None:
        self.path = path

    async def on_before_tool(
        self, agent: Agent, name: str, args: dict[str, Any], call: ToolCall
    ) -> ToolDecision:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"run": agent.run_id, "tool": name, "args": args}) + "\n")
        return None


def make_workspace(root: Path) -> None:
    lines = [f"2026-11-30 08:{i // 60:02d}:{i % 60:02d} INFO request {i} ok" for i in range(200)]
    for i in (12, 57, 140):
        lines[i] = f"2026-11-30 08:{i // 60:02d}:{i % 60:02d} ERROR request {i} timed out"
    (root / "app.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (root / "config.toml").write_text("debug = false\n", encoding="utf-8")
    (root / "notes.md").write_text("# Notes\n", encoding="utf-8")


async def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root)
        audit_log = root / "audit.jsonl"

        print("=== Guard + Audit ===")
        agent = Agent(
            model=MODEL,
            tools=["ls", "read", "edit"],
            root=root,
            hooks=[Audit(audit_log), Guard()],  # audit first: it sees every call
        )
        answer = await agent.ask(
            "Find the ERROR lines in app.log (read it in pages; it has 200 lines), then read "
            "its first page again to double-check. Append a one-line summary to notes.md, "
            "and set debug = true in config.toml."
        )
        print(answer)
        print("\nnotes.md:", (root / "notes.md").read_text(encoding="utf-8"))
        print("config.toml:", (root / "config.toml").read_text(encoding="utf-8"))
        print(f"audit log: {len(audit_log.read_text(encoding='utf-8').splitlines())} calls")

        print("\n=== a critical hook that fails ends the run ===")
        agent = Agent(
            model=MODEL,
            tools=["ls"],
            root=root,
            hooks=Audit(root),  # a directory, so writing the log fails
        )
        try:
            await agent.ask("List the files here.")
        except HookError as exc:
            print(f"HookError: {exc}")
        if agent.last_run:
            print(f"ended: {agent.last_run.reason}")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
