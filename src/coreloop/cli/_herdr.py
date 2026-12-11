"""Herdr agent-state reporting (https://herdr.dev/docs/add-herdr-support/).

When the CLI runs inside a herdr pane (``HERDR_ENV=1``), report the REPL's
state through the ``$HERDR_BIN_PATH`` CLI so herdr can show it in the
sidebar and ``herdr agent wait`` can block on it.  Outside herdr every call
is a no-op.

Reports are spawned with ``subprocess.Popen`` and never awaited: the REPL
blocks the event loop in ``typer.prompt`` (piped stdin), so an asyncio task would not run
until the user pressed enter.  Each report carries ``--seq`` set to
``time.time_ns()``, bumped past the previous value when the clock has not
advanced (``time_ns`` ticks every ~16 ms on Windows before Python 3.13); herdr drops any report whose seq is not higher than the
last one accepted, so reports that arrive out of order resolve to the latest.
Failures are ignored so herdr can never slow or break the agent.
"""

import os
import subprocess
import time

_SOURCE = "coreloop"
_AGENT = "coreloop"
_RELEASE_TIMEOUT = 1.0
_last_seq = 0


def _next_seq() -> int:
    """Wall-clock nanoseconds, strictly greater than the previous seq."""
    global _last_seq
    _last_seq = max(time.time_ns(), _last_seq + 1)
    return _last_seq


def _target() -> tuple[str, str] | None:
    """Return ``(bin_path, pane_id)`` when running inside herdr, else None."""
    if os.environ.get("HERDR_ENV") != "1":
        return None
    bin_path = os.environ.get("HERDR_BIN_PATH")
    pane_id = os.environ.get("HERDR_PANE_ID")
    if not bin_path or not pane_id or not os.environ.get("HERDR_SOCKET_PATH"):
        return None
    return bin_path, pane_id


def _send(command: str, *args: str, wait: bool = False) -> None:
    target = _target()
    if target is None:
        return
    bin_path, pane_id = target
    argv = [
        bin_path, "pane", command, pane_id,
        "--source", _SOURCE, "--agent", _AGENT, "--seq", str(_next_seq()),
        *args,
    ]  # fmt: skip
    try:
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if wait:
            proc.wait(timeout=_RELEASE_TIMEOUT)
    except (OSError, subprocess.SubprocessError):
        pass


def report(state: str) -> None:
    """Report ``working``, ``idle`` or ``blocked`` for this pane."""
    _send("report-agent", "--state", state)


def release() -> None:
    """Clear this agent from the pane.  Waits briefly, since the process is exiting."""
    _send("release-agent", wait=True)
