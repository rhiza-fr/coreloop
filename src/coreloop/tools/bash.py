"""bash.py -- run shell commands via bash with best-effort guardrails.

Uses ``asyncio.create_subprocess_exec`` (matching ``grep.py``'s pattern)
with ``bash -c`` for portable command execution.

This is NOT a sandbox. Commands run with the host user's full privileges and can
read, write, or delete anything that account can reach, and make network calls.
The guardrails below reduce obvious accidents; they are not a security boundary.

Guardrails:

*   A small blocklist rejects a few catastrophic patterns (``rm -rf /``, ``mkfs``,
    fork bombs, ...). Trivial variants intentionally slip through -- treat it as a
    speed bump, not a fence.
*   The working directory is validated to stay inside the allowed root (this does
    NOT confine the command itself -- only its initial ``cwd``).
*   Output is middle-truncated at a configurable char limit.
*   Timeout kills the entire process group (Unix) or the process (Windows).
"""

import asyncio
import os
import re
import signal
import sys
from pathlib import Path, PureWindowsPath

from ..tool_registry import ToolInfo
from ._shared import _make_tool_info, _resolve_safe_strict

DEFAULT_DANGEROUS_PATTERNS: list[str] = [
    # rm -rf (any flag order/combo containing r or f) targeting the filesystem
    # root or a top-level dir: /, /etc, /home, /tmp/ ... Deliberately does NOT
    # match deeper paths like /tmp/build so ordinary recursive deletes still work.
    r"\brm\s+-\w*[rf]\w*\s+/\w*/?(?:\s|$)",
    r"\bdd\s+if=",
    r">\s*/dev/sd",
    r":\(\)\s*\{",
    r"\bmkfs\.",
    r"\bmkswap\b",
    r"chmod\s+777\s+/",
    r">\s*/dev/sda",
]


def make_bash_tool(
    root: str,
    *,
    max_chars: int = 10_000,
    max_raw_bytes: int = 100 * 1024,
    default_timeout: int = 180,
    max_timeout: int = 300,
    dangerous_patterns: list[str] | None = None,
) -> ToolInfo:
    """Build a ``bash`` tool scoped to *root*.

    Parameters
    ----------
    root :
        Absolute path to the allowed root directory.  All commands and
        working-directory values are validated against this.
    max_chars :
        Output character cap before middle-truncation kicks in.
    """
    root_path = Path(root).resolve()
    _patterns = [
        re.compile(p)
        for p in (
            dangerous_patterns if dangerous_patterns is not None else DEFAULT_DANGEROUS_PATTERNS
        )
    ]

    async def bash(
        command: str,
        timeout: int | None = default_timeout,
        workdir: str | None = None,
    ) -> str:
        """Run a shell command with bash and return its combined stdout and stderr.

        Very long output is shortened in the middle.

        Parameters
        ----------
        command :
            Shell command to run.
        timeout :
            Seconds before the command is killed (at most 300).
        workdir :
            Directory to run the command in, inside the project root. Defaults to the root.
        """
        # --- dangerous command guard ---
        for pattern in _patterns:
            if pattern.search(command):
                return f"Error: command matches blocked pattern ({pattern.pattern!r})"

        # --- resolve working directory ---
        cwd = str(root_path)
        if workdir is not None:
            try:
                cwd = _resolve_safe_strict(workdir, root_path)
            except ValueError as exc:
                return f"Error: {exc}"

        # --- clamp timeout ---
        _timeout = min(int(timeout or default_timeout), max_timeout)

        # --- resolve bash executable ---
        executable = _resolve_bash()
        if executable is None:
            return _bash_not_found_hint()

        # --- spawn subprocess ---
        try:
            proc = await asyncio.create_subprocess_exec(
                executable,
                "-c",
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                cwd=cwd,
                preexec_fn=_preexec_setpgid if sys.platform != "win32" else None,
            )
            try:
                stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=_timeout)
            except TimeoutError:
                _kill_process_group(proc)
                await proc.communicate()
                return (
                    f"Error: command timed out after {_timeout}s. "
                    "Try increasing timeout or simplifying the command."
                )
        except FileNotFoundError:
            return "Error: bash not found on PATH"
        except OSError as exc:
            return f"Error: {exc}"

        # --- decode with raw byte cap ---
        raw = stdout[:max_raw_bytes]
        truncated_wire = len(stdout) > max_raw_bytes
        output = raw.decode("utf-8", errors="replace")

        # --- middle truncation ---
        if truncated_wire or len(output) > max_chars:
            total = len(stdout)
            head_len = max_chars * 4 // 10
            tail_len = max_chars * 4 // 10
            head = output[:head_len]
            tail = output[-tail_len:] if tail_len > 0 else ""
            output = (
                f"{head}\n"
                f"[Truncated: first {head_len} and last {tail_len} "
                f"chars of {total} total chars shown. "
                f"Simplify the command or write output to a file.]\n"
                f"{tail}"
            )

        # --- prepend exit code on failure ---
        exit_code = proc.returncode
        if exit_code != 0:
            output = f"Exit code: {exit_code}\n{output}"

        return output.rstrip("\n")

    return _make_tool_info(bash, parallel_safe=False)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _preexec_setpgid() -> None:
    """Create a new process group so we can kill the whole tree on timeout.

    Used as ``preexec_fn`` argument to ``create_subprocess_exec`` on Unix.
    No-op on Windows (``None`` is passed instead).
    """
    setpgrp = getattr(os, "setpgrp", None)
    if setpgrp is not None:
        setpgrp()


def _kill_process_group(proc: asyncio.subprocess.Process) -> None:
    """Terminate the process group, falling back to SIGKILL after 2 s.

    On Windows falls back to ``proc.kill()`` immediately.
    """
    if sys.platform == "win32":
        proc.kill()
        return

    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        proc.kill()
        return

    # --- async-safe SIGKILL timer ---
    def _force_kill() -> None:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, OSError):
            pass

    import threading

    threading.Timer(2.0, _force_kill).start()


def _resolve_bash() -> str | None:
    """Return the path to a usable ``bash`` executable, or ``None``.

    On Windows this is Git Bash, never the WSL launcher (``System32\\bash.exe``
    or the ``WindowsApps`` alias), which is often first on PATH: WSL runs
    commands in a Linux VM with its own uv, ssh keys, PATH and ``/mnt/<drive>``
    paths, not in the Windows environment the agent was started from.
    """
    import shutil

    if sys.platform != "win32":
        return shutil.which("bash")

    # 1. Git Bash next to git.exe on PATH (<Git>\cmd\git.exe or <Git>\mingw64\bin\git.exe)
    git = shutil.which("git")
    if git:
        for parent in Path(git).resolve().parents:
            candidate = parent / "bin" / "bash.exe"
            if candidate.exists():
                return str(candidate)

    # 2. Common Git for Windows install paths
    candidates = [
        r"C:\Program Files\Git\bin\bash.exe",
        r"C:\Program Files (x86)\Git\bin\bash.exe",
        str(Path.home() / "AppData" / "Local" / "Programs" / "Git" / "bin" / "bash.exe"),
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            return candidate

    # 3. Any other bash on PATH (MSYS2, Cygwin), skipping the WSL launchers
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        exe = shutil.which("bash", path=directory) if directory else None
        if exe and not _is_wsl_launcher(exe):
            return exe

    return None


def _is_wsl_launcher(exe: str) -> bool:
    """True for the WSL ``bash.exe`` in System32 or the WindowsApps alias."""
    parts = {p.lower() for p in PureWindowsPath(exe).parts}
    return "system32" in parts or "windowsapps" in parts


def _bash_not_found_hint() -> str:
    """Return a user-friendly error message when bash cannot be found."""
    if sys.platform == "win32":
        return (
            "Error: bash not found. "
            "Install Git for Windows (winget install Git.Git) or "
            "ensure bash.exe is on PATH."
        )
    return (
        "Error: bash not found on PATH. Install bash (apt install bash, brew install bash, etc.)."
    )
