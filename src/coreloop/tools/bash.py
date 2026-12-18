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
    NOT confine the command itself -- only its initial ``cwd``). A ``Permissions``
    hook also checks the paths the command names (see ``coreloop.permissions``).
*   Output is middle-truncated at a configurable char limit.
*   Timeout kills the entire process group (Unix) or process tree (Windows).
*   The call returns when the shell exits: children it leaves running (``cmd &``)
    do not hold it, though what they print within a short grace period is kept.
"""

import asyncio
import contextlib
import os
import re
import signal
import sys
from pathlib import Path, PureWindowsPath

from ..tool_registry import ToolInfo
from ._shared import _fail, _make_tool_info, _resolve_safe_strict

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

_DRAIN_GRACE = 1.0  # seconds to keep reading output after the shell exits
_KILL_GRACE = 5.0  # seconds to wait for a killed shell to exit


def make_bash_tool(
    root: str,
    *,
    max_chars: int | None = None,
    max_raw_bytes: int = 100 * 1024,
    default_timeout: float = 180,
    max_timeout: float = 300,
    dangerous_patterns: list[str] | None = None,
) -> ToolInfo:
    """Build a ``bash`` tool scoped to *root*.

    Parameters
    ----------
    root :
        Absolute path to the allowed root directory.  All commands and
        working-directory values are validated against this.
    max_chars :
        Output character cap before middle-truncation kicks in (default: only the
        agent's result cap).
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
        timeout: float | None = default_timeout,
        workdir: str | None = None,
    ) -> str:
        """Run a shell command with bash and return its combined stdout and stderr.

        Each call starts a new shell, so cd and variables do not carry over. On Windows
        this is Git Bash: use Unix syntax. A non-zero exit is reported on the first line
        as "Exit code: N". Commands get no input (stdin is empty). Very long output is
        shortened in the middle.

        Parameters
        ----------
        command :
            Shell command to run.
        timeout :
            Seconds before the command is killed.
        workdir :
            Directory to run the command in, inside the project root. Defaults to the root.
        """
        # --- dangerous command guard ---
        for pattern in _patterns:
            if pattern.search(command):
                return _fail(f"Error: command matches blocked pattern ({pattern.pattern!r})")

        # --- resolve working directory ---
        cwd = str(root_path)
        if workdir is not None:
            try:
                cwd = _resolve_safe_strict(workdir, root_path)
            except ValueError as exc:
                return _fail(f"Error: {exc}")

        # --- clamp timeout ---
        _timeout = min(float(timeout or default_timeout), max_timeout)

        # --- resolve bash executable ---
        executable = _resolve_bash()
        if executable is None:
            return _fail(_bash_not_found_hint())

        # --- spawn subprocess ---
        try:
            proc = await asyncio.create_subprocess_exec(
                executable,
                "-c",
                command,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                cwd=cwd,
                preexec_fn=_preexec_setpgid if sys.platform != "win32" else None,
            )
        except FileNotFoundError:
            return _fail("Error: bash not found on PATH")
        except OSError as exc:
            return _fail(f"Error: {exc}")

        # Wait for the shell, not for EOF: children it leaves running, or that
        # survive a kill, keep the pipe open and would hold the call.
        assert proc.stdout is not None
        buf = bytearray()
        reader = asyncio.create_task(_pump(proc.stdout, buf))
        timed_out = False
        try:
            try:
                await asyncio.wait_for(_exited(proc), timeout=_timeout)
            except TimeoutError:
                timed_out = True
                await _kill_process_group(proc)
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(_exited(proc), timeout=_KILL_GRACE)
            await asyncio.wait({reader}, timeout=_DRAIN_GRACE)
        finally:
            reader.cancel()
            if proc.returncode is None:  # cancelled: do not leave the command running
                await _kill_process_group(proc)
            # Stop reading from children still running; Process has no public close.
            transport = getattr(proc, "_transport", None)
            if transport is not None:
                transport.close()
        stdout = bytes(buf)

        # --- decode with raw byte cap ---
        raw = stdout[:max_raw_bytes]
        truncated_wire = len(stdout) > max_raw_bytes
        output = raw.decode("utf-8", errors="replace")

        # --- middle truncation ---
        if max_chars is not None and (truncated_wire or len(output) > max_chars):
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
        elif truncated_wire:
            output += (
                f"\n[Truncated: only the first {max_raw_bytes} of {len(stdout)} bytes kept. "
                f"Simplify the command or write output to a file.]"
            )

        if timed_out:  # keep what it printed: often enough to see where it stuck
            msg = (
                f"Error: command timed out after {_timeout:g}s. "
                "Try increasing timeout or simplifying the command."
            )
            output = output.rstrip("\n")
            return _fail(f"{msg}\nOutput before the timeout:\n{output}" if output else msg)

        # --- prepend exit code on failure ---
        exit_code = proc.returncode
        if exit_code != 0:
            output = f"Exit code: {exit_code}\n{output}"

        return output.rstrip("\n")

    info = _make_tool_info(bash, parallel_safe=False)
    info.parameters["properties"]["timeout"]["description"] = (
        f"Seconds before the command is killed (at most {max_timeout:g})."
    )
    return info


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


async def _exited(proc: asyncio.subprocess.Process) -> None:
    """Wait until the shell has exited.

    Not ``proc.wait()``: that also waits for the output pipe to close, which
    children the shell leaves running keep open.
    """
    while proc.returncode is None:
        await asyncio.sleep(0.05)


async def _pump(stream: asyncio.StreamReader, buf: bytearray) -> None:
    """Append everything read from *stream* to *buf* until EOF."""
    while chunk := await stream.read(65536):
        buf.extend(chunk)


async def _kill_process_group(proc: asyncio.subprocess.Process) -> None:
    """Terminate the process group, falling back to SIGKILL after 2 s.

    On Windows kills the process tree with ``taskkill /T``: ``proc.kill()``
    alone stops only Git Bash's launcher, leaving its ``bash.exe`` and the
    command's processes running.
    """
    if sys.platform == "win32":
        with contextlib.suppress(OSError):
            killer = await asyncio.create_subprocess_exec(
                "taskkill",
                "/F",
                "/T",
                "/PID",
                str(proc.pid),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await killer.wait()
        with contextlib.suppress(ProcessLookupError):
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
