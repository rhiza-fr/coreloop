"""The operating system: ``!cmd`` shell commands and the clipboard."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


def run_shell(cmd: str, root: Path, timeout: float = 120.0) -> tuple[int, str]:
    """Run *cmd* in *root* with bash (Git Bash on Windows) or the system shell."""
    from ..tools.bash import _resolve_bash

    bash = _resolve_bash()
    argv: list[str] | str = [bash, "-c", cmd] if bash else cmd
    try:
        proc = subprocess.run(
            argv,
            check=False,
            shell=bash is None,
            cwd=root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        return 124, f"timed out after {timeout:.0f}s"
    except OSError as exc:
        return 127, str(exc)
    return proc.returncode, proc.stdout + proc.stderr


def copy_os(text: str) -> bool:
    """Copy with the platform's clipboard tool, if there is one."""
    if sys.platform == "win32":
        cmds = [["clip"]]
        data = text.encode("utf-16-le")  # clip takes UTF-16 as Unicode; a BOM would be kept
    elif sys.platform == "darwin":
        cmds = [["pbcopy"]]
        data = text.encode()
    else:
        cmds = [["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "-ib"]]
        data = text.encode()
    for argv in cmds:
        if shutil.which(argv[0]):
            try:
                subprocess.run(argv, input=data, check=True, timeout=5)
                return True
            except (OSError, subprocess.SubprocessError):
                continue
    return False
