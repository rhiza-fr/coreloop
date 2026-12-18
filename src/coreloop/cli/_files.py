"""``@path`` mentions: the files under the root, and attaching them to a message."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

from ._render import approx_tokens

_MENTION = re.compile(r'(?<![^\s(])@(?:"([^"]+)"|([^\s"]+))')
_MAX_ATTACH = 200_000
_MAX_FILES = 20_000
_SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", ".mypy_cache", ".ruff_cache"}


def list_files(root: Path) -> list[str]:
    """Files under *root* as ``/``-separated relative paths (``rg --files`` when
    available, so .gitignore applies), at most ``_MAX_FILES``."""
    rg = shutil.which("rg")
    if rg:
        try:
            out = subprocess.run(
                [rg, "--files", "--hidden", *(f"--glob=!{d}" for d in sorted(_SKIP_DIRS))],
                check=False,
                cwd=root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=3,
                stdin=subprocess.DEVNULL,
            ).stdout
            return [line.replace("\\", "/") for line in out.splitlines()[:_MAX_FILES]]
        except (OSError, subprocess.TimeoutExpired):
            pass
    files: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        rel = Path(dirpath).relative_to(root).as_posix()
        files.extend(f if rel == "." else f"{rel}/{f}" for f in filenames)
        if len(files) >= _MAX_FILES:
            break
    return files[:_MAX_FILES]


def _path_like(word: str) -> bool:
    """Whether an ``@word`` looks like a file (a separator or an extension), not a name."""
    return "/" in word or "\\" in word or re.search(r"\.\w", word) is not None


def expand_mentions(text: str, root: Path) -> tuple[str, list[str]]:
    """*text* with each ``@path`` (``@"a b.txt"`` for a name with spaces) naming a file
    under *root* attached at the end as a ``<file>`` block; also returns a line per file
    mention for the user: what was attached and roughly how many tokens it costs, or why
    it was not attached. Other ``@words`` stay as typed, without a line."""
    blocks: list[str] = []
    notes: list[str] = []
    seen: set[str] = set()
    root = root.resolve()
    for m in _MENTION.finditer(text):
        quoted = m.group(1)
        rel = quoted if quoted is not None else m.group(2).rstrip(".,;:!?)")
        if rel in seen:
            continue
        seen.add(rel)
        path = (root / rel).resolve()
        why = None
        if not path.is_relative_to(root):
            why = "outside the root"
        elif path.is_dir():
            why = "a directory"
        elif not path.is_file():
            why = "no such file under the root"
        else:
            try:
                size = path.stat().st_size
                with path.open("rb") as f:
                    data = f.read(_MAX_ATTACH).decode("utf-8", errors="replace")
            except OSError as exc:
                why = exc.strerror or "unreadable"
        if why is not None:
            if quoted is not None or _path_like(rel) or path.exists():
                notes.append(f"not attached: {rel} ({why})")
            continue
        note = f"attached {rel} ({approx_tokens(len(data))}"
        if size > _MAX_ATTACH:
            note += f", only the first {round(_MAX_ATTACH / 1024)} KB of {round(size / 1024)} KB"
        notes.append(note + ")")
        blocks.append(f'<file path="{rel}">\n{data}\n</file>')
    if not blocks:
        return text, notes
    return text + "\n\n" + "\n\n".join(blocks), notes
