"""edit.py -- atomic string-replace edit tool for text files."""

import asyncio
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path

from ..tool_registry import ToolInfo
from ._shared import _fail, _fmt_size, _make_tool_info, _resolve_safe, _resolve_safe_strict


def make_edit_tool(
    root: str, *, max_bytes: int = 10 * 1024 * 1024, extra_roots: Sequence[Path] = ()
) -> ToolInfo:
    """Build an edit tool scoped to *root* (and *extra_roots*) with an atomic write via a
    temp file."""
    root_path = Path(root).resolve()

    async def edit(
        path: str,
        old_text: str,
        new_text: str,
    ) -> str:
        """Use this for a small change to a long file: replace one exact piece of text.

        To create a file or replace a short file's whole content, use write instead.
        If write is not available, pass an empty old_text to create a new file.

        Parameters
        ----------
        path :
            Path to the file, relative to the root or absolute inside it.
        old_text :
            Exact text to replace, including indentation. It must appear exactly once in the
            file. Empty creates the file, only when it does not exist yet.
        new_text :
            Text to put in its place.
        """
        if not old_text:
            try:
                safe = _resolve_safe(path, root_path, extra_roots)
            except ValueError as exc:
                return _fail(f"Error: {exc}")
            if not Path(safe).exists():
                try:
                    Path(safe).parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.NamedTemporaryFile(
                        "w",
                        dir=Path(safe).parent,
                        delete=False,
                        encoding="utf-8",
                        newline="",
                        suffix=".tmp",
                    ) as tmp:
                        tmp.write(new_text)
                        tmp_path = tmp.name
                    os.replace(tmp_path, safe)
                except OSError as exc:
                    return _fail(f"Error: cannot create {path!r}: {exc}")
                return f"Created {path!r}"
            # file exists and old_text is empty -- fall through to the empty-file check below
        else:
            try:
                safe = _resolve_safe_strict(path, root_path, extra_roots)
            except ValueError as exc:
                return _fail(f"Error: {exc}")

        try:
            file_size = Path(safe).stat().st_size
        except OSError as exc:
            return _fail(f"Error: cannot stat {path!r}: {exc}")

        if file_size > max_bytes:
            return _fail(
                f"Error: {path!r} is too large to edit "
                f"({_fmt_size(file_size)} > {_fmt_size(max_bytes)})"
            )

        def _read_all() -> str:
            with open(safe, encoding="utf-8", errors="strict", newline="") as f:
                return f.read()

        try:
            content = await asyncio.to_thread(_read_all)
        except UnicodeDecodeError:
            return _fail(f"Error: {path!r} contains non-UTF-8 bytes; cannot edit")
        except OSError as exc:
            return _fail(f"Error: cannot read {path!r}: {exc}")

        # Match and write a CRLF file in LF form, then restore its line endings.
        crlf = "\r\n" in content and "\n" not in content.replace("\r\n", "")
        if crlf:
            content = content.replace("\r\n", "\n")
            old_text = old_text.replace("\r\n", "\n")
            new_text = new_text.replace("\r\n", "\n")

        if not old_text:
            if content:
                return _fail(
                    f"Error: {path!r} already has content. "
                    "Pass old_text with the exact text to replace. "
                    "Empty old_text only works for creating new files. "
                    "To replace the whole file, use the write tool if it is available."
                )
            idx = 0
        else:
            if old_text not in content:
                return _fail(f"Error: old_text not found in {path!r}")

            count = content.count(old_text)

            if count == 1:
                idx = content.find(old_text)
            else:
                return _fail(
                    f"Error: old_text {old_text!r} appears {count} times in "
                    f"{path!r}. Use a longer, unique excerpt as old_text."
                )

        new_content = content[:idx] + new_text + content[idx + len(old_text) :]
        if crlf:
            new_content = new_content.replace("\n", "\r\n")

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                dir=Path(safe).parent,
                delete=False,
                encoding="utf-8",
                newline="",
                suffix=".tmp",
            ) as tmp:
                tmp.write(new_content)
                tmp_path = tmp.name
            os.replace(tmp_path, safe)
        except OSError as exc:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            return _fail(f"Error: cannot write {path!r}: {exc}")

        return f"Replaced 1 occurrence in {path!r}"

    return _make_tool_info(edit, parallel_safe=False)
