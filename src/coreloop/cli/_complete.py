"""Completion in the editor: slash commands, their arguments and ``@path`` files."""

from __future__ import annotations

import re
import time
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

from prompt_toolkit.completion import CompleteEvent, Completer, Completion
from prompt_toolkit.document import Document
from prompt_toolkit.formatted_text import StyleAndTextTuples

from ._files import list_files

if TYPE_CHECKING:
    from ._tui import ReplUI

_FILE_CACHE_SECONDS = 15.0
_ARG_HINT = re.compile(r"(/[\w-]+)((?: [<\[][^>\]]+[>\]])+)")


def command_hint(name: str, doc: str) -> str:
    """The argument part of a docstring's ``/name <arg>`` usage, e.g. ``<name>``."""
    for m in _ARG_HINT.finditer(doc):
        if m.group(1) == name:
            hint = m.group(2).strip()
            return hint if len(hint) <= 18 else hint[:17] + "\u2026"
    return ""


class ReplCompleter(Completer):
    """Slash commands (with live state as their description), their arguments, and
    ``@path`` file mentions under the root."""

    def __init__(self, ui: ReplUI) -> None:
        self.ui = ui
        self._files: list[str] = []
        self._files_at = 0.0
        self._files_root = ""

    def get_completions(
        self, document: Document, complete_event: CompleteEvent
    ) -> Iterator[Completion]:
        text = document.text_before_cursor
        if text.startswith("/") and "\n" not in text:
            name, space, arg = text.partition(" ")
            if not space:
                yield from self._commands(name.lower())
            else:
                yield from self.ui.arg_completions(name.lower(), arg, complete_event)
            return
        m = re.search(r'(?:^|\s)@("[^"]*|[^\s"]*)$', text)
        if m:
            yield from self._mentions(m.group(1))

    def _commands(self, word: str) -> Iterator[Completion]:
        rows = self.ui.command_rows()
        prefix = [r for r in rows if r[0].startswith(word)]
        inner = [r for r in rows if word[1:] and word[1:] in r[0] and r not in prefix]
        for name, hint, meta in prefix + inner:
            display: StyleAndTextTuples = [("", name)]
            if hint:
                display.append(("class:placeholder", " " + hint))
            yield Completion(name, start_position=-len(word), display=display, display_meta=meta)

    def _file_list(self) -> list[str]:
        root = str(self.ui.root)
        now = time.monotonic()
        if root == self._files_root and now - self._files_at < _FILE_CACHE_SECONDS:
            return self._files
        self._files = list_files(Path(root))
        self._files_at, self._files_root = now, root
        return self._files

    def _mentions(self, word: str) -> Iterator[Completion]:
        needle = word.lstrip('"').lower().replace("\\", "/")
        files = self._file_list()
        hits = [f for f in files if needle in f.lower()] if needle else files
        hits.sort(key=lambda f: (not f.lower().rsplit("/", 1)[-1].startswith(needle), len(f), f))
        for f in hits[:50]:
            text = f'"{f}" ' if " " in f else f + " "  # expand_mentions reads @"a b.txt"
            yield Completion(text, start_position=-len(word), display=f)
