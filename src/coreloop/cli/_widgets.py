"""prompt-toolkit pieces of the terminal UI: the placeholder, the full-screen
transcript, and the question card's state."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from prompt_toolkit.data_structures import Point
from prompt_toolkit.formatted_text import ANSI, StyleAndTextTuples, to_formatted_text
from prompt_toolkit.formatted_text.utils import fragment_list_to_text
from prompt_toolkit.layout import (
    UIContent,
    UIControl,
)
from prompt_toolkit.layout.processors import (
    Processor,
    Transformation,
    TransformationInput,
)
from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType
from rich.console import RenderableType

from ._render import render_ansi

if TYPE_CHECKING:
    from ._tui import ReplUI


class Placeholder(Processor):
    """Grey hint text in the empty editor."""

    def __init__(self, text: Callable[[], str]) -> None:
        self.text = text

    def apply_transformation(self, transformation_input: TransformationInput) -> Transformation:
        ti = transformation_input
        if ti.document.text or ti.lineno != 0:
            return Transformation(ti.fragments)
        return Transformation([*ti.fragments, ("class:placeholder", self.text())])


class Transcript(UIControl):
    """The conversation in full-screen mode: Rich renderables drawn as ANSI lines,
    bottom-aligned, scrolled with PgUp/PgDn and the mouse wheel. A drag selects text and
    the release copies it (the app takes the mouse, so the terminal cannot select)."""

    def __init__(self, ui: ReplUI) -> None:
        self.ui = ui
        self.items: list[Callable[[], RenderableType]] = []
        self.offset = 0  # lines scrolled up from the bottom
        self._cache: dict[tuple[int, int, bool, bool], list[StyleAndTextTuples]] = {}
        self._height = 20
        self._width = 0
        self._top = 0  # line index of the pane's first row (negative when padded)
        self.dragging = False
        self._selection: tuple[tuple[int, int], tuple[int, int]] | None = None  # (line, col)

    def add(self, item: Callable[[], RenderableType]) -> None:
        self.items.append(item)

    def clear(self) -> None:
        self.items.clear()
        self._cache.clear()
        self.offset = 0
        self._selection = None

    def lines(self, width: int) -> list[StyleAndTextTuples]:
        out: list[StyleAndTextTuples] = []
        state = (self.ui.expanded, self.ui.show_thinking)
        for i, item in enumerate(self.items):
            key = (i, width, *state)
            if key not in self._cache:
                self._cache[key] = [
                    to_formatted_text(ANSI(line)) for line in render_ansi(item(), width)
                ]
            out.extend(self._cache[key])
        return out

    def scroll(self, delta: int) -> None:
        self.offset = max(0, self.offset + delta)

    def create_content(self, width: int, height: int) -> UIContent:
        self._height = height
        if width != self._width:  # lines re-wrap: the selection no longer fits them
            self._width, self._selection = width, None
        lines = self.lines(width)
        n = len(lines)
        self.offset = min(self.offset, max(0, n - height))
        end = n - self.offset
        self._top = end - height
        visible = [
            self._highlight(i, line)
            for i, line in enumerate(lines[max(0, end - height) : end], max(0, end - height))
        ]
        pad: list[StyleAndTextTuples] = [[] for _ in range(height - len(visible))]
        shown = pad + visible
        return UIContent(
            get_line=lambda i: shown[i] if i < len(shown) else [],
            line_count=len(shown),
            cursor_position=Point(0, 0),
            show_cursor=False,
        )

    def mouse_handler(self, mouse_event: MouseEvent) -> None:
        kind, pos = mouse_event.event_type, mouse_event.position
        if kind == MouseEventType.SCROLL_UP:
            self.scroll(3)
        elif kind == MouseEventType.SCROLL_DOWN:
            self.scroll(-3)
        elif kind == MouseEventType.MOUSE_DOWN and mouse_event.button == MouseButton.LEFT:
            at = self._at(pos.x, pos.y)
            self._selection, self.dragging = (at, at), True
        elif kind == MouseEventType.MOUSE_MOVE and self.dragging and self._selection:
            self._selection = (self._selection[0], self._at(pos.x, pos.y))
        elif kind == MouseEventType.MOUSE_UP and self.dragging:
            self.dragging = False
            text = self.selected_text()
            if text:
                self.ui.copy(text)
                self.ui.notice(f"Copied {len(text)} characters")
            else:
                self._selection = None
        else:
            return NotImplemented  # type: ignore[return-value]
        return None

    def _at(self, x: int, y: int) -> tuple[int, int]:
        """The (line, column) under the pane's row *y*, column *x*; rows below the pane
        (a drag over the editor) count as its last row."""
        y = min(max(y, 0), self._height - 1)
        return max(0, self._top + y), max(0, x)

    def _span(self, i: int) -> tuple[int, int] | None:
        """The selected columns of line *i*, end exclusive, or None."""
        if self._selection is None:
            return None
        (l1, c1), (l2, c2) = sorted(self._selection)
        if (l1, c1) == (l2, c2) or not l1 <= i <= l2:
            return None
        return (c1 if i == l1 else 0, c2 + 1 if i == l2 else 1 << 30)

    def _highlight(self, i: int, line: StyleAndTextTuples) -> StyleAndTextTuples:
        span = self._span(i)
        if span is None:
            return line
        out: StyleAndTextTuples = []
        col = 0
        for style, text, *_ in line:
            for ch in text:
                out.append((f"{style} reverse" if span[0] <= col < span[1] else style, ch))
                col += 1
        return out

    def selected_text(self) -> str:
        """The selection as plain text, trailing spaces and blank lines dropped."""
        if self._selection is None:
            return ""
        lines = self.lines(self._width)
        first, last = sorted(line for line, _ in self._selection)
        out = []
        for i in range(first, min(last + 1, len(lines))):
            span = self._span(i)
            if span is not None:
                out.append(fragment_list_to_text(lines[i])[span[0] : span[1]].rstrip())
        return "\n".join(out).strip("\n")

    def is_focusable(self) -> bool:
        return False


@dataclass(frozen=True)
class Answer:
    """The answer to ``ReplUI.ask``: a choice's key, or ``"reply"`` with the typed *text*."""

    key: str
    text: str = ""


@dataclass
class Question:
    """The question card above the editor, while ``ReplUI.ask`` waits."""

    text: str
    choices: tuple[tuple[str, str], ...]  # (key, label); a key is one character
    reply: bool  # whether Tab switches the editor to typing a reply
    future: asyncio.Future[Answer | None]
    replying: bool = False
    saved: str = ""  # what the editor held, put aside while a reply is typed
