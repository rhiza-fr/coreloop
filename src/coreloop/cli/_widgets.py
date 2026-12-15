"""prompt-toolkit pieces of the terminal UI: the placeholder, the full-screen
transcript, and the question card's state."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from prompt_toolkit.data_structures import Point
from prompt_toolkit.formatted_text import ANSI, StyleAndTextTuples, to_formatted_text
from prompt_toolkit.layout import (
    UIContent,
    UIControl,
)
from prompt_toolkit.layout.processors import (
    Processor,
    Transformation,
    TransformationInput,
)
from prompt_toolkit.mouse_events import MouseEvent, MouseEventType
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
    bottom-aligned, scrolled with PgUp/PgDn and the mouse wheel."""

    def __init__(self, ui: ReplUI) -> None:
        self.ui = ui
        self.items: list[Callable[[], RenderableType]] = []
        self.offset = 0  # lines scrolled up from the bottom
        self._cache: dict[tuple[int, int, bool, bool], list[StyleAndTextTuples]] = {}
        self._height = 20

    def add(self, item: Callable[[], RenderableType]) -> None:
        self.items.append(item)

    def clear(self) -> None:
        self.items.clear()
        self._cache.clear()
        self.offset = 0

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
        lines = self.lines(width)
        n = len(lines)
        self.offset = min(self.offset, max(0, n - height))
        end = n - self.offset
        visible = lines[max(0, end - height) : end]
        pad: list[StyleAndTextTuples] = [[] for _ in range(height - len(visible))]
        shown = pad + visible
        return UIContent(
            get_line=lambda i: shown[i] if i < len(shown) else [],
            line_count=len(shown),
            cursor_position=Point(0, 0),
            show_cursor=False,
        )

    def mouse_handler(self, mouse_event: MouseEvent) -> None:
        if mouse_event.event_type == MouseEventType.SCROLL_UP:
            self.scroll(3)
        elif mouse_event.event_type == MouseEventType.SCROLL_DOWN:
            self.scroll(-3)
        else:
            return NotImplemented  # type: ignore[return-value]
        return None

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
