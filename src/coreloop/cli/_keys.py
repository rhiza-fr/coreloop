"""The editor's key bindings, and the ``HOTKEYS`` list ``/hotkeys`` shows."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from prompt_toolkit.document import Document
from prompt_toolkit.filters import Condition
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent

from ._widgets import Answer

if TYPE_CHECKING:
    from ._tui import ReplUI

EFFORTS = ("none", "low", "medium", "high")
HOTKEYS = [
    ("Enter", "send (queued while the agent works)"),
    ("Alt+Enter, Ctrl+J, \\ Enter", "new line"),
    ("Tab", "complete a /command, its argument or an @file; take the suggested message"),
    ("Up / Down", "earlier input (prefix search)"),
    ("Esc", "interrupt the agent, or hide the recap"),
    ("Ctrl+C", "interrupt, else clear the input; twice on empty input quits"),
    ("Ctrl+D", "quit (on empty input)"),
    ("Shift+Tab", "cycle thinking effort: none, low, medium, high"),
    ("Ctrl+O", "expand or collapse tool output"),
    ("Ctrl+T", "show or hide the model's thinking"),
    ("Ctrl+L", "redraw the screen"),
    ("PgUp / PgDn, wheel", "scroll the conversation (full screen)"),
    ("mouse drag", "select text and copy it (full screen)"),
    ("!cmd", "run a shell command and give its output to the model"),
    ("!!cmd", "run a shell command, output shown only"),
    ("@path", "attach a file under the root to the message"),
]


def key_bindings(ui: ReplUI) -> KeyBindings:
    """The editor's keys (see ``HOTKEYS``), bound to *ui*."""
    kb = KeyBindings()
    card = Condition(lambda: ui._question is not None)
    asking = Condition(lambda: ui._question is not None and not ui._question.replying)
    replying = Condition(lambda: ui._question is not None and ui._question.replying)
    menu_selected = Condition(
        lambda: (
            ui.buffer.complete_state is not None
            and ui.buffer.complete_state.current_completion is not None
        )
    )

    @kb.add("enter", filter=~card & menu_selected)
    def _accept(event: KeyPressEvent) -> None:
        ui.buffer.complete_state = None  # keep the selected completion
        text = ui.buffer.text
        if text.startswith("/") and " " not in text.strip() and not text.endswith(" "):
            ui.submit()  # a complete command name runs at once

    @kb.add("enter", filter=~card & ~menu_selected)
    def _enter(event: KeyPressEvent) -> None:
        doc = ui.buffer.document
        if doc.text_before_cursor.endswith("\\") and doc.is_cursor_at_the_end:
            ui.buffer.delete_before_cursor()
            ui.buffer.insert_text("\n")
            return
        ui.submit()

    suggesting = Condition(
        lambda: bool(ui.recap.suggestion) and not ui.buffer.text and not ui.running
    )

    @kb.add("tab", filter=~card & suggesting)
    def _take_suggestion(event: KeyPressEvent) -> None:
        ui.buffer.insert_text(ui.recap.suggestion)

    @kb.add("escape", "enter", filter=~asking)
    @kb.add("c-j", filter=~asking)
    def _newline(event: KeyPressEvent) -> None:
        ui.buffer.insert_text("\n")

    @kb.add("escape", filter=~card, eager=False)
    def _escape(event: KeyPressEvent) -> None:
        if ui.buffer.complete_state is not None:
            ui.buffer.cancel_completion()
        elif ui.running:
            ui.interrupt()
        else:
            ui.recap.clear()

    @kb.add("c-c")
    def _ctrl_c(event: KeyPressEvent) -> None:
        if ui._question is not None:
            ui._answer(None)
        elif ui.running:
            ui.interrupt()
        elif ui.buffer.text:
            ui.buffer.reset()
        elif time.monotonic() - ui._ctrl_c_at < 2.0:
            ui.quit()
        else:
            ui._ctrl_c_at = time.monotonic()
            ui.notice("Press ctrl+c again to quit", 2.0)

    @kb.add("c-d", filter=~card)
    def _ctrl_d(event: KeyPressEvent) -> None:
        if not ui.buffer.text:
            ui.quit()
        else:
            ui.buffer.delete()

    @kb.add("s-tab", filter=~card)
    def _effort(event: KeyPressEvent) -> None:
        current = ui.effort()
        nxt = EFFORTS[(EFFORTS.index(current) + 1) % len(EFFORTS)] if current in EFFORTS else "low"
        ui.set_effort(nxt)
        ui.notice(f"Thinking effort: {nxt}", 1.5)

    # Inline, what is already printed stays in the terminal's scrollback as it is.
    later = "" if ui.fullscreen else " from now on"

    @kb.add("c-o")
    def _expand(event: KeyPressEvent) -> None:
        ui.expanded = not ui.expanded
        state = "expanded" if ui.expanded else "collapsed"
        ui.notice(f"Tool output {state}{later}", 1.5)
        if ui.expanded:
            ui._reprint_changed()

    @kb.add("c-t")
    def _thinking(event: KeyPressEvent) -> None:
        ui.show_thinking = not ui.show_thinking
        ui.notice(f"Thinking {'shown' if ui.show_thinking else 'hidden'}{later}", 1.5)
        if ui.show_thinking:
            ui._reprint_changed()

    @kb.add("c-l")
    def _redraw(event: KeyPressEvent) -> None:
        event.app.renderer.clear()

    @kb.add("pageup")
    def _page_up(event: KeyPressEvent) -> None:
        ui.transcript.scroll(max(1, ui.transcript._height - 2))

    @kb.add("pagedown")
    def _page_down(event: KeyPressEvent) -> None:
        ui.transcript.scroll(-max(1, ui.transcript._height - 2))

    # A question card: only a choice's key answers. Enter, typed just as the card
    # appears, must not, and other keys are swallowed.
    @kb.add("<any>", filter=asking)
    def _choose(event: KeyPressEvent) -> None:
        q = ui._question
        if q is not None and any(k == event.data.lower() for k, _ in q.choices):
            ui._answer(Answer(event.data.lower()))

    @kb.add("escape", filter=asking)
    def _ask_escape(event: KeyPressEvent) -> None:
        ui._answer(None)

    @kb.add("tab", filter=asking)
    def _start_reply(event: KeyPressEvent) -> None:
        q = ui._question
        if q is not None and q.reply:
            q.replying, q.saved = True, ui.buffer.text
            ui.buffer.reset()

    @kb.add("enter", filter=replying)
    def _send_reply(event: KeyPressEvent) -> None:
        if text := ui.buffer.text.strip():
            ui._answer(Answer("reply", text))

    @kb.add("escape", filter=replying, eager=False)
    def _stop_reply(event: KeyPressEvent) -> None:
        q = ui._question
        if q is not None and not q.choices:  # nothing to go back to: cancel
            ui._answer(None)
        elif q is not None:
            q.replying = False
            ui.buffer.reset(Document(q.saved))

    return kb
