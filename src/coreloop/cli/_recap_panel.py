"""The recap panel above the editor: after a run that used tools, once the user is
idle, the model writes the goal, what was done and an open question, and suggests the
next message (Tab takes it)."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from ..types import Message
from ._recap import RECAP_PROMPT, is_local, recap_rows

if TYPE_CHECKING:
    from ._tui import ReplUI

RECAP_DELAY = 3.0  # idle seconds after a run before the recap panel is written


class RecapPanel:
    """The panel's rows and suggestion, and the task writing them, for *ui*."""

    def __init__(self, ui: ReplUI) -> None:
        self.ui = ui
        self.rows: list[tuple[str, str]] = []  # (label, text), drawn by live_area()
        self.suggestion = ""  # the next message Tab puts in the empty editor
        self._task: asyncio.Task[None] | None = None

    def allowed(self) -> bool:
        """Whether the panel may be written: ``auto_recap`` is on, the endpoint is local,
        and no message is queued."""
        from ..profiles import get_config

        ui = self.ui
        if ui.queue or not get_config("ui.core.auto_recap", ui.repl.profile, True):
            return False
        return is_local(ui.agent.base_url)

    def wanted(self) -> bool:
        """Whether the run that just ended gets a recap: it finished and used tools."""
        agent = self.ui.agent
        end = agent.last_run
        if end is None or end.reason != "done" or not self.allowed():
            return False
        for m in reversed(agent.messages):
            if m.role == "user":
                break
            if m.tool_calls:
                return True
        return False

    def start(self) -> None:
        """Write the panel once the user has been idle for ``RECAP_DELAY`` seconds."""
        self._task = asyncio.create_task(self._write())

    async def _write(self) -> None:
        """Have the model write the panel; typing cancels it (``cancel``)."""
        ui = self.ui
        await asyncio.sleep(RECAP_DELAY)
        if ui.buffer.text:
            return
        history = ui.agent.messages
        ask = Message(role="user", content=RECAP_PROMPT)
        try:
            reply = await ui._side_request([*history, ask], retries=0)
        except Exception as exc:  # noqa: BLE001 (nobody asked for it: no error on screen)
            logging.getLogger("coreloop").debug("No recap: %s", exc)
            return
        rows = recap_rows(reply.content or "", history)
        if "Goal" not in dict(rows):  # no task yet ("what time is it?"): nothing to recap
            return
        self.suggestion = dict(rows).get("Next", "")
        self.rows = [r for r in rows if r[0] in ("Goal", "Done", "Question", "Edited")]
        ui.app.invalidate()

    def resumed(self) -> None:
        """Start the panel for a conversation just resumed, the moment its context is
        least obvious."""
        if any(m.role == "user" for m in self.ui.agent.messages) and self.allowed():
            self.start()

    def cancel(self) -> None:
        if self._task is not None:
            self._task.cancel()
            self._task = None

    def clear(self) -> None:
        self.cancel()
        self.rows, self.suggestion = [], ""
        self.ui.app.invalidate()
