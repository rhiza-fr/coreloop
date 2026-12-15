"""ask_user: the model asks the user a question and waits for the answer.

The front end supplies the asker, ``async def asker(question, options) -> str | None``
(None: the user gave no answer). The ``core`` REPL shows a question card; without an
asker the tool tells the model that no one can be asked.
"""

from collections.abc import Awaitable, Callable
from typing import Any

from ..tool_registry import ToolInfo
from ._shared import _fail, _make_tool_info

UserAsker = Callable[[str, list[str]], Awaitable[str | None]]


class AskUser:
    """Holds the asker; ``ask_user`` is the tool function."""

    def __init__(self, asker: UserAsker | None = None) -> None:
        self.asker = asker

    async def ask_user(self, question: str, options: list[str] | None = None) -> str:
        """Ask the user a question and wait for the answer.

        Use this only when you need a decision or a fact from the user to go on. The
        user may not have followed your work: make the question self-contained, naming
        the file, option or decision it is about. Give options when there are a few
        clear answers; the user can always type their own.

        Parameters
        ----------
        question :
            The question, complete on its own.
        options :
            Short possible answers, at most 9.
        """
        if self.asker is None:
            return _fail("No one can be asked here: decide yourself and say what you assumed.")
        answer = await self.asker(question, list(options or [])[:9])
        if answer is None:
            return "The user dismissed the question without answering."
        return answer

    @staticmethod
    def of(agent: Any) -> "AskUser | None":
        """The ``AskUser`` behind the agent's ``ask_user`` tool, or None."""
        info = getattr(agent, "tools", {}).get("ask_user")
        owner = getattr(getattr(info, "fn", None), "__self__", None)
        return owner if isinstance(owner, AskUser) else None


def make_ask_tool(asker: UserAsker | None = None) -> ToolInfo:
    """Build the ``ask_user`` tool. *asker* can also be set later on ``AskUser.of(agent)``."""
    return _make_tool_info(AskUser(asker).ask_user, parallel_safe=False)
