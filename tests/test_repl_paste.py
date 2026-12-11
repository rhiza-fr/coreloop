"""The terminal line editor keeps a multi-line paste as one message."""

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from coreloop.cli import _run


async def _read(keys: str) -> str:
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        inp.send_text(keys)
        return await _run._prompt_session().prompt_async("You: ")


@pytest.mark.asyncio
async def test_bracketed_paste_is_one_message():
    text = await _read("\x1b[200~first line\r\nsecond line\x1b[201~\r")
    assert text == "first line\nsecond line"


@pytest.mark.asyncio
async def test_alt_enter_inserts_newline_and_enter_sends():
    assert await _read("a\x1b\rb\r") == "a\nb"
