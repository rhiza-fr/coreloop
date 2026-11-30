"""Example showing image input via Message.attachments.

ImagePart.from_path() embeds a local file as a data URI; ImagePart.from_url()
references one by URL. Attachments are sent as content parts after the text.
The model must support vision (qwen3.5, gemma4, llama3.2-vision, ...).

run this with

uv run examples/example18_images.py [image-path]
"""

import asyncio
import struct
import sys
import tempfile
import zlib
from pathlib import Path

from coreloop import Agent, ImagePart, Message


def _png(path: Path, rgb: tuple[int, int, int], size: int = 64) -> None:
    """Write a solid-colour PNG with the standard library only."""
    raw = b"".join(b"\x00" + bytes(rgb) * size for _ in range(size))

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


async def main(image: Path) -> None:
    agent = Agent(model="qwen3.5:9b")
    answer = await agent.ask(
        [
            Message(
                role="user",
                content="Describe this image in one short sentence.",
                attachments=[ImagePart.from_path(image)],
            )
        ]
    )
    print(answer)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        if len(sys.argv) > 1:
            target = Path(sys.argv[1])
        else:
            target = Path(tmp) / "green.png"
            _png(target, (20, 180, 60))
        try:
            asyncio.run(main(target))
        except KeyboardInterrupt:
            pass
