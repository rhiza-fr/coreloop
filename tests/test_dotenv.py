"""A .env file is read from the directory core runs in (or a parent), not from where
coreloop is installed."""

import os
import subprocess
import sys
from pathlib import Path


def test_dotenv_is_read_from_the_working_directory(tmp_path: Path):
    # A script file, like the core entry point: python -c makes python-dotenv use the
    # working directory anyway.
    script = tmp_path / "bin" / "run.py"
    script.parent.mkdir()
    script.write_text(
        "import os, coreloop.profiles\nprint(os.environ.get('CORELOOP_TEST_DOTENV'))\n",
        encoding="utf-8",
    )
    work = tmp_path / "work"
    (work / "sub").mkdir(parents=True)
    (work / ".env").write_text("CORELOOP_TEST_DOTENV=from-cwd\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "CORELOOP_TEST_DOTENV"}
    out = subprocess.run(
        [sys.executable, str(script)],
        cwd=work / "sub",
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "from-cwd"
