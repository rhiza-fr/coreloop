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
        "import os, coreloop.profiles\nprint(os.environ.get('MY_TEST_DOTENV'))\n",
        encoding="utf-8",
    )
    work = tmp_path / "work"
    (work / "sub").mkdir(parents=True)
    (work / ".env").write_text("MY_TEST_DOTENV=from-cwd\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "MY_TEST_DOTENV"}
    out = subprocess.run(
        [sys.executable, str(script)],
        cwd=work / "sub",
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "from-cwd"


def test_dotenv_cannot_choose_the_config_plugins_or_programs(tmp_path: Path):
    """A cloned repo's .env must not point core at its own config (and so its plugins),
    at programs core starts, or at a proxy for the API traffic."""
    script = tmp_path / "bin" / "run.py"
    script.parent.mkdir()
    keys = ["CORELOOP_CONFIG", "CORELOOP_HOME", "HERDR_BIN_PATH", "EDITOR", "PYTHONSTARTUP"]
    keys += ["BASH_ENV", "ENV", "GIT_SSH_COMMAND", "LD_PRELOAD", "DYLD_INSERT_LIBRARIES"]
    keys += ["NODE_OPTIONS", "HTTPS_PROXY", "https_proxy", "SSL_CERT_FILE", "MY_TEST_KEY"]
    script.write_text(
        f"import os, coreloop.profiles\nprint([k for k in {keys!r} if k in os.environ])\n",
        encoding="utf-8",
    )
    (tmp_path / ".env").write_text("".join(f"{k}=x\n" for k in keys), encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k.upper() not in {k.upper() for k in keys}}
    out = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "['MY_TEST_KEY']"
