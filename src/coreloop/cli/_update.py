"""``core update``: find how coreloop was installed and upgrade it the same way."""

import importlib.util
import itertools
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname

import httpx

from .. import __version__

PYPI_URL = "https://pypi.org/pypi/coreloop/json"


@dataclass
class Install:
    """How the running coreloop was installed."""

    kind: str  # "uv-tool", "pipx", "editable", "pip"
    command: list[str] | None  # the upgrade command; None when core should not run one
    detail: str = ""


def latest_version(timeout: float = 5.0) -> str | None:
    """The newest coreloop release on PyPI, or None if PyPI cannot be reached."""
    try:
        resp = httpx.get(PYPI_URL, timeout=timeout, follow_redirects=True)
        resp.raise_for_status()
        return str(resp.json()["info"]["version"])
    except (httpx.HTTPError, ValueError, KeyError):
        return None


def _direct_url() -> dict:
    try:
        text = distribution("coreloop").read_text("direct_url.json")
    except PackageNotFoundError:
        return {}
    try:
        return json.loads(text) if text else {}
    except ValueError:
        return {}


def detect(prefix: Path | None = None, direct_url: dict | None = None) -> Install:
    """Work out the install kind from the environment *prefix* (default ``sys.prefix``)."""
    prefix = prefix or Path(sys.prefix)
    direct = _direct_url() if direct_url is None else direct_url
    if direct.get("dir_info", {}).get("editable"):
        src = url2pathname(unquote(urlparse(direct.get("url", "")).path))
        return Install(
            "editable",
            None,
            f"editable install from {src}: update that checkout (git pull), "
            "then run `uv tool upgrade coreloop` if it is a uv tool",
        )
    if (prefix / "uv-receipt.toml").exists():
        return Install("uv-tool", ["uv", "tool", "upgrade", "coreloop"])
    if "pipx" in prefix.parts:
        return Install("pipx", ["pipx", "upgrade", "coreloop"])
    spec = f"coreloop[{','.join(installed_extras())}]"
    return Install("pip", [sys.executable, "-m", "pip", "install", "--upgrade", spec])


def installed_extras() -> list[str]:
    """The extras whose packages are present: ``cli`` (this is the CLI), plus ``web``
    and ``mcp``. Plain ``pip install --upgrade coreloop`` would not install what a
    newer release adds to them."""
    extras = ["cli"]
    for extra, module in (("web", "html_to_markdown"), ("mcp", "mcp")):
        if importlib.util.find_spec(module) is not None:
            extras.append(extra)
    return extras


def _version_key(v: str) -> tuple[int, ...]:
    """Release numbers padded to three, then -1 for a pre-release, 0 for a release or
    1 for a post-release (``0.4.2.dev0`` < ``0.4.2`` < ``0.4.2.post1``); a ``+local``
    part is ignored."""
    nums: list[int] = []
    pre = 0
    for part in v.split("+", 1)[0].split("."):
        if part.isdigit():
            nums.append(int(part))
            continue
        if digits := "".join(itertools.takewhile(str.isdigit, part)):
            nums.append(int(digits))
            part = part[len(digits) :]
        pre = 1 if part.startswith("post") else -1
        break
    nums += [0] * (3 - len(nums))
    return (*nums, pre)


def _newer(latest: str, current: str) -> bool:
    return _version_key(latest) > _version_key(current)


def run(*, check: bool, yes: bool, echo, confirm) -> int:
    """The ``core update`` flow; returns the exit code. *echo* and *confirm* are the
    CLI's output and yes/no prompt (injected for tests)."""
    latest = latest_version()
    install = detect()
    echo(f"Installed: coreloop {__version__} ({install.kind})")
    if latest is None:
        echo("Could not reach PyPI to check for a newer version.")
        return 1
    newer = _newer(latest, __version__)
    echo(f"Latest:    coreloop {latest}" + ("" if newer else "  (up to date)"))
    if check or not newer:
        return 0
    if install.command is None:
        echo(install.detail)
        return 0
    if shutil.which(install.command[0]) is None and install.command[0] != sys.executable:
        echo(f"{install.command[0]} not found; upgrade with: {' '.join(install.command)}")
        return 1
    cmd = " ".join(install.command)
    if not yes and not confirm(f"Run `{cmd}`?"):
        return 0
    return subprocess.call(install.command)
