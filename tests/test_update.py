"""`core update`: install detection and the upgrade flow."""

import sys
from pathlib import Path

import pytest

from coreloop.cli import _update


def test_detect_kinds(tmp_path: Path):
    editable = {"url": "file:///D:/src/coreloop", "dir_info": {"editable": True}}
    assert _update.detect(tmp_path, editable).kind == "editable"
    assert _update.detect(tmp_path, editable).command is None

    (tmp_path / "uv-receipt.toml").write_text("", encoding="utf-8")
    uv = _update.detect(tmp_path, {})
    assert (uv.kind, uv.command) == ("uv-tool", ["uv", "tool", "upgrade", "coreloop"])

    assert _update.detect(tmp_path / "pipx" / "venvs" / "coreloop", {}).kind == "pipx"
    pip = _update.detect(tmp_path / "venv", {})
    assert pip.kind == "pip" and pip.command is not None and pip.command[0] == sys.executable


def test_version_order():
    assert _update._newer("0.4.2", "0.4.1")
    assert _update._newer("0.4.2", "0.4.2.dev0")
    assert not _update._newer("0.4.1", "0.4.2.dev0")
    assert not _update._newer("0.4.1", "0.4.1")
    assert _update._newer("0.10.0", "0.9.9")
    assert _update._newer("0.4.2.post1", "0.4.2")
    assert not _update._newer("0.4.2", "0.4.2.post1")
    assert _update._newer("0.5.0", "0.5.0rc1")
    assert not _update._newer("0.4.2", "0.4.2+local")


def test_pip_upgrade_keeps_the_extras(tmp_path: Path):
    pip = _update.detect(tmp_path / "venv", {})
    assert pip.command is not None
    spec = pip.command[-1]
    assert spec.startswith("coreloop[cli")  # a new CLI dependency gets installed too


def test_editable_path_is_a_real_path():
    url = Path("/src/coreloop").resolve().as_uri()
    detail = _update.detect(Path("x"), {"url": url, "dir_info": {"editable": True}}).detail
    assert str(Path("/src/coreloop").resolve()) in detail


def _flow(monkeypatch: pytest.MonkeyPatch, latest: str | None, kind: str = "uv-tool", **kw):
    monkeypatch.setattr(_update, "__version__", "0.4.1")
    monkeypatch.setattr(_update, "latest_version", lambda: latest)
    cmd = None if kind == "editable" else [sys.executable, "-c", "pass"]
    monkeypatch.setattr(_update, "detect", lambda: _update.Install(kind, cmd, "edit it"))
    calls: list[list[str]] = []
    monkeypatch.setattr(_update.subprocess, "call", lambda argv: calls.append(argv) or 0)
    lines: list[str] = []
    code = _update.run(
        echo=lines.append, confirm=lambda _q: True, **{"check": False, "yes": False, **kw}
    )
    return code, lines, calls


def test_run_upgrades_when_newer(monkeypatch: pytest.MonkeyPatch):
    code, lines, calls = _flow(monkeypatch, "0.5.0")
    assert code == 0 and calls == [[sys.executable, "-c", "pass"]]
    assert "Latest:    coreloop 0.5.0" in lines


def test_run_check_and_up_to_date_do_nothing(monkeypatch: pytest.MonkeyPatch):
    assert _flow(monkeypatch, "0.5.0", check=True)[2] == []
    _code, lines, calls = _flow(monkeypatch, "0.4.1")
    assert calls == [] and any("up to date" in line for line in lines)


def test_run_editable_explains(monkeypatch: pytest.MonkeyPatch):
    code, lines, calls = _flow(monkeypatch, "0.5.0", kind="editable")
    assert code == 0 and calls == [] and lines[-1] == "edit it"


def test_run_offline(monkeypatch: pytest.MonkeyPatch):
    code, lines, _ = _flow(monkeypatch, None)
    assert code == 1 and "Could not reach PyPI" in lines[-1]
