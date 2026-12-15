"""Edit the config file (``~/.coreloop/config.toml``) in place: profiles and keys, keeping comments and layout.

Used by ``core config`` and the REPL's ``/profile`` and ``/config`` commands, and by
the ``/self`` skill's ``coreloop_config`` tool.
"""

import re
import tomllib
from pathlib import Path
from typing import Any

import tomlkit
from tomlkit.items import Table

from .. import profiles

_SECRET = re.compile(r"key|token|secret|password", re.IGNORECASE)
_TEMPLATE = re.compile(r"^\{\{\w+\}\}$")
_NAME = re.compile(r"[A-Za-z0-9_-]+")


def config_file() -> Path:
    """The file to edit: ``$CORELOOP_CONFIG``, else ``~/.coreloop/config.toml`` (or an
    older ``~/.coreloop.toml`` while that one does not exist)."""
    return profiles.user_config_file()


def ensure_file() -> Path:
    """The config file to edit, created on first use from the one core reads now (the
    bundled defaults), so an edit never starts from an empty file. Afterwards core
    reads the file that is edited."""
    p = config_file()
    if not p.exists():
        src = profiles.config_path()
        if src.exists() and src.resolve() != p.resolve():
            p.parent.mkdir(parents=True, exist_ok=True)
            header = (
                f"# Originally installed by coreloop from {src}\n"
                "# Edit this file to configure profiles and default tools.\n\n"
            )
            p.write_text(header + src.read_text(encoding="utf-8"), encoding="utf-8")
            # Core chose its file at import, before this one existed: read this one now.
            profiles._CONFIG_PATH = p
            profiles._load_config.cache_clear()
    return p


def load(path: Path | None = None) -> tomlkit.TOMLDocument:
    """Parse the config file, creating it first (``ensure_file``) when *path* is not given."""
    p = path or ensure_file()
    return tomlkit.parse(p.read_text(encoding="utf-8")) if p.exists() else tomlkit.document()


def save(doc: tomlkit.TOMLDocument, path: Path | None = None) -> Path:
    """Write *doc* atomically and drop the cached parse so the next load sees it."""
    p = path or config_file()
    text = tomlkit.dumps(doc)
    tomllib.loads(text)  # never write a file core cannot read
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(p)
    profiles._load_config.cache_clear()
    if profiles.config_path().resolve() != p.resolve() and p == config_file():
        # A config created after import (first run) is now the one to read.
        profiles._CONFIG_PATH = p
    return p


def parse_value(text: str) -> Any:
    """A TOML value (``120``, ``true``, ``["read", "ls"]``, ``{a = 1}``), else the plain string."""
    try:
        return tomllib.loads(f"v = {text}")["v"]
    except tomllib.TOMLDecodeError:
        return text


def profile_names(doc: tomlkit.TOMLDocument) -> list[str]:
    """Profile names, ``default`` first."""
    names = list(doc.get("profiles", {}))
    return sorted(names, key=lambda n: (n != "default", n))


def default_profile(doc: tomlkit.TOMLDocument) -> str:
    """The profile ``core`` uses without ``--profile`` (top-level ``default_profile``)."""
    return str(doc.get("default_profile", "default"))


def _profiles(doc: tomlkit.TOMLDocument) -> Table:
    if "profiles" not in doc:
        doc["profiles"] = tomlkit.table(is_super_table=True)
    return doc["profiles"]  # type: ignore[return-value]


def _profile(doc: tomlkit.TOMLDocument, name: str, *, create: bool = False) -> Table:
    table = _profiles(doc)
    if name not in table:
        if not create:
            raise KeyError(f"Unknown profile {name!r}. Known: {', '.join(profile_names(doc))}")
        table[name] = tomlkit.table()
    return table[name]  # type: ignore[return-value]


def check_name(name: str) -> str:
    """*name* if it is a valid profile name, else ValueError."""
    if not _NAME.fullmatch(name):
        raise ValueError(f"Invalid profile name {name!r}: use letters, digits, '-' and '_'")
    return name


def set_value(doc: tomlkit.TOMLDocument, profile: str, key: str, value: Any) -> None:
    """Set *key* (dotted for nested tables: ``config.tool.read.max_lines``) in *profile*,
    creating the profile and tables as needed."""
    node: Any = _profile(doc, check_name(profile), create=True)
    *parents, leaf = key.split(".")
    for part in parents:
        if part not in node:
            node[part] = tomlkit.table()
        node = node[part]
        if not isinstance(node, dict):
            raise TypeError(f"{key!r}: {part!r} is not a table")
    node[leaf] = value


def unset_value(doc: tomlkit.TOMLDocument, profile: str, key: str) -> bool:
    """Remove *key* from *profile*; False if it was not set."""
    node: Any = _profile(doc, profile)
    *parents, leaf = key.split(".")
    for part in parents:
        node = node.get(part) if isinstance(node, dict) else None
    if not isinstance(node, dict) or leaf not in node:
        return False
    del node[leaf]
    return True


def add_profile(
    doc: tomlkit.TOMLDocument, name: str, values: dict[str, Any], *, copy_from: str | None = None
) -> None:
    """Add profile *name* with *values*, starting from a copy of *copy_from* if given."""
    table = _profiles(doc)
    if check_name(name) in table:
        raise ValueError(f"Profile {name!r} already exists")
    new = tomlkit.table()
    if copy_from is not None:
        for k, v in _profile(doc, copy_from).unwrap().items():
            new[k] = v
    for k, v in values.items():
        new[k] = v
    table[name] = new


def remove_profile(doc: tomlkit.TOMLDocument, name: str) -> None:
    """Remove profile *name*; ``default`` is the base of every profile and stays."""
    if name == "default":
        raise ValueError("The default profile is the base of all profiles; edit it instead")
    _profile(doc, name)
    del _profiles(doc)[name]
    if default_profile(doc) == name:
        del doc["default_profile"]


def use_profile(doc: tomlkit.TOMLDocument, name: str) -> None:
    """Make *name* the profile ``core`` uses without ``--profile``."""
    _profile(doc, name)
    if name == "default":
        doc.pop("default_profile", None)
        return
    doc["default_profile"] = name  # tomlkit places a new top-level key before the tables


def is_secret(key: str, value: Any) -> bool:
    """Whether *value* is a literal secret (an ``api_key`` that is not a ``{{VAR}}``)."""
    return (
        bool(_SECRET.search(key)) and isinstance(value, str) and not _TEMPLATE.match(value.strip())
    )


def redact(data: Any, key: str = "") -> Any:
    """*data* with literal secrets replaced by ``***`` (``{{VAR}}`` references stay)."""
    if isinstance(data, dict):
        return {k: redact(v, k) for k, v in data.items()}
    if isinstance(data, list):
        return [redact(v, key) for v in data]
    return "***" if is_secret(key, data) and data else data


def format_profile(doc: tomlkit.TOMLDocument, name: str) -> str:
    """The profile's own keys as TOML (secrets redacted)."""
    own = redact(_profile(doc, name).unwrap())
    return tomlkit.dumps({"profiles": {name: own}}).strip()
