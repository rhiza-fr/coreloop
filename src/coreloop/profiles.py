"""Configuration loaded from coreloop.toml: named profiles with default merging.

Profile resolution:
  1. Load [profiles.default] as the base.
  2. Merge [profiles.<name>] on top (named keys win).
  3. Deep-merge [config] global settings with any [profiles.<name>.config] overrides.
  4. Resolve {{VAR_NAME}} in any string value from the environment.
  5. Strip non-AgentConfig keys and return AgentConfig.

The special name "default" is the base -- every other profile inherits from it.
[config] is the global settings tree; profiles can override any sub-key.
"""

import functools
import logging
import os
import re
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .config import AgentConfig

from dotenv import dotenv_values, find_dotenv

logger = logging.getLogger("coreloop.profiles")

_CONFIG_FILENAME = ".coreloop.toml"
_TEMPLATE_RE = re.compile(r"\{\{(\w+)\}\}")

# A .env may come with a cloned repo, so it cannot set what picks the config (and so
# the plugins core imports), the programs core starts, or where API traffic goes.
_DOTENV_REFUSED = re.compile(
    r"CORELOOP_|HERDR_|PYTHON|SSL_CERT_|BASH|GIT_|LD_|DYLD_|((HTTPS?|ALL|NO)_PROXY"
    r"|REQUESTS_CA_BUNDLE|CURL_CA_BUNDLE|EDITOR|VISUAL|PAGER|ENV|SHELLOPTS|PS4|PATH|PATHEXT"
    r"|HOME|USERPROFILE|COMSPEC|NODE_OPTIONS|PERL5OPT|PERL5LIB|RUBYOPT|RUBYLIB)$",
    re.IGNORECASE,
)


def _load_dotenv() -> None:
    """Set the variables of the .env of the directory core runs in (or a parent), not of
    the installed package; variables already set win, and _DOTENV_REFUSED are skipped."""
    for key, value in dotenv_values(find_dotenv(usecwd=True)).items():
        if value is None or key in os.environ:
            continue
        if _DOTENV_REFUSED.match(key):
            logger.warning(".env: %s not set: a .env cannot set this variable", key)
            continue
        os.environ[key] = value


_load_dotenv()


def config_path() -> Path:
    """Return the path of the config file currently being used."""
    return _CONFIG_PATH


def home_dir() -> Path:
    """coreloop's own directory, ``$CORELOOP_HOME`` or ``~/.coreloop``: the config
    (``config.toml``), saved sessions, input history, user plugins and skills."""
    return Path(os.environ.get("CORELOOP_HOME") or Path.home() / ".coreloop")


def user_config_file() -> Path:
    """The user's config file: ``$CORELOOP_CONFIG``, else ``<home>/config.toml``.

    A ``~/.coreloop.toml`` (where coreloop 0.5 and earlier keep it) is used instead
    while ``<home>/config.toml`` does not exist. The file need not exist yet.
    """
    if env := os.environ.get("CORELOOP_CONFIG"):
        return Path(env)
    new = home_dir() / "config.toml"
    legacy = Path.home() / _CONFIG_FILENAME
    return legacy if legacy.exists() and not new.exists() else new


def _find_config_path() -> Path:
    user = user_config_file()
    if user.exists() or os.environ.get("CORELOOP_CONFIG"):
        return user
    pkg_local = Path(__file__).resolve().parent / _CONFIG_FILENAME
    if pkg_local.exists():
        return pkg_local
    repo_root = Path(__file__).resolve().parent.parent.parent
    repo_new = repo_root / _CONFIG_FILENAME
    if repo_new.exists():
        return repo_new
    return repo_new


_CONFIG_PATH = _find_config_path()


@functools.lru_cache(maxsize=8)
def _load_config(path: Path | None = None) -> dict[str, Any]:
    p = path or _CONFIG_PATH
    if not p.exists():
        msg = f"Config file not found at {p}. Create {user_config_file()} or set CORELOOP_CONFIG."
        raise FileNotFoundError(msg)
    return tomllib.loads(p.read_bytes().decode("utf-8"))


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return base with override applied recursively. Dicts merge; all other types replace."""
    result = dict(base)
    for k, v in override.items():
        result[k] = (
            _deep_merge(result[k], v)
            if isinstance(v, dict) and isinstance(result.get(k), dict)
            else v
        )
    return result


def _interpolate(value: Any) -> Any:
    """Resolve {{VAR_NAME}} in string values from the environment."""
    if not isinstance(value, str):
        return value

    def _sub(m: re.Match) -> str:
        var = m.group(1)
        val = os.environ.get(var)
        if val is None:
            msg = (
                f"Environment variable {var!r} referenced in config is not set; "
                "set it in the environment, or pick another profile"
            )
            raise ValueError(msg)
        return val

    return _TEMPLATE_RE.sub(_sub, value)


def _interpolate_strings(data: dict[str, Any]) -> dict[str, Any]:
    return {k: _interpolate(v) for k, v in data.items()}


def default_profile_name(config_path: Path | str | None = None) -> str:
    """The profile ``core`` uses without ``--profile``: the config file's top-level
    ``default_profile`` key (``core config use NAME`` sets it), else ``"default"``."""
    try:
        raw = _load_config(Path(config_path) if config_path else None)
    except FileNotFoundError:
        return "default"
    return str(raw.get("default_profile") or "default")


def profile_names(config_path: Path | str | None = None) -> list[str]:
    """Names of the profiles in the config file, ``default`` first."""
    names = _load_config(Path(config_path) if config_path else None).get("profiles", {})
    return sorted(names, key=lambda n: (n != "default", n))


def load_profile(name: str, config_path: Path | str | None = None) -> dict[str, Any]:
    """Return the merged profile dict (default base + named overlay + config tree).

    Pass it to ``get_config()`` and ``build_tools()``. String values are not yet
    interpolated; ``get_config()`` interpolates what it returns.

    Top-level profile keys are shallow-merged (named profile wins over default).
    The [config] tree is deep-merged: global < default profile < named profile.
    Includes all keys -- callers that only need AgentConfig should use resolve_profile().
    """
    raw = _load_config(Path(config_path) if config_path else None)
    profiles = raw.get("profiles", {})
    global_cfg = raw.get("config", {})

    base = dict(profiles.get("default", {}))
    base_cfg = base.pop("config", {})

    if name != "default":
        if name not in profiles:
            known = ", ".join(sorted(k for k in profiles if k != "default"))
            msg = f"Unknown profile {name!r}. Known: {known or '(none)'}"
            raise KeyError(msg)
        overlay = dict(profiles[name])
        overlay_cfg = overlay.pop("config", {})
        merged = {**base, **overlay}
        profile_cfg = _deep_merge(base_cfg, overlay_cfg)
    else:
        merged = base
        profile_cfg = base_cfg

    merged["config"] = _deep_merge(global_cfg, profile_cfg)
    return merged


def get_config(
    key: str,
    raw_profile: dict[str, Any] | None = None,
    default: Any = None,
    *,
    config_path: Path | str | None = None,
) -> Any:
    """Look up a dot-path key in the [config] tree.

    get_config("tool.web_search.url", raw)   -- uses merged profile config
    get_config("tool.web_search.url")         -- uses global [config] only

    {{VAR_NAME}} interpolation is applied to string values.
    Returns default if the key is absent or the path is invalid.
    """
    if raw_profile is not None:
        node: Any = raw_profile.get("config", {})
    else:
        node = _load_config(Path(config_path) if config_path else None).get("config", {})

    for part in key.split("."):
        if not isinstance(node, dict):
            return default
        node = node.get(part)
        if node is None:
            return default

    return _interpolate(node) if isinstance(node, str) else node


def resolve_profile(
    name: str = "default", *, config_path: Path | str | None = None
) -> "AgentConfig":
    """Return an AgentConfig for the named profile.

    Merges [profiles.default] as base, then [profiles.<name>] on top.
    {{VAR_NAME}} in any string value is resolved from the environment.
    ``config`` and ``plugins`` are read by ``load_profile()`` callers; any other key that
    is not an ``AgentConfig`` field logs a warning (usually a typo) and is ignored.
    """
    import dataclasses

    from .config import AgentConfig

    raw = _interpolate_strings(load_profile(name, config_path=config_path))
    known = {f.name for f in dataclasses.fields(AgentConfig)}
    if unknown := sorted(raw.keys() - known - {"config", "plugins"}):
        logger.warning("Profile %r: unknown keys ignored: %s", name, ", ".join(unknown))
    filtered = {k: v for k, v in raw.items() if k in known}
    if isinstance(filtered.get("tools"), str):
        filtered["tools"] = [t.strip() for t in filtered["tools"].split(",") if t.strip()]
    return AgentConfig(**filtered)
