"""``core config``: view and edit profiles in ``~/.coreloop/config.toml`` from the shell."""

import asyncio
import sys

import typer

from . import _config

config_app = typer.Typer(
    name="config",
    help="View and edit profiles in the config file (comments and layout are kept).",
    invoke_without_command=True,
    no_args_is_help=False,
)


def _fail(msg: str) -> typer.Exit:
    typer.secho(f"Error: {msg}", fg="red", err=True)
    return typer.Exit(1)


def _doc():
    try:
        return _config.load()
    except Exception as exc:  # noqa: BLE001 (a TOML syntax error, reported plainly)
        raise _fail(f"cannot read {_config.config_file()}: {exc}") from None


def _save(doc) -> None:
    try:
        path = _config.save(doc)
    except Exception as exc:  # noqa: BLE001
        raise _fail(str(exc)) from None
    typer.secho(f"Saved {path}", fg="bright_black")


@config_app.callback()
def summary(ctx: typer.Context) -> None:
    """Show the config file, the default profile and each profile's model and endpoint."""
    if ctx.invoked_subcommand is not None:
        return
    from . import _ensure_home_config

    _ensure_home_config()
    doc = _doc()
    default = _config.default_profile(doc)
    typer.echo(f"Config: {_config.config_file()}")
    typer.echo(f"Default profile: {default}  (core config use <name> to change)")
    profiles = doc.get("profiles", {})
    base = profiles.get("default", {})
    width = max((len(n) for n in profiles), default=0)
    for name in _config.profile_names(doc):
        p = {**base, **profiles[name]}
        mark = "*" if name == default else " "
        model = p.get("model", "")
        url = p.get("base_url", "")
        typer.echo(f" {mark} {name:<{width}}  {model}  {typer.style(url, fg='bright_black')}")
    typer.echo(
        typer.style(
            "Commands: show, set, unset, add, remove, use, models, edit, path", fg="bright_black"
        )
    )


@config_app.command()
def path() -> None:
    """Print the config file's path."""
    typer.echo(_config.config_file())


@config_app.command()
def show(
    profile: str | None = typer.Argument(None, help="Profile name (default: the default profile)"),
    merged: bool = typer.Option(
        False, "--merged", help="Show the effective settings (default profile merged in)"
    ),
) -> None:
    """Show a profile's settings (secrets hidden)."""
    doc = _doc()
    profile = profile or _config.default_profile(doc)
    if not merged:
        try:
            typer.echo(_config.format_profile(doc, profile))
        except KeyError as exc:
            raise _fail(exc.args[0]) from None
        return
    import tomlkit

    from ..profiles import load_profile

    try:
        raw = load_profile(profile)
    except KeyError as exc:
        raise _fail(exc.args[0]) from None
    typer.echo(tomlkit.dumps(_config.redact(raw)).strip())


@config_app.command("set")
def set_(
    profile: str = typer.Argument(..., help="Profile name (created if missing)"),
    key: str = typer.Argument(..., help="Key; dotted for settings: config.tool.read.max_lines"),
    value: str = typer.Argument(..., help='A TOML value (120, true, ["read","ls"]) or a string'),
) -> None:
    """Set a key in a profile: core config set qq model qwen3:8b."""
    doc = _doc()
    try:
        _config.set_value(doc, profile, key, _config.parse_value(value))
    except (KeyError, ValueError, TypeError) as exc:
        raise _fail(str(exc)) from None
    _save(doc)


@config_app.command()
def unset(
    profile: str = typer.Argument(..., help="Profile name"),
    key: str = typer.Argument(..., help="Key; dotted for settings"),
) -> None:
    """Remove a key from a profile."""
    doc = _doc()
    try:
        removed = _config.unset_value(doc, profile, key)
    except KeyError as exc:
        raise _fail(exc.args[0]) from None
    if not removed:
        raise _fail(f"{key} is not set in profile {profile}")
    _save(doc)


@config_app.command()
def add(
    name: str = typer.Argument(..., help="New profile name"),
    copy_from: str | None = typer.Option(None, "--from", help="Start from a copy of this profile"),
    base_url: str | None = typer.Option(None, "--base-url", help="OpenAI-compatible API URL"),
    model: str | None = typer.Option(None, "--model", "-m", help="Model id"),
    api_key_env: str | None = typer.Option(
        None, "--api-key-env", help="Environment variable holding the API key"
    ),
) -> None:
    """Add a profile. In a terminal, asks for what is missing and lists the endpoint's models."""
    doc = _doc()
    if name in doc.get("profiles", {}):
        raise _fail(f"profile {name!r} already exists")
    interactive = sys.stdin.isatty() and sys.stdout.isatty() and model is None
    values: dict[str, str] = {}
    if interactive:
        base_url, model, api_key_env = _ask_profile(doc, copy_from, base_url, api_key_env)
    if base_url:
        values["base_url"] = base_url
    if model:
        values["model"] = model
    if api_key_env:
        values["api_key"] = "{{" + api_key_env.strip("{}$ ") + "}}"
    try:
        _config.add_profile(doc, name, values, copy_from=copy_from)
    except (KeyError, ValueError) as exc:
        raise _fail(exc.args[0]) from None
    _save(doc)
    typer.echo(f"Added profile {name}. Try it: core --profile {name}")


def _ask_profile(doc, copy_from, base_url, api_key_env):
    """Prompt for endpoint, key variable and model, completing model ids from the endpoint."""
    from prompt_toolkit import prompt
    from prompt_toolkit.completion import FuzzyWordCompleter

    from .._api_client import list_models
    from ..profiles import _interpolate

    profiles = doc.get("profiles", {})
    start = {**profiles.get("default", {}), **profiles.get(copy_from or "default", {})}
    base_url = base_url or prompt(
        "Base URL: ", default=str(start.get("base_url", "http://localhost:11434/v1"))
    )
    api_key_env = api_key_env or prompt("API key environment variable (empty for none): ")
    key = None
    if api_key_env:
        try:
            key = _interpolate("{{" + api_key_env.strip("{}$ ") + "}}")
        except ValueError:
            typer.secho(f"{api_key_env} is not set; listing models without a key.", fg="yellow")
    models = asyncio.run(list_models(base_url, api_key=key))
    if models:
        typer.echo(f"{len(models)} models at {base_url} (Tab to complete)")
    model = prompt(
        "Model: ", completer=FuzzyWordCompleter(models), default=str(start.get("model", ""))
    )
    return base_url, model, api_key_env


@config_app.command()
def remove(
    name: str = typer.Argument(..., help="Profile name"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask"),
) -> None:
    """Remove a profile."""
    doc = _doc()
    try:
        _config.remove_profile(doc, name)
    except (KeyError, ValueError) as exc:
        raise _fail(exc.args[0]) from None
    if not yes and not typer.confirm(f"Remove profile {name}?"):
        raise typer.Exit(0)
    _save(doc)


@config_app.command()
def use(name: str = typer.Argument(..., help="Profile name")) -> None:
    """Make a profile the one core uses without --profile."""
    doc = _doc()
    try:
        _config.use_profile(doc, name)
    except KeyError as exc:
        raise _fail(exc.args[0]) from None
    _save(doc)
    typer.echo(f"Default profile: {name}")


@config_app.command()
def models(
    profile: str = typer.Argument(None, help="Profile (default: the default profile)"),
) -> None:
    """List the models the profile's endpoint serves."""
    from .._api_client import list_models
    from ..profiles import default_profile_name, resolve_profile

    try:
        cfg = resolve_profile(profile or default_profile_name())
    except (KeyError, ValueError) as exc:
        raise _fail(exc.args[0]) from None
    found = asyncio.run(list_models(cfg.base_url, api_key=cfg.api_key))
    if not found:
        raise _fail(f"{cfg.base_url} did not list any models")
    for m in found:
        mark = "*" if m == cfg.model else " "
        typer.echo(f" {mark} {m}")


@config_app.command()
def edit() -> None:
    """Open the config file in $VISUAL / $EDITOR (else notepad, or a terminal editor over SSH)."""
    from . import _ensure_home_config
    from ._run import run_editor

    _ensure_home_config()
    if error := run_editor(_config.config_file()):
        typer.echo(error, err=True)
        raise typer.Exit(1)
