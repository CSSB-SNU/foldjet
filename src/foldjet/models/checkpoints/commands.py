"""Lazy command-line weight management; help never imports Torch."""
# ruff: noqa: PLC0415 - keep command discovery lightweight

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import rich_click as click


def _group_help() -> str:
    """Build the model lists of ``weights --help`` from the packaged catalog."""
    models = json.loads(Path(__file__).with_name("sources.json").read_text())["models"]
    automatic = " ".join(sorted(n for n, s in models.items() if not s.get("manual")))
    manual = " ".join(sorted(n for n, s in models.items() if s.get("manual")))
    return (
        "Get, convert and verify model weights.\n\n\b\n"
        "Downloaded automatically (also on first `foldjet fold`):\n"
        f"  {automatic}\n"
        "Downloaded by you, then registered once with `foldjet weights register`:\n"
        f"  {manual}"
    )


@click.group(help=_group_help())
def weights() -> None:
    """Get, convert and verify model weights (the help text is generated)."""


@weights.command("list")
@click.option("--json", "as_json", is_flag=True, help="Show pinned sources and hashes.")
def list_weights(*, as_json: bool) -> None:
    """List the models, how each gets its weights and whether they are installed."""
    from foldjet import paths
    from foldjet.models.checkpoints.download import (
        catalog,
        install_state,
        model_pin,
    )

    data = catalog()
    if as_json:
        click.echo(json.dumps(data, indent=2))
        return
    from rich.console import Console
    from rich.table import Table

    root = paths.checkpoints().expanduser()
    table = Table(title="FoldJet weights")
    for name in ("Model", "Weights", "Installed", "GB", "Additional weights"):
        table.add_column(name)
    for model, spec in data["models"].items():
        extra = [*spec["aux"], *(item["name"] for item in spec.get("extras", []))]
        table.add_row(
            model,
            "register yourself" if spec.get("manual") else "automatic",
            install_state(model, root),
            f"{model_pin(model).size / 1e9:.2f}",
            ", ".join(extra) or "—",
        )
    Console().print(table)
    click.echo("automatic: foldjet weights download MODEL (or just foldjet fold MODEL)")
    click.echo(
        "register yourself: foldjet weights register MODEL FILE "
        "(foldjet weights register MODEL says where to get FILE)"
    )


@weights.command("register")
@click.argument("model")
@click.argument("path", required=False, type=click.Path(path_type=Path, dir_okay=False))
@click.option(
    "--root",
    type=click.Path(path_type=Path, file_okay=False),
    help="Checkpoint destination; default: FOLDJET_CHECKPOINT_DIR or cache.",
)
def register(model: str, path: Path | None, root: Path | None) -> None:
    """Install MODEL from the official weight file PATH that you downloaded.

    For the models FoldJet does not download (listed in `foldjet weights --help`).
    Without PATH, prints where to get the file and
    which terms to read.

    PATH is checked by SHA-256 (its name does not matter) and converted once, on the
    CPU, to the file inference loads. It is not modified or deleted.

    \b
    Examples:
      foldjet weights register openfold3
      foldjet weights register openfold3 ~/Downloads/of3-ob-2025-06-30-174k.pt
    """  # noqa: D301 - "\b" is click's keep-line-breaks marker
    from foldjet.models.checkpoints.download import (
        catalog,
        manual_instructions,
        manual_models,
        register_weights,
    )

    manual = manual_models()
    if model not in catalog()["models"]:
        message = f"Unknown model: {model}; models to register: {', '.join(manual)}"
        raise click.UsageError(message)
    if model not in manual:
        message = (
            f"{model} needs no registration: FoldJet downloads its weights on first "
            f"use (or now: foldjet weights download {model})."
        )
        raise click.UsageError(message)
    if path is None:
        click.echo(manual_instructions(model))
        return
    if root is not None:
        destination = root.expanduser().resolve()
        click.echo(f"For inference, set FOLDJET_CHECKPOINT_DIR={destination}")
    try:
        native = register_weights(model, path, root=root, report=click.echo)
    except (OSError, RuntimeError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"OK {model}: {native}")


@weights.command("download")
@click.argument("models", nargs=-1)
@click.option(
    "--all",
    "all_models",
    is_flag=True,
    help="Every model that downloads automatically; lists the ones to register.",
)
@click.option(
    "--all-public", is_flag=True, help="Every model that downloads automatically."
)
@click.option(
    "--dry-run", is_flag=True, help="Print the plan without I/O or downloads."
)
@click.option(
    "--root",
    type=click.Path(path_type=Path, file_okay=False),
    help="Checkpoint destination; default: FOLDJET_CHECKPOINT_DIR or cache.",
)
@click.option(
    "--from-dir",
    "source_dir",
    type=click.Path(path_type=Path, file_okay=False, exists=True),
    help="Import an authorized locked checkpoint tree without network access.",
)
@click.option(
    "--keep-originals",
    is_flag=True,
    help="Keep the downloaded release files after conversion (deleted by default).",
)
def download(
    models: tuple[str, ...],
    *,
    all_models: bool,
    all_public: bool,
    dry_run: bool,
    root: Path | None,
    source_dir: Path | None,
    keep_originals: bool,
) -> None:
    """Install the weights of MODELS and their language models, checked by SHA-256.

    Examples: foldjet weights download boltz2 chai1

    foldjet weights download --all --dry-run

    The models listed under "Downloaded by you" in `foldjet weights --help` are not
    downloaded: see foldjet weights register.
    """
    from foldjet import paths
    from foldjet.models.checkpoints.download import (
        catalog,
        download_weights,
    )

    data = catalog()
    selected = _select_models(
        data, models, all_models=all_models, all_public=all_public
    )
    destination = (root or paths.checkpoints()).expanduser().resolve()
    click.echo(f"Checkpoint root: {destination}")
    if root is not None:
        click.echo(f"For inference, set FOLDJET_CHECKPOINT_DIR={destination}")
    if dry_run:
        _print_plan(selected, data, source_dir=source_dir, root=destination)
        return
    try:
        results = download_weights(
            selected,
            root=destination,
            source_dir=source_dir,
            report=click.echo,
            keep_originals=keep_originals,
        )
    except OSError as error:
        raise click.ClickException(str(error)) from error
    # --all asks for what can be had: a model to register is listed, not a failure
    skipped = [
        result.model
        for result in results
        if all_models and source_dir is None and result.manual
    ]
    results = [result for result in results if result.model not in skipped]
    for result in results:
        click.echo(
            f"{'OK' if result.installed else 'FAILED'} {result.model}: {result.message}"
        )
    if skipped:
        click.echo(
            "Not installed, you download and register these yourself "
            "(foldjet weights register MODEL says how):"
        )
        for model in skipped:
            click.echo(f"  {model}")
    failures = sum(not result.installed for result in results)
    if failures:
        message = f"{failures}/{len(results)} model(s) could not be provisioned."
        raise click.ClickException(message)


def _select_models(
    data: dict[str, Any], models: tuple[str, ...], *, all_models: bool, all_public: bool
) -> list[str]:
    if (all_models and all_public) or (models and (all_models or all_public)):
        message = "Choose model names, --all or --all-public."
        raise click.UsageError(message)
    selected = list(dict.fromkeys(models))
    if all_models:
        selected = list(data["models"])
    elif all_public:
        selected = [
            name for name, spec in data["models"].items() if not spec.get("manual")
        ]
    if not selected:
        message = (
            "Provide model names, --all or --all-public; see foldjet weights list."
        )
        raise click.UsageError(message)
    unknown = set(selected) - data["models"].keys()
    if unknown:
        message = (
            f"Unknown models: {', '.join(sorted(unknown))}; see foldjet weights list."
        )
        raise click.UsageError(message)
    return selected


def _print_plan(  # noqa: C901
    selected: list[str], data: dict[str, Any], *, source_dir: Path | None, root: Path
) -> None:
    from foldjet.models.checkpoints.download import (
        hosted_files,
        install_state,
        model_pin,
    )

    artifacts = {}
    for model in selected:
        spec = data["models"][model]
        hosted = hosted_files(model)
        if source_dir is None and install_state(model, root) == "yes":
            click.echo(f"{model}: already installed -> {model_pin(model).path}")
            continue
        action = _plan_action(model, spec, hosted=bool(hosted), source_dir=source_dir)
        click.echo(f"{model}: {action} -> {model_pin(model).path}")
        own: dict[str, dict[str, Any]] = {}
        if not spec.get("manual"):
            for artifact in [vars(item) for item in hosted] or spec["files"]:
                own[artifact["sha256"]] = artifact
        for artifact in spec.get("extras", []):
            if artifact.get("url") or artifact.get("repo"):
                own[artifact["sha256"]] = artifact
        for dependency in spec["aux"]:
            click.echo(f"  requires shared {dependency}")
            for artifact in data["aux"][dependency]:
                own[artifact["sha256"]] = artifact
        if source_dir is None and own:
            total = sum(item["size"] for item in own.values()) / 1e9
            click.echo(f"  download: {total:.2f} GB")
        artifacts.update(own)
    size = sum(item["size"] for item in artifacts.values()) / 1e9
    if source_dir is None:
        click.echo(f"Pinned source files: {size:.2f} GB (before cache reuse).")
        click.echo("Allow extra space for caches, conversion and installed weights.")


def _plan_action(
    model: str, spec: dict[str, Any], *, hosted: bool, source_dir: Path | None
) -> str:
    if source_dir is not None:
        return "local import"
    if spec.get("manual"):
        return f"not downloaded: foldjet weights register {model} FILE"
    return "download (already converted)" if hosted else "download + convert"


@weights.command("convert")
@click.argument("models", nargs=-1)
@click.option(
    "--all",
    "all_models",
    is_flag=True,
    help="Convert every registered model whose released blob is present.",
)
@click.option(
    "--blob",
    type=click.Path(path_type=Path, dir_okay=False, exists=True),
    help="Released blob (one model only).",
)
@click.option(
    "--out",
    type=click.Path(path_type=Path, dir_okay=False),
    help="Output file (one model only).",
)
@click.option(
    "--mode", type=click.Choice(["fast", "exact"]), default="fast", show_default=True
)
def convert(
    models: tuple[str, ...],
    *,
    all_models: bool,
    blob: Path | None,
    out: Path | None,
    mode: str,
) -> None:
    """Convert released blobs to the miniworld checkpoint format, once.

    ``<model>.bin.zst`` becomes ``<model>.miniworld.pt``. The loader reads only the
    converted file and never converts at run time. See
    docs/guides/CHECKPOINT-FORMAT.md.

    Examples: foldjet weights convert af3

    foldjet weights convert --all
    """
    from foldjet.models.checkpoints import DEFAULT_FILES, resolve
    from foldjet.models.checkpoints.miniworld import NATIVE_FILES, convert_model

    if all_models == bool(models):
        message = "Provide model names or --all."
        raise click.UsageError(message)
    if (blob or out) and len(models) != 1:
        message = "--blob / --out need exactly one model."
        raise click.UsageError(message)
    unknown = set(models) - set(NATIVE_FILES)
    if unknown:
        message = (
            f"Unknown models: {', '.join(sorted(unknown))}; choose from "
            f"{', '.join(sorted(NATIVE_FILES))}."
        )
        raise click.UsageError(message)
    selected = list(NATIVE_FILES) if all_models else list(dict.fromkeys(models))
    failures = 0
    for model in selected:
        if blob is None and not _present(model, DEFAULT_FILES[model]):
            if _present(model, NATIVE_FILES[model]):
                click.echo(
                    f"OK {model}: {resolve(model, NATIVE_FILES[model])} "
                    "(already converted)"
                )
                continue
            if all_models:
                click.echo(f"SKIP {model}: not installed; {_install_command(model)}")
                continue
        try:
            report = convert_model(model, blob=blob, out=out, mode=mode)
        except Exception as error:  # noqa: BLE001 - report each model, keep going
            failures += 1
            click.echo(f"FAILED {model}: {error}")
            continue
        click.echo(f"OK {model}: {report['out']} ({report['records']} tensors)")
    if failures:
        message = f"{failures} conversion(s) failed."
        raise click.ClickException(message)


def _install_command(model: str) -> str:
    from foldjet.models.checkpoints.download import manual_models

    if model in manual_models():
        return f"foldjet weights register {model} FILE"
    return f"foldjet weights download {model}"


def _present(model: str, filename: str) -> bool:
    from foldjet.models.checkpoints import resolve

    try:
        resolve(model, filename)
    except FileNotFoundError:
        return False
    return True


@weights.command("clean")
@click.argument("models", nargs=-1)
@click.option(
    "--dry-run", is_flag=True, help="Say what would be freed, delete nothing."
)
@click.option(
    "--root",
    type=click.Path(path_type=Path, file_okay=False),
    help="Checkpoint directory; default: FOLDJET_CHECKPOINT_DIR or cache.",
)
def clean(models: tuple[str, ...], *, dry_run: bool, root: Path | None) -> None:
    """Delete the files installed models no longer need (default: all models).

    For each model whose <model>.miniworld.pt exists: its release files, their
    download cache, and a <model>.bin.zst an older FoldJet left behind (only if it is
    exactly the pinned file). Models that are not converted yet are not touched.
    """
    from foldjet.models.checkpoints.download import catalog, clean_weights

    known = catalog()["models"]
    selected = _select_models(
        catalog(), models, all_models=not models, all_public=False
    )
    freed = clean_weights(
        [name for name in selected if name in known], root=root, dry_run=dry_run
    )
    verb = "would free" if dry_run else "freed"
    for model, size in freed.items():
        if size:
            click.echo(f"{model}: {verb} {size / 1e9:.2f} GB")
    click.echo(f"Total {verb}: {sum(freed.values()) / 1e9:.2f} GB")
