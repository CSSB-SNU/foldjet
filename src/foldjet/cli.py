"""Human-friendly commands over FoldJet's public Python prediction API."""
# ruff: noqa: PLC0415 - optional commands remain lazy

from __future__ import annotations

import json
import os
import warnings
from importlib import import_module
from pathlib import Path
from typing import Any

import rich_click as click

from foldjet.batch.cli import fold_batch_command
from foldjet.design.cli import design
from foldjet.errors import InputError, InputWarning
from foldjet.models import describe, known_models, registered_models
from foldjet.models.checkpoints.commands import weights
from foldjet.models.io.options import FoldArguments, fold_command
from foldjet.msa_server import MSAServerError
from foldjet.scaling import scaling_command


@click.group(
    context_settings={"help_option_names": ["-h", "--help"]}, no_args_is_help=True
)
@click.version_option(package_name="foldjet")
def app() -> None:
    """FoldJet: structure prediction with Boltz-2, OpenFold3, Protenix, Chai-1, ...

    \b
    Start here:
      foldjet gpu                              check this machine
      foldjet models                           list the models
      foldjet fold boltz2 input.fasta          predict (weights download on first use)
      foldjet weights list                     weights: automatic or register yourself
      foldjet fold boltz2 SEQUENCE --msa-server
    """  # noqa: D301 - "\b" is click's keep-line-breaks marker


app.add_command(fold_command)
app.add_command(fold_batch_command)
app.add_command(scaling_command)
app.add_command(weights)
app.add_command(design)


@app.result_callback()
def dispatch(result: Any, **_: Any) -> int:
    """Separate parsing from library execution."""
    if isinstance(result, FoldArguments):
        import torch
        import yaml

        from foldjet.models.inference import execute

        try:
            return execute(result)
        except torch.OutOfMemoryError as error:
            message = (
                f"GPU out of memory: {str(error).splitlines()[0]}\n"
                "Try fewer samples (--samples), a shallower MSA (--msa-depth), "
                "--no-cuda-graph, execution.confidence_sample_chunk: 1, or a larger "
                "GPU; sizes that fit each model: "
                "https://github.com/CSSB-SNU/foldjet/blob/main/"
                "docs/guides/INPUTS-AND-OUTPUTS.md#gpu-memory"
            )
            raise click.ClickException(message) from error
        except (OSError, ValueError, yaml.YAMLError) as error:
            raise click.ClickException(str(error)) from error
    return result if isinstance(result, int) else 0


@app.command("models")
@click.option(
    "--json", "as_json", is_flag=True, help="Print structured model metadata."
)
@click.option("--plain", is_flag=True, help="Print the original tab-separated listing.")
def models(*, as_json: bool, plain: bool) -> int:
    """List models without loading Torch or weights."""
    if as_json and plain:
        message = "Choose --json or --plain."
        raise click.UsageError(message)
    registered = set(registered_models())
    rows = [
        {
            "model": name,
            "implemented": name in registered,
            "description": describe(name),
        }
        for name in known_models()
    ]
    if as_json:
        click.echo(json.dumps(rows, indent=2))
    elif plain:
        for row in rows:
            status = "implemented" if row["implemented"] else "not ported"
            click.echo(f"{row['model']}\t{status}\t{row['description']}")
    else:
        from rich.console import Console
        from rich.table import Table

        table = Table(title="FoldJet models", header_style="bold cyan")
        table.add_column("Model", style="bold")
        table.add_column("Status")
        table.add_column("Description")
        for row in rows:
            table.add_row(
                row["model"],
                "implemented" if row["implemented"] else "not ported",
                row["description"],
            )
        Console().print(table)
    return 0


@app.command("gpu")
def gpu() -> int:
    """Show the GPUs, driver and torch CUDA build, and whether FoldJet runs here."""
    from foldjet.gpu import describe, detect, warn_if_untested

    report = detect()
    for line in describe(report):
        click.echo(line)
    for card in report.gpus:
        warn_if_untested(report, card)
    return 1 if report.problem else 0


def _utility(name: str, module: str, help_text: str) -> None:
    """Forward admin commands without reparsing their flags."""

    @app.command(
        name,
        help=help_text,
        add_help_option=False,
        context_settings={"ignore_unknown_options": True},
    )
    @click.argument("arguments", nargs=-1, type=click.UNPROCESSED)
    def utility(arguments: tuple[str, ...]) -> int:
        return import_module(module).main(list(arguments))


@app.command("ccd")
@click.argument("action", type=click.Choice(["download", "prepare", "verify", "pack"]))
@click.option(
    "--components", type=click.Path(path_type=Path), help="prepare: components.cif."
)
@click.option(
    "--out",
    type=click.Path(path_type=Path),
    help="Database to create (default: FOLDJET_CCD_DB or cache); pack: the archive.",
)
@click.option(
    "--ccd-db", type=click.Path(path_type=Path), help="verify, pack: the database."
)
@click.option(
    "--archive",
    type=click.Path(path_type=Path),
    help="download: install this local copy of the prebuilt archive.",
)
@click.option(
    "--cache",
    type=click.Path(path_type=Path),
    help="download: where downloaded files are kept (default: next to the database).",
)
def ccd(
    action: str,
    components: Path | None,
    out: Path | None,
    ccd_db: Path | None,
    archive: Path | None,
    cache: Path | None,
) -> int:
    """Download, prepare, verify or pack the chemical component database (CCD).

    \b
    download  install the pinned prebuilt database (about 90 MB) at the default place
    prepare   build it from a local components.cif (--components)
    verify    check an installed database
    pack      write the download archive of a database (--out)
    """  # noqa: D301 - "\b" is click's keep-line-breaks marker
    options = {
        "--components": components,
        "--out": out,
        "--ccd-db": ccd_db,
        "--archive": archive,
        "--cache": cache,
    }
    argv = [action]
    for flag, value in options.items():
        if value is not None:
            argv += [flag, str(value)]
    return import_module("foldjet.data.ccd.prepare").main(argv)


_utility(
    "checkpoints", "foldjet.models.checkpoints.lock", "Verify converted checkpoints."
)
_utility(
    "validate",
    "foldjet.eval.references",
    "Compare predictions with release references.",
)


def _show_warning(
    message: Warning | str,
    category: type[Warning],
    filename: str,
    lineno: int,
    file: Any = None,
    line: str | None = None,
) -> None:
    """Print an `InputWarning` as one `Warning:` line; other warnings as Python does."""
    if issubclass(category, InputWarning):
        click.secho(f"Warning: {message}", fg="yellow", err=True)
    else:
        _DEFAULT_SHOWWARNING(message, category, filename, lineno, file, line)


_DEFAULT_SHOWWARNING = warnings.showwarning


def main(argv: list[str] | None = None) -> int:
    """Console and module entry point with concise user errors."""
    # Kernel launch diagnostics of the engine's C++ code are for developers;
    # set TORCH_CPP_LOG_LEVEL=WARNING to see them.
    os.environ.setdefault("TORCH_CPP_LOG_LEVEL", "ERROR")
    warnings.showwarning = _show_warning
    try:
        result = app.main(args=argv, prog_name="foldjet", standalone_mode=False)
        return result if isinstance(result, int) else 0
    except click.ClickException as error:
        error.show()
        return error.exit_code
    except click.Abort:
        click.echo("Aborted.", err=True)
        return 130
    except (InputError, FileNotFoundError, MSAServerError) as error:
        # A user mistake, not a bug: one line instead of a traceback
        # (FOLDJET_DEBUG=1 keeps the traceback).
        if os.environ.get("FOLDJET_DEBUG"):
            raise
        click.ClickException(str(error)).show()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
