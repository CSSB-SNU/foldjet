"""Human-friendly commands over FoldJet's public Python prediction API."""

from __future__ import annotations

import json
import os
import sys
import warnings
from importlib import import_module
from typing import Any

import rich_click as click

from foldjet.errors import InputError, InputWarning
from foldjet.models import describe, known_models, registered_models
from foldjet.models.checkpoints.commands import weights
from foldjet.models.design.cli import design_group
from foldjet.models.io.options import FoldArguments, fold_command
from foldjet.runtime.batch.cli import fold_batch_command
from foldjet.runtime.msa_server import MSAServerError
from foldjet.runtime.scaling import scaling_command


@click.group(
    context_settings={"help_option_names": ["-h", "--help"]}, no_args_is_help=True
)
@click.version_option(package_name="foldjet")
def app() -> None:
    """FoldJet: structure prediction with Boltz-2, OpenFold3, Protenix, Chai-1, ...

    \b
    Start here:
      foldjet gpu                       check this machine
      foldjet models                    list structure prediction models
      foldjet design models             list protein design models
      foldjet fold boltz2 in.fasta      predict (downloads weights once)
      foldjet weights list              weights: installed or not, size
      foldjet fold boltz2 SEQ --msa-server
                                        add an MSA from ColabFold
    """  # noqa: D301 - "\b" is click's keep-line-breaks marker


app.add_command(fold_command)
app.add_command(fold_batch_command)
app.add_command(scaling_command)
app.add_command(weights)
app.add_command(design_group)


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
        # "implemented" in every row says nothing: show the column only if one differs
        show_status = not all(row["implemented"] for row in rows)
        if show_status:
            table.add_column("Status")
        table.add_column("Description")
        for row in rows:
            cells = [row["model"]]
            if show_status:
                cells.append("implemented" if row["implemented"] else "not ported")
            table.add_row(*cells, row["description"])
        Console().print(table)
    return 0


@app.command("gpu")
@click.option("--json", "as_json", is_flag=True, help="Print structured GPU report.")
def gpu(*, as_json: bool) -> int:
    """Show the GPUs, driver and torch CUDA build, and whether FoldJet runs here."""
    from foldjet.gpu import as_dict, describe, detect, warn_if_untested

    report = detect()
    if as_json:
        click.echo(json.dumps(as_dict(report), indent=2))
    else:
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


_utility("ccd", "foldjet.data.ccd.prepare", "Prepare or verify the CCD database.")
_utility(
    "checkpoints", "foldjet.models.checkpoints.lock", "Verify converted checkpoints."
)
_utility(
    "validate",
    "foldjet.runtime.eval.references",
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
        # (config runtime.debug keeps the traceback).
        from foldjet.config import get_config

        if get_config().runtime.debug:
            raise
        click.ClickException(str(error)).show()
        return 1


#: Subcommand prefixes whose outputs are flushed and closed before returning, leaving
#: no background workers or cleanup handlers to run (safe for fast ``os._exit``).
_FAST_EXIT_PREFIXES: tuple[tuple[str, ...], ...] = (
    ("design", "sample"),
    ("design", "score"),
    ("design", "sequence"),
    ("design", "generate", "esm3"),
    ("design", "esm3"),
)


def console() -> int:
    """Run :func:`main`, skipping slow CUDA teardown for self-contained design commands."""
    code = main()
    argv = tuple(sys.argv[1:4])
    if not any(argv[: len(prefix)] == prefix for prefix in _FAST_EXIT_PREFIXES):
        return code
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    raise SystemExit(main())
