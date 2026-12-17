"""``foldjet fold-batch``: many inputs on one or more GPUs (`foldjet.batch.predict_batch`)."""
# ruff: noqa: PLC0415 - Torch and the input stack load only when the command runs

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import rich_click as click

from foldjet.models.io.options import ModelChoice
from foldjet.modules.engine.backends import BACKENDS


def _ints(text: str | None) -> list[int | tuple[int, int]] | None:
    if not text:
        return None
    out: list[int | tuple[int, int]] = []
    for part in text.split(","):
        t, _, d = part.strip().partition(":")
        out.append((int(t), int(d)) if d else int(t))
    return out


@click.command("fold-batch", context_settings={"help_option_names": ["-h", "--help"]})
@click.argument("model", type=ModelChoice(), metavar="MODEL")
@click.argument(
    "inputs", nargs=-1, required=True, type=click.Path(path_type=Path, exists=True)
)
@click.option(
    "--out",
    type=click.Path(path_type=Path),
    required=True,
    help="Batch output directory (any path; one sub-directory per target; a re-run resumes).",
)
@click.option(
    "--config",
    type=click.Path(path_type=Path, dir_okay=False),
    help="YAML configuration (as for foldjet fold).",
)
@click.option(
    "--checkpoint",
    type=click.Path(path_type=Path),
    help="Checkpoint override; otherwise the model registry.",
)
@click.option(
    "--seeds",
    help="Trunk seeds, each run as --seed s (e.g. 1,2,3), or trunk:diffusion pairs. Default: the config's seeds, once.",
)
@click.option(
    "--samples",
    type=click.IntRange(min=1),
    help="Diffusion samples per seed (default: each input's own).",
)
@click.option(
    "--gpus", help="Comma list of GPU indices (default: CUDA_VISIBLE_DEVICES, else 0)."
)
@click.option(
    "--group-seeds",
    type=click.IntRange(min=1),
    default=1,
    show_default=True,
    help="Sample this many trunk seeds of a small target in one sampler run (other samples than one by one).",
)
@click.option(
    "--group-max-tokens",
    type=click.IntRange(min=0),
    default=512,
    show_default=True,
    help="Group seeds only for targets up to this many tokens.",
)
@click.option(
    "--small-concurrency",
    type=click.IntRange(min=1),
    default=1,
    show_default=True,
    help="Workers per GPU for small targets, under CUDA MPS.",
)
@click.option(
    "--small-max-tokens",
    type=click.IntRange(min=1),
    default=512,
    show_default=True,
    help="A target is small up to this many tokens.",
)
@click.option(
    "--mps",
    type=click.Choice(("auto", "on", "off")),
    default="auto",
    show_default=True,
    help="CUDA MPS daemon (auto: with --small-concurrency > 1).",
)
@click.option(
    "--no-overlap",
    is_flag=True,
    help="Decode and write every seed on the GPU thread (slower; same outputs).",
)
@click.option(
    "--verbose",
    is_flag=True,
    help="Print every scheduler event (always written to <out>/multi_events.log).",
)
@click.option(
    "--backend",
    type=click.Choice(BACKENDS),
    help="Kernel backend (default: miniworld).",
)
@click.option(
    "--precision",
    type=click.Choice(("bf16", "fp32", "af3_default", "model_default")),
    help="Parameter precision (default: bf16).",
)
@click.option(
    "--recycles",
    type=click.IntRange(min=1),
    help="Total trunk passes, including the first.",
)
@click.option("--steps", type=click.IntRange(min=1), help="Diffusion steps.")
@click.option(
    "--msa-depth", type=click.IntRange(min=1), help="Maximum prepared MSA depth."
)
@click.option(
    "--compile/--no-compile",
    default=None,
    help="Compile the configured execution boundary.",
)
@click.option(
    "--cuda-graph/--no-cuda-graph",
    default=None,
    help="Sample with CUDA graphs: faster, same outputs (default: on, except with --compile or another --execution-scope).",
)
@click.option(
    "--execution-scope",
    type=click.Choice(("denoiser", "trunk")),
    help="Compile/graph scope.",
)
@click.option(
    "--max-graphs",
    type=click.IntRange(1, 32),
    help="Maximum cached graphs per callable.",
)
@click.option(
    "--msa-server",
    is_flag=True,
    default=False,
    help="As in `foldjet fold`: fetch MSAs for protein chains without one from the "
    "ColabFold MMseqs2 server (sends the sequences to that external service; inputs "
    "are searched one after the other; no retries on a rate limit; FASTA / JSON inputs only).",
)
@click.option(
    "--ccd-db",
    type=click.Path(path_type=Path),
    help="CCD database for AF3 JSON inputs (YAML inputs declare their own).",
)
def fold_batch_command(model: str, inputs: tuple[Path, ...], **options: Any) -> int:
    """Predict many inputs with one model on one or more GPUs.

    INPUTS: directories (their FASTA / *.yaml / *.json files), .txt lists (one path per line) or input files.
    Each target gets <out>/<name>/seed-<s>/ with the files of `foldjet fold`, plus ranking.csv over
    all its seeds and <out>/<name>/best.cif (the best sample over all seeds); <out>/batch_index.tsv lists every target and its
    best sample. A YAML in a directory that is a model configuration (not an input spec) is skipped with a warning. For example:

      foldjet fold-batch af3 inputs/ --out runs/batch-1 --seeds 1,2,3 --gpus 0,1 \\
        --config docs/examples/inference/graph-buckets-bf16.yaml
    """
    from foldjet.batch import predict_batch
    from foldjet.models.inference import check_gpu, provision, resolve_cli_config
    from foldjet.models.io.options import FoldArguments
    from foldjet.models.io.paths import run_directory

    check_gpu(None)  # stop before any download where FoldJet cannot run
    # CCD database first, then every input is checked against it, then the weights
    provision(model, weights=False, ccd=options["ccd_db"] is None)
    _check_inputs(model, inputs, options["ccd_db"])
    provision(model, weights=options["checkpoint"] is None, ccd=False)

    fold = FoldArguments(
        model=model,
        config=options["config"],
        backend=options["backend"],
        precision=options["precision"],
        recycles=options["recycles"],
        steps=options["steps"],
        msa_depth=options["msa_depth"],
        compile=options["compile"],
        cuda_graph=options["cuda_graph"],
        execution_scope=options["execution_scope"],
        max_graphs=options["max_graphs"],
    )
    result = predict_batch(
        list(inputs),
        run_directory(options["out"], model=model),
        model=model,
        config=resolve_cli_config(fold),
        checkpoint=options["checkpoint"],
        seeds=_ints(options["seeds"]),
        samples=options["samples"],
        gpus=None if not options["gpus"] else options["gpus"].split(","),
        group_seeds=options["group_seeds"],
        group_max_tokens=options["group_max_tokens"],
        small_concurrency=options["small_concurrency"],
        small_max_tokens=options["small_max_tokens"],
        mps=options["mps"],
        overlap=not options["no_overlap"],
        quiet=not options["verbose"],
        ccd_db=options["ccd_db"],
        msa_server=options["msa_server"],
    )
    click.echo(
        f"{len(result.done)} done, {len(result.failed)} failed, {len(result.skipped)} already done before; "
        f"{result.out / 'batch_index.tsv'}"
    )
    for name in result.failed:
        click.echo(f"failed: {name} ({result.out / 'failures.tsv'})", err=True)
    return 1 if result.failed else 0


def _check_inputs(model: str, inputs: tuple[Path, ...], ccd_db: Path | None) -> None:
    """Stop before any weights are downloaded when an input cannot be folded."""
    from foldjet.api import validate_input
    from foldjet.batch import collect_inputs
    from foldjet.errors import InputError

    with warnings.catch_warnings():  # collect_inputs warns again when the batch plans
        warnings.simplefilter("ignore")
        files = collect_inputs(list(inputs))
    for path in files:
        try:
            yaml = path.suffix.lower() in {".yaml", ".yml"}  # a spec names its own
            validate_input(path, model=model, ccd_db=None if yaml else ccd_db)
        except InputError as error:
            message = f"{path}: {error}"
            raise InputError(message) from error
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            first = str(error).strip().splitlines()[0] if str(error).strip() else ""
            message = f"{path}: not a readable input ({type(error).__name__}: {first})"
            raise InputError(message) from error
