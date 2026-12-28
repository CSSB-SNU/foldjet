"""``foldjet fold-batch``: many inputs on one or more GPUs (`foldjet.batch.predict_batch`)."""
# ruff: noqa: PLC0415 - Torch and the input stack load only when the command runs

from __future__ import annotations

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


def _requested_seeds(seeds: str | None, config: Any) -> set[int]:
    """The trunk seeds this batch folds: ``--seeds``, else the configuration's one."""
    parsed = _ints(seeds)
    if parsed is None:
        return {int(config.trunk_seed)}
    return {int(s[0] if isinstance(s, tuple) else s) for s in parsed}


def _check_input_seeds(path: Path, payload: Any, requested: set[int]) -> None:
    """Refuse an input whose own ``modelSeeds`` the batch would not fold.

    Every input of a batch is folded at the batch's seeds, and each run is written to
    ``seed-<s>/`` under that name, so an input asking for a seed of its own cannot be
    honoured here without the file landing under another seed's name. Before this
    check, those seeds were dropped without a word.
    """
    from foldjet.api import input_seeds

    seeds = input_seeds(payload)
    listed = ", ".join(str(s) for s in sorted(requested))
    if len(seeds) > 1:
        message = (
            f"{path.name}: the input's modelSeeds asks for {len(seeds)} seeds "
            f"({', '.join(str(s) for s in seeds)}), and a batch folds every input at "
            f"the seeds of --seeds (now {listed}). Pass them as "
            f"--seeds {','.join(str(s) for s in seeds)}, or remove modelSeeds from "
            "the input."
        )
        raise click.ClickException(message)
    if seeds and seeds[0] not in requested:
        message = (
            f"{path.name}: the input's modelSeeds asks for seed {seeds[0]}, and this "
            f"batch folds seed {listed}. Pass --seeds {seeds[0]} (every input is "
            "folded at the same seeds), or remove modelSeeds from the input."
        )
        raise click.ClickException(message)


def _check_inputs(
    model: str,
    files: list[Path],
    fold: Any,
    config: Any,
    *,
    seeds: str | None,
    msa_server: bool,
) -> None:
    """Check every input before the weights: dialect, residues, SMILES, CCD, seeds.

    The same checks ``foldjet fold`` makes on its one input (the GPU-free ones), plus
    one line about the inputs whose protein chains have no MSA, which the batch used
    to fold without a word while ``foldjet fold`` warned.
    """
    from foldjet.models.inference import (
        lacks_msa,
        validate_ccd_codes,
        validate_chemistry,
    )
    from foldjet.query import read_query

    requested = _requested_seeds(seeds, config)
    without_msa = []
    for path in files:
        query = read_query(path)
        payload = validate_chemistry(query)
        if payload is not None:
            validate_ccd_codes(fold, payload)
            _check_input_seeds(path, payload, requested)
        if not model.startswith("esmfold2") and lacks_msa(query.source):
            without_msa.append(path.name)
    if without_msa and not msa_server:
        shown = ", ".join(without_msa[:3])
        more = f" and {len(without_msa) - 3} more" if len(without_msa) > 3 else ""  # noqa: PLR2004 - three names fit one line
        click.secho(
            f"Warning: {len(without_msa)} of {len(files)} input(s) have a protein "
            f"chain with no MSA ({shown}{more}), so those chains are folded from "
            "their sequence alone, which is often much less accurate.\n"
            "  Add --msa-server to fetch alignments (sends the sequences to "
            "api.colabfold.com), or give .a3m files: >A|protein|chain_A.a3m",
            fg="yellow",
            err=True,
        )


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
    help="Diffusion samples per seed (default: a YAML input's own count, else 5).",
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
    all its seeds; <out>/batch_index.tsv lists every target and its best sample. For example:

      foldjet fold-batch af3 inputs/ --out runs/batch-1 --seeds 1,2,3 --gpus 0,1 \\
        --config docs/examples/inference/graph-buckets-bf16.yaml
    """
    from foldjet.batch import collect_inputs, predict_batch
    from foldjet.models.inference import check_gpu, provision, resolve_cli_config
    from foldjet.models.io.options import FoldArguments
    from foldjet.models.io.paths import run_directory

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
    if options["config"] is not None and not Path(options["config"]).exists():
        message = f"--config: file not found: {options['config']}"
        raise click.ClickException(message)
    config = resolve_cli_config(fold)  # a bad --config stops here, before any download
    files = collect_inputs(list(inputs))
    check_gpu(None)  # stop before any download where FoldJet cannot run
    # the small CCD database first: the input checks below look CCD codes up in it,
    # and a mistake in an input is then reported before the multi-GB weights
    provision(model, weights=False, ccd=options["ccd_db"] is None)
    _check_inputs(
        model,
        files,
        fold,
        config,
        seeds=options["seeds"],
        msa_server=options["msa_server"],
    )
    if options["checkpoint"] is None:
        provision(model, weights=True, ccd=False)
    result = predict_batch(
        files,
        run_directory(options["out"], model=model),
        model=model,
        config=config,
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
