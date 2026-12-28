"""``foldjet fold-batch``: many inputs on one or more GPUs (`foldjet.batch.predict_batch`)."""
# ruff: noqa: PLC0415 - Torch and the input stack load only when the command runs

from __future__ import annotations

from pathlib import Path
from typing import Any

import rich_click as click
import yaml

from foldjet.models.io.options import ModelChoice
from foldjet.modules.engine.backends import BACKENDS


def _ints(text: str | None) -> list[int | tuple[int, int]] | None:
    """Parse ``--seeds``: ``1,2`` or ``trunk:diffusion`` pairs, checked here.

    The worker checks the values too, but only once the weights are there, and a
    typo would arrive as a traceback: every seed is validated as ``--seed`` is, and
    a trunk seed may appear once (the runs are named after it).
    """
    from foldjet.data.inputs.validation import validate_inference_seed

    if not text:
        return None
    out: list[int | tuple[int, int]] = []
    trunks: set[int] = set()
    for part in text.split(","):
        trunk, _, diffusion = part.strip().partition(":")
        try:
            pair = (
                (validate_inference_seed(trunk), validate_inference_seed(diffusion))
                if diffusion
                else validate_inference_seed(trunk)
            )
        except (ValueError, TypeError) as error:
            message = f"--seeds {text!r}: {error}"
            raise click.ClickException(message) from error
        first = pair[0] if isinstance(pair, tuple) else pair
        if first in trunks:
            message = (
                f"--seeds {text!r}: every trunk seed may appear once ({first} twice); "
                "each one names a seed-<s>/ directory of its own."
            )
            raise click.ClickException(message)
        trunks.add(first)
        out.append(pair)
    return out


def _requested_seeds(seeds: str | None, config: Any) -> set[int]:
    """The trunk seeds this batch folds: ``--seeds``, else the configuration's one."""
    parsed = _ints(seeds)
    if parsed is None:
        return {int(config.trunk_seed)}
    return {int(s[0] if isinstance(s, tuple) else s) for s in parsed}


def _unfolded_seeds(payload: Any, requested: set[int]) -> list[int]:
    """Return the seeds an input asks for that this batch will not fold.

    A batch folds every input at the batch's seeds (``--seeds``, else the
    configuration's) and writes each run to ``seed-<s>/`` named after them, so an
    input's own ``modelSeeds`` cannot be honoured here. It is not an error -- the
    seeds of the batch are what the user just typed -- but it used to pass without a
    word, and the inputs it drops are named in one warning now. A lone 0, which
    AlphaFold 3's format requires of a file that cares nothing for seeds, asks for
    nothing and is never reported (:func:`foldjet.api.input_seeds`).
    """
    from foldjet.api import input_seeds

    return [seed for seed in input_seeds(payload) if seed not in requested]


def _warn_unfolded_seeds(
    dropped: dict[Path, list[int]], folded: str, *, from_option: bool
) -> None:
    """Name the inputs whose own ``modelSeeds`` this batch does not fold.

    ``folded`` is what the batch does fold, written as the user would read it: the
    seeds of ``--seeds``, else the configuration's trunk and diffusion seed.
    """
    if not dropped:
        return
    names = ", ".join(
        f"{path.name} ({','.join(str(s) for s in seeds)})"
        for path, seeds in list(dropped.items())[:3]
    )
    more = f" and {len(dropped) - 3} more" if len(dropped) > 3 else ""  # noqa: PLR2004 - three names fit one line
    one_input = len(dropped) == 1
    asks = "input asks" if one_input else "inputs ask"
    seed_word = (
        "a seed" if one_input and len(next(iter(dropped.values()))) == 1 else "seeds"
    )
    where = f"--seeds {folded}" if from_option else f"the configuration's seed {folded}"
    click.secho(
        f"Warning: {len(dropped)} {asks} for {seed_word} this batch does not fold "
        f"({names}{more}); every input is folded at {where}, which names the run "
        "directories.\n"
        "  Pass --seeds with the seeds you mean, or set modelSeeds to [0] in the "
        "inputs (the format requires the field).",
        fg="yellow",
        err=True,
    )


def _check_not_empty(files: list[Path]) -> None:
    """Refuse a batch with nothing in it, before any download."""
    if not files:
        message = (
            "no input files: INPUTS named nothing FoldJet reads (a directory's "
            "FASTA / *.yaml / *.json files, a .txt list, or input files)"
        )
        raise click.ClickException(message)


def _check_name(path: Path, name: str, seen: dict[str, Path]) -> None:
    """Refuse two inputs of one target name, before any download.

    A target's name is its directory under ``--out``, so two of a name would write
    over each other. ``plan_batch`` refuses them as well, but only once the weights
    are there, and as a bare ``ValueError``. The name is the one it will use: the
    input's own ``name`` (sanitised), else the file's stem.
    """
    if name in seen:
        message = (
            f"two inputs are named {name!r}: {seen[name]} and {path}. Every target "
            "gets its own directory under --out, so give them distinct names (the "
            "`name` field of the input, else the file name)."
        )
        raise click.ClickException(message)
    seen[name] = path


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
    from concurrent.futures import ThreadPoolExecutor

    from foldjet.batch import _target_name, sanitised_name
    from foldjet.inputs import check_ccd_codes
    from foldjet.models.inference import ccd_lookup, lacks_msa, validate_chemistry
    from foldjet.query import read_query

    requested = _requested_seeds(seeds, config)
    lookup = ccd_lookup(fold)  # the database is opened once, not once per input
    without_msa: list[str] = []
    examined = 0
    dropped: dict[Path, list[int]] = {}
    seen: dict[str, Path] = {}
    # every input is read here, a YAML spec included (its chains, MSA and template
    # references are resolved by the read): a spec that cannot be loaded is reported
    # before the weights, not inside the scheduler. plan_batch reads them all again,
    # in a thread pool; this read runs in one too, so a large batch starts as before.
    with ThreadPoolExecutor(min(16, max(1, len(files)))) as pool:
        queries = list(pool.map(read_query, files))
    for path, query in zip(files, queries, strict=True):
        payload = validate_chemistry(query)
        if payload is not None:
            examined += 1
            if lookup is not None:
                check_ccd_codes(lookup, payload)
            unfolded = _unfolded_seeds(payload, requested)
            if unfolded:
                dropped[path] = unfolded
        # the name plan_batch will use: for a FASTA / JSON input `_target_name` is
        # that name exactly; a YAML spec's comes from the spec it just read
        name = (
            sanitised_name(query.name, path)
            if query.kind == "yaml"
            else _target_name(query.source, path)
        )
        _check_name(path, name, seen)
        source = payload if payload is not None else query.source
        if not model.startswith("esmfold2") and lacks_msa(source):
            without_msa.append(path.name)
    if without_msa and not msa_server:
        shown = ", ".join(without_msa[:3])
        more = f" and {len(without_msa) - 3} more" if len(without_msa) > 3 else ""  # noqa: PLR2004 - three names fit one line
        one = len(without_msa) == 1
        has = "input has" if one else "inputs have"
        those = (
            "that chain is folded from its"
            if one
            else "those chains are folded from their"
        )
        click.secho(
            f"Warning: {len(without_msa)} of {examined} {has} a protein "
            f"chain with no MSA ({shown}{more}), so {those} "
            "sequence alone, which is often much less accurate.\n"
            "  Add --msa-server to fetch alignments (sends the sequences to "
            "api.colabfold.com), or give .a3m files: >A|protein|chain_A.a3m",
            fg="yellow",
            err=True,
        )
    folded = (
        ",".join(str(s) for s in sorted(requested))
        if seeds
        else f"{config.trunk_seed}:{config.diffusion_seed}"
    )
    _warn_unfolded_seeds(dropped, folded, from_option=bool(seeds))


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
    try:
        return _fold_batch(model, inputs, **options)
    except (OSError, ValueError, yaml.YAMLError) as error:
        # as `foldjet fold` does through foldjet.cli.dispatch: one line, not a
        # traceback (a pydantic ValidationError is a ValueError)
        raise click.ClickException(str(error)) from error


def _fold_batch(model: str, inputs: tuple[Path, ...], **options: Any) -> int:
    """Run `fold-batch`: checks first, then the weights, then the scheduler."""
    from foldjet.batch import collect_inputs, predict_batch
    from foldjet.models.inference import (
        check_gpu,
        check_option_files,
        provision,
        resolve_cli_config,
    )
    from foldjet.models.io.options import FoldArguments
    from foldjet.models.io.paths import run_directory

    expanded = {
        name: Path(options[name]).expanduser() if options[name] is not None else None
        for name in ("config", "checkpoint", "ccd_db")
    }
    options.update(expanded)  # `~` once, for the checks and for the fold alike
    fold = FoldArguments(
        model=model,
        config=options["config"],
        checkpoint=options["checkpoint"],
        ccd_db=options["ccd_db"],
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
    check_option_files(fold)  # --config / --checkpoint / --ccd-db, as `foldjet fold`
    seeds = _ints(options["seeds"])  # a seed that is no seed: before anything else
    config = resolve_cli_config(fold)  # a bad --config stops here, before any download
    files = list(dict.fromkeys(collect_inputs(list(inputs))))  # one path once
    _check_not_empty(files)  # nothing to fold: before any download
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
        seeds=seeds,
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
