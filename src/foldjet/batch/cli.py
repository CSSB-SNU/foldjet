"""``foldjet fold-batch``: many inputs on one or more GPUs (`foldjet.batch.predict_batch`)."""
# ruff: noqa: PLC0415 - Torch and the input stack load only when the command runs

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import rich_click as click
import yaml

from foldjet.models.io.options import ModelChoice
from foldjet.modules.engine.backends import BACKENDS
from foldjet.msa_server import NO_MSA_SERVER_FOR_YAML as _NO_MSA_SERVER_FOR_YAML

#: seeds one ``--seeds`` range may name (every one folds every input)
_MAX_RANGE = 10_000


def _parts(text: str) -> list[str]:
    """``--seeds`` by comma, with ``a-b`` written out as the seeds it names.

    ``foldjet scaling --seeds`` takes the same ranges; a bare number keeps the
    meaning it has here (that one seed), where in ``scaling`` it is a count.
    """
    out: list[str] = []
    for raw in text.split(","):
        part = raw.strip()
        low, dash, high = part.partition("-")
        if dash and low.strip().isdigit() and high.strip().isdigit():
            first, last = int(low), int(high)
            if last < first:
                message = f"--seeds {text!r}: the range {part!r} counts down."
                raise click.ClickException(message)
            if last - first + 1 > _MAX_RANGE:
                message = (
                    f"--seeds {text!r}: the range {part!r} names "
                    f"{last - first + 1} seeds, more than the {_MAX_RANGE} this "
                    "command folds in one run."
                )
                raise click.ClickException(message)
            out += [str(s) for s in range(first, last + 1)]
        else:
            out.append(part)
    return out


def _ints(text: str | None) -> list[int | tuple[int, int]] | None:
    """Parse ``--seeds``: ``1,2``, ``1-4`` ranges or ``trunk:diffusion`` pairs.

    The worker checks the values too, but only once the weights are there, and a
    typo would arrive as a traceback: every seed is validated as ``--seed`` is, and
    a trunk seed may appear once (the runs are named after it).
    """
    from foldjet.data.inputs.validation import validate_inference_seed

    if not text:
        return None
    out: list[int | tuple[int, int]] = []
    trunks: set[int] = set()
    for part in _parts(text):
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

    ``folded`` is what the batch does fold, written as the user typed it: the value
    of ``--seeds``, else ``trunk:diffusion`` of the resolved configuration (which is
    ``0:0`` when no ``--config`` named one, so it is not called a configuration).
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
    trunk, _, diffusion = folded.partition(":")
    where = (
        f"--seeds {folded}"
        if from_option
        else f"trunk seed {trunk} and diffusion seed {diffusion}"
    )
    click.secho(
        f"Warning: {len(dropped)} {asks} for {seed_word} this batch does not fold "
        f"({names}{more}); every input is folded at {where}, which the run "
        "directories are named after.\n"
        "  Pass --seeds with the seeds you mean, or set modelSeeds to [0] in the "
        "inputs (the format requires the field).",
        fg="yellow",
        err=True,
    )



@dataclass(frozen=True)
class _InputFailure:
    """An input that could not be read or checked, kept so the rest are checked too."""

    path: Path
    error: Exception


def _report_broken(broken: list[tuple[Path, Exception]]) -> None:
    """Refuse the batch naming the inputs that are wrong, before any download.

    Every input is checked before the first is reported, so a batch of five broken
    files is five fixes in one pass rather than five runs; and every message carries
    its file name, which the checks themselves do not (a bare "modelSeeds must be a
    list of whole numbers" says nothing about which of 500 inputs said it).
    """
    if not broken:
        return
    shown = "\n".join(f"  {path}: {error}" for path, error in broken[:5])
    more = (
        f"\n  ... and {len(broken) - 5} more"
        if len(broken) > 5  # noqa: PLR2004 - five lines fit a screen
        else ""
    )
    head = (
        "this input cannot be folded:"
        if len(broken) == 1
        else f"{len(broken)} of the inputs cannot be folded:"
    )
    message = f"{head}\n{shown}{more}"
    raise click.ClickException(message)


def _check_gpus(gpus: str | None) -> None:
    """Report the GPUs the batch will use, before any download.

    `foldjet fold` checks the one GPU it folds on; a batch checks the ones
    ``--gpus`` names (an index the machine does not have would otherwise surface
    from the scheduler, once the weights were there), and reports the first, as it
    reports one fold's.
    """
    from foldjet.gpu import detect
    from foldjet.models.inference import check_gpu

    wanted = [g.strip() for g in (gpus or "").split(",") if g.strip()]
    if not wanted:
        check_gpu(None)
        return
    report = detect(driver_info=False)
    if report.problem:
        raise click.ClickException(report.problem)
    have = {str(gpu.index) for gpu in report.gpus}
    missing = [g for g in wanted if g not in have]
    if missing:
        listed = ", ".join(missing)
        known = ", ".join(sorted(have, key=int)) or "none"
        message = (
            f"--gpus names {listed}, which this machine does not have (it has {known})."
        )
        raise click.ClickException(message)
    check_gpu(f"cuda:{wanted[0]}")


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
            "`name` of an AF3 JSON or a YAML spec, else the file name)."
        )
        raise click.ClickException(message)
    seen[name] = path


def _warn_without_msa(without_msa: list[str], examined: int) -> None:
    """Name the inputs whose protein chains have no MSA, in one warning."""
    shown = ", ".join(without_msa[:3])
    more = f" and {len(without_msa) - 3} more" if len(without_msa) > 3 else ""  # noqa: PLR2004 - three names fit one line
    one = len(without_msa) == 1
    # "1 of 5 inputs has": the noun follows the 5, the verb follows the 1
    has = "has" if one else "have"
    inputs = "input" if examined == 1 else "inputs"
    those = (
        "that chain is folded from its" if one else "those chains are folded from their"
    )
    click.secho(
        f"Warning: {len(without_msa)} of {examined} {inputs} {has} a protein "
        f"chain with no MSA ({shown}{more}), so {those} "
        "sequence alone, which is often much less accurate.\n"
        "  Add --msa-server to fetch alignments (sends the sequences to "
        "api.colabfold.com), or give .a3m files: >A|protein|chain_A.a3m",
        fg="yellow",
        err=True,
    )


def _check_inputs(  # noqa: C901 - one pass over the inputs, with the four checks `foldjet fold` makes on its one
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

    from foldjet.batch import _target_name, spec_name
    from foldjet.errors import InputError
    from foldjet.inputs import check_ccd_codes
    from foldjet.models.inference import ccd_lookup, lacks_msa, validate_chemistry
    from foldjet.query import read_query

    requested = _requested_seeds(seeds, config)
    lookup = ccd_lookup(fold)  # the database is opened once, not once per input
    without_msa: list[str] = []
    examined = 0
    dropped: dict[Path, list[int]] = {}
    seen: dict[str, Path] = {}

    def read(path: Path) -> Any:
        try:
            return read_query(path)
        except (OSError, ValueError, InputError) as error:
            return _InputFailure(path, error)

    def chemistry(query: Any) -> dict | None:
        """The input's payload, checked; a YAML spec has none to check here."""
        payload = validate_chemistry(query)
        if payload is not None and lookup is not None:
            check_ccd_codes(lookup, payload)
        if query.kind == "yaml" and msa_server:
            raise InputError(_NO_MSA_SERVER_FOR_YAML)
        return payload

    # every input is read here, a YAML spec included (its chains, MSA and template
    # references are resolved by the read): a spec that cannot be loaded is reported
    # before the weights, not inside the scheduler. plan_batch reads them all again,
    # in a thread pool; this read runs in one too, so a large batch starts as before.
    with ThreadPoolExecutor(min(16, max(1, len(files)))) as pool:
        queries = list(pool.map(read, files))
    broken: list[tuple[Path, Exception]] = [
        (q.path, q.error) for q in queries if isinstance(q, _InputFailure)
    ]

    def examine(path: Path, query: Any) -> bool:
        """Check one input and record what the warnings below count; False: broken.

        A YAML spec has no payload to check for chemistry, and is checked and counted
        like any other input (the warning below says "1 of 5 inputs", so an input the
        count leaves out makes the sentence wrong).
        """
        try:
            payload = chemistry(query)
            # the seeds too: `modelSeeds` that is not a list of whole numbers must be
            # reported with the file that holds it, not as a bare line
            unfolded = _unfolded_seeds(payload, requested) if payload else []
        except (OSError, ValueError, InputError) as error:
            broken.append((path, error))
            return False
        if unfolded:
            dropped[path] = unfolded
        # the name plan_batch will use, from the input's own `name` as written:
        # `_target_name` reads a FASTA / JSON input's, `spec_name` a YAML spec's
        source = payload if payload is not None else query.source
        name = spec_name(path) if query.kind == "yaml" else _target_name(source, path)
        _check_name(path, name, seen)
        if not model.startswith("esmfold2") and lacks_msa(source):
            without_msa.append(path.name)
        return True

    for path, query in zip(files, queries, strict=True):
        if isinstance(query, _InputFailure):
            continue
        if examine(path, query):
            examined += 1
    _report_broken(broken)
    if without_msa and not msa_server:
        _warn_without_msa(without_msa, examined)
    # --seeds as it was typed: `requested` holds the trunk seeds alone, so a
    # trunk:diffusion pair would come back as a command that folds something else
    folded = seeds or f"{config.trunk_seed}:{config.diffusion_seed}"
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
    help="Trunk seeds, each run as --seed s (e.g. 1,2,3 or 1-4), or trunk:diffusion pairs. Default: the config's seeds, once.",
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
@click.option(
    "--mode",
    type=click.Choice(("fast", "exact")),
    help="As in `foldjet fold`: model conventions (default: fast).",
)
@click.option(
    "--ref-conformers",
    type=click.Choice(("ccd", "rdkit")),
    help="As in `foldjet fold`: reference conformers, CCD coordinates or the "
    "RDKit ones a release ships (OpenDDE) (default: ccd).",
)
@click.option(
    "--download/--no-download",
    default=True,
    help="Fetch the missing weights and chemical component database (CCD) on "
    "first use (default: on).",
)
def fold_batch_command(model: str, inputs: tuple[Path, ...], **options: Any) -> int:
    """Predict many inputs with one model on one or more GPUs.

    INPUTS: directories (their FASTA / *.yaml / *.json files), .txt lists (one path per line) or input files.
    Each target gets <out>/<name>/seed-<s>/ with the files of `foldjet fold`, plus ranking.csv over
    all its seeds; <out>/batch_index.tsv lists every target and its best sample. For example:

      foldjet fold-batch af3 inputs/ --out runs/batch-1 --seeds 1,2,3 --gpus 0,1 \\
        --config docs/examples/inference/graph-buckets-bf16.yaml
    """
    return _fold_batch(model, inputs, **options)


def _fold_batch(model: str, inputs: tuple[Path, ...], **options: Any) -> int:
    """Run `fold-batch`: checks first, then the weights, then the scheduler."""
    from foldjet.models.inference import provision, require_weights

    try:
        # only what the run is checked with: a failure inside the scheduler, hours
        # in, keeps its traceback instead of arriving as one unhelpful line
        config, files, seeds = _checked(model, inputs, options)
    except (OSError, ValueError, yaml.YAMLError) as error:
        # as `foldjet fold` does through foldjet.cli.dispatch: one line, not a
        # traceback (a pydantic ValidationError is a ValueError)
        raise click.ClickException(str(error)) from error
    if options["checkpoint"] is None:
        if options["download"]:
            provision(model, weights=True, ccd=False)
        else:
            require_weights(model)  # say which weights are missing, and how to get them
    return _run(model, files, config, seeds, options)


def _checked(
    model: str, inputs: tuple[Path, ...], options: dict[str, Any]
) -> tuple[Any, list[Path], Any]:
    """Check everything the weights are not needed for; return what the run takes."""
    from foldjet.batch import collect_inputs
    from foldjet.models.inference import (
        check_option_files,
        provision,
        resolve_cli_config,
    )
    from foldjet.models.io.options import FoldArguments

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
        mode=options["mode"],
        ref_conformers=options["ref_conformers"],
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
    _check_gpus(options["gpus"])  # stop before any download: no CUDA, no such GPU
    # the small CCD database first: the input checks below look CCD codes up in it,
    # and a mistake in an input is then reported before the multi-GB weights
    if options["download"]:
        provision(model, weights=False, ccd=options["ccd_db"] is None)
    _check_inputs(
        model,
        files,
        fold,
        config,
        seeds=options["seeds"],
        msa_server=options["msa_server"],
    )
    return config, files, seeds


def _run(
    model: str, files: list[Path], config: Any, seeds: Any, options: dict[str, Any]
) -> int:
    """Hand the checked batch to the scheduler and report what it did."""
    from foldjet.batch import predict_batch
    from foldjet.models.io.paths import run_directory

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
        download=options["download"],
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
