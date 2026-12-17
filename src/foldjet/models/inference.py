"""CLI-to-library adaptation; prediction orchestration belongs to foldjet.api."""
# ruff: noqa: PLC0415 - selected CLI execution imports optional backends lazily

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import click

from foldjet.api import (
    _validate_target as _validate_input,  # noqa: F401 - legacy helper export
)
from foldjet.api import predict, resolve_config, validate_input
from foldjet.data.inputs.build import load
from foldjet.errors import WeightsNotFoundError
from foldjet.models.io.paths import run_directory
from foldjet.query import Query, read_query, target_name

if TYPE_CHECKING:
    from foldjet.models.config import Config
    from foldjet.models.io.options import FoldArguments


def _explicit(arguments: FoldArguments, names: tuple[str, ...]) -> dict:
    """Collect explicit overrides without replacing omitted or false values."""
    return {
        name: getattr(arguments, name)
        for name in names
        if getattr(arguments, name) is not None
    }


def resolve_cli_config(arguments: FoldArguments) -> Config:
    """Merge explicit options; omitted booleans never overwrite YAML."""
    config = resolve_config(arguments.config)
    data = config.model_dump()
    data.update(
        _explicit(
            arguments,
            (
                "backend",
                "precision",
                "mode",
                "ref_conformers",
                "trunk_seed",
                "diffusion_seed",
            ),
        )
    )
    if arguments.seed is not None:
        data.update(trunk_seed=arguments.seed, diffusion_seed=arguments.seed)
    data["execution"].update(
        _explicit(
            arguments,
            (
                "compile",
                "cuda_graph",
                "bucketing",
                "tf32",
                "max_graphs",
                "benchmark_repeats",
            ),
        )
    )
    if arguments.execution_scope is not None:
        data["execution"]["scope"] = arguments.execution_scope
    if arguments.cuda_graph is None and (
        "cuda_graph" not in config.execution.model_fields_set
    ):
        # The CLI's default (the library's stays off): sampler graphs are faster for
        # one fold and for many, with the same outputs.
        data["execution"]["cuda_graph"] = (
            not data["execution"]["compile"]
            and data["execution"]["scope"] == "denoiser"
        )
    data["trunk"].update(_explicit(arguments, ("recycles", "msa_depth")))
    if arguments.steps is not None:
        data["diffusion"]["steps"] = arguments.steps
    if arguments.save_images:
        data["output"]["images"] = arguments.save_images
    return resolve_config(data)


DEFAULT_SAMPLES = 5


def _query(arguments: FoldArguments) -> Query:
    """Resolve the one input given: INPUT, or the hidden --spec / --input forms."""
    if arguments.query is not None:
        return read_query(arguments.query)
    if arguments.spec is not None:
        target = load(arguments.spec)
        name = target_name(target.spec.name or Path(arguments.spec).stem)
        return Query(target, name, "yaml")
    if arguments.input is None:
        message = "Give one input: a FASTA, JSON or YAML file, or a sequence"
        raise ValueError(message)
    return read_query(arguments.input)


def _say(message: str) -> None:
    print(message, flush=True)  # noqa: T201 - CLI progress


def provision(model: str, *, weights: bool, ccd: bool) -> None:
    """Download what a first fold needs: the model's weights, the CCD database.

    The CLI (``--no-download``) and ``foldjet.predict`` / ``foldjet.load_model``
    (``download=False``) both do this on first use.
    """
    if weights:
        from foldjet.models.checkpoints.download import download_weights
        from foldjet.models.checkpoints.miniworld import resolve_native

        try:
            resolve_native(model)
        except FileNotFoundError:
            first_use = _first_use(model)
            if first_use:
                _say(f"First use of {model}: {first_use}")
            (result,) = download_weights([model], report=_say)
            if result.manual:
                raise WeightsNotFoundError(result.message) from None
            if not result.installed:
                message = (
                    f"Could not install the {model} weights: {result.message}\n"
                    "See https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/WEIGHTS.md"
                )
                raise WeightsNotFoundError(message) from None
    if ccd:
        from foldjet.data.ccd import default_path
        from foldjet.data.ccd.prepare import main as ccd_main

        if not default_path().exists():
            _say("First use: setting up the chemical component database")
            ccd_main(["download"])


def _first_use(model: str) -> str:
    """Say what installing ``model`` is about to do: not every install downloads."""
    from foldjet.models.checkpoints import DEFAULT_FILES, resolve
    from foldjet.models.checkpoints.download import hosted_files, manual_models

    try:
        resolve(model, DEFAULT_FILES[model])
    except FileNotFoundError:
        if model in manual_models():
            return ""  # nothing is about to happen: the user is told what to do
        if hosted_files(model):
            return "downloading its weights"
        return "downloading and converting its weights"
    return "converting its weights"


def check_gpu(device: str | None) -> str | None:
    """Stop early, with the fix, where FoldJet cannot run; else name the GPU it uses.

    Without ``--device`` the GPU with the most free memory is chosen.
    """
    from foldjet.gpu import detect, warn_if_untested

    report = detect(driver_info=False)
    if report.problem:
        raise click.ClickException(report.problem)
    if device is None:
        gpu = report.best()
        device = None if gpu is None else f"cuda:{gpu.index}"
    else:
        suffix = device.rpartition(":")[2] if ":" in device else "0"
        index = int(suffix) if suffix.isdigit() else -1
        gpu = next((g for g in report.gpus if g.index == index), None)
    if gpu is not None:
        _say(
            f"GPU: cuda:{gpu.index} {gpu.name} ({gpu.arch}, {gpu.free_gb:.0f} GB "
            f"free), {report.kernels(gpu)}"
        )
        warn_if_untested(report, gpu)
    return device


def _lacks_msa(source: dict | Path) -> bool:
    """Tell whether a FASTA / sequence / AF3 JSON input has a protein with no MSA."""
    data = source
    if isinstance(source, Path):
        if source.suffix.lower() != ".json":
            return False  # a YAML input states its MSAs itself
        try:
            data = json.loads(source.read_text())
        except (OSError, ValueError):
            return False  # the loader reports a bad file
    chains = data.get("sequences") if isinstance(data, dict) else None
    for chain in chains or []:
        protein = chain.get("protein") if isinstance(chain, dict) else None
        if isinstance(protein, dict) and not any(
            protein.get(key)
            for key in ("unpairedMsa", "unpairedMsaPath", "pairedMsa", "pairedMsaPath")
        ):
            return True
    return False


def warn_without_msa(model: str, source: dict | Path) -> None:
    """Say so when an MSA-based model is about to fold from the sequence alone."""
    if model.startswith("esmfold2") or not _lacks_msa(source):
        return
    click.secho(
        "Warning: no MSA for at least one protein chain, so it is folded from its "
        "sequence alone, which is often much less accurate.\n"
        "  Add --msa-server to fetch one (sends the sequences to api.colabfold.com), "
        "or give an .a3m file: >A|protein|chain_A.a3m",
        fg="yellow",
        err=True,
    )


def _needs_default_ccd(arguments: FoldArguments, query: Query) -> bool:
    """Whether the first fold should fetch the CCD database to its default place.

    Not when ``--ccd-db`` names one; a YAML input that points at its own database
    (``ccd_db:``) keeps it, one that leaves the default gets it provisioned too.
    """
    if arguments.ccd_db is not None:
        return False
    if not query.is_yaml:
        return True
    if not isinstance(query.source, (str, Path)):
        return False  # an already loaded input names its own database
    import yaml

    from foldjet.data.ccd import default_path

    try:
        named = (yaml.safe_load(Path(query.source).read_text()) or {}).get("ccd_db")
    except (OSError, yaml.YAMLError, AttributeError):
        return False  # the loader reports a bad file
    return named is None or (
        (Path(query.source).parent / named).expanduser().resolve()
        == default_path().expanduser().resolve()
    )


def execute(arguments: FoldArguments) -> int:
    """Call the public API used by external Python applications."""
    query = _query(arguments)
    output = run_directory(arguments.out, model=arguments.model, name=query.name)
    if not arguments.msa_server:
        warn_without_msa(arguments.model, query.source)
    device = check_gpu(arguments.device)
    config = resolve_cli_config(arguments)
    # Order matters: the small CCD database first, then the input is checked against
    # it, and only then the multi-GB weights are downloaded (a typo fails in seconds).
    if arguments.download:
        provision(
            arguments.model, weights=False, ccd=_needs_default_ccd(arguments, query)
        )
    validate_input(query.source, config, model=arguments.model, ccd_db=arguments.ccd_db)
    if arguments.download and arguments.checkpoint is None:
        provision(arguments.model, weights=True, ccd=False)
    inputs = query.source
    if arguments.msa_server:
        from foldjet.msa_server import add_msas

        inputs = add_msas(inputs, cache=output / "msa")
    samples = arguments.samples
    if samples is None and not query.is_yaml:
        samples = DEFAULT_SAMPLES
    result = predict(
        inputs,
        config,
        model=arguments.model,
        checkpoint=arguments.checkpoint,
        out=output,
        samples=samples,
        ccd_db=arguments.ccd_db,
        download=False,  # provisioned above, or turned off with --no-download
        engine_cache_dir=arguments.engine_cache_dir,
        verbose=True,
        device=device,
    )
    print(summary(result.report, shown_path(output, arguments.out)), flush=True)  # noqa: T201 - CLI output
    return 0


def shown_path(output: Path, given: str | Path | None) -> Path:
    """Name the output directory the way the user wrote it (relative stays relative).

    ``--out`` as given; the default ``foldjet_out/<name>`` relative to the current
    directory, unless it lies elsewhere (``$FOLDJET_RUNS``).
    """
    if given is not None:
        return Path(given).expanduser()
    try:
        return output.relative_to(Path.cwd().resolve())
    except ValueError:
        return output


def summary(report: dict, output: Path) -> str:
    """Say where the structures are and which sample is best, in a few lines."""
    cifs = [Path(p) for p in report.get("prediction_cifs") or []]
    ranking = report.get("af3_ranking") or {}
    best = ranking.get("best_sample")
    lines = [f"Wrote {len(cifs)} structure(s) to {output}"]
    if best is not None and best < len(cifs):
        terms = (ranking.get("samples") or [{}])[best]
        scores = ", ".join(
            f"{key} {terms[key]:.3f}"
            for key in ("ranking_score", "ptm", "iptm")
            if isinstance(terms.get(key), (int, float))
        )
        lines.append(f"Best: {cifs[best].name}" + (f" ({scores})" if scores else ""))
    plddt = report.get("mean_plddt")
    if isinstance(plddt, (int, float)):
        lines.append(f"Mean pLDDT: {plddt * 100 if plddt <= 1 else plddt:.1f}")
    if cifs:
        stem = cifs[0].stem if len(cifs) == 1 else cifs[0].stem.rsplit("-", 1)[0]
        report_file = output / f"{stem}.json"
        lines.append(f"Full report (confidences, settings): {report_file}")
    return "\n".join(lines)


def run(model: str, argv: list[str]) -> int:
    """Compatibility entry point through the shared parser."""
    import rich_click as click
    import yaml

    from foldjet.models.io.options import parse

    arguments = parse(model, argv)
    try:
        return execute(arguments)
    except (OSError, ValueError, yaml.YAMLError) as error:
        failure = click.ClickException(str(error))
        failure.show()
        raise SystemExit(failure.exit_code) from error
