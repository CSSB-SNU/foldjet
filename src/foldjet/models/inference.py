"""CLI-to-library adaptation; prediction orchestration belongs to foldjet.api."""
# ruff: noqa: PLC0415 - selected CLI execution imports optional backends lazily

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import click
import yaml

from foldjet.api import (
    _validate_target as _validate_input,  # noqa: F401 - legacy helper export
)
from foldjet.api import predict, resolve_config
from foldjet.data.inputs.build import load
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


def config_sets_seed(arguments: FoldArguments) -> bool:
    """Tell whether a ``--config`` file states a seed of its own, 0 included.

    ``Config`` cannot say it afterwards: its default seed is 0, so a file that asks
    for 0 outright (as `docs/examples/inference/native-bf16.yaml` does) looks exactly
    like a file that says nothing. The YAML is therefore read for the keys.
    """
    if arguments.config is None:
        return False
    try:
        data = yaml.safe_load(Path(arguments.config).expanduser().read_text())
    except (OSError, yaml.YAMLError):
        return False  # resolve_cli_config reports a file it cannot read
    return isinstance(data, dict) and any(
        key in data for key in ("seed", "trunk_seed", "diffusion_seed")
    )


def _seed_given(arguments: FoldArguments) -> tuple[int, str] | None:
    """Return the seed the command line gave and the option that gave it.

    ``--seed`` sets both seeds; ``--trunk-seed`` / ``--diffusion-seed`` set one each
    and cannot be combined with it (`foldjet.models.io.options` refuses that). The
    own name is returned so a message names what was actually typed.
    """
    if arguments.seed is not None:
        return arguments.seed, "--seed"
    if arguments.trunk_seed is not None:
        both = arguments.diffusion_seed == arguments.trunk_seed
        return arguments.trunk_seed, (
            "--trunk-seed/--diffusion-seed" if both else "--trunk-seed"
        )
    if arguments.diffusion_seed is not None:
        return arguments.diffusion_seed, "--diffusion-seed"
    return None


def _typed_seeds(arguments: FoldArguments) -> str:
    """Return the seed options as typed, so a message can say which to replace."""
    typed = [
        f"{name} {value}"
        for name, value in (
            ("--trunk-seed", arguments.trunk_seed),
            ("--diffusion-seed", arguments.diffusion_seed),
        )
        if value is not None
    ]
    return " ".join(typed) if typed else f"--seed {arguments.seed}"


def _batch_note(arguments: FoldArguments) -> str:
    """Remind a `--config` run to pass it to `fold-batch` too: it is not implied."""
    if arguments.config is None:
        return ""
    return (
        f" Give it --config {arguments.config} as well, or it folds with the defaults."
    )


def settle_seed(arguments: FoldArguments, payload: dict | None) -> None:
    """Settle the seed options against the input's ``modelSeeds``, before downloads.

    An AF3 JSON input states the seeds it is to be folded at (a lone 0, which the
    format requires of a file that cares nothing for seeds, asks for nothing). Where
    the command asked for no seed of its own, one seed becomes the fold's seed
    (:func:`foldjet.api.plan_prediction` applies it) and several stop the run, naming
    the `foldjet fold-batch --seeds` command that folds them all -- before this, the
    extra seeds were dropped without a word. Where a seed was asked for (`--seed`,
    `--trunk-seed`, `--diffusion-seed` or a `--config` file), that seed is folded and
    the line says so, so nothing is dropped in silence; against an explicit 0, which
    cannot be told from the default, the command asks which one was meant.
    """
    from foldjet.api import input_seeds, many_seeds_error

    seeds = input_seeds(payload)
    if not seeds:
        return
    given = _seed_given(arguments)
    from_config = given is None and config_sets_seed(arguments)
    if len(seeds) > 1:
        if given is None and not from_config:
            message = (
                f"{many_seeds_error(seeds, model=arguments.model)}"
                f"{_batch_note(arguments)}"
            )
            raise click.ClickException(message)
        listed = ", ".join(str(seed) for seed in seeds)
        click.secho(
            f"Warning: the input's modelSeeds asks for {len(seeds)} seeds "
            f"({listed}); folding the seed that was asked for instead. Fold them all "
            "with `foldjet fold-batch MODEL INPUT --out DIR --seeds "
            f"{','.join(str(s) for s in seeds)}`."
            f"{_batch_note(arguments)}",
            fg="yellow",
            err=True,
        )
        return
    if given is None:
        if from_config:
            click.secho(
                f"Warning: the input's modelSeeds asks for seed {seeds[0]}; folding "
                "the seed of --config instead.",
                fg="yellow",
                err=True,
            )
        return
    value, option = given
    # --seed sets both seeds, as modelSeeds does; --trunk-seed and --diffusion-seed
    # set one each, so the other half of the input's seed is not folded either way
    both = option in ("--seed", "--trunk-seed/--diffusion-seed")
    typed = _typed_seeds(arguments)
    if value == seeds[0] and both:
        return
    if value == 0:
        # a seed of 0 is also the default, so "0 wins" cannot be distinguished from
        # "nothing was given and the input's seed wins": ask instead of guessing
        instead = "" if both and option == "--seed" else f" in place of {typed}"
        message = (
            f"The input's modelSeeds asks for seed {seeds[0]} and {option} 0 was "
            f"given. Pass --seed {seeds[0]}{instead} to fold the seed the input "
            "names (it sets the trunk and the diffusion seed, as modelSeeds does, "
            "and cannot be combined with them), or set modelSeeds to [0] to fold "
            "seed 0."
        )
        raise click.UsageError(message)
    if not both:
        # one side only: name both seeds, since one of them is the default, not the
        # input's, and name the option to drop for `--seed`, which cannot join it
        trunk = arguments.trunk_seed or 0
        diffusion = arguments.diffusion_seed or 0
        click.secho(
            f"Warning: the input's modelSeeds asks for seed {seeds[0]}; folding trunk "
            f"seed {trunk} and diffusion seed {diffusion}, as {option} says. "
            f"`--seed {seeds[0]}` in place of {typed} sets both, as modelSeeds does.",
            fg="yellow",
            err=True,
        )
        return
    click.secho(
        f"Warning: the input's modelSeeds asks for seed {seeds[0]}; folding seed "
        f"{value} as {option} says.",
        fg="yellow",
        err=True,
    )


def _named(query: Query, name: str | None) -> Query:
    """Apply ``--name`` to the output directory and to the files inside it.

    A FASTA or a bare sequence is already a payload, so the name goes straight in.
    An AF3 JSON file is read here and handed on as that payload (its own relative
    MSA and template paths keep their directory, as ``base_dir``), and a YAML spec
    is loaded and renamed, because both name their files after the input's own
    ``name`` / ``spec.name``, not after the output directory.
    """
    if name is None:
        return query
    name = target_name(name)
    source = query.source
    base_dir = query.base_dir
    if isinstance(source, dict):
        source = {**source, "name": name}
    elif query.kind == "json":
        import json

        base_dir = Path(source).parent
        source = {**json.loads(Path(source).read_text()), "name": name}
    elif query.kind == "yaml":
        source = _respec(source, name)
    return Query(source, name, query.kind, base_dir)


def _respec(source: object, name: str) -> object:
    """Set a YAML spec's ``spec.name`` to ``--name``, so its files follow it too."""
    from dataclasses import replace

    target = load(source) if isinstance(source, (str, Path)) else source
    spec = target.spec
    return replace(
        target,
        spec=spec.__class__.model_validate({**spec.model_dump(), "name": name}),
    )


def _query(arguments: FoldArguments) -> Query:
    """Resolve the one input given: INPUT, or the hidden --spec / --input forms."""
    if arguments.query is not None:
        return _named(read_query(arguments.query), arguments.name)
    if arguments.spec is not None:
        target = load(arguments.spec)
        name = target_name(target.spec.name or Path(arguments.spec).stem)
        return _named(Query(target, name, "yaml"), arguments.name)
    if arguments.input is None:
        message = "Give one input: a FASTA, JSON or YAML file, or a sequence"
        raise ValueError(message)
    return _named(read_query(arguments.input), arguments.name)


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
            if result.manual or result.network:
                raise click.ClickException(result.message) from None
            if not result.installed:
                message = (
                    f"Could not install the {model} weights: {result.message}\n"
                    "See https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/WEIGHTS.md"
                )
                raise click.ClickException(message) from None
    if ccd:
        from foldjet.data.ccd import default_path
        from foldjet.data.ccd.prepare import main as ccd_main
        from foldjet.models.checkpoints.download import NetworkUnavailableError

        if not default_path().exists():
            _say("First use: setting up the chemical component database")
            try:
                ccd_main(["download"])
            except NetworkUnavailableError as error:
                raise click.ClickException(str(error)) from None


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
        named_cuda = device.partition(":")[0] in ("cuda", "")
        if gpu is None and named_cuda:  # stop here, not after the weights
            known = ", ".join(str(g.index) for g in report.gpus) or "none"
            message = (
                f"--device {device} is not a GPU this machine has "
                f"(it has {known})."
            )
            raise click.ClickException(message)
    if gpu is not None:
        _say(
            f"GPU: cuda:{gpu.index} {gpu.name} ({gpu.arch}, {gpu.free_gb:.0f} GB "
            f"free), {report.kernels(gpu)}"
        )
        warn_if_untested(report, gpu)
    return device


def lacks_msa(source: dict | Path) -> bool:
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
    if model.startswith("esmfold2") or not lacks_msa(source):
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
    import yaml

    from foldjet.data.ccd import default_path

    if not isinstance(query.source, (str, Path)):
        # an already loaded input (--spec, or a YAML renamed by --name) carries the
        # database its spec resolved to: the default one is still fetched
        named = getattr(getattr(query.source, "spec", None), "ccd_db", None)
        return named is not None and (
            Path(named).expanduser().resolve() == default_path().expanduser().resolve()
        )

    try:
        named = (yaml.safe_load(Path(query.source).read_text()) or {}).get("ccd_db")
    except (OSError, yaml.YAMLError, AttributeError):
        return False  # the loader reports a bad file
    return named is None or (
        (Path(query.source).parent / named).expanduser().resolve()
        == default_path().expanduser().resolve()
    )


def check_option_files(arguments: FoldArguments) -> None:
    """Name the option when a file it points to is missing (one actionable line)."""
    for option, path in (
        ("--config", arguments.config),
        ("--checkpoint", arguments.checkpoint),
        ("--ccd-db", arguments.ccd_db),
    ):
        if path is not None and not Path(path).expanduser().exists():
            message = f"{option}: file not found: {path}"
            raise click.ClickException(message)


def _payload(query: Query) -> dict | list | None:
    """Return the JSON of a FASTA / sequence / JSON input as it stands, else None.

    A list is returned as it is: an AlphaFold Server job file is one, and
    :func:`validate_chemistry` reports it here rather than after the weights.
    """
    source = query.source
    if isinstance(source, dict):
        return source
    if isinstance(source, Path) and source.suffix.lower() == ".json":
        try:
            return json.loads(source.read_text())
        except (OSError, ValueError):
            return None  # the loader reports a bad file
    return None


def validate_chemistry(query: Query) -> dict | None:
    """Check the dialect, residue letters and SMILES: no database, no GPU, no download.

    Returns the payload to check the CCD codes of, or None for a YAML input.
    """
    from copy import deepcopy

    from foldjet.inputs import is_server_json, normalize_payload, server_json_error

    payload = _payload(query)
    if payload is None:
        return None
    if is_server_json(payload):
        raise server_json_error()  # before the weights, naming the formats read
    if not isinstance(payload, dict) or not isinstance(payload.get("sequences"), list):
        return None  # another dialect: the loader reports it
    return normalize_payload(deepcopy(payload))


def ccd_lookup(arguments: FoldArguments) -> set[str] | None:
    """Return the CCD codes the database holds, or None where it is not there.

    Opening it parses a manifest and stats every file it names, so a batch takes the
    lookup once and checks every input against it.
    """
    from foldjet.data.ccd import CCDDatabase, default_path

    path = (
        Path(arguments.ccd_db).expanduser()
        if arguments.ccd_db is not None
        else default_path()
    )
    if not path.exists():  # else the prediction reports the missing database
        return None
    return CCDDatabase(path).lookup


def validate_ccd_codes(arguments: FoldArguments, payload: dict) -> None:
    """Check CCD codes against the database, when it is present (it is small)."""
    from foldjet.inputs import check_ccd_codes

    lookup = ccd_lookup(arguments)
    if lookup is not None:
        check_ccd_codes(lookup, payload)


def require_weights(model: str) -> None:
    """With ``--no-download``: stop with one message when the weights are missing."""
    from foldjet.models.checkpoints.download import manual_instructions, manual_models
    from foldjet.models.checkpoints.miniworld import resolve_native

    try:
        resolve_native(model)
    except FileNotFoundError:
        if model in manual_models():
            raise click.ClickException(manual_instructions(model)) from None
        message = (
            f"weights for {model} are not installed and --no-download is set; "
            f"run: foldjet weights download {model}"
        )
        raise click.ClickException(message) from None


def _warn_reused(out: Path | None) -> None:
    """Warn that an explicit ``--out`` holding files is reused."""
    if out is not None and out.is_dir() and any(out.iterdir()):
        click.secho(
            f"Warning: output directory {out} is not empty: files with the same name "
            "are overwritten, older samples stay",
            fg="yellow",
            err=True,
        )


def execute(arguments: FoldArguments) -> int:
    """Call the public API used by external Python applications.

    Order: the configuration file is validated, the input is read and its residues,
    SMILES and seeds checked, the GPU is checked, then (with downloads on) only the
    small CCD database is fetched to check the CCD codes, and only then the multi-GB
    weights. What the input says about the chemistry, the seeds and the options is
    therefore reported before anything large is downloaded; what only the featuriser
    can judge (an unknown top-level key of an AF3 JSON, a dialect mismatch) is still
    reported after the weights.
    """
    check_option_files(arguments)
    config = resolve_cli_config(arguments)
    query = _query(arguments)
    if arguments.msa_server and query.kind == "yaml":
        # the refusal lives in add_msas, which runs after the weights; say it here
        from foldjet.msa_server import NO_MSA_SERVER_FOR_YAML

        raise click.ClickException(NO_MSA_SERVER_FOR_YAML)
    payload = validate_chemistry(query)
    settle_seed(arguments, payload)
    output = run_directory(arguments.out, model=arguments.model, name=query.name)
    _warn_reused(output if arguments.out is not None else None)
    if not arguments.msa_server:
        # the payload is already parsed; `query.source` would read the file again
        source = payload if payload is not None else query.source
        warn_without_msa(arguments.model, source)
    device = check_gpu(arguments.device)
    if arguments.download and _needs_default_ccd(arguments, query):
        provision(arguments.model, weights=False, ccd=True)
    if payload is not None:
        validate_ccd_codes(arguments, payload)
    if arguments.checkpoint is None:
        if arguments.download:
            provision(arguments.model, weights=True, ccd=False)
        else:
            require_weights(arguments.model)
    inputs = query.source
    if arguments.msa_server:
        from foldjet.msa_server import add_msas

        inputs = add_msas(inputs, cache=output / "msa")
    result = predict(
        inputs,
        config,
        model=arguments.model,
        checkpoint=arguments.checkpoint,
        out=output,
        samples=arguments.samples,  # None: the YAML spec's own count, else five
        seed_given=_seed_given(arguments) is not None or config_sets_seed(arguments),
        ccd_db=arguments.ccd_db,
        # a renamed AF3 JSON travels as its payload: its own MSA and template paths
        # are still read from the file's directory
        base_dir=query.base_dir,
        download=False,  # provisioned above, or turned off with --no-download
        engine_cache_dir=arguments.engine_cache_dir,
        verbose=True,
        device=device,
    )
    print(summary(result.report, output), flush=True)  # noqa: T201 - CLI output
    return 0


def _shown(path: Path) -> Path:
    """``path`` relative to the current directory when it lies below it."""
    try:
        return path.relative_to(Path.cwd())
    except ValueError:
        return path


def summary(report: dict, output: Path) -> str:
    """Say where the structures are and which sample is best, in a few lines."""
    cifs = [Path(p) for p in report.get("prediction_cifs") or []]
    ranking = report.get("af3_ranking") or {}
    best = ranking.get("best_sample")
    lines = [f"Wrote {len(cifs)} structure(s) to {_shown(output)}"]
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
        lines.append(f"Full report (confidences, settings): {_shown(report_file)}")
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
