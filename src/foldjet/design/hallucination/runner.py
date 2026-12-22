"""``foldjet design hallucinate MODEL``: the one runner all hallucination models share.

BindCraft, BindCraft2, BoltzDesign1, ef2inv and Mosaic are one procedure
(:mod:`foldjet.design.hallucination.loop`) over five rows of data
(:mod:`foldjet.design.hallucination.spec`). What differs is how a target becomes a
:class:`~foldjet.design.hallucination.targets.Setup` -- the predictor, its features and
its connected engine modules -- and that is one entry of :data:`SETUPS`. Everything
else is here once: option checks, the writer process forked before CUDA exists, the
weight read-ahead, the CUDA warm-up thread, the lanes, the optional validation stage,
the timing marks, the file verification and the exit code. The ``--target``-less form
prints the procedure the model's row describes (:func:`describe`).

To add a model to the family: a row in ``spec.py``, a ``<model>_setup(**options)`` in
``targets.py`` that returns a ``Setup`` and prints its backend line through
``report.say_backends``, and one :class:`ModelEntry` in :data:`SETUPS` (what it
requires, how its setup is called).
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import rich_click as click

from foldjet.config import get_config

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from foldjet.design.hallucination.targets import Setup


@dataclass
class Options:
    """Every ``design hallucinate`` option, once (filled by the command)."""

    model: str
    binder_length: int = 100
    seed: int = 0
    target: Path | None = None
    chain: str = "A"
    weights: tuple[Path, ...] = ()
    esmc: Path | None = None
    ccd: Path | None = None
    out: Path | None = None
    settings: Path | None = None
    hotspots: str | None = None
    lanes: int = 1
    length_bucket: int = 64
    mpnn_weights: Path | None = None
    validation_weights: tuple[Path, ...] = ()
    num_designs: int = 1
    graph: bool = True
    recycles: int = 0
    deterministic: bool = False
    #: model-specific options (colabdesign: the protocol and its arguments)
    extra: dict[str, Any] = field(default_factory=dict)
    #: the keywords of the sequence stage of ``--mpnn`` (:func:`foldjet.design.cli._mpnn_stage`), or ``None`` without it
    mpnn: dict[str, Any] | None = None
    #: hand over rejected trajectories too (smoke tests; upstream hands over accepted ones only)
    mpnn_rejected: bool = False


@dataclass(frozen=True)
class ModelEntry:
    """What one model adds to the shared run: its requirements and setup builder."""

    #: ``None`` when satisfied, else the usage error to raise.
    requires: Callable[[Options], str | None]
    #: ``(options, device, lane) -> Setup``; ``lane`` > 0 are the extra lanes' copies.
    build: Callable[[Options, Any, int], Setup]


def _af2_requires(options: Options) -> str | None:
    if not options.weights:
        return f"{options.model} needs --weights params_model_N_multimer_v3.npz"
    return None


def _build_bindcraft(options: Options, device: Any, lane: int) -> Setup:
    from foldjet.design.hallucination import targets  # noqa: PLC0415

    shared = {
        "target": options.target,
        "chain": options.chain,
        "binder_length": options.binder_length,
        "params": list(options.weights),
        "settings": options.settings,
        "seed": options.seed,
        "device": device,
        "graph": options.graph,
    }
    if options.model == "bindcraft":
        return targets.bindcraft_setup(**shared)
    return targets.bindcraft2_setup(
        **shared,
        hotspots=options.hotspots,
        length_bucket=options.length_bucket,
        force_checkpointing=lane > 0 or options.lanes > 1,
    )


def _boltz_requires(options: Options) -> str | None:
    if len(options.weights) != 1 or options.ccd is None:
        return "boltzdesign1 needs --weights (Boltz-1 .ckpt) and --ccd (ccd.pkl)"
    return None


def _build_boltzdesign1(options: Options, device: Any, lane: int) -> Setup:  # noqa: ARG001
    from foldjet.design.hallucination import targets  # noqa: PLC0415

    return targets.boltzdesign1_setup(
        target=options.target,
        binder_length=options.binder_length,
        checkpoint=options.weights[0],
        ccd=options.ccd,
        seed=options.seed,
        device=device,
        graph=options.graph,
        recycles=options.recycles,
    )


def _mosaic_requires(options: Options) -> str | None:
    if len(options.weights) != 1:
        return "mosaic needs --weights boltz2.miniworld.pt (foldjet weights download boltz2; convert boltz2)"
    return None


def _build_mosaic(options: Options, device: Any, lane: int) -> Setup:  # noqa: ARG001
    from foldjet.design.hallucination import targets  # noqa: PLC0415

    return targets.mosaic_setup(
        target=options.target,
        chain=options.chain,
        binder_length=options.binder_length,
        checkpoint=options.weights[0],
        seed=options.seed,
        device=device,
        graph=options.graph,
        hotspots=options.hotspots,
        recycles=options.recycles,
    )


def _ef2inv_requires(options: Options) -> str | None:
    if not options.weights or options.ccd is None:
        return "ef2inv needs --weights (an ESMFold2 directory) and --ccd (ccd.pkl)"
    return None


def _build_ef2inv(options: Options, device: Any, lane: int) -> Setup:  # noqa: ARG001
    from foldjet.design.hallucination import targets  # noqa: PLC0415

    return targets.ef2inv_setup(
        target=options.target,
        chain=options.chain,
        binder_length=options.binder_length,
        models=list(options.weights),
        esmc=options.esmc,
        ccd=options.ccd,
        seed=options.seed,
        device=device,
        graph=options.graph,
    )


def _colabdesign_requires(options: Options) -> str | None:
    if not options.weights:
        return "colabdesign needs --weights params_model_N_multimer_v3.npz"
    protocol = options.extra.get("protocol", "binder")
    if protocol != "hallucination" and options.target is None:
        return f"colabdesign --protocol {protocol} needs --target (a structure)"
    return None


def _build_colabdesign(options: Options, device: Any, lane: int) -> Setup:
    from foldjet.design.hallucination.colabdesign_setup import (  # noqa: PLC0415
        colabdesign_setup,
    )

    extra = dict(options.extra)
    extra["omit"] = extra.pop("omit_aas", "")
    return colabdesign_setup(
        target=options.target,
        chain=options.chain,
        length=options.binder_length,
        params=list(options.weights),
        seed=options.seed,
        device=device,
        graph=options.graph,
        hotspots=options.hotspots,
        recycles=options.recycles,
        length_bucket=options.length_bucket,
        force_checkpointing=lane > 0 or options.lanes > 1,
        **extra,
    )


SETUPS: dict[str, ModelEntry] = {
    "bindcraft": ModelEntry(_af2_requires, _build_bindcraft),
    "bindcraft2": ModelEntry(_af2_requires, _build_bindcraft),
    "boltzdesign1": ModelEntry(_boltz_requires, _build_boltzdesign1),
    "ef2inv": ModelEntry(_ef2inv_requires, _build_ef2inv),
    "colabdesign": ModelEntry(_colabdesign_requires, _build_colabdesign),
    "mosaic": ModelEntry(_mosaic_requires, _build_mosaic),
}


def check(options: Options) -> None:
    """Raise a usage error for an option set the model cannot run."""
    from foldjet.design.hallucination import handoff  # noqa: PLC0415

    if options.out is None:
        message = "--target needs --out (the directory the designs are written to)"
        raise click.UsageError(message)
    entry = SETUPS.get(options.model)
    if entry is None:
        known = ", ".join(SETUPS)
        message = f"unknown hallucination model {options.model!r} (one of {known})"
        raise click.UsageError(message)
    if message := entry.requires(options):
        raise click.UsageError(message)
    if bool(options.mpnn_weights) != bool(options.validation_weights):
        message = (
            "the validation stage needs both --mpnn-weights and --validation-weights"
        )
        raise click.UsageError(message)
    if options.mpnn is not None and options.model not in handoff.CONNECTED:
        message = f"--mpnn is wired for {', '.join(handoff.CONNECTED)}; {handoff.NOT_CONNECTED.get(options.model, 'this model holds no atom37 coordinates')}"
        raise click.UsageError(message)
    if options.mpnn_weights and options.model != "bindcraft2":
        message = (
            "--mpnn-weights/--validation-weights are bindcraft2's validation stage"
        )
        raise click.UsageError(message)


def describe(options: Options, *, as_json: bool) -> int:
    """Print the procedure the model's row (plus ``--settings``) describes."""
    from foldjet.design.hallucination import bindcraft as bc  # noqa: PLC0415
    from foldjet.design.hallucination import bindcraft2 as bc2  # noqa: PLC0415
    from foldjet.design.hallucination import spec as hspec  # noqa: PLC0415

    model, settings, binder_length = (
        options.model,
        options.settings,
        options.binder_length,
    )
    try:
        row = hspec.spec_for(model)
    except KeyError as error:
        raise click.ClickException(str(error)) from error

    stages = list(row.stages)
    if model == "colabdesign":
        from foldjet.design.hallucination import colabdesign as cd  # noqa: PLC0415

        extra = options.extra
        row = cd.colabdesign_spec(
            extra.get("protocol", "binder"),
            copies=extra.get("copies", 1),
            redesign=bool(extra.get("binder_chain")),
            repeat=extra.get("repeat", False),
            weights=extra.get("weights"),
            omit=extra.get("omit_aas", ""),
            optimiser=extra.get("optimizer", "sgd"),
            learning_rate=extra.get("learning_rate", 0.1),
            num_recycles=options.recycles,
        )
        stages = cd.schedule(
            extra.get("schedule", "design_3stage"),
            iters=extra.get("iters"),
            tries=extra.get("tries", 10),
            models=max(len(options.weights), 1),
            dropout=extra.get("dropout", True),
        )
    if settings is not None:
        if model not in {"bindcraft", "bindcraft2"}:
            message = f"--settings is BindCraft's own format; {model} has no such file"
            raise click.UsageError(message)
        loaded = json.loads(settings.read_text())
        if model == "bindcraft2":
            row = bc2.spec_from_settings(loaded)
            stages = bc2.schedule_from_settings(loaded)
        else:
            row = bc.spec_from_settings(loaded)
            stages = bc.four_stage_schedule(loaded, binder_length)

    procedure = {
        "model": row.model,
        "predictor": row.predictor,
        "parameter": {
            "shape": [binder_length, row.width],
            "alphabet": row.alphabet,
            "init": f"{row.init_scale} * {row.init}",
            "alpha": row.alpha,
            "omitted": sorted(
                {row.alphabet.index(aa) for aa in (row.omit or "").split(",") if aa}
                | set(row.omit_columns)
            ),
        },
        "optimiser": {
            "name": row.optimiser,
            "learning_rate": row.learning_rate,
            "momentum": row.momentum,
            "normalise_gradient": row.normalise_gradient,
            "scale_learning_rate": row.scale_learning_rate,
        },
        "losses": dict(sorted(row.weights.items())),
        "stages": [
            {
                "name": stage.name,
                "kind": stage.kind,
                "iters": stage.iters,
                "first": dataclasses.asdict(stage.values(0)),
                "last": dataclasses.asdict(stage.values(stage.iters - 1)),
            }
            for stage in stages
        ],
        "steps": sum(stage.iters for stage in stages),
        "seed": options.seed,
    }
    if as_json:
        click.echo(json.dumps(procedure, indent=2))
        return 0
    click.echo(
        f"{row.model}: {procedure['steps']} steps over {len(stages)} stages, "
        f"[{binder_length}, {row.width}] on {row.predictor}"
    )
    for stage in procedure["stages"]:
        first, last = stage["first"], stage["last"]
        click.echo(
            f"  {stage['name']:<12} {stage['iters']:>4} x {stage['kind']:<10} "
            f"soft {first['soft']:.2f}->{last['soft']:.2f}  "
            f"temp {first['temp']:.3f}->{last['temp']:.3f}  "
            f"hard {first['hard']:.2f}->{last['hard']:.2f}"
        )
    terms = "  ".join(f"{k} {v:g}" for k, v in procedure["losses"].items())
    click.echo(f"  losses: {terms}")
    return 0


def _warm_cuda(device: Any) -> threading.Thread:
    """Start the CUDA context and cuBLAS while the host builds the model (a thread).

    The first CUDA call of a process creates the context and the first matmul loads
    cuBLAS; both release the GIL, and both otherwise sit inside the first step.
    """
    import torch  # noqa: PLC0415

    def run() -> None:
        a = torch.randn(256, 256, device=device)
        (a @ a).sum().item()

    thread = threading.Thread(target=run, daemon=True, name="foldjet-cuda-warm")
    thread.start()
    return thread


def _weight_files(weights: tuple[Path, ...]) -> list[Path]:
    """Return the files to read ahead: a weight file, or a directory's safetensors."""
    files: list[Path] = []
    for path in weights:
        files.extend(sorted(path.glob("*.safetensors")) if path.is_dir() else [path])
    return files


def _validation(
    options: Options, setup: Setup, device: Any
) -> tuple[Callable[..., None], Any]:
    """BindCraft2's validation stage: the hook ``run_designs`` calls, the validator."""
    from foldjet.design.hallucination import targets  # noqa: PLC0415

    validator = targets.bindcraft2_validator(
        setup,
        mpnn=options.mpnn_weights,
        validation=list(options.validation_weights),
        settings=options.settings,
        out=options.out / "validation",
        device=device,
    )

    def validate_stage(
        index: int, trajectory: Any, owner: Any, trajectory_seed: int
    ) -> None:
        validator.run(
            f"design_{index:05d}",
            trajectory.positions,
            trajectory.atom_mask,
            setup.target_sequence,
            trajectory.sequence,
            owner.feats["residue_index"],
            seed=trajectory_seed,
        )

    # the refold graphs are captured here, beside the weight loading and the
    # design step's own capture, so the stage itself is replays only
    if isinstance(validator.fold, targets.ValidationFold):
        validator.fold.prewarm(
            recycles=int(validator.settings.get("validation_recycles", 3)),
            unbound=validator.unbound,
        )
    return validate_stage, validator


def _echo_timings(
    timings: dict[str, float],
    marks: dict[str, float],
    rows: list[dict[str, Any]],
    validator: Any,
) -> None:
    """``FOLDJET_DESIGN_TIMINGS``: where the seconds of this run went (stderr)."""
    from foldjet.design.hallucination import graph as graph_marks  # noqa: PLC0415
    from foldjet.design.hallucination import targets  # noqa: PLC0415

    if validator is not None:
        timings.update(
            {f"validate.{key}": value for key, value in validator.seconds.items()}
        )
        timings.update(
            {
                f"validate.fold.{key}": value
                for key, value in getattr(validator.fold, "seconds", {}).items()
            }
        )
    click.echo(f"timings (s, summed over designs): {json.dumps(timings)}", err=True)
    marks.update(targets.MARKS)
    marks.update(graph_marks.MARKS)
    click.echo(f"marks (epoch s): {json.dumps(marks)}", err=True)
    seconds = [round(float(r.get("seconds", 0)), 3) for r in rows]
    click.echo("design seconds: " + json.dumps(seconds), err=True)


def run(options: Options) -> int:
    """Run ``options.num_designs`` designs of one target in this process.

    The order is the point: the writer process is forked and the weight file is read
    into the page cache before torch is asked for a device, so the two overlap the
    imports and the model build; the model and the captured step are built once;
    every design after the first is ``restart`` + the stages; and the command ends
    with ``generation.leave`` only after the writer has verified every file it wrote.
    """
    check(options)
    from foldjet.utils import seed as seeding  # noqa: PLC0415

    held = contextlib.ExitStack()
    held.enter_context(seeding.seed_context(None, deterministic=options.deterministic))
    click.get_current_context().call_on_close(held.close)

    marks = {"entry": time.time()}
    from foldjet.design.hallucination.designs import (  # noqa: PLC0415
        DesignWriter,
        run_designs,
    )
    from foldjet.design.hallucination import handoff  # noqa: PLC0415
    from foldjet.design.prefetch import prefetch  # noqa: PLC0415

    writer = DesignWriter(options.out)  # forked before CUDA exists
    sequence_stage = None
    ahead = (*options.weights, *([options.esmc] if options.esmc is not None else []))
    read_ahead = prefetch(
        *_weight_files(ahead), *([options.ccd] if options.ccd is not None else [])
    )

    import torch  # noqa: PLC0415

    from foldjet.design import generation  # noqa: PLC0415

    marks["imports"] = time.time()
    device = torch.device("cuda")
    _warm_cuda(device)
    entry = SETUPS[options.model]
    validate_stage, validator = None, None
    try:
        setup = entry.build(options, device, 0)
        extra = [entry.build(options, device, lane) for lane in range(1, options.lanes)]
        if options.mpnn_weights:
            validate_stage, validator = _validation(options, setup, device)
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        writer.close()
        raise click.ClickException(str(error)) from error

    marks["setup"] = time.time()
    sequence = None
    if options.mpnn is not None:
        from foldjet.design.fused import stage_class  # noqa: PLC0415

        try:
            sequence_stage = stage_class(options.mpnn).from_keywords(options.mpnn)
        except (ImportError, OSError, ValueError, RuntimeError) as error:
            writer.close()
            raise click.ClickException(str(error)) from error
        sequence = handoff.sequence_handoff(sequence_stage, options.out, rejected=options.mpnn_rejected)
        marks["mpnn_loaded"] = time.time()
    read_ahead.join()
    marks["prefetch_joined"] = time.time()
    for note in setup.notes:
        click.echo(f"note: {note}", err=True)

    timings: dict[str, float] = {}
    rows = run_designs(
        setup.loop,
        setup.stages,
        count=options.num_designs,
        seed=options.seed,
        writer=writer,
        graph=options.graph and setup.graph_ok,
        # 3 -> 1: 54.2 -> 51.4 s, 3 repeats each
        warmup=get_config().design.hallucination.warmup_steps,
        connect=setup.connect,
        judge=setup.judge,
        target_sequence=setup.target_sequence,
        timings=timings,
        lanes=[(s.loop, s.connect) for s in extra],
        validate=validate_stage,
        sequence=sequence,
    )
    marks["designs"] = time.time()
    if sequence_stage is not None:
        click.echo(f"sequences: {json.dumps(handoff.finish(sequence_stage))}", err=True)
    marks["sequences"] = time.time()
    report = writer.close()
    marks["closed"] = time.time()
    if get_config().design.hallucination.timings:
        _echo_timings(timings, marks, rows, validator)
    click.echo(
        f"{options.model}: {len(rows)} designs -> {options.out} "
        f"({report.get('files', 0)} files, {len(report.get('bad', []))} bad)",
        err=True,
    )
    for bad in report.get("bad", []):
        click.echo(f"  bad: {bad}", err=True)
    if report.get("bad") or report.get("designs") != len(rows):
        return generation.leave(1)
    return generation.leave(0)
