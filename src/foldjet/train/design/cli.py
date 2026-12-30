"""``foldjet design train --model X``: the one dispatch of every trainer.

Each model registers one function ``(Request) -> int`` with :func:`trainer`;
``design train`` builds the :class:`Request` from its options and calls :func:`run`.
``--set KEY=VALUE`` goes through :func:`~foldjet.train.design.config.apply_overrides`
onto the model's config dataclass (the RFD4 flow / autoencoder take upstream's
OmegaConf dotlist, which is their configuration).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING

import rich_click as click

from foldjet.train.design import logs, runtime
from foldjet.train.design.config import parse_overrides

if TYPE_CHECKING:
    from collections.abc import Callable


@dataclasses.dataclass
class Request:
    """The options of ``design train`` (a trainer reads what it needs)."""

    model: str
    out: Path
    seed: int
    graph: bool
    overrides: tuple[str, ...] = ()
    data: Path | None = None
    weights: Path | None = None
    init: Path | None = None
    steps: int | None = None
    gpus: int = 1
    nodes: int = 1
    engine: str = "auto"
    dtype: str = "tf32"
    smoke_data: bool = False
    accept_terms: bool = False
    boltzgen_config: str = "small"
    experiment: str | None = None
    recipe: str | None = None


TRAINERS: dict[str, Callable[[Request], int]] = {}
DATA_OPTIONAL = frozenset({"apnovo"})  # the synthetic set


def trainer(
    *names: str,
) -> Callable[[Callable[[Request], int]], Callable[[Request], int]]:
    """Register a trainer under ``--model`` names."""

    def register(function: Callable[[Request], int]) -> Callable[[Request], int]:
        for name in names:
            TRAINERS[name] = function
        return function

    return register


def run(request: Request) -> int:
    """Run the trainer of ``request.model``; the caller reports its errors."""
    if request.data is None and request.model not in DATA_OPTIONAL:
        message = "--data is required"
        raise click.UsageError(message)
    with runtime.deterministic_run():
        return TRAINERS[request.model](request)


def _one_gpu(request: Request, name: str) -> None:
    if request.gpus > 1 or request.nodes > 1:
        message = f"{name} training runs on one GPU here (--gpus 1, --nodes 1)"
        raise ValueError(message)


@trainer("apnovo")
def apnovo(request: Request) -> int:
    """Train AlphaProtein Novo's denoiser (``foldjet.models.design.models.apnovo.train``)."""
    from foldjet.models.design import generation
    from foldjet.models.design.models.apnovo import train as apnovo_train
    from foldjet.models.design.shared import terms

    reserved = {"out", "data", "init", "seed", "steps", "graph"}
    try:
        values = parse_overrides(
            apnovo_train.TrainConfig(out=""), request.overrides, reserved=reserved
        )
    except ValueError as error:
        raise click.UsageError(str(error)) from error
    if request.weights is not None:
        terms.require("apnovo", accepted=request.accept_terms, weights=request.weights)
    if request.init is not None and request.weights is not None:
        message = "--init and --weights (generator.bin.zst) exclude each other"
        raise click.UsageError(message)
    start = request.weights if request.weights is not None else request.init
    data = None if request.smoke_data else request.data
    cfg = apnovo_train.TrainConfig(
        out=str(request.out),
        data=None if data is None else str(data),
        seed=request.seed,
        graph=request.graph,
        init=None if start is None else str(start),
        **({"steps": request.steps} if request.steps is not None else {}),
        **values,
    )
    summary = apnovo_train.train(cfg)
    last = summary["history"][-1]
    click.echo(
        f"AlphaProtein Novo training: {cfg.steps} steps, "
        f"{last['ms_per_step']:.1f} ms/step, "
        f"loss {last['loss']:.4f}, mse {last['mse']:.2f}"
    )
    return generation.leave(0)


@trainer("proteinmpnn", "ligandmpnn")
def mpnn(request: Request) -> int:
    """ProteinMPNN / LigandMPNN on a cache from ``mpnn-prepare`` (``--data CACHE``)."""
    from foldjet.models.design import generation
    from foldjet.models.design.models.mpnn import train as mpnn_train
    from foldjet.train.design.config import apply_overrides

    kind = "ligand" if request.model == "ligandmpnn" else "protein"
    neighbors, noise = mpnn_train.model_defaults(kind)
    cfg = mpnn_train.TrainConfig(
        cache=str(request.data),
        output=str(request.out),
        model=kind,
        seed=request.seed,
        graph=request.graph,
        neighbors=neighbors,
        noise=noise,
        init_from=None if request.init is None else str(request.init),
        **({"max_steps": request.steps} if request.steps is not None else {}),
    )
    apply_overrides(
        cfg,
        request.overrides,
        reserved={"cache", "output", "model", "seed", "graph", "init_from"},
    )
    mpnn_train.train(cfg)
    return generation.leave(0)


@trainer("pxdesign")
def pxdesign(request: Request) -> int:
    """Train PXDesign-d's diffusion module on the engine, from PDB shards."""
    from foldjet.models.design import generation
    from foldjet.models.design.models.pxdesign import data as pxdesign_data
    from foldjet.models.design.models.pxdesign import train as pxdesign_train

    _one_gpu(request, "PXDesign")
    cfg = pxdesign_train.paper_config(
        steps=request.steps,
        seed=request.seed,
        engine=request.engine == "auto",
        graph=request.graph,
        overrides=request.overrides,
    )
    shards = pxdesign_data.ShardSet(request.data)
    epochs = -(-cfg.steps * cfg.batch_size // len(shards)) + 1
    source = pxdesign_data.loader(
        request.data,
        seed=request.seed,
        epochs=epochs,
        workers=cfg.workers,
        prefetch=cfg.prefetch,
        pad=True,
    )
    summary = pxdesign_train.train(cfg, source)
    logs.dump_summary(summary, Path(request.out) / "summary.json", indent=2)
    click.echo(
        f"PXDesign training: {summary['steps']} updates of {cfg.batch_size} examples, "
        f"{summary['step_s_mean']:.3f} s each; "
        f"engine moved {summary['moved']}; peak {summary['peak_gib']:.1f} GiB"
    )
    return generation.leave(0)


@trainer("boltzgen")
def boltzgen(request: Request) -> int:
    """Upstream's ``Training`` task, diffusion module on the engine."""
    from foldjet.models.design import generation
    from foldjet.models.design.models.boltzgen import train as boltzgen_train

    _one_gpu(request, "BoltzGen")
    cfg = boltzgen_train.configure(
        request.boltzgen_config,
        data=request.data,
        out=request.out,
        seed=request.seed,
        steps=request.steps,
        init=request.init,
        overrides=request.overrides,
        smoke=request.smoke_data,
    )
    summary = boltzgen_train.train(
        cfg,
        engine=request.engine == "auto",
        graph=request.graph,
        dtype=request.dtype,
        seed=request.seed,
    )
    logs.dump_summary(summary, Path(request.out) / "summary.json", tag="BOLTZGEN_TRAIN")
    click.echo(
        f"BoltzGen training: {summary['micro_batches']} micro-batches, "
        f"{summary['wall_per_batch_s']:.3f} s each; engine moved {summary['moved']}"
    )
    return generation.leave(0)


@trainer("flow", "autoencoder")
def rfd4(request: Request) -> int:
    """RFD4-Proteina: upstream's Lightning run with its step on CUDA graphs."""
    from foldjet.models.design import generation
    from foldjet.models.design.shared.prefetch import prefetch

    if request.weights is None:
        message = "--weights is required for RFD4-Proteina"
        raise ValueError(message)
    weights, init, autoencoder = (
        request.weights,
        request.init,
        request.model == "autoencoder",
    )
    # the checkpoints are read into the page cache while the imports below run
    # (the flow command without a recipe starts from the released bundle, ``hf_ckpt_path`` = ``weights``: model.safetensors)
    prefetch(
        *(
            []
            if autoencoder or request.recipe is not None
            else [weights / "model.safetensors"]
        ),
        weights / "ae_checkpoints" / "rfd4_proteina_ae-ema.ckpt",
        *(
            []
            if autoencoder
            else [weights / "flow_checkpoints" / "rfd4_proteina_flow-ema.ckpt"]
        ),
        *([init] if init is not None else []),
    )
    # PEFT (-> Transformer Engine, ~8 s of imports) is only imported if a run adapts the
    # denoiser (LoRA configured), as in generation;
    # in place before the first import of rfproteina below
    from foldjet.models.design.models.rfd4 import core as rfd4_core

    lora_deferred = rfd4_core.deferred_lora()
    lora_deferred.__enter__()
    from foldjet.models.design.models.rfd4 import ae_train as rfd4_ae_train
    from foldjet.models.design.models.rfd4 import train as rfd4_train
    from foldjet.train.design import loop

    # the process streams; upstream's own Hydra seed key is the RFD4 owner's (open item)
    loop.seed_process(request.seed)
    if request.recipe is not None and request.experiment is not None:
        message = "--recipe and --experiment exclude each other"
        raise ValueError(message)
    if autoencoder:
        if (
            request.gpus > 1
            or request.nodes > 1
            or request.recipe is not None
            or init is not None
        ):
            message = "--gpus, --nodes, --recipe and --init train the flow model only"
            raise ValueError(message)
        argv = rfd4_ae_train.arguments(
            weights,
            request.out,
            experiment=request.experiment or rfd4_ae_train.TUTORIAL,
            overrides=request.overrides,
        )
        runners = rfd4_ae_train.train(argv, data=request.data, graph=request.graph)
    else:
        if init is not None:
            rfd4_train.check_pretrain_checkpoint(init)
        argv = rfd4_train.arguments(
            weights,
            request.out,
            experiment=request.experiment or rfd4_train.TUTORIAL,
            overrides=request.overrides,
            gpus=request.gpus,
            nodes=request.nodes,
            recipe=request.recipe,
            init=init,
        )
        runners = rfd4_train.train(
            argv,
            data=request.data,
            engine=request.engine == "auto",
            graph=request.graph,
        )
    lora_deferred.__exit__(None, None, None)
    for runner in runners:
        click.echo(
            f"training step graphs: {runner.captures} captured, "
            f"{runner.replays} replayed, {runner.fallbacks} steps eager"
        )
    # Lightning has written its last file: skip the interpreter teardown
    return generation.leave(0)
