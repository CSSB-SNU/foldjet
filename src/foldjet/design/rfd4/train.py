"""RFD4-Proteina training: upstream's Lightning run with its step on CUDA graphs.

Data, model, optimizers, schedulers, callbacks and checkpoints are upstream's
``rfd4-train``. Only ``Proteina.training_step`` is replaced: the same step, with the
forward and backward on :class:`~foldjet.design.rfd4.TrainStepRunner` and the trunk on
foldjet-engine (training upstream's own parameters). One GPU, or one process per GPU under
SLURM (``srun --ntasks-per-node=N``, see :func:`arguments`): the model is not wrapped in
DDP (the backward runs in a CUDA graph its reducer never sees); the gradients are
averaged over the ranks once per optimizer update instead.
"""
# ruff: noqa: PLC0415 - the upstream package and the engine are optional

from __future__ import annotations

import collections
import contextlib
import functools
import os
import sys
import warnings
from typing import TYPE_CHECKING

import torch

from foldjet.design.rfd4 import core as rfd4
from foldjet.design.rfd4 import data as rfd4_data

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

#: Upstream's own tutorial: the released model on its small PLINDER subset.
TUTORIAL = "tutorial/finetune_test_dataset"

#: The paper's two flow-training stages (RFD4-Proteina, Section S4.2 and Table S12):
#: upstream's release experiment, the global batch in examples per optimizer update,
#: and the updates the stage is trained for. Each example is K = 4 noised candidates.
#: Pretraining: from scratch, crop 256, Muon and Adam. Fine-tuning: LoRA (rank 32,
#: scaling 64, no dropout) on the attention projections of the pretrained model, crop
#: 384, Muon. Upstream's release configs leave the run unbounded (``max_epochs``
#: 10,000,000): the paper's counts are set here, as whole epochs of
#: ``opt.steps_per_epoch`` updates, which is what upstream checkpoints on.
RECIPES = {
    "pretrain": ("sota", 512, 320_000),
    "finetune": ("sota_finetune", 256, 60_000),
}
#: examples per GPU per micro-step: both recipes take ``dataloaders.batch_size`` 4
#: rows of ``training.exploration_k`` 4 candidates, which the recipe pins
_RECIPE_ROWS = 4
_RECIPE_CANDIDATES = 4
#: each recipe's ``opt.steps_per_epoch``, upstream's own (the default 2,000 for
#: pretraining, 1,000 in the LoRA config): the updates it checkpoints and validates on
_RECIPE_EPOCHS = {"pretrain": 2000, "finetune": 1000}

#: What one fine-tuning step costs a card, at the recipe's crop of 384 tokens, with the
#: recycle-depth graphs and upstream's ``nn.checkpointing: none``: a fixed part and a
#: part for each batch row. Measured on an H100 (reserved, 14 graphs, 120 steps): one
#: row 37.7 GiB, two rows 65.6 GiB, four rows out of memory. The step itself holds
#: 3.7 GiB of weights, optimizer state and EMA, and 8.2 GiB of pair-shaped activations
#: a row (B x N x N x C, so 2.25 times the crop-256 pretraining stage).
_FINETUNE_BASE_GIB, _FINETUNE_ROW_GIB = 10.0, 28.0

#: Batch entries for logging and validation, which the flow model and its loss do not
#: read. They differ in every batch (atom and token counts), and a graph is specific
#: to the numbers in its batch: kept, they would capture a new graph every step.
_METADATA = ("extra_info", "task", "specification", "metrics_tags")


#: upstream callbacks with a gradient or optimizer hook that read no gradient
_PASSIVE_CALLBACKS = ("LightningTimingCallback", "SkipNanGradCallback", "TLossMonitoringCallback")

#: optimizer steps the host may be ahead of the GPU (bounds the batches held)
_AHEAD = 4

#: bytes per all-reduce of the gradient average (one bucket per dtype run)
_BUCKET = 256 << 20


def _skips_nan(trainer) -> bool:  # noqa: ANN001
    return any(type(c).__name__ == "SkipNanGradCallback" for c in trainer.callbacks)


def _optimizer_graph(module, optimizers: list, clip: float | None):  # noqa: ANN001, ANN202
    """Return the model's optimizer graph, or None while it cannot be one.

    The first step is upstream's own (it makes the optimizer states); a callback
    that reads or edits gradients before the step keeps every step upstream's.
    """
    from lightning import Callback

    from foldjet.design.rfd4 import optim as rfd4_optim

    if "_foldjet_optim" in module.__dict__:
        return module.__dict__["_foldjet_optim"]
    for callback in module.trainer.callbacks:
        hooked = any(
            getattr(type(callback), hook) is not getattr(Callback, hook)
            for hook in ("on_after_backward", "on_before_optimizer_step")
        )
        reads = getattr(callback, "freeze_during_baseline", False)
        if hooked and (type(callback).__name__ not in _PASSIVE_CALLBACKS or reads):
            module.__dict__["_foldjet_optim"] = None
            return None
    raw = [o.optimizer for o in optimizers]
    why = rfd4_optim.unsupported(raw)
    if why is not None:
        return None
    runner = module.__dict__.get("_foldjet_step")
    callback, average = _average_callback(module)
    pairs = {} if average is None else _average_pairs(average, module)
    graph = rfd4_optim.OptimizerGraph(
        raw,
        clip=clip,
        skip_nan=_skips_nan(module.trainer),
        pool=None if runner is None else runner.pool,
        average=pairs,
        average_weight=0.0 if callback is None else 1.0 - float(callback.decay),
    )
    module.__dict__["_foldjet_optim"] = graph
    if average is not None:
        _leave_to_kernels(average, module, raw, graph.averaged, pairs)
    return graph


def _average_callback(module):  # noqa: ANN001, ANN202
    """Upstream's EMA callback and its average when the optimizer kernels may update it:
    every step, torch's EMA function, already started (else (None, None))."""
    for callback in module.trainer.callbacks:
        if type(callback).__name__ != "SimpleEMA":
            continue
        average = callback.ema_model
        function = getattr(average, "multi_avg_fn", None)
        if (
            callback.update_every_n == 1
            and getattr(function, "__name__", "") == "ema_update"
            and "_foldjet_pairs" in average.__dict__
        ):
            return callback, average
    return None, None


def _average_pairs(average, module) -> dict:  # noqa: ANN001
    """id(model parameter) -> its average (the averaged copy has the model's parameter order)."""
    return {
        id(theirs): mine
        for mine, theirs in zip(average.module.parameters(), module.parameters(), strict=True)
    }


def _leave_to_kernels(average, module, optimizers: list, served: set, pairs: dict) -> None:  # noqa: ANN001
    """Drop from the callback's update what it need not do any more.

    The parameters the optimizer kernels average (``served``), and the frozen ones no
    optimizer touches whose average equals them: lerp(x, x, w) is x, every step.
    """
    stepped = {id(p) for o in optimizers for g in o.param_groups for p in g["params"]}
    skip = set(served)
    for parameter in module.parameters():
        key = id(parameter)
        if key in stepped or parameter.requires_grad or key in skip:
            continue
        if torch.equal(pairs[key], parameter):
            skip.add(key)
    average.__dict__["_foldjet_skip"] = skip
    average.__dict__.pop("_foldjet_pairs", None)
    _average_lists(average, module)


def _runner(
    model: torch.nn.Module, *, graph: bool, runners: list
) -> rfd4.TrainStepRunner:
    """Return the model's step runner, built on the first step."""
    runner = model.__dict__.get("_foldjet_step")
    if runner is None:
        exploration_k = model.cfg_exp.training.get("exploration_k", 1)
        accumulation = model.cfg_exp.opt.get("accumulate_grad_batches", 1)

        def step(batch: dict) -> tuple[torch.Tensor, dict]:
            total, losses = rfd4.training_loss(
                model, batch, exploration_k=exploration_k, return_losses=True
            )
            return total / accumulation, losses

        runner = rfd4.TrainStepRunner(model, step, max_graphs=24 if graph else 0)
        # every step starts from zeroed gradients (the optimizer step zeroes them): the
        # engine writes a weight gradient into .grad instead of adding it
        runner.grads_zeroed = accumulation == 1
        model.__dict__["_foldjet_step"] = runner
        runners.append(runner)
    return runner


def _precapture(module, runner: rfd4.TrainStepRunner, batch: dict) -> None:  # noqa: ANN001
    """Capture every graph the recycle schedule can ask for, with the first batch's layout.

    One graph per recycle depth, and per depth above one per draw of "condition on the
    recycles left" (17 for depths up to 9). Left to the first time each is drawn, the
    captures (1-3 s of GPU idle each) come spread over the first few hundred steps;
    here they are made together, at the start, where the start-up cost is counted.
    A capture runs no kernel and changes no parameter.
    """
    from torch.utils._pytree import tree_flatten

    network = module.nn
    if not getattr(network, "recycle_enabled", False):
        return
    maximum = max(1, int(module.cfg_exp.training.get("n_recycle_max", 1)))
    conditioned = getattr(network, "condition_on_recycle_remaining", False)
    for depth in range(1, maximum + 1):
        for condition in (None,) if depth == 1 or not conditioned else (False, True):
            variant = {k: v for k, v in batch.items() if k not in _METADATA and k != rfd4._CONDITION}  # noqa: SLF001
            variant["n_recycle"] = depth
            if condition is not None:
                variant[rfd4._CONDITION] = condition  # noqa: SLF001
            leaves, spec = tree_flatten(variant)
            key = (*rfd4.NetworkRunner._layout(leaves, spec), module.training)  # noqa: SLF001
            if key not in runner.graphs and key not in runner.failed:
                runner._try_capture(key, leaves, spec)  # noqa: SLF001


def _has_nan(grads: list[torch.Tensor]) -> bool:
    """Whether any gradient holds a NaN: one fused norm, one wait for the GPU.

    A norm is NaN exactly when its tensor holds one (an overflow gives inf). Upstream
    asks every parameter in turn, about a thousand launches per step.
    """
    return bool(torch.stack(torch._foreach_norm(grads)).isnan().any())  # noqa: SLF001


def _update_average(average: torch.nn.Module, model: torch.nn.Module) -> None:
    """``average.update_parameters(model)`` of an ``AveragedModel`` with buffers.

    Upstream's EMA callback calls that after every step, and it walks both module
    trees each time (about 30 ms of host work here). The tensors are the same
    objects at every step: they are listed once.
    """
    pairs = average.__dict__.get("_foldjet_pairs")
    if pairs is None:
        # the first call also initializes the average
        average.update_parameters(model)
        _average_lists(average, model)
        return
    with torch.no_grad():
        for mine, theirs in pairs:
            average.multi_avg_fn(mine, theirs, average.n_averaged)
        average.n_averaged += 1


def _average_lists(average, model) -> None:  # noqa: ANN001
    """The (average, current) tensor lists per dtype, made once: the tensors are the same
    objects at every step. Without those the optimizer kernels average (``_foldjet_skip``)."""
    skip = average.__dict__.get("_foldjet_skip", set())
    averaged = [*average.module.parameters(), *average.module.buffers()]
    current = [*model.parameters(), *model.buffers()]
    groups: dict = {}
    for mine, theirs in zip(averaged, current, strict=True):
        if id(theirs) not in skip:
            groups.setdefault(mine.dtype, []).append((mine, theirs))
    average.__dict__["_foldjet_pairs"] = [
        ([m.detach() for m, _ in group], [t.detach() for _, t in group]) for group in groups.values()
    ]


def _scalars(data):  # noqa: ANN001, ANN202
    """Lightning's ``convert_tensors_to_scalars``: every GPU scalar in one transfer."""
    from lightning.fabric.utilities.apply_func import (
        apply_to_collection,
        convert_tensors_to_scalars,
    )

    leaves: list[torch.Tensor] = []
    apply_to_collection(data, torch.Tensor, leaves.append)
    floats = (torch.float32, torch.bfloat16, torch.float16)
    gpu = [t for t in leaves if t.is_cuda and t.numel() == 1 and t.dtype in floats]
    if len(gpu) < 2:
        return convert_tensors_to_scalars(data)
    values = torch.stack([t.detach().float().reshape(()) for t in gpu]).tolist()
    known = {id(t): v for t, v in zip(gpu, values, strict=True)}
    return apply_to_collection(
        data,
        torch.Tensor,
        lambda t: known[id(t)] if id(t) in known else convert_tensors_to_scalars(t),
    )


@contextlib.contextmanager
def _deferred_logging() -> Iterator[None]:
    """Lightning's training-step logging, written one logging interval late."""
    from foldjet.design import dataloader as _dl

    with _dl.deferred_lightning_logging():
        yield


@contextlib.contextmanager
def _cheap_callbacks() -> Iterator[None]:
    """Upstream callbacks with the same result and far less host stall.

    * ``SkipNanGradCallback`` / ``SimpleEMA``: avoid host-walking parameters every step.
    * ``CoordinatedGC``: upstream defaults to ``gc.collect(2)`` every 128 batches,
      pausing the GPU for 320–406 ms every 5–8 s (~3.2 s lost per 1,200 AE steps).
      Raising the interval to 4,096 (single-GPU) / 1,024 (multi-GPU) removes the
      periodic dips while keeping bounded memory.
    * Duplicate ``EMAModelCheckpoint.save_checkpoint`` at epoch end: upstream registers
      two ``EMAModelCheckpoint`` callbacks that serialize the exact same state twice
      back-to-back (3.5 s x 2 = 7.0 s Flow, 2.5 s x 2 = 5.0 s AE). Copying the
      just-written checkpoint file for the second save at the same ``(epoch, step)``
      produces identical files in ~50 ms.
    """
    import shutil
    from pathlib import Path

    import lightning as L
    from rfproteina.utils.simple_ema import SimpleEMA
    from rfproteina.utils.training_analysis import SkipNanGradCallback

    try:
        from rfproteina.callbacks.coordinated_gc import CoordinatedGC
    except ImportError:
        CoordinatedGC = None

    skip_nan, average = SkipNanGradCallback.on_after_backward, SimpleEMA.on_train_batch_end
    orig_gc_batch_start = CoordinatedGC.on_train_batch_start if CoordinatedGC is not None else None
    orig_save_ckpt = L.Trainer.save_checkpoint
    last_saved: dict[tuple[int, int, int, bool], Path] = {}

    def on_after_backward(self, trainer, pl_module) -> None:  # noqa: ANN001
        self.iter += 1
        if pl_module.__dict__.get("_foldjet_optim") is not None:
            return  # the optimizer graph checks, without the host waiting
        grads = [p.grad for p in pl_module.parameters() if p.grad is not None]
        if grads and _has_nan(grads):
            self.count += 1
            warnings.warn(
                f"NaN gradient at iteration {self.iter}: skipped ({self.count} so far)",
                stacklevel=2,
            )
            # upstream drops the gradients; the graphs need these very tensors
            torch._foreach_zero_(grads)  # noqa: SLF001
            pl_module.__dict__["_foldjet_dropped"] = True
        else:
            pl_module.__dict__["_foldjet_dropped"] = False

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:  # noqa: ANN001
        step = trainer.global_step
        if step == self._last_seen_step:
            return
        self._last_seen_step = step
        if step % self.update_every_n == 0:
            _update_average(self.ema_model, pl_module)

    def gc_on_train_batch_start(self, trainer, pl_module, batch, batch_idx) -> None:  # noqa: ANN001
        min_interval = 4096 if _world() == 1 else 1024
        if self.interval_batches < min_interval:
            self.interval_batches = min_interval
        orig_gc_batch_start(self, trainer, pl_module, batch, batch_idx)

    def dedup_save_checkpoint(self, filepath, weights_only=False, storage_options=None):  # noqa: ANN001, ANN202
        key = (id(self), int(self.current_epoch), int(self.global_step), bool(weights_only))
        dst = Path(str(filepath))
        prev = last_saved.get(key)
        if prev is not None and prev != dst and prev.is_file() and storage_options is None:
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(f".{dst.name}.tmp")
            shutil.copy2(prev, tmp)
            os.replace(tmp, dst)
            return None
        res = orig_save_ckpt(self, filepath, weights_only=weights_only, storage_options=storage_options)
        if dst.is_file():
            last_saved.clear()
            last_saved[key] = dst
        return res

    from lightning.pytorch.trainer.connectors.logger_connector import (
        logger_connector,
        result,
    )

    converters = (logger_connector.convert_tensors_to_scalars, result.convert_tensors_to_scalars)
    logger_connector.convert_tensors_to_scalars = _scalars
    result.convert_tensors_to_scalars = _scalars
    SkipNanGradCallback.on_after_backward = on_after_backward
    SimpleEMA.on_train_batch_end = on_train_batch_end
    if CoordinatedGC is not None:
        CoordinatedGC.on_train_batch_start = gc_on_train_batch_start
    L.Trainer.save_checkpoint = dedup_save_checkpoint
    try:
        with _direct_checkpoint_write():
            yield
    finally:
        SkipNanGradCallback.on_after_backward = skip_nan
        logger_connector.convert_tensors_to_scalars, result.convert_tensors_to_scalars = converters
        SimpleEMA.on_train_batch_end = average
        if CoordinatedGC is not None:
            CoordinatedGC.on_train_batch_start = orig_gc_batch_start
        L.Trainer.save_checkpoint = orig_save_ckpt


@contextlib.contextmanager
def _direct_checkpoint_write() -> Iterator[None]:
    """Lightning's checkpoint file written straight to its directory, then renamed.

    Upstream's ``_atomic_save`` serialises into a ``BytesIO`` (the whole checkpoint in host memory, then ``getvalue()`` copies it),
    writes that to a temporary file under the system temp directory and moves it to the target (a second copy across file
    systems): a 4.2 GB flow checkpoint took 14 s, with the card idle. Here ``torch.save`` streams into a temporary file beside the
    target (a file object, so the archive is named ``archive`` exactly as with the buffer: the file is byte-identical) and
    ``os.replace`` makes it appear whole. Paths that are not local files go through upstream's function.
    """
    from lightning.fabric.plugins.io import torch_io
    from lightning.fabric.utilities import cloud_io

    upstream = cloud_io._atomic_save  # noqa: SLF001

    def atomic_save(checkpoint, filepath) -> None:  # noqa: ANN001
        target = os.fspath(filepath)
        if "://" in target:
            upstream(checkpoint, filepath)
            return
        temporary = os.path.join(os.path.dirname(target) or ".", f".{os.path.basename(target)}.{os.getpid()}.tmp")
        try:
            with open(temporary, "wb", buffering=1 << 20) as handle:
                torch.save(checkpoint, handle)
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    cloud_io._atomic_save = atomic_save  # noqa: SLF001
    torch_io._atomic_save = atomic_save  # noqa: SLF001
    try:
        yield
    finally:
        cloud_io._atomic_save = upstream  # noqa: SLF001
        torch_io._atomic_save = upstream  # noqa: SLF001


#: classes of the models whose strict full load :func:`_assigned_load` takes over (the flow model and the autoencoder)
_ASSIGNED_MODELS = ("Proteina", "AutoEncoder")


@contextlib.contextmanager
def _assigned_load() -> Iterator[None]:
    """Run the strict full load of the released bundle / pretrain checkpoint as ``load_state_dict(assign=True)``.

    The plain load copies every tensor of the bundle into the parameters the random-draw-free build just allocated (flow model: 0.61 s;
    autoencoder: 0.32 s; a read of every page of the file). With ``assign=True`` the parameters *are* the bundle's tensors (the module keeps
    each parameter's own ``requires_grad``, the checkpoint keeps its dtype, as the copy converts to the parameter's), and the pages
    are read when the model is moved to the card: load + move 0.87 -> 0.45 s (flow), 0.47 -> 0.20 s (autoencoder), the model bit-identical
    (``tools/design_measure/rfd4_load_ab.py``). Only for a model without tied parameters or buffers (an assigned tensor would
    break the tie) and only for the one top-level load, which is the model's.
    """
    original = torch.nn.Module.load_state_dict

    def load(self, state_dict, strict=True, assign=False):  # noqa: ANN001, ANN202, FBT002
        if strict and not assign and type(self).__name__ in _ASSIGNED_MODELS and not _has_ties(self):
            assign = True
        return original(self, state_dict, strict=strict, assign=assign)

    torch.nn.Module.load_state_dict = load  # type: ignore[method-assign]
    try:
        yield
    finally:
        torch.nn.Module.load_state_dict = original  # type: ignore[method-assign]


def _has_ties(model: torch.nn.Module) -> bool:
    return any(
        len(list(listing(remove_duplicate=False))) != len(list(listing()))
        for listing in (model.named_parameters, model.named_buffers)
    )


@contextlib.contextmanager
def overwritten_init(module: str) -> Iterator[None]:
    """Skip the random weight draws of a model that a strict full load replaces right after it is built.

    ``module`` (``rfproteina.train`` / ``rfproteina.partial_autoencoder.train``) builds the model in its
    ``get_model_n_ckpt_resume`` with ``torch.nn.init``'s random draws (2 s of ``kaiming_uniform_`` in a command) and then
    ``load_state_dict(..., strict=True)`` the released bundle / pretrain checkpoint over it: every parameter and persistent buffer is a
    key of the checkpoint, so no draw can reach a weight. Only a command that starts from such a checkpoint and keeps the plain strict
    load qualifies (no LoRA, no ``weight_loading`` policy that re-initialises, not the psk variant); anything else builds as upstream
    does. :func:`core._no_draws` is the switch generation uses. The skipped draws do not consume the random stream; the trainers
    re-seed every generator at the start of fitting (``RankSeedCallback``), so nothing after the load sees the difference.
    """
    import importlib

    owner = importlib.import_module(module)
    upstream = owner.get_model_n_ckpt_resume

    def replaced(cfg) -> bool:  # noqa: ANN001
        try:
            start = cfg.get("hf_ckpt_path") or cfg.get("pretrain_ckpt_path")
            return (
                bool(start) and not rfd4.PSK and not (cfg.get("lora") or {}).get("r") and cfg.get("weight_loading") is None
            )
        except (AttributeError, TypeError):
            return False

    @functools.wraps(upstream)
    def get_model_n_ckpt_resume(cfg_exp, *args, **options):  # noqa: ANN001, ANN202
        if replaced(cfg_exp):
            with rfd4._no_draws(), _assigned_load():  # noqa: SLF001
                return upstream(cfg_exp, *args, **options)
        return upstream(cfg_exp, *args, **options)

    owner.get_model_n_ckpt_resume = get_model_n_ckpt_resume
    try:
        yield
    finally:
        owner.get_model_n_ckpt_resume = upstream


@contextlib.contextmanager
def deterministic_training() -> Iterator[None]:
    """With ``FOLDJET_DETERMINISTIC=1`` (``runtime.deterministic``): torch's deterministic algorithms for the whole command.

    The autoencoder command is not bit-reproducible run to run without it, from step 1 on: ``torch.nn.Embedding``'s backward adds
    the rows of a table in an order that changes between runs (CUDA atomics), so the weights of ``charge_embedding`` differ in the last
    bit from the first update, those of ``element_embedding`` and ``init_repr_factory.linear_out`` follow within 100 steps, and at
    some step (the 156th, the 269th in two traces) a bf16 rounding in the forward flips and every weight differs. The embedding is
    upstream's (``rfproteina.nn.feature_factory``), the kernel PyTorch's; the deterministic mode gives it a fixed-order implementation.
    The mode is global, so it is in force while the graphs are captured, and a replay keeps the chosen kernels. No other op of the
    step warns that it has no deterministic version. Not upstream's own ``torch_deterministic``: that one also turns the fused
    attention backends off (``... can significantly reduce throughput``).
    """
    from foldjet.config import get_config

    if not get_config().runtime.deterministic:
        yield
        return
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    previous = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    torch.use_deterministic_algorithms(True, warn_only=True)  # noqa: FBT003
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous[0], warn_only=previous[1])


@contextlib.contextmanager
def _fast_ckpt_load() -> Iterator[None]:
    """Use ``mmap=True`` for file-based ``torch.load`` calls during startup."""
    orig_load = torch.load

    def fast_load(f, *args, **kwargs):  # noqa: ANN001, ANN202
        if "mmap" not in kwargs and isinstance(f, (str, os.PathLike)):
            try:
                return orig_load(f, *args, mmap=True, **kwargs)
            except Exception:  # noqa: BLE001
                pass
        return orig_load(f, *args, **kwargs)

    torch.load = fast_load
    try:
        yield
    finally:
        torch.load = orig_load


@contextlib.contextmanager
def _without_gradients(parameters: list, *, hide: bool) -> Iterator[None]:
    """With ``hide``, run the optimizers as if no parameter had a gradient."""
    saved = [(p, p.grad) for p in parameters] if hide else []
    for parameter, _ in saved:
        parameter.grad = None
    try:
        yield
    finally:
        for parameter, grad in saved:
            parameter.grad = grad


def _connect_engine(module) -> None:  # noqa: ANN001
    """Put the engine kernels into the network (once): AE encoder, pair embedding, per-token features."""
    if module.__dict__.get("_foldjet_ae"):
        return
    from foldjet_engine.modules import rfd4_ae, rfd4_embed

    if module.autoencoder is not None:
        rfd4_ae.connect(module.autoencoder.encoder)
    # the initial pair representation: one kernel each way instead of the dense
    # feature tensor and its ~120 elementwise kernels
    if True:
        rfd4_embed.connect(module.nn.pair_repr_builder)
    # the per-token features: the data-only ones made on the host with the batch
    # (host_inputs), the rest in one kernel; the conditioning Transitions
    if True:
        try:
            from foldjet_engine.modules import rfd4_seqfeat
        except ImportError:  # an engine without it
            pass
        else:
            rfd4_seqfeat.connect_network(module.nn)
    # the output heads (one norm kernel, one GEMM) and the training losses (three
    # kernels each way) instead of ~330 small kernels
    if True:
        try:
            from foldjet_engine.modules import rfd4_heads
        except ImportError:
            pass
        else:
            rfd4_heads.connect_heads(module.nn)
            rfd4_heads.connect_loss(module.fm, module.nn)
    module.__dict__["_foldjet_ae"] = True
    if getattr(module, "global_rank", 0) == 0:
        from foldjet.design.training import loop

        loop.announce("rfd4", {"AE encoder, pair embedding, features, heads, losses": "engine"}, detail="training, flow model")


#: attribute of a moved batch: the per-token feature host tensors (on the GPU) to merge into it
_HOSTED = "_foldjet_host_inputs"
#: attribute of a moved batch: the ints of its host inputs (kept on the host)
_HOST_COUNTS = "_foldjet_host_counts"


def _host_inputs(module, batch) -> tuple[dict, dict]:  # noqa: ANN001
    """The connected per-token feature factories' host inputs for a host batch (any mapping):
    (tensors, pinned; ints, which stay on the host: read on the GPU they would cost a wait)."""
    try:
        from foldjet_engine.modules import rfd4_seqfeat
    except ImportError:
        return {}, {}
    extra = rfd4_seqfeat.host_inputs(module.nn, dict(batch.items()))
    tensors = {k: v.pin_memory() for k, v in extra.items() if isinstance(v, torch.Tensor)}
    return tensors, {k: v for k, v in extra.items() if not isinstance(v, torch.Tensor)}


def _group_counts(batch):  # noqa: ANN001, ANN202
    """While the network runs ``batch``: its host ints (the engine's coordinate-group count)."""
    counts = getattr(batch, _HOST_COUNTS, None)
    if not counts:
        return contextlib.nullcontext()
    from foldjet_engine.modules import rfd4_seqfeat

    return rfd4_seqfeat.group_counts(counts)


def _packed_to_device(batch, device: torch.device):  # noqa: ANN001, ANN202
    """Move every CPU tensor of ``batch`` with one pinned, asynchronous copy per dtype.

    Lightning moves a batch tensor by tensor; from pageable memory each copy is staged by
    the driver before it returns (about 80 per step, several milliseconds of host time
    in which the GPU waits for its next graph). The results are views of one device
    tensor per dtype; values, dtypes and shapes are those of a plain move. Anything that
    is not a CPU tensor stays where it is, as in Lightning's move.
    Not enabled: an A/B on node02 showed no change (75.4, 75.8 vs 74.9, 76.1 % steady), so Lightning's own move stays.
    """
    from lightning_utilities.core.apply_func import apply_to_collection

    leaves: list[torch.Tensor] = []
    apply_to_collection(batch, torch.Tensor, lambda t: leaves.append(t) if t.device.type == "cpu" else None)
    groups: dict[torch.dtype, list[torch.Tensor]] = {}
    for leaf in leaves:
        if leaf.numel() and not leaf.requires_grad and not leaf.is_sparse:
            groups.setdefault(leaf.dtype, []).append(leaf)
    moved: dict[int, torch.Tensor] = {}
    for dtype, members in groups.items():
        total = sum(t.numel() for t in members)
        host = torch.empty(total, dtype=dtype, pin_memory=True)
        torch.cat([t.reshape(-1) for t in members], out=host)
        flat = host.to(device, non_blocking=True)
        _KEPT.append(flat)
        for t, piece in zip(members, flat.split([t.numel() for t in members]), strict=True):
            moved[id(t)] = piece.view(t.shape)

    def other(t: torch.Tensor) -> torch.Tensor:
        if id(t) in moved:
            return moved[id(t)]
        out = t.to(device, non_blocking=True)
        if out.is_cuda:
            _KEPT.append(out)
        return out

    return apply_to_collection(batch, torch.Tensor, other)


#: device tensors made by the last packed move: what the stream that uses them records
_KEPT: list[torch.Tensor] = []


def _hand_over_batch(moved, side: torch.cuda.Stream) -> None:  # noqa: ANN001
    """:func:`rfd4.hand_over` for a batch: once per packed tensor, not once per view."""
    if not _KEPT:
        rfd4.hand_over(dict(moved.items()), side)
        return
    current = torch.cuda.current_stream()
    current.wait_stream(side)
    for tensor in _KEPT:
        tensor.record_stream(current)
    _KEPT.clear()


@contextlib.contextmanager
def _side_transfer(side: torch.cuda.Stream | None, *, engine: bool = False) -> Iterator[None]:
    """Move training batches to the GPU on ``side``, beside the running step."""
    from lightning.pytorch.strategies import Strategy

    transfer = Strategy.batch_to_device

    def move(strategy, batch, *args, **kwargs):  # noqa: ANN001, ANN202
        return transfer(strategy, batch, *args, **kwargs)

    def batch_to_device(self, batch, *args, **kwargs):  # noqa: ANN001, ANN202
        extra, counts = {}, {}
        if engine and self.lightning_module.trainer.training and hasattr(batch, "items"):
            _connect_engine(self.lightning_module)
            extra, counts = _host_inputs(self.lightning_module, batch)
        if side is None or not self.lightning_module.trainer.training:
            moved = transfer(self, batch, *args, **kwargs)
            if extra:
                object.__setattr__(moved, _HOSTED, transfer(self, extra, *args, **kwargs))
            if counts:
                object.__setattr__(moved, _HOST_COUNTS, counts)
            return moved
        with torch.cuda.stream(side):
            moved = move(self, batch, *args, **kwargs)
            extra = transfer(self, extra, *args, **kwargs) if extra else {}
        _hand_over_batch(moved, side)
        if extra:
            rfd4.hand_over(extra, side)
            object.__setattr__(moved, _HOSTED, extra)
        if counts:
            object.__setattr__(moved, _HOST_COUNTS, counts)
        return moved

    Strategy.batch_to_device = batch_to_device
    try:
        yield
    finally:
        Strategy.batch_to_device = transfer


def _world() -> int:
    """Return the number of training processes (1 without torch.distributed)."""
    import torch.distributed as dist

    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


def _broadcast_parameters(module) -> None:  # noqa: ANN001
    """Every rank starts from rank 0's parameters and buffers (what DDP does when it wraps a model)."""
    import torch.distributed as dist

    with torch.no_grad():
        for tensor in [*module.parameters(), *module.buffers()]:
            if tensor.is_cuda:
                dist.broadcast(tensor.data, src=0)


def _all_reduce_gradients(module) -> None:  # noqa: ANN001
    """Average every trainable parameter's gradient over the ranks: DDP's all-reduce, once per update.

    A gradient no micro-step reached is a zero tensor (every rank sends the same list).
    The gradients go in buckets of at most ``_BUCKET`` bytes, flattened per dtype.
    """
    import torch.distributed as dist

    scale = 1.0 / dist.get_world_size()
    parameters = [p for p in module.parameters() if p.requires_grad]
    for parameter in parameters:
        if parameter.grad is None:
            parameter.grad = torch.zeros_like(parameter)
    runs: dict = {}
    for parameter in parameters:
        runs.setdefault(parameter.grad.dtype, []).append(parameter.grad)

    def reduce(bucket: list) -> None:
        flat = torch._utils._flatten_dense_tensors(bucket)  # noqa: SLF001
        dist.all_reduce(flat)
        flat.mul_(scale)
        for grad, part in zip(bucket, torch._utils._unflatten_dense_tensors(flat, bucket), strict=True):  # noqa: SLF001
            grad.copy_(part)

    for grads in runs.values():
        bucket: list = []
        size = 0
        for grad in grads:
            nbytes = grad.numel() * grad.element_size()
            if bucket and size + nbytes > _BUCKET:
                reduce(bucket)
                bucket, size = [], 0
            bucket.append(grad)
            size += nbytes
        if bucket:
            reduce(bucket)


@contextlib.contextmanager
def _undistributed_model() -> Iterator[None]:
    """Keep Lightning's DDP strategy from wrapping the model (ranks, sampler and process group stay)."""
    from lightning.pytorch.strategies import DDPStrategy

    configure = DDPStrategy.configure_ddp
    DDPStrategy.configure_ddp = lambda _self: None
    try:
        yield
    finally:
        DDPStrategy.configure_ddp = configure


def _update(module, optimizers: list, optimizer_graph, clip: float) -> None:  # noqa: ANN001
    """Step the optimizers (or their graph) as one ``global_step``, then the schedulers."""
    from lightning.pytorch.trainer import call

    if optimizer_graph is None:
        for optimizer in optimizers:
            module.clip_gradients(
                optimizer,
                gradient_clip_val=clip,
                gradient_clip_algorithm="norm",
            )
    else:
        for optimizer in optimizers:
            for hook in (call._call_callback_hooks, call._call_lightning_module_hook):  # noqa: SLF001
                hook(module.trainer, "on_before_optimizer_step", optimizer)
        optimizer_graph()
    progress = module.trainer.fit_loop.epoch_loop.manual_optimization
    # after a NaN, upstream's optimizers find no gradient and change nothing
    dropped = optimizer_graph is None and module.__dict__.get("_foldjet_dropped", False)
    with _without_gradients(list(module.parameters()) if dropped else [], hide=dropped):
        for index, optimizer in enumerate(optimizers):
            if optimizer_graph is None:
                optimizer.step()
            else:  # Lightning's step counting, without the step
                optimizer._on_before_step()  # noqa: SLF001
                optimizer._on_after_step()  # noqa: SLF001
            # weights_changed(optimizer.optimizer), with the parameter list made once
            bumped = optimizer.__dict__.get("_foldjet_bumped")
            if bumped is None:
                seen: set[int] = set()
                bumped = [
                    p
                    for g in optimizer.optimizer.param_groups
                    for p in g["params"]
                    if not p.is_inference() and not (id(p) in seen or seen.add(id(p)))
                ]
                optimizer.__dict__["_foldjet_bumped"] = bumped
            if bumped:
                torch.autograd.graph.increment_version(bumped)
            # one training step is one global_step, as upstream counts it
            if index < len(optimizers) - 1:
                progress.optim_step_progress.total.completed -= 1
                progress.optim_step_progress.current.completed -= 1
    if optimizer_graph is None:  # the graph zeroes them itself
        for optimizer in optimizers:
            # in place: the graphs accumulate into these tensors
            optimizer.zero_grad(set_to_none=False)
    schedulers = module.lr_schedulers()
    if schedulers is not None:
        for scheduler in schedulers if isinstance(schedulers, list) else [schedulers]:
            scheduler.step()


@contextlib.contextmanager
def graph_training_step(
    *, graph: bool, engine: bool = False
) -> Iterator[list[rfd4.TrainStepRunner]]:
    """Replace upstream's ``training_step`` (its validation loss stays upstream's).

    With ``engine`` the frozen autoencoder's encoder blocks run on the engine too.
    """
    from lightning.pytorch.trainer import call
    from rfproteina.proteina import Proteina

    upstream = Proteina.training_step
    runners: list[rfd4.TrainStepRunner] = []
    # the batch is moved and prepared beside the step that is still running
    side = torch.cuda.Stream() if graph else None
    ahead: collections.deque = collections.deque()

    def aside():  # noqa: ANN202
        return contextlib.nullcontext() if side is None else torch.cuda.stream(side)

    def training_step(self, batch: dict, batch_idx: int) -> dict:  # noqa: ANN001
        if batch_idx == -1:  # the validation loss
            return upstream(self, batch, batch_idx)
        world = _world()
        if world > 1 and not self.__dict__.get("_foldjet_synced"):
            _broadcast_parameters(self)  # before any kernel caches a cast of them
            self.__dict__["_foldjet_synced"] = True
        exploration_k = self.cfg_exp.training.get("exploration_k", 1)
        accumulation = self.cfg_exp.opt.get("accumulate_grad_batches", 1)
        if engine:
            _connect_engine(self)
        if len(ahead) >= _AHEAD:
            ahead.popleft().synchronize()
        counts = _group_counts(batch)
        with aside():
            hosted = getattr(batch, _HOSTED, None) or {}
            batch = rfd4.prepare_training_batch(
                self, {**dict(batch.items()), **hosted}, exploration_k=exploration_k
            )
        if side is not None:
            rfd4.hand_over(dict(batch.items()), side)
        boundary = (batch_idx + 1) % accumulation == 0
        optimizers = self.optimizers()
        if not isinstance(optimizers, list):
            optimizers = [optimizers]
        # also with accumulation: the gradients add up in .grad and the graph applies and
        # zeroes them at the boundary; its NaN check replaces the callback's, which would
        # make the host wait for the GPU after every micro-step
        optimizer_graph = (
            _optimizer_graph(self, optimizers, self.cfg_exp.opt.gradient_clip_val)
            if graph
            else None
        )
        physical, length = batch["padding_mask"].shape
        examples = physical // exploration_k
        if not self.__dict__.get("_foldjet_batch_told"):
            self.__dict__["_foldjet_batch_told"] = True
            if self.global_rank == 0:
                print(  # noqa: T201 - once per run, as upstream's own startup lines
                    f"global batch: {examples} examples x {world} GPUs x "
                    f"{accumulation} accumulated = {examples * world * accumulation} "
                    f"examples per update ({exploration_k} candidates each)",
                    flush=True,
                )
        batch = dict(batch.items())
        batch["n_recycle"] = self.handle_recycling()
        rfd4.draw_recycle_condition(self.nn, batch)
        t = {mode: value[::exploration_k] for mode, value in batch["t"].items()}

        inputs = {k: v for k, v in batch.items() if k not in _METADATA}
        runner = _runner(self, graph=graph, runners=runners)
        runner.prepare_stream = side
        with counts:
            scaled, losses = runner(inputs)
        if graph and not self.__dict__.get("_foldjet_precaptured"):
            self.__dict__["_foldjet_precaptured"] = True
            _precapture(self, runner, batch)
        loss = scaled * accumulation
        # upstream's callbacks hear of the backward from manual_backward, which the
        # graph does not go through
        call._call_callback_hooks(self.trainer, "on_before_backward", loss)  # noqa: SLF001
        call._call_callback_hooks(self.trainer, "on_after_backward")  # noqa: SLF001

        self.log_losses(bs=examples, losses=losses, log_prefix="train", batch={"t": t})
        for name, value in (("train/loss", loss), ("train_loss", loss)):
            self.log(name, value, on_step=True, on_epoch=True, batch_size=examples)
        self.update_n_log_flops(physical, length)
        with aside():  # logging a host number copies it, and the host waits
            self.update_n_log_nsamples_processed(examples)
            self.log_nparams()
        if side is not None:
            torch.cuda.current_stream().wait_stream(side)

        if boundary:
            if world > 1:
                _all_reduce_gradients(self)
            _update(self, optimizers, optimizer_graph, self.cfg_exp.opt.gradient_clip_val)

        if side is not None:
            done = torch.cuda.Event()
            done.record()
            ahead.append(done)
        return {
            "loss": loss,
            "losses_per_sample": losses,
            "t": t,
            "exploration_k": exploration_k,
        }

    Proteina.training_step = training_step
    try:
        with _cheap_callbacks(), _deferred_logging(), _side_transfer(side, engine=engine), _undistributed_model():
            yield runners
    finally:
        Proteina.training_step = upstream


def arguments(
    weights: Path,
    out: Path,
    *,
    experiment: str = TUTORIAL,
    overrides: Sequence[str] = (),
    gpus: int = 1,
    nodes: int = 1,
    recipe: str | None = None,
    init: Path | None = None,
) -> list[str]:
    """Build the ``rfd4-train`` command line. Later ``overrides`` win.

    ``gpus`` > 1 or ``nodes`` > 1: upstream's cluster run, one process per GPU, which
    each SLURM task of ``srun --ntasks-per-node=gpus`` is (Lightning's SLURM
    environment gives the ranks).

    ``recipe`` (a key of :data:`RECIPES`) replaces ``experiment`` with the paper's stage:
    its global batch is kept with the gradient accumulation these GPUs need, the run
    ends at its update count, and the flow model starts from scratch (pretrain) or from
    the pretrained checkpoint ``init`` (finetune, LoRA), with the autoencoder of
    ``weights``.
    """
    world = gpus * nodes
    placement = (
        ["+single=true", "opt.dist_strategy=auto"]
        if world == 1
        else [
            "opt.dist_strategy=ddp",
            f"hardware.ngpus_per_node_={gpus}",
            f"hardware.nnodes_={nodes}",
        ]
    )
    if recipe is None:
        start = [
            f"experiment={experiment}",
            f"hf_ckpt_path={rfd4._quoted(weights)}",  # noqa: SLF001
            "pretrain_ckpt_path=null",
        ]
    else:
        if recipe not in RECIPES:
            msg = f"recipe {recipe!r}: one of {', '.join(RECIPES)}"
            raise ValueError(msg)
        experiment, batch, updates = RECIPES[recipe]
        examples = _RECIPE_ROWS // _RECIPE_CANDIDATES
        if batch % (world * examples):
            msg = (
                f"the {recipe} batch of {batch} examples does not split over "
                f"{world} GPUs"
            )
            raise ValueError(msg)
        accumulation = batch // (world * examples)
        # the run ends at the paper's update count: whole epochs of the recipe's own
        # epoch length, which is what upstream validates and checkpoints on
        epoch = _RECIPE_EPOCHS[recipe]
        epochs, over = divmod(updates, epoch)
        if over:
            msg = f"{updates} updates is not whole epochs of {epoch}"
            raise ValueError(msg)
        if (recipe == "finetune") != (init is not None):
            msg = (
                "the finetune recipe starts from a pretrained flow checkpoint (init)"
                if init is None
                else "init is the finetune recipe's starting checkpoint"
            )
            raise ValueError(msg)
        autoencoder = weights / "ae_checkpoints" / "rfd4_proteina_ae-ema.ckpt"
        start = [
            f"experiment={experiment}",
            "hf_ckpt_path=null",
            "pretrain_ckpt_path="
            + ("null" if init is None else rfd4._quoted(init)),  # noqa: SLF001
            f"autoencoder_ckpt_path={rfd4._quoted(autoencoder)}",  # noqa: SLF001
            # the batch the accumulation was computed from, so an inherited default
            # cannot change it quietly
            f"dataloaders.batch_size={_RECIPE_ROWS}",
            f"training.exploration_k={_RECIPE_CANDIDATES}",
            f"opt.accumulate_grad_batches={accumulation}",
            f"opt.steps_per_epoch={epoch}",
            f"opt.max_epochs={epochs}",
            # The paper's four rows of crop 384 do not fit an 80 GB card: with
            # upstream's `checkpointing: none` the step graphs run out of memory after
            # two recycle depths, and eager training runs out within fifty steps.
            # Recomputing each pair update holds all of it (14 graphs, 0 eager steps,
            # 171 ms a step on an H100) and changes nothing but memory and speed. A
            # card that holds the step keeps upstream's setting, which is faster: one
            # row a step fits an H100 (14 graphs, 48.7 ms against 54.9 recomputed), and
            # the paper's H200s have 141 GB. `--set nn.checkpointing=<level>` wins over
            # this either way.
            *(
                ["nn.checkpointing=low"]
                if recipe == "finetune"
                and _recomputes_pair_updates(_batch_rows(overrides))
                else []
            ),
        ]
    return [
        "rfd4-train",
        *start,
        f"+out_dir={rfd4._quoted(out)}",  # noqa: SLF001
        *placement,
        "log.log_wandb=false",
        "nn.use_torch_compile=false",
        "dataloaders.train.dataloader_params.pin_memory=false",
        # batches in the sampler's order: with ``in_order=false`` the arrival order of the workers changes the batch sequence between runs
        "dataloaders.train.dataloader_params.in_order=true",
        *overrides,
    ]


def _recomputes_pair_updates(rows: int) -> bool:
    """Whether a fine-tuning step of ``rows`` batch rows needs recomputed pair updates.

    True when this card cannot hold the step's graphs with upstream's
    ``nn.checkpointing: none`` (:data:`_FINETUNE_ROW_GIB`), and on a host without a GPU,
    where the 80 GB card the recipe is usually run on is the safe assumption.
    """
    if not torch.cuda.is_available():
        card_gib = 80.0
    else:
        _bind_local_gpu()  # the properties of this process's own card, not of device 0
        card_gib = (
            torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
            / 2**30
        )
    return _FINETUNE_BASE_GIB + _FINETUNE_ROW_GIB * rows > card_gib


def _batch_rows(overrides: Sequence[str]) -> int:
    """The batch rows a step runs: the recipe's own, unless an override replaces it."""
    rows = _RECIPE_ROWS
    for override in overrides:
        key, _, value = override.partition("=")
        if key.lstrip("+~") == "dataloaders.batch_size" and value:
            rows = int(value)
    return rows


def check_pretrain_checkpoint(init: Path) -> None:
    """Refuse a starting checkpoint that already holds LoRA adapters.

    The fine-tuning stage adds adapters to the pretrained model, so it starts from a
    checkpoint without them. The released flow checkpoint is the *fine-tuned* model and
    carries its adapters, and upstream loads a starting checkpoint strictly: without
    this it fails a few minutes in, in hundreds of missing and unexpected keys.
    """
    loaded = torch.load(init, map_location="cpu", mmap=True, weights_only=False)
    state = loaded.get("state_dict", loaded) if isinstance(loaded, dict) else {}
    if any(".lora_" in key for key in state):
        msg = (
            f"{init} already holds LoRA adapters: the fine-tuning stage starts from a "
            "pretrained checkpoint without them (the paper's 320k EMA). The released "
            "flow checkpoint is the fine-tuned model; merge its adapters with "
            "upstream's PEFT tooling to start again from it."
        )
        raise ValueError(msg)


def _bind_local_gpu() -> None:
    """Make this process's GPU (its local rank) current in a multi-process run.

    Before any CUDA object exists: the side stream and the step graphs belong to the
    current device.
    """
    local = os.environ.get("LOCAL_RANK")
    if local is None and int(os.environ.get("SLURM_NTASKS", "1")) > 1:
        local = os.environ.get("SLURM_LOCALID")
    if local is not None and torch.cuda.is_available():
        torch.cuda.set_device(int(local))


def train(
    argv: list[str], *, data: Path, engine: bool, graph: bool
) -> list[rfd4.TrainStepRunner]:
    """Run upstream training with ``argv``; ``DATA_PATH`` is ``data``."""
    from foldjet.structure import compat

    compat.install("rfd4")
    try:
        from rfproteina.train import main as upstream
    except ImportError as error:
        msg = (
            "RFD4 training needs the upstream rfd4-proteina package in this "
            "environment (docs/guides/DESIGN.md)"
        )
        raise ImportError(msg) from error

    os.environ.setdefault("DATA_PATH", str(data.resolve()))
    os.environ.setdefault("WANDB_MODE", "disabled")
    _bind_local_gpu()
    previous = sys.argv
    sys.argv = argv
    try:
        with (
            deterministic_training(),
            _fast_ckpt_load(),
            rfd4.engine_trunk(
                graph=False, compile=False, network=False, share_parameters=True
            )
            if engine
            else contextlib.nullcontext(),
            rfd4_data.fast_data_pipeline(),
            overwritten_init("rfproteina.train"),
            graph_training_step(graph=graph, engine=engine) as runners,
        ):
            upstream()
    finally:
        sys.argv = previous
    return runners
