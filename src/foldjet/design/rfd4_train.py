"""RFD4-Proteina training: upstream's Lightning run with its step on CUDA graphs.

Data, model, optimizers, schedulers, callbacks and checkpoints are upstream's
``rfd4-train``. Only ``Proteina.training_step`` is replaced: the same step, with the
forward and backward on :class:`~foldjet.design.rfd4.TrainStepRunner` and the trunk on
foldjet-engine (training upstream's own parameters). One GPU.
"""
# ruff: noqa: PLC0415 - the upstream package and the engine are optional

from __future__ import annotations

import contextlib
import os
import sys
import warnings
from typing import TYPE_CHECKING

import torch

from foldjet.design import rfd4

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

#: Upstream's own tutorial: the released model on its small PLINDER subset.
TUTORIAL = "tutorial/finetune_test_dataset"

#: Batch entries for logging and validation, which the flow model and its loss do not
#: read. They differ in every batch (atom and token counts), and a graph is specific
#: to the numbers in its batch: kept, they would capture a new graph every step.
_METADATA = ("extra_info", "task", "specification", "metrics_tags")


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
        model.__dict__["_foldjet_step"] = runner
        runners.append(runner)
    return runner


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
        averaged = [*average.module.parameters(), *average.module.buffers()]
        current = [*model.parameters(), *model.buffers()]
        groups: dict = {}
        for mine, theirs in zip(averaged, current, strict=True):
            groups.setdefault(mine.dtype, []).append((mine, theirs))
        average.__dict__["_foldjet_pairs"] = list(groups.values())
        return
    with torch.no_grad():
        for group in pairs:
            mine, theirs = zip(*group, strict=True)
            average.multi_avg_fn(
                [t.detach() for t in mine],
                [t.detach() for t in theirs],
                average.n_averaged,
            )
        average.n_averaged += 1


@contextlib.contextmanager
def _cheap_callbacks() -> Iterator[None]:
    """Two of upstream's callbacks, with the same result and far less host work.

    While the host walks the parameters the GPU waits for its next kernels.
    """
    from rfproteina.utils.simple_ema import SimpleEMA
    from rfproteina.utils.training_analysis import SkipNanGradCallback

    skip_nan, average = SkipNanGradCallback.on_after_backward, SimpleEMA.on_train_batch_end

    def on_after_backward(self, trainer, pl_module) -> None:  # noqa: ANN001
        self.iter += 1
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

    SkipNanGradCallback.on_after_backward = on_after_backward
    SimpleEMA.on_train_batch_end = on_train_batch_end
    try:
        yield
    finally:
        SkipNanGradCallback.on_after_backward = skip_nan
        SimpleEMA.on_train_batch_end = average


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


@contextlib.contextmanager
def graph_training_step(
    *, graph: bool, engine: bool = False
) -> Iterator[list[rfd4.TrainStepRunner]]:
    """Replace upstream's ``training_step`` (its validation loss stays upstream's).

    With ``engine`` the frozen autoencoder's encoder blocks run on the engine too.
    """
    from foldjet_engine.kernels._capture import weights_changed
    from lightning.pytorch.trainer import call
    from rfproteina.proteina import Proteina

    upstream = Proteina.training_step
    runners: list[rfd4.TrainStepRunner] = []

    def training_step(self, batch: dict, batch_idx: int) -> dict:  # noqa: ANN001
        if batch_idx == -1:  # the validation loss
            return upstream(self, batch, batch_idx)
        if self.trainer.world_size > 1:
            msg = "graph training runs on one GPU"
            raise ValueError(msg)
        exploration_k = self.cfg_exp.training.get("exploration_k", 1)
        accumulation = self.cfg_exp.opt.get("accumulate_grad_batches", 1)
        if engine and not self.__dict__.get("_foldjet_ae"):
            from foldjet_engine.modules import rfd4_ae

            if self.autoencoder is not None:
                rfd4_ae.connect(self.autoencoder.encoder)
            self.__dict__["_foldjet_ae"] = True
        batch = rfd4.prepare_training_batch(
            self, dict(batch.items()), exploration_k=exploration_k
        )
        physical, length = batch["padding_mask"].shape
        examples = physical // exploration_k
        batch = dict(batch.items())
        batch["n_recycle"] = self.handle_recycling()
        rfd4.draw_recycle_condition(self.nn, batch)
        t = {mode: value[::exploration_k] for mode, value in batch["t"].items()}

        inputs = {k: v for k, v in batch.items() if k not in _METADATA}
        scaled, losses = _runner(self, graph=graph, runners=runners)(inputs)
        loss = scaled * accumulation
        # upstream's callbacks hear of the backward from manual_backward, which the
        # graph does not go through
        call._call_callback_hooks(self.trainer, "on_before_backward", loss)  # noqa: SLF001
        call._call_callback_hooks(self.trainer, "on_after_backward")  # noqa: SLF001

        self.log_losses(bs=examples, losses=losses, log_prefix="train", batch={"t": t})
        for name, value in (("train/loss", loss), ("train_loss", loss)):
            self.log(name, value, on_step=True, on_epoch=True, batch_size=examples)
        self.update_n_log_flops(physical, length)
        self.update_n_log_nsamples_processed(examples)
        self.log_nparams()

        if (batch_idx + 1) % accumulation == 0:
            optimizers = self.optimizers()
            if not isinstance(optimizers, list):
                optimizers = [optimizers]
            for optimizer in optimizers:
                self.clip_gradients(
                    optimizer,
                    gradient_clip_val=self.cfg_exp.opt.gradient_clip_val,
                    gradient_clip_algorithm="norm",
                )
            progress = self.trainer.fit_loop.epoch_loop.manual_optimization
            # after a NaN, upstream's optimizers find no gradient and change nothing
            dropped = self.__dict__.get("_foldjet_dropped", False)
            with _without_gradients(list(self.parameters()), hide=dropped):
                for index, optimizer in enumerate(optimizers):
                    optimizer.step()
                    weights_changed(optimizer.optimizer)
                    # one training step is one global_step, as upstream counts it
                    if index < len(optimizers) - 1:
                        progress.optim_step_progress.total.completed -= 1
                        progress.optim_step_progress.current.completed -= 1
            for optimizer in optimizers:
                # in place: the graphs accumulate into these tensors
                optimizer.zero_grad(set_to_none=False)
            schedulers = self.lr_schedulers()
            if schedulers is not None:
                for scheduler in (
                    schedulers if isinstance(schedulers, list) else [schedulers]
                ):
                    scheduler.step()

        return {
            "loss": loss,
            "losses_per_sample": losses,
            "t": t,
            "exploration_k": exploration_k,
        }

    Proteina.training_step = training_step
    try:
        with _cheap_callbacks():
            yield runners
    finally:
        Proteina.training_step = upstream


def arguments(
    weights: Path,
    out: Path,
    *,
    experiment: str = TUTORIAL,
    overrides: Sequence[str] = (),
) -> list[str]:
    """Build the ``rfd4-train`` command line. Later ``overrides`` win."""
    return [
        "rfd4-train",
        f"experiment={experiment}",
        f"hf_ckpt_path={rfd4._quoted(weights)}",  # noqa: SLF001
        "pretrain_ckpt_path=null",
        f"+out_dir={rfd4._quoted(out)}",  # noqa: SLF001
        "+single=true",
        "log.log_wandb=false",
        "nn.use_torch_compile=false",
        "opt.dist_strategy=auto",
        *overrides,
    ]


def train(
    argv: list[str], *, data: Path, engine: bool, graph: bool
) -> list[rfd4.TrainStepRunner]:
    """Run upstream training with ``argv``; ``DATA_PATH`` is ``data``."""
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
    previous = sys.argv
    sys.argv = argv
    try:
        with (
            rfd4.engine_trunk(
                graph=False, compile=False, network=False, share_parameters=True
            )
            if engine
            else contextlib.nullcontext()
        ), graph_training_step(graph=graph, engine=engine) as runners:
            upstream()
    finally:
        sys.argv = previous
    return runners
