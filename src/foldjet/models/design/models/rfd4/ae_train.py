"""RFD4-Proteina autoencoder training: upstream's Lightning run with its step on a graph.

Data, model, optimizers, callbacks and checkpoints are upstream's
``partial_autoencoder/train.py``. Only ``AutoEncoder.training_step`` is replaced: the
same encoder, decoder and loss calls inside one CUDA graph with their backward, the
optimizer step in another, and upstream's logging outside both. One GPU.
"""

from __future__ import annotations

import collections
import contextlib
import warnings
from typing import TYPE_CHECKING

import torch

from foldjet.models.design.models.rfd4 import core as rfd4
from foldjet.models.design.models.rfd4 import data as rfd4_data
from foldjet.models.design.models.rfd4 import train as rfd4_train
from foldjet.train.design import upstream as upstream_run

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

#: ``--experiment`` default: the released model on upstream's small PLINDER subset
TUTORIAL = "test_dataset"

#: upstream has no autoencoder tutorial: its test data with the default training config
_TUTORIAL_OVERRIDES = (
    "~experiment_ae",
    "datasets=none",
    "+datasets/train@datasets.train.test_dataset=test_dataset",
    "datasets.train.test_dataset.probability=1.0",
    "dataloaders.train.dataloader_params.batch_size=4",
    "opt.steps_per_epoch=50",
    "opt.max_epochs=3",
)

#: the KL weight of this step, a batch entry so that annealing does not change the graph
_KL = "_foldjet_kl_weight"


def _step_function(model):
    """The part of upstream's ``training_step`` up to the loss."""
    from rfproteina.model_masks import compute_ae_supervision_mask
    from rfproteina.partial_autoencoder import autoencoder as upstream

    loss_cfg = model.cfg_ae.loss
    accumulation = model.cfg_ae.opt.get("accumulate_grad_batches", 1)

    def step(batch: dict) -> tuple[torch.Tensor, dict]:
        batch = dict(batch)
        kl_weight = batch.pop(_KL)
        batch["coord_mask"] = batch["atom37_mask"]
        coords_nm = batch["coords"] / 10.0
        batch["coords_nm"] = coords_nm
        output_enc = model.encoder(batch)
        mask = compute_ae_supervision_mask(batch)
        batch["z_latent"] = output_enc["z_latent"]
        batch["ca_coors_nm"] = coords_nm[..., 1, :]
        output_dec = model.decoder(batch)

        token_metrics: dict = {}
        losses = model.compute_kl_penalty(
            mean=output_enc["mean"],
            log_scale=output_enc["log_scale"],
            mask=mask,
            w=kl_weight,
            token_metrics=token_metrics,
        )
        token_weights = batch.get("loss_weight")
        if loss_cfg.get("balanced_fraction", 0):
            token_weights = upstream.blended_token_weights(
                batch["residue_type"], mask, loss_cfg.balanced_fraction
            )
        common = {
            "output_dec": output_dec,
            "batch": batch,
            "loss_mask": mask,
            "token_weights": token_weights,
            "token_metrics": token_metrics,
        }
        losses.update(
            model.compute_struct_rec_loss(
                **common,
                reduce_mode="sum",
                loss_ty=loss_cfg.struct.type,
                weight=loss_cfg.struct.weight,
                atom_permutation=loss_cfg.struct.get("atom_permutation", False),
                atom_permutation_align=loss_cfg.struct.get(
                    "atom_permutation_align", False
                ),
            )
        )
        losses.update(model.compute_seq_rec_loss(**common, weight=loss_cfg.seq.weight))
        losses.update(
            model.compute_atom_presence_loss(
                **common, weight=loss_cfg.atom_presence.weight
            )
        )
        total = upstream.optimization_loss(losses, loss_cfg.struct.type)
        read = {
            "losses": losses,
            "groups": _group_statistics(upstream, batch, mask, token_metrics),
            "mask": mask,
            "mean": output_enc["mean"],
            "log_scale": output_enc["log_scale"],
            "z": output_enc["z_latent"],
        }
        step.group_keys = [k for k in token_metrics if k not in _NOT_AVERAGED]
        return total / accumulation, _detached(read)

    return step


def _detached(tree: object) -> object:
    from torch.utils._pytree import tree_map

    return tree_map(lambda x: x.detach(), tree)


#: per-token diagnostics that are not averaged on their own
_NOT_AVERAGED = ("atom_count", "squared_error_ang")


def _group_statistics(
    upstream, batch: dict, mask: torch.Tensor, token_metrics: dict
) -> dict:
    """Per residue group, the sums upstream's ``log_token_type_metrics`` averages.

    Upstream indexes every metric with a boolean mask for each group (a host wait each,
    a hundred a logging step). Here the groups are one masked sum on the GPU.
    """
    names = [key for key in token_metrics if key not in _NOT_AVERAGED]
    groups = upstream._RESIDUE_GROUP_IDS[batch["residue_type"].long()]
    ids = torch.arange(len(upstream.VALIDATION_RESIDUE_GROUPS) + 1, device=mask.device)
    selected = mask[None] & (groups[None] == ids[:, None, None])  # [group, b, n]
    zero = torch.zeros((), device=mask.device)

    def total(value: torch.Tensor, where: torch.Tensor) -> torch.Tensor:
        return torch.where(where, value.float()[None], zero).sum((1, 2))

    atoms = token_metrics["atom_count"]
    occupied = selected & (atoms > 0)[None]
    error = (token_metrics["squared_error_ang"] / atoms.clamp(min=1)).sqrt()
    return {
        "metrics": torch.stack([total(token_metrics[key], selected) for key in names]),
        "tokens": selected.sum((1, 2)),
        "rmsd": total(error, occupied),
        "occupied": occupied.sum((1, 2)),
    }


def _flush_group_logs(model, *, on_epoch_end: bool = False) -> None:
    """Flush any pending async group-metric D2H transfers and log them."""
    pending = model.__dict__.get("_foldjet_pending_groups")
    if not pending:
        return
    from rfproteina.partial_autoencoder import autoencoder

    structure = {
        "l1": ("struct_l1",),
        "l2": ("struct_l2",),
        "l12": ("struct_l1", "struct_l2"),
    }
    objective = (
        "kl_w",
        "ce_seq",
        "atom_presence_bce",
        *structure[model.cfg_ae.loss.struct.type],
    )
    while pending:
        host, done, n_rows, n_groups, keys = pending.pop(0)
        if done is not None:
            done.synchronize()
        n_metrics = n_rows * n_groups
        sums = host[:n_metrics].reshape(n_rows, n_groups)
        tokens = host[n_metrics : n_metrics + n_groups]
        rmsd = host[n_metrics + n_groups : n_metrics + 2 * n_groups]
        occupied = host[n_metrics + 2 * n_groups :]
        for index, name in enumerate((*autoencoder.VALIDATION_RESIDUE_GROUPS, "other")):
            if not tokens[index]:
                continue
            scalars = {
                key: float(sums[i, index] / tokens[index]) for i, key in enumerate(keys)
            }
            if occupied[index]:
                scalars["rmsd_no_align_a37_ang"] = float(rmsd[index] / occupied[index])
            scalars["token_count"] = float(tokens[index])
            scalars["loss"] = sum(scalars[key] for key in objective)
            for key, value in scalars.items():
                model.log(
                    f"train_by_token_type/{name}/{key}",
                    torch.tensor(
                        value
                    ),  # on the host: a float becomes a tensor on the card by a blocking copy that waits for the step
                    on_step=not on_epoch_end,
                    on_epoch=on_epoch_end,
                    sync_dist=False,
                )


def _log_groups(model, groups: dict, keys: list[str]) -> None:
    """What ``log_token_type_metrics`` logs, deferred one interval so the GPU never stalls."""
    metrics = groups["metrics"]
    n_rows, n_groups = metrics.shape
    packed = torch.cat(
        [
            metrics.float().reshape(-1),
            groups["tokens"].float().reshape(-1),
            groups["rmsd"].float().reshape(-1),
            groups["occupied"].float().reshape(-1),
        ]
    )
    _flush_group_logs(model)
    if packed.is_cuda:
        host = model.__dict__.get("_foldjet_group_host")
        if host is None or host.numel() != packed.numel():
            host = torch.empty(packed.numel(), dtype=torch.float32, pin_memory=True)
            model.__dict__["_foldjet_group_host"] = host
        host.copy_(packed, non_blocking=True)
        done = torch.cuda.Event()
        done.record()
        model.__dict__.setdefault("_foldjet_pending_groups", []).append(
            (host, done, n_rows, n_groups, list(keys))
        )
    else:
        model.__dict__.setdefault("_foldjet_pending_groups", []).append(
            (packed.cpu(), None, n_rows, n_groups, list(keys))
        )
        _flush_group_logs(model)


def _log_scalars(
    model, examples: int, losses: dict, loss: torch.Tensor, kl_weight: torch.Tensor
) -> None:
    """Upstream's per-loss logging (``log_losses``) and the counters, without a ``self.log`` per step.

    Lightning clones and reduces every logged tensor on every step (about 25 calls, a
    third of the step's host time). What reaches a logger is the same: the step value at
    each logging step (``<name>_step``) and the example-weighted epoch mean
    (``<name>_epoch``, logged at the epoch end from sums kept on the device).
    """
    names = list(losses)
    values = torch.stack(
        [*(losses[k].mean() for k in names), loss.detach().reshape(())]
    )
    state = model.__dict__.setdefault(
        "_foldjet_epoch_sums", {"sum": None, "n": 0, "names": names}
    )
    state["sum"] = (
        values * examples if state["sum"] is None else state["sum"] + values * examples
    )
    state["n"] += examples
    model.nsamples_processed = (
        model.nsamples_processed + examples * model.trainer.world_size
    )
    if not model.trainer._logger_connector.should_update_logs:
        return
    for index, name in enumerate(names):
        model.log(
            f"train/loss_{name}_step",
            values[index],
            on_step=True,
            on_epoch=False,
            batch_size=examples,
            sync_dist=False,
        )
    model.log(
        "train/loss_step",
        loss,
        on_step=True,
        on_epoch=False,
        batch_size=examples,
        sync_dist=False,
    )
    model.log(
        "train_loss_step",
        loss,
        on_step=True,
        on_epoch=False,
        prog_bar=model.trainer.progress_bar_callback is not None,
        logger=True,
        batch_size=examples,
        sync_dist=False,
    )
    model.log("kl_weight", kl_weight, on_step=True, on_epoch=False, sync_dist=False)
    # host tensors, not floats: Lightning makes a card tensor of a float by a copy that waits for the step's graphs (each of these
    # waits was followed by milliseconds of Python before the next step could start); a host tensor stays on the host
    model.log(
        "scaling/nsamples_processed",
        torch.tensor(model.nsamples_processed * 1.0),
        on_step=True,
        on_epoch=False,
        batch_size=1,
        sync_dist=False,
    )
    for name, count in (
        ("scaling/nparams_enc", model.nparams_enc),
        ("scaling/nparams_dec", model.nparams_dec),
    ):  # upstream's log_nparams
        model.log(
            name,
            torch.tensor(count * 1.0),
            on_step=True,
            on_epoch=False,
            prog_bar=False,
            logger=True,
            batch_size=1,
            sync_dist=False,
        )


def _log_epoch_sums(model) -> None:
    state = model.__dict__.get("_foldjet_epoch_sums")
    if not state or state["sum"] is None:
        return
    mean = state["sum"] / state["n"]
    for index, name in enumerate(state["names"]):
        model.log(
            f"train/loss_{name}_epoch",
            mean[index],
            on_step=False,
            on_epoch=True,
            batch_size=1,
            sync_dist=False,
        )
    total_mean = mean[-1]
    model.log(
        "train/loss_epoch",
        total_mean,
        on_step=False,
        on_epoch=True,
        batch_size=1,
        sync_dist=False,
    )
    model.log(
        "train_loss_epoch",
        total_mean,
        on_step=False,
        on_epoch=True,
        batch_size=1,
        sync_dist=False,
    )
    model.log(
        "train_loss",
        total_mean,
        on_step=False,
        on_epoch=True,
        batch_size=1,
        sync_dist=False,
    )
    state.update(sum=None, n=0)


_STATISTICS = ("max", "min", "mean", "median", "std")


def _log_statistics(
    model,
    *,
    bs: int,
    v: torch.Tensor,
    log_prefix: str,
    mask: torch.Tensor,
    do_hist: bool = True,
    histogram_every_n: int = 3000,
    stats_to_log: Sequence[str] = _STATISTICS,
) -> None:
    """Upstream's ``log_tensor_statistics`` for a training step, without a host wait.

    Upstream selects the supervised entries with ``v[mask]``, which needs the number of
    selected entries on the host: the card drained its queue of graphs, and the next
    batch of eager launches (about 25 logged values, 13 ms) ran with the card idle,
    every 50th step. Here the statistics are masked reductions on the card, logged as
    card tensors (Lightning reads them one logging interval late, see
    ``deferred_lightning_logging``); ``median`` is the lower median, as ``torch.median``,
    ``std`` the unbiased one. A step that also logs a histogram is upstream's.
    """
    histogram = (
        do_hist and histogram_every_n and model.global_step % histogram_every_n == 0
    )
    if histogram or mask.dtype != torch.bool:
        model.log_tensor_statistics(
            bs=bs,
            v=v,
            log_prefix=log_prefix,
            mask=mask,
            do_hist=do_hist,
            histogram_every_n=histogram_every_n,
            stats_to_log=list(stats_to_log),
        )
        return
    if model.global_step % 50:
        return
    with torch.no_grad():
        values = v.detach().float()
        keep = mask[..., None].expand_as(values).reshape(-1)
        flat = values.reshape(-1)
        count = keep.sum()
        total = torch.where(keep, flat, torch.zeros((), device=flat.device)).sum()
        mean = total / count
        statistics = {
            "max": torch.where(
                keep, flat, torch.full((), -torch.inf, device=flat.device)
            ).max(),
            "min": torch.where(
                keep, flat, torch.full((), torch.inf, device=flat.device)
            ).min(),
            "mean": mean,
        }
        if "median" in stats_to_log:
            ordered = (
                torch.where(keep, flat, torch.full((), torch.inf, device=flat.device))
                .sort()
                .values
            )
            statistics["median"] = ordered.gather(
                0, ((count - 1) // 2).reshape(1)
            ).reshape(())
        if "std" in stats_to_log:
            spread = torch.where(
                keep, (flat - mean) ** 2, torch.zeros((), device=flat.device)
            ).sum()
            statistics["std"] = torch.where(
                count > 1,
                (spread / (count - 1).clamp(min=1)).sqrt(),
                torch.zeros_like(spread),
            )
    for key in stats_to_log:
        model.log(
            f"{log_prefix}/{key}",
            statistics[key],
            on_step=True,
            on_epoch=True,
            prog_bar=False,
            logger=True,
            batch_size=bs,
            sync_dist=False,
        )


def _log(
    model,
    batch: dict,
    read: dict,
    loss: torch.Tensor,
    kl_weight: torch.Tensor,
    group_keys: list[str],
) -> None:
    """Upstream's logging of one training step, from what the step left behind.

    Upstream's statistics run every 50th step; the others return at once, and so
    they are not started here.
    """
    mask, mean, log_scale = read["mask"], read["mean"], read["log_scale"]
    examples = batch["padding_mask"].shape[0]
    every = 5000
    has_logger = bool(getattr(model.trainer, "loggers", None))
    sampled = has_logger and (model.global_step % 50 == 0)
    if sampled:
        for name, value in (
            ("mean", mean),
            ("scale", torch.exp(log_scale)),
            ("z", read["z"]),
        ):
            _log_statistics(
                model,
                bs=examples,
                v=value,
                log_prefix=f"train_stats_latent_{name}_LS",
                mask=mask,
                histogram_every_n=every,
            )
    _log_scalars(model, examples, read["losses"], loss, kl_weight)
    interval = model.trainer.log_every_n_steps
    if has_logger and interval > 0 and model.global_step % interval == 0:
        _log_groups(model, read["groups"], group_keys)
    per_component = None
    if sampled:
        per_component = model._per_component_kl(
            mean=mean, log_scale=log_scale, mask=mask
        )
        _log_statistics(
            model,
            bs=examples,
            v=per_component,
            log_prefix="train_kl_latent",
            mask=mask,
            histogram_every_n=every,
        )
        _log_statistics(
            model,
            bs=examples,
            v=(per_component > 0.1) * 1.0,
            log_prefix="train_kl_latent_active_thresh_0p1",
            mask=mask,
            do_hist=False,
            stats_to_log=["mean"],
        )
    if model.global_step % every == 2000:
        per_component = model._per_component_kl(
            mean=mean, log_scale=log_scale, mask=mask
        )
        for kind in range(model.decoder.logit_linear[-1].out_features):
            model.log_tensor_statistics(
                bs=examples,
                v=(per_component > 0.1) * 1.0,
                log_prefix="train_stats_latent_kl_latent_active_thresh_0p1_per_restype",
                mask=mask * (batch["residue_type"] == kind),
                do_hist=False,
                suffix=f"_restype_{kind}",
                stats_to_log=["mean"],
            )


@contextlib.contextmanager
def graph_training_step(*, graph: bool) -> Iterator[list[rfd4.TrainStepRunner]]:
    """Replace the autoencoder's ``training_step`` (validation stays upstream's)."""
    from lightning.pytorch.trainer import call
    from rfproteina.partial_autoencoder import autoencoder
    from rfproteina.partial_autoencoder.autoencoder import AutoEncoder

    upstream, groups = AutoEncoder.training_step, autoencoder._RESIDUE_GROUP_IDS
    runners: list[rfd4.TrainStepRunner] = []
    side = torch.cuda.Stream() if graph else None
    ahead: collections.deque = collections.deque()

    def aside():
        return contextlib.nullcontext() if side is None else torch.cuda.stream(side)

    def runner_of(model) -> rfd4.TrainStepRunner:
        runner = model.__dict__.get("_foldjet_step")
        if runner is None:
            graphs = 24 if graph else 0
            if graphs and model.cfg_ae.loss.struct.get("atom_permutation", False):
                warnings.warn(
                    "loss.struct.atom_permutation searches permutations on the host: "
                    "the forward and backward run without a CUDA graph",
                    stacklevel=2,
                )
                graphs = 0
            runner = rfd4.TrainStepRunner(
                model, _step_function(model), max_graphs=graphs
            )
            model.__dict__["_foldjet_step"] = runner
            runners.append(runner)
        return runner

    def training_step(self, batch: dict, batch_idx: int):
        if batch_idx == -1:  # the validation loss
            return upstream(self, batch, batch_idx)
        if self.trainer.world_size > 1:
            msg = "graph training runs on one GPU"
            raise ValueError(msg)
        if not self.__dict__.get("_foldjet_ae"):
            from foldjet_engine.modules import rfd4_ae

            served = [
                rfd4_ae.connect_trainable(m) for m in (self.encoder, self.decoder)
            ]
            if not all(served):
                warnings.warn(
                    "the engine kernels do not serve every autoencoder block: upstream blocks",
                    stacklevel=2,
                )
            self.__dict__["_foldjet_ae"] = True
            from foldjet.train.design import loop

            loop.announce(
                "rfd4-ae",
                {
                    "encoder, decoder blocks": "engine"
                    if all(served)
                    else "engine + upstream blocks"
                },
                detail="training, autoencoder",
            )
        if len(ahead) >= rfd4_train._AHEAD:
            ahead.popleft().synchronize()
        batch = dict(batch.items())
        accumulation = self.cfg_ae.opt.get("accumulate_grad_batches", 1)
        optimizers = self.optimizers()
        if not isinstance(optimizers, list):
            optimizers = [optimizers]
        clip = self.cfg_ae.opt.get("gradient_clip_val", 1.0)
        optimizer_graph = (
            rfd4_train._optimizer_graph(self, optimizers, clip) if graph else None
        )
        kl = self.cfg_ae.loss.kl
        anneal = min(1.0, self.global_step / kl.patience) if kl.anneal else 1.0
        runner = runner_of(self)
        runner.checked_modules = (
            "rfproteina.nn.feature_factory",
            "rfproteina.partial_autoencoder.decoder",
        )
        runner.prepare_stream = side
        inputs = batch
        if not self.cfg_ae.loss.struct.get("atom_permutation", False):
            inputs = {k: v for k, v in batch.items() if k not in rfd4_train._METADATA}
        kl_buf = self.__dict__.get("_foldjet_kl_buf")
        if kl_buf is None or kl_buf.device != self.device:
            kl_buf = torch.empty((), device=self.device, dtype=torch.float32)
            self.__dict__["_foldjet_kl_buf"] = kl_buf
        kl_buf.fill_(kl.weight * anneal)
        inputs = {**inputs, _KL: kl_buf}
        scaled, read = runner(inputs, clone=False)
        loss = scaled * accumulation
        call._call_callback_hooks(self.trainer, "on_before_backward", loss)
        call._call_callback_hooks(self.trainer, "on_after_backward")

        _log(self, batch, read, loss, inputs[_KL], runner.step.group_keys)
        if side is not None:
            torch.cuda.current_stream().wait_stream(side)
        if (batch_idx + 1) % accumulation == 0:
            rfd4_train._update(self, optimizers, optimizer_graph, clip)
        if side is not None:
            done = torch.cuda.Event()
            done.record()
            ahead.append(done)
        return loss

    AutoEncoder.training_step = training_step
    epoch_end = getattr(AutoEncoder, "on_train_epoch_end", None)

    def on_train_epoch_end(self) -> None:
        _flush_group_logs(self, on_epoch_end=True)
        if epoch_end is not None:
            epoch_end(self)
        _log_epoch_sums(self)

    AutoEncoder.on_train_epoch_end = on_train_epoch_end
    # upstream makes a tensor of this tuple in the loss; a graph cannot copy from the host
    autoencoder._RESIDUE_GROUP_IDS = torch.tensor(groups, device="cuda")
    try:
        with (
            warnings.catch_warnings(),
            rfd4_train._cheap_callbacks(),
            rfd4_train._deferred_logging(),
            rfd4_train._side_transfer(side),
        ):
            warnings.filterwarnings("ignore", message="To copy construct from a tensor")
            yield runners
    finally:
        AutoEncoder.training_step = upstream
        if epoch_end is None:
            del AutoEncoder.on_train_epoch_end
        else:
            AutoEncoder.on_train_epoch_end = epoch_end
        autoencoder._RESIDUE_GROUP_IDS = groups


def arguments(
    weights: Path,
    out: Path,
    *,
    experiment: str = TUTORIAL,
    overrides: Sequence[str] = (),
) -> list[str]:
    """Build the autoencoder training command line. Later ``overrides`` win.

    ``experiment``: :data:`TUTORIAL`, or an upstream ``experiment_ae`` name.
    """
    checkpoint = weights / "ae_checkpoints" / "rfd4_proteina_ae-ema.ckpt"
    chosen = (
        _TUTORIAL_OVERRIDES
        if experiment == TUTORIAL
        else (f"experiment_ae={experiment}",)
    )
    return [
        "rfd4-train-ae",
        *chosen,
        f"pretrain_ckpt_path={rfd4._quoted(checkpoint)}",
        f"+out_dir={rfd4._quoted(out)}",
        "+single=true",
        "log.log_wandb=false",
        "nn_ae.use_torch_compile=false",
        "opt.dist_strategy=auto",
        "dataloaders.train.dataloader_params.pin_memory=false",
        # batches in the sampler's order: with ``in_order=false`` the arrival order of the workers changes the batch sequence between runs
        "dataloaders.train.dataloader_params.in_order=true",
        *overrides,
    ]


def train(argv: list[str], *, data: Path, graph: bool) -> list[rfd4.TrainStepRunner]:
    """Run upstream's autoencoder training with ``argv``; ``DATA_PATH`` is ``data``."""
    from foldjet.data.structure import compat
    from foldjet.models.design.shared import lean_imports

    try:
        # torchmetrics (imported by Lightning) binds names of ``transformers`` for BERTScore / CLIPScore, which makes ``transformers``
        # load its model registry (about 2 s here); nothing in this command calls them. The two packages that dominate the rest of
        # the import (cuequivariance_torch, lightning) are imported beside each other and beside the structure compatibility layer.
        with lean_imports.stubbed({"transformers": "*"}):
            lean_imports.import_ahead("cuequivariance_torch", "lightning")
            compat.install("rfd4")
            from rfproteina.partial_autoencoder.train import main as upstream
    except ImportError as error:
        msg = (
            "RFD4 training needs the upstream rfd4-proteina package in this "
            "environment (docs/guides/DESIGN.md)"
        )
        raise ImportError(msg) from error

    with (
        upstream_run.launched(argv, data),
        rfd4_train._fast_ckpt_load(),
        rfd4_data.fast_data_pipeline(ae_only=True),
        rfd4_train.overwritten_init("rfproteina.partial_autoencoder.train"),
        graph_training_step(graph=graph) as runners,
    ):
        upstream()
    return runners
