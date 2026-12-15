"""PXDesign-d training on the engine: ``foldjet design train --model pxdesign``.

PXDesign's release is inference only (``pxdesign.runner`` has no training task), but what trains is small and
fully specified by the Protenix package it is built on:

* the model is ``ProtenixDesign`` = ``DesignConditionEmbedder`` (1.2 M) + Protenix's ``DiffusionModule`` (137.8 M:
  atom encoder 4 blocks, token transformer 16 blocks x 768, atom decoder 4 blocks). There is NO trunk (no Pairformer,
  no MSA module): the trunk single is zeros and the trunk pair is the condition-template embedding, so the whole
  step is the embedder + one diffusion module;
* the step is Protenix's ``sample_diffusion_training`` (AF3 appendix: centre + random augmentation, one log-normal
  noise level per sample, EDM preconditioning inside the module) with ``MSELoss`` (weighted rigid alignment of the
  label, per-sample noise scale) and ``SmoothLDDTLoss`` (+ ``BondLoss`` when bonds are fed), weighted as
  ``ProtenixLoss`` weights them (``alpha_diffusion``, ``smooth_lddt``, ``alpha_bond``);
* the optimiser is Protenix's: Adam(0.9, 0.95), the AF3 warm-up / step-decay schedule, EMA 0.999.

The values below that the tech report would pin (crop sizes, batch sizes, step counts, loss weights) are
Protenix's defaults and flagged as such in :class:`TrainConfig`: the report's PDF could not be fetched
(10 MB limit, then HTTP 429), so none of the PXDesign-specific numbers is verified.

The engine side is :func:`connect_training`: the token / atom transformers of :mod:`foldjet.design.pxdesign` (the
same ``TokenDiTProtenix`` / ``AtomDiTProtenix`` blocks sharing upstream's parameter objects, gradients included),
plus the ``encoder_pair`` part, which builds the atom pair once for all samples (its gradient then sums over the
samples through the broadcast, where taking one slice of a per-sample copy would drop the others). The inference
hoists that cache by object identity (``conditioning``) and the sampler graph (``graph``) are NOT used: a
training step changes the parameters under them.
"""
# ruff: noqa: PLC0415 - the upstream packages are optional

from __future__ import annotations

import contextlib
import dataclasses
import json
import random
import time
from typing import TYPE_CHECKING, Any

import torch

from foldjet.design import pxdesign

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

#: The parts of :data:`foldjet.design.pxdesign.PARTS` a training step connects.
TRAIN_PARTS = ("token", "encoder_atom", "decoder_atom", "encoder_pair")


@dataclasses.dataclass
class TrainConfig:
    """One training run. Defaults are Protenix's (``protenix.config`` / ``ProtenixLoss``), NOT verified PXDesign numbers."""

    steps: int = 20
    #: examples per optimizer step (each one micro-batch of one structure here)
    batch_size: int = 1
    #: noisy copies of every structure per micro-step (``diffusion_batch_size``; 48 in Protenix pre-training)
    samples: int = 16
    lr: float = 1.8e-3
    betas: tuple[float, float] = (0.9, 0.95)
    warmup_steps: int = 1000
    decay_every: int = 50000
    decay_factor: float = 0.95
    grad_clip: float = 10.0
    ema_decay: float = 0.999
    #: Protenix: ``alpha_diffusion`` 4.0, ``smooth_lddt`` 1.0, ``alpha_bond`` 0.0 (1.0 in the fine-tuning stages)
    alpha_diffusion: float = 4.0
    weight_smooth_lddt: float = 1.0
    alpha_bond: float = 0.0
    #: ``TrainingNoiseSampler``: sigma = exp(p_mean + p_std z) * sigma_data
    p_mean: float = -1.2
    p_std: float = 1.5
    sigma_data: float = 16.0
    #: probability that the whole condition (trunk single / pair) is dropped for a step
    condition_drop_rate: float = 0.1
    lddt_radius: float = 15.0
    backend: str = "auto"
    engine: bool = True
    graph: bool = True
    seed: int = 0
    workers: int = 3
    timer_skip: int = 2


def lr_at(step: int, cfg: TrainConfig) -> float:
    """Protenix's ``AlphaFold3LRScheduler``: linear warm-up, then x ``decay_factor`` every ``decay_every`` steps."""
    if step <= cfg.warmup_steps:
        return step / cfg.warmup_steps * cfg.lr
    return cfg.lr * cfg.decay_factor ** (step // cfg.decay_every)


@contextlib.contextmanager
def connect_training(model: torch.nn.Module, *, backend: str = "auto") -> Iterator[dict[str, int]]:
    """Run ``model``'s (``ProtenixDesign``) diffusion module on the engine for the duration, training-mode.

    Only :data:`TRAIN_PARTS`; yields ``{part: blocks moved}``. Refuses a Triton backend (a Triton connection in a
    real run is a bug): the per-module backends are printed once connected.
    """
    with pxdesign.connect(model, backend=backend, parts=TRAIN_PARTS) as moved:
        backends = sorted({m.backend for m in model.modules() if hasattr(m, "backend") and isinstance(m.backend, str)})
        print(f"pxdesign training: engine parts {moved}; backends {backends}", flush=True)
        if any("triton" in b for b in backends):
            msg = f"a Triton backend is connected in a training run: {backends}"
            raise RuntimeError(msg)
        yield moved


class Noise:
    """Protenix's ``TrainingNoiseSampler`` (no print)."""

    def __init__(self, cfg: TrainConfig) -> None:
        self.cfg = cfg

    def __call__(self, size: tuple[int, ...], device: torch.device) -> torch.Tensor:
        z = torch.randn(size, device=device)
        return (z * self.cfg.p_std + self.cfg.p_mean).exp() * self.cfg.sigma_data


class Losses:
    """MSE + smooth LDDT (+ bond) on one denoised batch, as ``ProtenixLoss.calculate_losses`` computes the diffusion part."""

    def __init__(self, cfg: TrainConfig) -> None:
        from protenix.model.loss import BondLoss, MSELoss, SmoothLDDTLoss

        self.cfg = cfg
        self.mse = MSELoss()
        self.lddt = SmoothLDDTLoss()
        self.bond = BondLoss()

    def __call__(
        self, x_denoised: torch.Tensor, sigma: torch.Tensor, feats: dict[str, Any], label: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        scale = (sigma**2 + cfg.sigma_data**2) / (cfg.sigma_data * sigma) ** 2
        mask = label["coordinate_mask"]
        zeros = torch.zeros_like(mask)
        mse = self.mse(
            pred_coordinate=x_denoised,
            true_coordinate=label["coordinate"],
            coordinate_mask=mask,
            is_dna=feats.get("is_dna", zeros).to(mask.dtype),
            is_rna=feats.get("is_rna", zeros).to(mask.dtype),
            is_ligand=feats.get("is_ligand", zeros).to(mask.dtype),
            per_sample_scale=scale,
        )
        pred_d = torch.cdist(x_denoised, x_denoised)
        true_d = torch.cdist(label["coordinate"], label["coordinate"])
        pair_mask = mask[:, None] * mask[None, :]
        eye = torch.eye(mask.shape[0], device=mask.device, dtype=mask.dtype)
        lddt_mask = (true_d < cfg.lddt_radius).to(mask.dtype) * pair_mask * (1 - eye)
        lddt = self.lddt(pred_distance=pred_d, true_distance=true_d, distance_mask=pair_mask, lddt_mask=lddt_mask)
        out = {"mse": mse, "smooth_lddt": lddt}
        total = cfg.alpha_diffusion * (mse + cfg.weight_smooth_lddt * lddt)
        if cfg.alpha_bond and "bond_mask" in label:
            bond = self.bond(
                pred_distance=pred_d, true_distance=true_d, distance_mask=pair_mask, bond_mask=label["bond_mask"],
                per_sample_scale=scale,
            )
            out["bond"] = bond
            total = total + cfg.alpha_diffusion * cfg.alpha_bond * bond
        out["loss"] = total
        return out


def diffusion_loss(
    model: torch.nn.Module,
    feats: dict[str, Any],
    label: dict[str, torch.Tensor],
    cfg: TrainConfig,
    losses: Losses,
    noise: Noise,
    *,
    use_conditioning: bool = True,
) -> dict[str, torch.Tensor]:
    """One micro-step forward: condition embedding, noisy samples, denoise, loss (``sample_diffusion_training``)."""
    from protenix.model.utils import centre_random_augmentation

    s_inputs, s, z = model.get_condition_embedding(feats)
    x_gt = centre_random_augmentation(
        x_input_coords=label["coordinate"], N_sample=cfg.samples, mask=label["coordinate_mask"]
    ).to(label["coordinate"].dtype)
    sigma = noise((cfg.samples,), label["coordinate"].device).to(x_gt.dtype)
    x_noisy = x_gt + torch.randn_like(x_gt) * sigma[:, None, None]
    x_denoised = model.diffusion_module(
        x_noisy=x_noisy,
        t_hat_noise_level=sigma,
        input_feature_dict=feats,
        s_inputs=s_inputs,
        s_trunk=s,
        z_trunk=z,
        use_conditioning=use_conditioning,
    )
    return losses(x_denoised, sigma, feats, label)


def build_model(device: str = "cuda", seed: int = 0) -> tuple[torch.nn.Module, Any]:
    """Random-initialised ``ProtenixDesign`` in training mode (torch's draw of upstream's initialisation)."""
    from pxdesign.model.pxdesign import ProtenixDesign
    from pxdesign.utils.infer import get_configs

    torch.manual_seed(seed)
    configs = get_configs([])
    with pxdesign.drawn_by_torch():
        model = ProtenixDesign(configs)
    return model.to(device).train(), configs


def load_released(model: torch.nn.Module, checkpoint: Path) -> None:
    """Sanity check against the released weights (private, ``~/pxdesign-weights``)."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = state.get("model", state)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=False)


class Ema:
    """EMA of the parameters, ``lerp`` over foreach lists (fp32 masters)."""

    def __init__(self, params: Sequence[torch.nn.Parameter], decay: float) -> None:
        self.params = list(params)
        self.shadow = [p.detach().clone() for p in self.params]
        self.decay = decay

    @torch.no_grad()
    def update(self) -> None:
        torch._foreach_lerp_(self.shadow, [p.detach() for p in self.params], 1.0 - self.decay)


def _tree_clone(x: Any) -> Any:  # noqa: ANN401
    if isinstance(x, torch.Tensor):
        return x.clone()
    if isinstance(x, dict):
        return {k: _tree_clone(v) for k, v in x.items()}
    return x


def _tree_copy(dst: Any, src: Any) -> None:  # noqa: ANN401
    if isinstance(dst, torch.Tensor):
        dst.copy_(src)
    elif isinstance(dst, dict):
        for k, v in dst.items():
            _tree_copy(v, src[k])


class GraphedMicroStep:
    """Forward + backward of one micro-step as a CUDA graph per (shapes, use_conditioning).

    The first sight of a shape warms up three eager passes on a side stream, then captures; every replay copies the
    batch into the captured tensors. Gradients are the graph's own tensors (accumulated by the replay: the optimizer
    zeroes them).
    """

    def __init__(self, run: Any, params: Sequence[torch.nn.Parameter]) -> None:  # noqa: ANN401
        self.run = run
        self.params = list(params)
        self.graphs: dict[tuple, tuple] = {}
        self.pool = torch.cuda.graph_pool_handle()
        self.captures = 0
        self.replays = 0

    def __call__(self, feats: dict, label: dict, use_conditioning: bool) -> dict[str, torch.Tensor]:
        key = (
            tuple(sorted((k, tuple(v.shape)) for k, v in feats.items() if isinstance(v, torch.Tensor))),
            tuple(label["coordinate"].shape),
            use_conditioning,
        )
        entry = self.graphs.get(key)
        if entry is None:
            static_f, static_l = _tree_clone(feats), _tree_clone(label)
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    self.run(static_f, static_l, use_conditioning)["loss"].backward()
            torch.cuda.current_stream().wait_stream(side)
            # the gradients are the caller's fixed buffers (accumulated into in place, zeroed by the optimizer step)
            for p in self.params:
                p.grad.zero_()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.pool):
                out = self.run(static_f, static_l, use_conditioning)
                out["loss"].backward()
            entry = (graph, static_f, static_l, out)
            self.graphs[key] = entry
            self.captures += 1
        graph, static_f, static_l, out = entry
        _tree_copy(static_f, feats)
        _tree_copy(static_l, label)
        graph.replay()
        self.replays += 1
        return out


def train(cfg: TrainConfig, items: Sequence[tuple[dict, dict]], *, checkpoint: Path | None = None) -> dict[str, Any]:
    """Train on ``items`` ((features, label) pairs, cycled); returns the step timing and the loss trace."""
    from foldjet.design import rfd4_optim

    random.seed(cfg.seed)
    device = "cuda"
    model, _ = build_model(device, cfg.seed)
    if checkpoint is not None:
        load_released(model, checkpoint)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=cfg.lr, betas=cfg.betas)
    ema = Ema(params, cfg.ema_decay)
    losses, noise = Losses(cfg), Noise(cfg)

    for p in params:
        p.grad = torch.zeros_like(p)  # fixed gradient buffers: eager and graphed micro-steps accumulate into them

    def run(feats: dict, label: dict, use_conditioning: bool) -> dict[str, torch.Tensor]:
        out = diffusion_loss(model, feats, label, cfg, losses, noise, use_conditioning=use_conditioning)
        out["loss"] = out["loss"] / cfg.batch_size
        return out

    stack = contextlib.ExitStack()
    moved: dict[str, int] = {}
    if cfg.engine:
        moved = stack.enter_context(connect_training(model, backend=cfg.backend))
    micro = GraphedMicroStep(run, params) if cfg.graph else None
    trace, times = [], []
    opt_graph = None
    with stack:
        torch.cuda.reset_peak_memory_stats()
        for step in range(cfg.steps):
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step + 1, cfg)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for b in range(cfg.batch_size):
                feats, label = items[(step * cfg.batch_size + b) % len(items)]
                drop = random.random() < cfg.condition_drop_rate
                if micro is not None:
                    out = micro(feats, label, not drop)
                else:
                    out = run(feats, label, not drop)
                    out["loss"].backward()
            if opt_graph is None:
                if cfg.graph and step >= 1:
                    # one ordinary step made Adam's state; from now on the step is the graph's
                    opt_graph = rfd4_optim.OptimizerGraph(
                        [optimizer], clip=cfg.grad_clip, skip_nan=True, pool=micro.pool if micro else None,
                        average={id(p): s for p, s in zip(ema.params, ema.shadow, strict=True)},
                        average_weight=1.0 - cfg.ema_decay,
                    )
                torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
                optimizer.step()
                ema.update()
                optimizer.zero_grad(set_to_none=False)
            else:
                opt_graph()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
            trace.append({k: float(v) for k, v in out.items()})
    timed = times[cfg.timer_skip :] or times
    return {
        "steps": cfg.steps,
        "moved": moved,
        "step_s_mean": sum(timed) / len(timed),
        "step_s_min": min(timed),
        "step_s_max": max(timed),
        "loss": trace,
        "graph": None if micro is None else {"captures": micro.captures, "replays": micro.replays},
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
    }


def dump(summary: dict[str, Any], path: Path) -> None:
    """Write the summary as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2))
