"""PXDesign-d training on the engine: ``foldjet design train --model pxdesign``.

PXDesign's release is inference only (``pxdesign.runner`` has no training task), but what trains is small and
fully specified by the Protenix package it is built on:

* the model is ``ProtenixDesign`` = ``DesignConditionEmbedder`` (1.2 M) + Protenix's ``DiffusionModule`` (137.8 M:
  atom encoder 4 blocks, token transformer 16 blocks x 768, atom decoder 4 blocks). There is NO trunk (no Pairformer,
  no MSA module): the trunk single is zeros and the trunk pair is the condition-template embedding, so the whole
  step is the embedder + one diffusion module;
* the step is Protenix's ``sample_diffusion_training`` (AF3 appendix: centre + random augmentation, one log-normal
  noise level per sample, EDM preconditioning inside the module) with ``MSELoss`` (weighted rigid alignment of the
  label, per-sample noise scale) and ``SmoothLDDTLoss`` and a distogram on the token embeddings, weighted as
  ``ProtenixLoss`` weights them (``alpha_diffusion``, ``smooth_lddt``, ``alpha_distogram``);
* the optimiser is Protenix's: Adam(0.9, 0.95), the AF3 warm-up / step-decay schedule, EMA 0.999.

The values below that the tech report would pin (crop sizes, batch sizes, step counts, loss weights) are
Protenix's defaults and flagged as such in :class:`TrainConfig`: the report's PDF could not be fetched
(10 MB limit, then HTTP 429), so none of the PXDesign-specific numbers is verified.

The engine side is :func:`connect_training`: the token / atom transformers of :mod:`foldjet.models.design.models.pxdesign` (the
same ``TokenDiTProtenix`` / ``AtomDiTProtenix`` blocks sharing upstream's parameter objects, gradients included),
plus the ``encoder_pair`` part, which builds the atom pair once for all samples (its gradient then sums over the
samples through the broadcast, where taking one slice of a per-sample copy would drop the others). The inference
hoists that cache by object identity (``conditioning``) and the sampler graph (``graph``) are NOT used: a
training step changes the parameters under them.
"""

from __future__ import annotations

import contextlib
import dataclasses
import time
from typing import TYPE_CHECKING, Any

import torch

from foldjet.models.design.models import pxdesign
from foldjet.train.design import loop
from foldjet.train.design.config import apply_overrides
from foldjet.train.design.graphs import GraphCache

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence
    from pathlib import Path

#: The parts of :data:`foldjet.models.design.models.pxdesign.PARTS` a training step connects.
TRAIN_PARTS = ("token", "encoder_atom", "decoder_atom", "encoder_pair")


@dataclasses.dataclass
class TrainConfig:
    """One training run.

    VERIFIED from the PXDesign report (bioRxiv 10.1101/2025.08.15.670450, Appendix C, read 2026-12-15): Adam, lr 5e-4,
    crop 640, batch 64, diffusion batch (``samples``) 8, MSE + smooth LDDT + distogram on projected token embeddings,
    samples with noise scale < 4 A masked out of the smooth LDDT and distogram terms, two stages (monomer distillation
    first, then PDB complexes / target-conditioned tasks), PDB cutoff 2021-05-01 + AFDB + MGnify, hotspots embedded in
    the single-token condition. NOT STATED in the report (Protenix defaults here): loss weights, warm-up / decay,
    grad clip, EMA, Adam betas, noise distribution, the form of the token-embedding distogram head.
    """

    steps: int = 20
    #: examples per optimizer step (paper: 64; each one micro-batch of one structure here)
    batch_size: int = 1
    #: noisy copies of every structure per micro-step (paper: diffusion batch 8)
    samples: int = 8
    lr: float = 5e-4
    betas: tuple[float, float] = (0.9, 0.95)
    warmup_steps: int = 1000
    decay_every: int = 50000
    decay_factor: float = 0.95
    grad_clip: float = 10.0
    ema_decay: float = 0.999
    #: Protenix: ``alpha_diffusion`` 4.0, ``smooth_lddt`` 1.0, ``alpha_distogram`` 0.03
    alpha_diffusion: float = 4.0
    weight_smooth_lddt: float = 1.0
    alpha_distogram: float = 0.03
    #: paper: samples with sigma below this (A) are masked out of the smooth LDDT and distogram losses
    mask_sigma: float = 4.0
    crop: int = 640
    #: ``TrainingNoiseSampler``: sigma = exp(p_mean + p_std z) * sigma_data
    p_mean: float = -1.2
    p_std: float = 1.5
    sigma_data: float = 16.0
    #: probability that the whole condition (trunk single / pair) is dropped for a step
    condition_drop_rate: float = 0.1
    lddt_radius: float = 15.0
    backend: str = "auto"
    #: activation checkpointing of every engine block, as upstream's training config (``blocks_per_ckpt = 1``)
    checkpoint: bool = True
    engine: bool = True
    graph: bool = True
    seed: int = 0
    workers: int = 3
    #: examples each loader worker reads ahead
    prefetch: int = 8
    #: updates before the steady window starts (the captures of the first sight of each shape happen before it)
    warm_steps: int = 2


def lr_at(step: int, cfg: TrainConfig) -> float:
    """Protenix's ``AlphaFold3LRScheduler``: linear warm-up, then x ``decay_factor`` every ``decay_every`` steps."""
    if step <= cfg.warmup_steps:
        return step / cfg.warmup_steps * cfg.lr
    return cfg.lr * cfg.decay_factor ** (step // cfg.decay_every)


@contextlib.contextmanager
def connect_training(
    model: torch.nn.Module,
    *,
    backend: str = "auto",
    parts: Sequence[str] = TRAIN_PARTS,
    checkpoint: bool = False,
) -> Iterator[dict[str, int]]:
    """Run ``model``'s (``ProtenixDesign``) diffusion module on the engine for the duration, training-mode.

    ``parts``: which of :data:`TRAIN_PARTS` to move; ``checkpoint``: every engine block under activation checkpointing (upstream's
    ``blocks_per_ckpt = 1``). Yields ``{part: blocks moved}``. The engine backend every stack is built
    with is the one named here (``auto``: this GPU's own, ``cuda`` on an H100) and a Triton one is refused; what really
    runs is checked from the kernels of a step (:func:`kernel_names`), not from a name.
    """
    resolved = pxdesign._backend(backend)
    if "triton" in resolved:
        msg = f"a Triton backend is connected in a training run: {resolved}"
        raise RuntimeError(msg)
    with (
        pxdesign.checkpointed_blocks(checkpoint),
        pxdesign.connect(model, backend=backend, parts=parts) as moved,
    ):
        loop.announce(
            "pxdesign",
            {"diffusion module": resolved},
            detail=f"training; engine parts {moved}",
        )
        yield moved


def kernel_names(fn: Any) -> dict[str, float]:
    """Run ``fn`` once under the torch profiler: ``{CUDA kernel name: total device time in us}``."""
    from torch.profiler import ProfilerActivity, profile

    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    names: dict[str, float] = {}
    for event in prof.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            names[event.name] = names.get(event.name, 0.0) + float(
                getattr(event, "device_time", None) or getattr(event, "cuda_time", 0.0)
            )
    return names


class Noise:
    """Protenix's ``TrainingNoiseSampler`` (no print)."""

    def __init__(self, cfg: TrainConfig) -> None:
        self.cfg = cfg

    def __call__(self, size: tuple[int, ...], device: torch.device) -> torch.Tensor:
        z = torch.randn(size, device=device, dtype=torch.float32)
        return (z * self.cfg.p_std + self.cfg.p_mean).exp() * self.cfg.sigma_data


class Losses:
    """The PXDesign-d diffusion-step losses (paper, Appendix C): MSE + smooth LDDT + distogram on projected token embeddings.

    Samples whose noise scale is below ``cfg.mask_sigma`` (4 A) are masked out of the smooth LDDT and distogram terms
    (stated in the paper). The weights are NOT stated in the paper: Protenix's ``alpha_diffusion`` / ``alpha_distogram``.
    """

    def __init__(self, cfg: TrainConfig) -> None:
        from protenix.model.loss import DistogramLoss, MSELoss, SmoothLDDTLoss

        self.cfg = cfg
        self.mse = MSELoss()
        self.lddt = SmoothLDDTLoss()
        self.disto = DistogramLoss()
        # the engine SmoothLddtLoss (kernels, per-sample weights) for the 15 A radius it implements; Protenix's dense chunk otherwise
        self.engine_lddt = None
        if cfg.engine and cfg.lddt_radius == 15.0:
            from foldjet_engine.modules.smooth_lddt import SmoothLddtLoss

            self.engine_lddt = SmoothLddtLoss(
                backend="cuda" if cfg.backend == "auto" else cfg.backend
            )

    def _distogram(
        self,
        logits: torch.Tensor,
        feats: dict[str, Any],
        label: dict[str, torch.Tensor],
        keep: torch.Tensor | None,
    ) -> torch.Tensor:
        from protenix.model.loss import softmax_cross_entropy

        # the representative-atom index is a feature (``rep_index``: the mask's nonzero, made once outside the graph):
        # boolean indexing reads the mask back to the host
        index = feats["distogram_rep_index"]
        coord = label["coordinate"].index_select(-2, index)
        token_mask = label["coordinate_mask"].index_select(-1, index)
        distance = torch.cdist(coord, coord)
        boundaries = torch.linspace(
            self.disto.min_bin,
            self.disto.max_bin,
            self.disto.no_bins - 1,
            device=coord.device,
        )
        bins = torch.nn.functional.one_hot(
            (distance.unsqueeze(-1) > boundaries).sum(-1), self.disto.no_bins
        )
        pair = token_mask[:, None] * token_mask[None, :]
        err = softmax_cross_entropy(logits=logits, labels=bins)  # [..., N, N]
        per = (err * pair).sum((-1, -2)) / (pair.sum() + 1e-6)
        if keep is None:
            return per.mean()
        return (per * keep).sum() / keep.sum().clamp(min=1.0)

    def __call__(
        self,
        x_denoised: torch.Tensor,
        sigma: torch.Tensor,
        feats: dict[str, Any],
        label: dict[str, torch.Tensor],
        z_logits: torch.Tensor | None = None,
        token_logits: torch.Tensor | None = None,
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
        keep = (sigma >= cfg.mask_sigma).to(x_denoised.dtype)
        if self.engine_lddt is not None and x_denoised.is_cuda:
            # sum(keep * (1 - lddt)) / max(sum keep, 1) on the engine kernels; all samples masked out: Protenix's 1 - 0 = 1 (no gradient)
            lddt = self.engine_lddt(
                x_denoised[:, None],
                label["coordinate"][None],
                torch.zeros_like(mask, dtype=torch.bool)[None],
                (mask > 0)[None],
                keep[:, None],
            ) + (keep.sum() < 1.0).to(x_denoised.dtype)
        else:
            pred_d = torch.cdist(x_denoised, x_denoised)
            true_d = torch.cdist(label["coordinate"], label["coordinate"])
            pair_mask = mask[:, None] * mask[None, :]
            eye = torch.eye(mask.shape[0], device=mask.device, dtype=mask.dtype)
            lddt_mask = (
                (true_d < cfg.lddt_radius).to(mask.dtype) * pair_mask * (1 - eye)
            )
            per_sample = self.lddt._chunk_forward(
                pred_d, true_d, lddt_mask.bool().unsqueeze(-3)
            )
            lddt = 1 - (per_sample * keep).sum() / keep.sum().clamp(min=1.0)
        out = {"mse": mse, "smooth_lddt": lddt}
        total = cfg.alpha_diffusion * (mse + cfg.weight_smooth_lddt * lddt)
        if z_logits is not None:
            out["distogram_z"] = self._distogram(z_logits, feats, label, None)
            total = total + cfg.alpha_distogram * out["distogram_z"]
        if token_logits is not None:
            out["distogram_token"] = self._distogram(token_logits, feats, label, keep)
            total = total + cfg.alpha_distogram * out["distogram_token"]
        out["loss"] = total
        return out


class TokenDistogram(torch.nn.Module):
    """Distogram head on the diffusion module's token embeddings (paper: "distogram loss on projected token embeddings").

    The report gives no form; this is z_ij = W_i a_i + W_j a_j (c_token -> c_token) into Protenix's ``DistogramHead``
    with ``c_z = 768`` (the ``design_diffusion_distogram`` config upstream carries but its release model leaves out).
    """

    def __init__(self, c_z: int, no_bins: int) -> None:
        from protenix.model.modules.head import DistogramHead

        super().__init__()
        self.left = torch.nn.Linear(c_z, c_z, bias=False)
        self.right = torch.nn.Linear(c_z, c_z, bias=False)
        self.head = DistogramHead(c_z=c_z, no_bins=no_bins)

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        return self.head(self.left(a)[..., :, None, :] + self.right(a)[..., None, :, :])


def with_rep_index(feats: dict[str, Any]) -> dict[str, Any]:
    """``feats`` plus ``distogram_rep_index`` (the representative atoms' indices), made outside any graph."""
    if "distogram_rep_index" in feats:
        return feats
    return {
        **feats,
        "distogram_rep_index": feats["distogram_rep_atom_mask"].nonzero()[:, 0],
    }


def augment(
    coords: torch.Tensor, mask: torch.Tensor, n_sample: int, s_trans: float = 1.0
) -> torch.Tensor:
    """Protenix's ``centre_random_augmentation`` with the random rotations drawn on the GPU.

    Upstream draws them on the CPU (``uniform_random_rotation(...).to(device)``), which a CUDA graph cannot capture.
    Here: unit quaternions from four normals (uniform on SO(3)), centre by the masked mean, one translation per sample.
    """
    centre = (coords * mask[..., None]).sum(-2) / (mask.sum(-1) + 1e-12)
    x = (coords - centre[..., None, :])[None].expand(n_sample, -1, -1)
    q = torch.nn.functional.normalize(
        torch.randn(n_sample, 4, device=coords.device, dtype=torch.float32).to(
            coords.dtype
        ),
        dim=-1,
    )  # drawn in fp32: same stream for any dtype
    w, a, b, c = q.unbind(-1)
    rot = torch.stack(
        [
            1 - 2 * (b * b + c * c),
            2 * (a * b - c * w),
            2 * (a * c + b * w),
            2 * (a * b + c * w),
            1 - 2 * (a * a + c * c),
            2 * (b * c - a * w),
            2 * (a * c - b * w),
            2 * (b * c + a * w),
            1 - 2 * (a * a + b * b),
        ],
        dim=-1,
    ).reshape(n_sample, 3, 3)
    trans = s_trans * torch.randn(
        n_sample, 1, 3, device=coords.device, dtype=torch.float32
    ).to(coords.dtype)
    return x @ rot.transpose(-1, -2) + trans


def diffusion_loss(
    model: torch.nn.Module,
    feats: dict[str, Any],
    label: dict[str, torch.Tensor],
    cfg: TrainConfig,
    losses: Losses,
    noise: Noise,
    *,
    use_conditioning: bool = True,
    noisy: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """:func:`_diffusion_loss` with the example's padding (``token_valid`` / ``atom_valid``, :mod:`pxdesign_pad`) masked out of every key."""
    from foldjet.models.design.models.pxdesign import pad as pxdesign_pad

    pxdesign_pad.padding_masks(feats)
    return _diffusion_loss(
        model,
        feats,
        label,
        cfg,
        losses,
        noise,
        use_conditioning=use_conditioning,
        noisy=noisy,
    )


def _diffusion_loss(
    model: torch.nn.Module,
    feats: dict[str, Any],
    label: dict[str, torch.Tensor],
    cfg: TrainConfig,
    losses: Losses,
    noise: Noise,
    *,
    use_conditioning: bool = True,
    noisy: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """One micro-step forward: condition embedding, noisy samples, denoise, loss (``sample_diffusion_training``)."""
    feats = with_rep_index(feats)
    if noisy is None:
        x_gt = augment(label["coordinate"], label["coordinate_mask"], cfg.samples)
        sigma = noise((cfg.samples,), label["coordinate"].device).to(x_gt.dtype)
        x_noisy = (
            x_gt
            + torch.randn(x_gt.shape, device=x_gt.device, dtype=torch.float32).to(
                x_gt.dtype
            )
            * sigma[:, None, None]
        )
    else:  # the caller's noisy coordinates and noise levels (a padded-vs-unpadded comparison needs the same draw)
        x_noisy, sigma = noisy
    s_inputs, s, z = model.get_condition_embedding(feats)
    tokens: list[torch.Tensor] = []
    hook = model.diffusion_module.diffusion_transformer.register_forward_hook(
        lambda _m, _i, out: tokens.append(out)
    )
    try:
        x_denoised = model.diffusion_module(
            x_noisy=x_noisy,
            t_hat_noise_level=sigma,
            input_feature_dict=feats,
            s_inputs=s_inputs,
            s_trunk=s,
            z_trunk=z,
            use_conditioning=use_conditioning,
        )
    finally:
        hook.remove()
    return losses(
        x_denoised,
        sigma,
        feats,
        label,
        z_logits=model.design_distogram_head(z),
        token_logits=model.design_diffusion_distogram(tokens[-1]),
    )


def build_model(device: str = "cuda") -> tuple[torch.nn.Module, Any]:
    """Random-initialised ``ProtenixDesign`` + the two distogram heads the release leaves out, in training mode."""
    from protenix.model.modules.head import DistogramHead

    from pxdesign.model.pxdesign import ProtenixDesign
    from pxdesign.utils.infer import get_configs

    configs = get_configs([])
    with pxdesign.drawn_by_torch():
        model = ProtenixDesign(configs)
    model.design_distogram_head = DistogramHead(**configs.model.design_distogram_head)
    model.design_diffusion_distogram = TokenDistogram(
        **configs.model.design_diffusion_distogram
    )
    return model.to(device).train(), configs


def load_released(model: torch.nn.Module, checkpoint: Path) -> None:
    """Sanity check against the released weights (private, ``~/pxdesign-weights``)."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = state.get("model", state)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=False)


def _tree_clone(x: Any) -> Any:
    if isinstance(x, torch.Tensor):
        return x.clone()
    if isinstance(x, dict):
        return {k: _tree_clone(v) for k, v in x.items()}
    return x


def _tree_copy(dst: Any, src: Any) -> None:
    if isinstance(dst, torch.Tensor):
        dst.copy_(src)
    elif isinstance(dst, dict):
        for k, v in dst.items():
            if (
                k in src
            ):  # keys the embedder added to the captured dict are made inside the graph
                _tree_copy(v, src[k])


def rigid_align(
    x: torch.Tensor, x_target: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """Weighted Kabsch alignment of ``x`` onto ``x_target`` (Protenix's ``weighted_rigid_align``), without a host read.

    Upstream's ``torch.svd`` + ``det`` path reads a status back to the host and builds a CPU mask, neither of which a
    CUDA graph can capture. This is Horn's closed form: the rotation is the quaternion of the largest eigenvector of a
    4 x 4 symmetric matrix, found by repeated squaring of the shifted matrix (pure matmuls, float64, always a proper
    rotation). ``x``, ``x_target`` ``[..., N, 3]``, ``weight`` ``[N]`` or ``[..., N]``.
    """
    dtype = x.dtype
    a, b = x.double(), x_target.double()
    w = weight.double().expand(a.shape[:-1])[..., None]
    total = w.sum(-2, keepdim=True)
    a = a - (a * w).sum(-2, keepdim=True) / total
    centre_b = (b * w).sum(-2, keepdim=True) / total
    b = b - centre_b
    s = torch.einsum("...ni,...nj->...ij", a * w, b)
    sxx, sxy, sxz = s[..., 0, 0], s[..., 0, 1], s[..., 0, 2]
    syx, syy, syz = s[..., 1, 0], s[..., 1, 1], s[..., 1, 2]
    szx, szy, szz = s[..., 2, 0], s[..., 2, 1], s[..., 2, 2]
    rows = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ]
    n = torch.stack([torch.stack(r, dim=-1) for r in rows], dim=-2)
    scale = n.flatten(-2).norm(dim=-1)[..., None, None].clamp(min=1e-30)
    m = n / scale + torch.eye(
        4, dtype=n.dtype, device=n.device
    )  # PSD: eigenvalues of n / scale lie in [-1, 1]
    for _ in range(24):
        m = m @ m
        m = m / m.flatten(-2).norm(dim=-1)[..., None, None]
    column = m.norm(dim=-2).argmax(-1)
    q = torch.gather(m, -1, column[..., None, None].expand(*m.shape[:-2], 4, 1))[..., 0]
    q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-30)
    qw, qx, qy, qz = q.unbind(-1)
    rot = torch.stack(
        [
            1 - 2 * (qy * qy + qz * qz),
            2 * (qx * qy - qz * qw),
            2 * (qx * qz + qy * qw),
            2 * (qx * qy + qz * qw),
            1 - 2 * (qx * qx + qz * qz),
            2 * (qy * qz - qx * qw),
            2 * (qx * qz - qy * qw),
            2 * (qy * qz + qx * qw),
            1 - 2 * (qx * qx + qy * qy),
        ],
        dim=-1,
    ).reshape(*q.shape[:-1], 3, 3)
    return (a @ rot.transpose(-1, -2) + centre_b).to(dtype)


@contextlib.contextmanager
def capturable_scatter() -> Iterator[None]:
    """Protenix's ``scatter_sum`` sizes its output with ``int(index.max())`` (a host read a CUDA graph cannot capture).

    The first call for an index (the eager warm-up passes) reads it and keeps the answer; the captured call reuses it.
    Valid because a graph is captured per feature shape, and the atom -> token index of one shape fixes the token count.
    """
    from protenix.utils import scatter_utils

    original = scatter_utils.scatter_sum
    seen: dict[tuple, int] = {}

    def scatter_sum(src, index, dim=-1, out=None, dim_size=None):
        if out is None and dim_size is None and index.numel():
            key = (index.data_ptr(), tuple(index.shape))
            if key not in seen:
                if torch.cuda.is_current_stream_capturing():
                    msg = "scatter_sum reached under capture without a warm-up call for this index"
                    raise RuntimeError(msg)
                seen[key] = int(index.max()) + 1
            dim_size = seen[key]
        return original(src, index, dim, out, dim_size)

    from protenix.model import loss as protenix_loss

    held = protenix_loss.weighted_rigid_align

    def align(x, x_target, atom_weight, stop_gradient=True):
        del stop_gradient  # always detached: the aligned label is a constant
        with torch.no_grad():
            return rigid_align(x, x_target, atom_weight).detach()

    scatter_utils.scatter_sum = scatter_sum
    protenix_loss.weighted_rigid_align = align
    try:
        yield
    finally:
        scatter_utils.scatter_sum = original
        protenix_loss.weighted_rigid_align = held


class GraphedMicroStep:
    """Forward + backward of one micro-step as a CUDA graph per (shapes, use_conditioning).

    The first sight of a shape warms up three eager passes on a side stream, then captures (one
    :class:`~foldjet.train.design.graphs.GraphCache`, one pool); every replay copies the batch into
    the captured tensors. Gradients are the graph's own tensors (accumulated by the replay: the optimizer
    zeroes them).
    """

    def __init__(self, run: Any, params: Sequence[torch.nn.Parameter]) -> None:
        self.run = run
        self.params = list(params)
        self.cache = GraphCache()
        self.statics: dict[tuple, tuple] = {}
        self.captures = 0
        self.replays = 0

    @property
    def pool(self) -> Any:
        """The graph pool of the micro-steps (the optimizer graph shares it)."""
        return self.cache.pool

    def __call__(
        self, feats: dict, label: dict, use_conditioning: bool
    ) -> dict[str, torch.Tensor]:
        feats = with_rep_index(feats)
        key = (
            tuple(
                sorted(
                    (k, tuple(v.shape))
                    for k, v in feats.items()
                    if isinstance(v, torch.Tensor)
                )
            ),
            tuple(label["coordinate"].shape),
            use_conditioning,
        )
        if key not in self.cache:
            static_f, static_l = _tree_clone(feats), _tree_clone(label)

            def warmup() -> None:
                self.run(static_f, static_l, use_conditioning)["loss"].backward()
                # the gradients are the caller's fixed buffers (accumulated into in place, zeroed by the optimizer step)
                for p in self.params:
                    p.grad.zero_()

            def body() -> dict[str, torch.Tensor]:
                out = self.run(static_f, static_l, use_conditioning)
                out["loss"].backward()
                return out

            self.cache.capture(key, body, warmup, warm=1 if self.captures else 3)
            self.statics[key] = (static_f, static_l)
            self.captures += 1
        static_f, static_l = self.statics[key]
        _tree_copy(static_f, feats)
        _tree_copy(static_l, label)
        self.replays += 1
        return self.cache.replay(key)


def _to_device(x: Any, _side: torch.cuda.Stream | None = None) -> Any:
    """``x`` copied to the GPU on the active stream."""
    if isinstance(x, torch.Tensor):
        return x.to("cuda", non_blocking=False)
    if isinstance(x, dict):
        return {k: _to_device(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return type(x)(_to_device(v) for v in x)
    return x


def _prepare_and_to_device(item: Any) -> Any:
    if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], dict):
        f, lbl = item
        if "distogram_rep_atom_mask" in f and "distogram_rep_index" not in f:
            f = with_rep_index(f)  # compute nonzero on CPU before H2D to avoid GPU sync
        return (_to_device(f), _to_device(lbl))
    return _to_device(item)


def GpuPrefetch(source: Iterable[tuple[dict, dict]]) -> Iterator[tuple[dict, dict]]:  # noqa: N802
    """Prefetch and H2D-transfer ``(features, label)`` via shared :class:`SideStreamPrefetch`."""
    from foldjet.models.design.shared import dataloader as _dl

    return iter(_dl.SideStreamPrefetch(source, _prepare_and_to_device, maxsize=4))


def train(
    cfg: TrainConfig,
    items: Sequence[tuple[dict, dict]] | Iterable[tuple[dict, dict]],
    *,
    checkpoint: Path | None = None,
) -> dict[str, Any]:
    """Train on ``items`` (a list, cycled, or an iterator of ``(features, label)``); returns the timing, the loss trace and the windows.

    No host wait inside the loop (loss tensors are kept, the learning rate is a host value, the representative-atom index
    comes with the shard): the host runs ahead of the GPU, and two synchronisations bracket the steady window, which starts
    after ``cfg.warm_steps`` updates (the graphs of the first sight of each shape are captured before it).
    """
    from foldjet.runtime.utils import seed as seeds
    from foldjet.train.design import optim as train_optim

    seeds.seed_all(cfg.seed)
    device = "cuda"
    with seeds.seed_context(seeds.derive(cfg.seed, "init")):
        model, _ = build_model(device)
    if checkpoint is not None:
        load_released(model, checkpoint)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=cfg.lr, betas=cfg.betas, fused=True)
    ema = train_optim.Ema(params, cfg.ema_decay)
    losses, noise = Losses(cfg), Noise(cfg)
    drop_rng = seeds.numpy_rng(cfg.seed, "condition-drop")

    for p in params:
        p.grad = torch.zeros_like(
            p
        )  # fixed gradient buffers: eager and graphed micro-steps accumulate into them

    def run(
        feats: dict, label: dict, use_conditioning: bool
    ) -> dict[str, torch.Tensor]:
        out = diffusion_loss(
            model, feats, label, cfg, losses, noise, use_conditioning=use_conditioning
        )
        out["loss"] = out["loss"] / cfg.batch_size
        return out

    cycled = hasattr(items, "__len__")
    stream = None if cycled else GpuPrefetch(items)
    if cycled:
        items = [(tree_to(f), tree_to(label)) for f, label in items]
    stack = contextlib.ExitStack()
    stack.enter_context(capturable_scatter())
    moved: dict[str, int] = {}
    if cfg.engine:
        moved = stack.enter_context(
            connect_training(model, backend=cfg.backend, checkpoint=cfg.checkpoint)
        )
    micro = GraphedMicroStep(run, params) if cfg.graph else None
    trace: list[dict[str, torch.Tensor]] = []
    opt_graph = None
    window: dict[str, Any] = {}
    with stack:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t_start = time.time()
        for step in range(cfg.steps):
            if step == cfg.warm_steps:
                torch.cuda.synchronize()
                window["t0"], window["step0"] = time.time(), step
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step + 1, cfg)
            out = None
            for b in range(cfg.batch_size):
                try:
                    feats, label = (
                        next(stream)
                        if stream is not None
                        else items[(step * cfg.batch_size + b) % len(items)]
                    )
                except StopIteration:
                    break
                drop = bool(drop_rng.random() < cfg.condition_drop_rate)
                if micro is not None:
                    out = micro(feats, label, not drop)
                else:
                    out = run(feats, label, not drop)
                    out["loss"].backward()
            if out is None:
                break
            if opt_graph is None:
                if cfg.graph and step >= 1:
                    # one ordinary step made Adam's state; from now on the step is the graph's
                    opt_graph = train_optim.OptimizerGraph(
                        [optimizer],
                        clip=cfg.grad_clip,
                        skip_nan=True,
                        pool=micro.pool if micro else None,
                        average={
                            id(p): s
                            for p, s in zip(ema.params, ema.shadow, strict=True)
                        },
                        average_weight=1.0 - cfg.ema_decay,
                    )
                torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
                optimizer.step()
                ema.update()
                optimizer.zero_grad(set_to_none=False)
            else:
                opt_graph()
            trace.append({k: v.detach().clone() for k, v in out.items()})
        torch.cuda.synchronize()
        t_end = time.time()
    done = len(trace)
    if "t0" in window:
        window.update(
            t1=t_end, steps=done - window["step0"], seconds=t_end - window["t0"]
        )
    return {
        "steps": done,
        "moved": moved,
        "t_start": t_start,
        "t_end": t_end,
        "command_s": t_end - t_start,
        "window": window,
        "step_s_mean": (window["seconds"] / window["steps"])
        if window.get("steps")
        else (t_end - t_start) / max(done, 1),
        "loss": [{k: float(v) for k, v in row.items()} for row in trace],
        "graph": None
        if micro is None
        else {"captures": micro.captures, "replays": micro.replays},
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
    }


def tree_to(x: Any) -> Any:
    """``x`` (tensors in nested dicts) on the GPU."""
    return _to_device(x, torch.cuda.current_stream())


def paper_config(
    *,
    steps: int | None,
    seed: int,
    engine: bool,
    graph: bool,
    overrides: Sequence[str] = (),
) -> TrainConfig:
    """The report's recipe (batch 64, diffusion batch 8, crop 640, lr 5e-4) with ``name=value`` overrides applied.

    Stage 1 (monomer distillation from AFDB / MGnify): not implemented (no such data here); this is stage 2, the PDB
    complexes with a target condition.
    """
    cfg = TrainConfig(
        steps=steps or 20, seed=seed, engine=engine, graph=graph, batch_size=64
    )
    return apply_overrides(cfg, overrides, label="PXDesign training")
