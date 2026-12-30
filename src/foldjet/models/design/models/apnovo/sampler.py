"""AlphaProtein Novo's joint structure + sequence sampler on the torch denoiser, batched over designs and replayed as one CUDA graph per step.

What upstream does (``alphaprotein_novo.model.sampling``), step ``t`` of ``num_timesteps`` (1000), unchanged here:

* **structure** -- stochastic EDM: ``gamma = min(s_churn / T, gamma_max) * (sigma > s_t_min) * (sigma < s_t_max)``, the coordinates are re-noised to
  ``sigma (1 + gamma)``, the motif atoms are reset to the crop-conditioning target plus noise of that level, the denoiser predicts ``x0`` and an Euler
  step of size ``step_scale * (t_next - t_new)`` follows;
* **sequence** -- masked discrete diffusion: a still-masked free residue is unmasked with probability ``(alpha_s - alpha_t) / (1 - alpha_t)`` to a token
  drawn from ``softmax(logits[:20] / temperature)``, else it stays masked; the draw is ``argmax(log p + Gumbel)``;
* the self-conditioning input of the next step is the denoised coordinates (the aatype one is zero).

Differences, all deliberate: the random numbers are not JAX's threefry stream. Design ``i`` of a run draws its noise from generators seeded by
``derive(seed, "sample", i, stream)`` (:mod:`foldjet.runtime.utils.seed`), so it is a function of ``(seed, i)`` and not of the batch it ran in; the
step's noise is handed to the captured graph as tensors (a replay reads its row ``t``), as the ESM-IF1 sampler does. Padding residues are
inert (see :mod:`foldjet_engine.modules.apnovo`), so designs are padded to the tight extent (a multiple of 8 rows; the 64-row design bucket with design.tight_extent=0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from foldjet_engine.modules.apnovo import APNovoDenoiser, DenoiserInput

from foldjet.models.design.generation.sampler_base import sample_streams

MASK_TOKEN = 64
NUM_DESIGNABLE = 20


@dataclass(frozen=True)
class SamplingConfig:
    num_timesteps: int = 1000
    # structure (``StochasticSamplingAlgorithmConfig``)
    s_churn: float = 65.0
    s_t_min: float = 0.1
    s_t_max: float = float("inf")
    gamma_max: float = 0.41421356237309515
    step_scale: float = 4.0
    # timesteps (``log_normal``, shared by structure and sequence)
    tmin: float = 0.01
    tmax: float = 100.0
    lognormal_mean: float = 1.7
    lognormal_std: float = 2.0
    # sequence (``masked`` process + ``MaskedSamplingAlgorithmConfig``)
    temperature: float = 0.2
    start_t: float = 0.93
    tau: float = 0.3
    start: float = -4.0
    end: float = 3.0
    #: partial diffusion: start from step ``num_timesteps - n`` of the input structure (None: from pure noise)
    num_partial_diffusion_steps: int | None = None


def lognormal_timesteps(
    cfg: SamplingConfig, device: torch.device | str = "cpu"
) -> torch.Tensor:
    """``compute_lognormal_timesteps``: ``cfg.num_timesteps`` values from ``tmax`` down to ``tmin`` (float32)."""
    s2 = math.sqrt(2.0)
    tau_min = 0.5 + 0.5 * math.erf(
        (math.log(cfg.tmin) - cfg.lognormal_mean) / cfg.lognormal_std / s2
    )
    tau_max = 0.5 + 0.5 * math.erf(
        (math.log(cfg.tmax) - cfg.lognormal_mean) / cfg.lognormal_std / s2
    )
    grid = torch.linspace(tau_max, tau_min, cfg.num_timesteps, dtype=torch.float64)
    t = torch.exp(torch.special.ndtri(grid) * cfg.lognormal_std + cfg.lognormal_mean)
    return t.float().to(device)


def sequence_alpha(t: torch.Tensor, cfg: SamplingConfig) -> torch.Tensor:
    """``masked_sequence_alpha``: the unmask probability ``alpha(t)`` (float32 maths, as upstream)."""
    t = t.float()
    norm = 0.5 + 0.5 * torch.erf(
        (torch.log(t) - cfg.lognormal_mean) / cfg.lognormal_std / math.sqrt(2.0)
    )
    scaled = (norm / cfg.start_t).clamp(0.0, 1.0)
    v_start = torch.sigmoid(torch.tensor(cfg.start / cfg.tau))
    v_end = torch.sigmoid(torch.tensor(cfg.end / cfg.tau))
    x = scaled * (cfg.end - cfg.start) + cfg.start
    return (v_end - torch.sigmoid(x / cfg.tau)) / (v_end - v_start)


@dataclass
class Static:
    """The per-design inputs that do not change during a trajectory (``[B, ...]``; masks 0/1)."""

    atom_mask: torch.Tensor  # [B, L, A] the super-all-atom mask
    sequence_mask: torch.Tensor
    chain_index: torch.Tensor
    residue_index: torch.Tensor
    fixed_atom_mask: torch.Tensor
    fixed_seq_mask: torch.Tensor
    crop_cond_positions: torch.Tensor
    crop_cond_aatype: torch.Tensor
    ligand_charge: torch.Tensor
    ligand_hybridization: torch.Tensor
    unindexed_positions: torch.Tensor
    unindexed_atom_mask: torch.Tensor
    unindexed_aatype: torch.Tensor
    unindexed_aatype_mask: torch.Tensor
    unindexed_res_id: torch.Tensor
    unindexed_chain: torch.Tensor


@dataclass
class Tables:
    """Everything the schedule gives per step, on the card: indexed by the step's device scalar inside the graph."""

    struct_t: torch.Tensor  # [T]
    seq_t: torch.Tensor  # [T]
    gamma_sigma: torch.Tensor  # [T] sigma * (1 + gamma)
    sigma_diff: torch.Tensor  # [T]
    dt: torch.Tensor  # [T] t_next - sigma_new (t_next clamped to the last step, as JAX's out-of-range index does)
    log_unmask: torch.Tensor  # [T]
    log_mask: torch.Tensor  # [T]
    cfg: SamplingConfig = field(repr=False, default_factory=SamplingConfig)


def make_tables(cfg: SamplingConfig, device: torch.device | str) -> Tables:
    ts = lognormal_timesteps(cfg, "cpu")
    n = cfg.num_timesteps
    gamma = (
        min(cfg.s_churn / n, cfg.gamma_max)
        * ((ts > cfg.s_t_min) & (ts < cfg.s_t_max)).float()
    )
    sigma_new = ts * (1 + gamma)
    nxt = ts[torch.clamp(torch.arange(n) + 1, max=n - 1)]
    alpha_t = sequence_alpha(ts, cfg)
    alpha_s = torch.where(
        torch.arange(n) + 1 < n, sequence_alpha(nxt, cfg), torch.ones(n)
    )
    zero = alpha_t == 0.0
    log_unmask = torch.where(
        zero,
        torch.full_like(alpha_t, -math.inf),
        torch.log(alpha_s - alpha_t) - torch.log1p(-alpha_t),
    )
    return Tables(
        struct_t=ts.to(device),
        seq_t=ts.to(device),
        gamma_sigma=sigma_new.to(device),
        sigma_diff=torch.sqrt(sigma_new**2 - ts**2).to(device),
        dt=(nxt - sigma_new).to(device),
        log_unmask=log_unmask.to(device),
        log_mask=torch.log1p(-torch.exp(log_unmask)).to(device),
        cfg=cfg,
    )


@dataclass
class State:
    xt: torch.Tensor  # [B, L, A, 3]
    aatype: torch.Tensor  # [B, L] long
    self_cond: torch.Tensor  # [B, L, A, 3]


def _model_input(
    s: Static, state: State, t_struct: torch.Tensor, t_seq: torch.Tensor
) -> DenoiserInput:
    b = state.xt.shape[0]
    return DenoiserInput(
        atom_positions=state.xt,
        atom_mask=s.atom_mask,
        aatype=state.aatype,
        residue_index=s.residue_index,
        chain_index=s.chain_index,
        sequence_mask=s.sequence_mask,
        fixed_atom_mask=s.fixed_atom_mask,
        fixed_seq_mask=s.fixed_seq_mask,
        crop_cond_aatype=s.crop_cond_aatype,
        crop_cond_positions=s.crop_cond_positions,
        self_cond_positions=state.self_cond,
        ligand_charge=s.ligand_charge,
        ligand_hybridization=s.ligand_hybridization,
        t_struct=t_struct.expand(b),
        t_seq=t_seq.expand(b),
        unindexed_positions=s.unindexed_positions,
        unindexed_atom_mask=s.unindexed_atom_mask,
        unindexed_aatype=s.unindexed_aatype,
        unindexed_aatype_mask=s.unindexed_aatype_mask,
        unindexed_res_id=s.unindexed_res_id,
        unindexed_chain=s.unindexed_chain,
    )


def _at(table: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """``table[t]`` for a 0-d device index without the host read ``table[t]`` does (graph-capturable)."""
    return table.index_select(0, t.view(1)).squeeze(0)


def step(
    model: APNovoDenoiser,
    s: Static,
    tab: Tables,
    state: State,
    t: torch.Tensor,
    noise_x: torch.Tensor,
    noise_c: torch.Tensor,
    gumbel: torch.Tensor,
) -> State:
    """One synchronised structure + sequence step. ``t`` is a 0-d long tensor, the noises are this step's rows (``[B, L, A, 3]`` x2, ``[B, L, 21]``)."""
    cfg = tab.cfg
    sigma_new = _at(tab.gamma_sigma, t)
    xt = state.xt + _at(tab.sigma_diff, t) * noise_x
    target = s.crop_cond_positions + sigma_new * noise_c
    xt = torch.where(s.fixed_atom_mask[..., None] > 0, target, xt)
    out = model(
        _model_input(
            s, State(xt, state.aatype, state.self_cond), sigma_new, _at(tab.seq_t, t)
        )
    )
    delta = (xt - out.coords) / torch.clamp(sigma_new, min=1e-6)
    xt = xt + cfg.step_scale * delta * _at(tab.dt, t)

    logits = out.aatype_logits[..., :NUM_DESIGNABLE] / cfg.temperature
    log_probs_vocab = _at(tab.log_unmask, t) + torch.log_softmax(logits, dim=-1)
    log_probs = torch.cat(
        [log_probs_vocab, _at(tab.log_mask, t).expand(*log_probs_vocab.shape[:-1], 1)],
        dim=-1,
    )
    sampled = torch.argmax(log_probs + gumbel, dim=-1)
    sampled = torch.where(
        sampled == NUM_DESIGNABLE, torch.full_like(sampled, MASK_TOKEN), sampled
    )
    free = s.sequence_mask * (1.0 - s.fixed_seq_mask)
    is_mask = (state.aatype == MASK_TOKEN) & (free > 0)
    aatype = torch.where(is_mask, sampled, state.aatype) * s.sequence_mask.long()
    aatype = torch.where(s.fixed_seq_mask > 0, s.crop_cond_aatype, aatype)
    return State(xt, aatype, out.coords * s.atom_mask[..., None])


def final_denoise(
    model: APNovoDenoiser, s: Static, tab: Tables, state: State
) -> tuple[torch.Tensor, torch.Tensor]:
    """The last ``apply_fn(dinput)`` after the loop (at the last step's ``t``), with the motif atoms put back: ``(coords, aatype logits)``."""
    n = tab.struct_t.shape[0]
    out = model(_model_input(s, state, tab.struct_t[n - 1], tab.seq_t[n - 1]))
    coords = torch.where(
        s.fixed_atom_mask[..., None] > 0, s.crop_cond_positions, out.coords
    )
    return coords, out.aatype_logits


def noise_bytes(batch: int, steps: int, length: int, atoms: int) -> int:
    """Bytes of the per-step noise of one batch (:func:`draw_noise`'s ``x``, ``c`` and gumbel tensors, float32)."""
    return 4 * batch * steps * length * (2 * atoms * 3 + NUM_DESIGNABLE + 1)


def draw_noise(
    seed: int,
    indices: list[int],
    t0: int,
    cfg: SamplingConfig,
    length: int,
    atoms: int,
    device: torch.device,
    out: tuple[torch.Tensor, ...] | None = None,
) -> tuple[torch.Tensor, ...]:
    """Per-design noise of the whole trajectory: ``(init [B,L,A,3], x [B,T,L,A,3], c [B,T,L,A,3], gumbel [B,T,L,21])`` -- row ``i`` a function of ``(seed, indices[i])``.

    ``out`` ``(x, c, gumbel)``: tensors of those shapes the draws are written into, one design at a time (the values are the same; the batch's noise then exists
    once, not as per-design lists plus their stack), and returned with ``init``.
    """
    n = cfg.num_timesteps - t0
    init, nx, nc, gu = [], [], [], []
    for i, g in enumerate(sample_streams(seed, indices, device, "apnovo")):
        init.append(torch.randn(length, atoms, 3, generator=g, device=device))
        x = torch.randn(n, length, atoms, 3, generator=g, device=device)
        c = torch.randn(n, length, atoms, 3, generator=g, device=device)
        u = torch.rand(
            n,
            length,
            NUM_DESIGNABLE + 1,
            generator=g,
            device=device,
            dtype=torch.float64,
        )
        gumbel = (-torch.log(-torch.log(u.clamp(1e-300, 1 - 1e-16)))).float()
        if out is None:
            nx.append(x), nc.append(c), gu.append(gumbel)
        else:
            out[0][i].copy_(x), out[1][i].copy_(c), out[2][i].copy_(gumbel)
    if out is not None:
        return (torch.stack(init), *out)
    return torch.stack(init), torch.stack(nx), torch.stack(nc), torch.stack(gu)
