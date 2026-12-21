# ruff: noqa: T201 - progress lines of a long command
"""AlphaProtein Novo training on the engine's denoiser.

Loss, one CUDA graph per step, optimiser, EMA and checkpoints.

The released code is inference only (no loss, no optimiser, no data), so the
recipe is assembled from what the release fixes (the network, the EDM structure
process with ``sigma_data = 14.4``, the log-normal time distribution, the masked
sequence process and its ``alpha(t)``, ``preprocess_diffusion_input``) and from
standard EDM / masked-diffusion training for the rest. ASSUMED, in one place
(every one is a field of :class:`TrainConfig` or ``train_data.DataConfig``):

* structure loss: EDM-weighted squared error of the denoised coordinates over the
  free atoms, ``lambda(t) = (t^2 + sd^2) / (t sd)^2``, with the learned uncertainty
  of the network's ``coords_uncertainty`` head as the EDM log-variance ``u``:
  ``exp(-u) lambda mse + u`` (the head sees only the noise embedding, which is what
  EDM's ``u(sigma)`` is);
* sequence loss: cross-entropy of the aatype logits on the masked free residues,
  the same uncertainty form with ``seq_uncertainty``;
* motif loss: 2-class cross-entropy of ``motif_logits`` with "residue is a fixed
  motif residue" as target, weight ``w_motif = 0.1`` (the head's meaning is not
  documented upstream);
* self-conditioning: the previous prediction (stop-gradient) with probability 0.5,
  per step (two graphs, one forward more in the self-conditioned one);
* AdamW(0.9, 0.99), lr ``1e-4`` after a linear warm-up, global-norm clipping at 1,
  EMA 0.999 (with the ``(1+n)/(10+n)`` ramp);
* initialisation: LeCun-normal matrices, zero biases, output projections and heads
  small / zero (the checkpoint of the release can be the starting point instead).

The step (zero the gradients, forward, backward, clip, AdamW, EMA) is one CUDA
graph per self-conditioning case, captured through
:func:`foldjet.models.execution.capture_graph`; the host only copies the batch,
sets two scalars and replays. Attention is upstream's materialised-logit form
(torch SDPA with the mask in the bias was measured and is not faster, and its
masked-row gradients are wrong) in fp32 / TF32 by default (the pair-bias logits
stay fp32 in training); ``attn_dtype="bf16"`` is upstream's inference precision.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from foldjet_engine.modules.apnovo import (
    APNovoConfig,
    APNovoDenoiser,
    DenoiserInput,
    DenoiserOutput,
    load_flax_params,
)
from foldjet_engine.modules.apnovo.model import Dense

from foldjet.design import dataloader as dl
from foldjet.design.apnovo import train_data as data_lib
from foldjet.design.apnovo.checkpoint import read_checkpoint
from foldjet.design.apnovo.fourier import FOURIER_BIAS, FOURIER_WEIGHT
from foldjet.models.execution import capture_graph
from foldjet.utils import seed as seeding

STATS = (
    "loss",
    "coord_term",
    "seq_term",
    "motif_term",
    "mse",
    "ce",
    "seq_acc",
    "var0",
    "mse_low",
    "grad_norm",
)
LOW_NOISE = 3.0  # the "low t" of the ``mse_low`` statistic
QUIET_SCALE = 0.1  # residual outputs start at a tenth of LeCun scale
RING = 3  # pinned staging sets for the batch copy


@dataclass
class TrainConfig:
    """Everything a run depends on (``--set KEY=VALUE`` of the CLI)."""

    out: str
    data: str | None = None  # a directory of .npz structures; None: synthetic set
    synthetic: int = 32
    batch: int = 16
    length: int = 128  # the training bucket
    rows: int = 32
    steps: int = 200
    seed: int = 0
    lr: float = 1e-4
    warmup: int = 100
    betas: tuple[float, float] = (0.9, 0.99)
    weight_decay: float = 0.0
    clip: float = 1.0
    ema: float = 0.999
    w_coord: float = 1.0
    w_seq: float = 1.0
    w_motif: float = 0.1
    sigma_data: float = 14.4
    p_self_cond: float = 0.5
    attn_dtype: str = "fp32"  # "bf16": upstream's inference precision (opt-in)
    blocks: int = 32
    tf32_backward: bool = True  # backward GEMMs on TF32 tensor cores
    grads_none: bool = True  # gradients are fresh tensors of each backward (autograd takes them over), not accumulated into zeroed buffers
    graph: bool = True
    workers: int = 4
    log_every: int = 20
    save_every: int = 0
    # a checkpoint of this trainer (.pt) or the directory of generator.bin.zst
    # (the terms are accepted by the caller)
    init: str | None = None
    resume: bool = True


def model_config(cfg: TrainConfig) -> APNovoConfig:
    """Return the denoiser's configuration of a run."""
    return APNovoConfig(
        blocks=cfg.blocks,
        use_bf16=cfg.attn_dtype == "bf16",
        sigma_data=cfg.sigma_data,
        fourier_weight=FOURIER_WEIGHT,
        fourier_bias=FOURIER_BIAS,
    )


def build_model(
    cfg: TrainConfig, *, device: str | torch.device = "cuda"
) -> APNovoDenoiser:
    """Build a freshly initialised denoiser (generic torch ops) in train mode."""
    model = APNovoDenoiser(model_config(cfg), backend="pytorch")
    initialise(model, cfg.seed)
    return model.to(device).train()


def initialise(model: APNovoDenoiser, seed: int) -> None:
    """LeCun-normal matrices, zero biases, quiet residual outputs, zero heads."""
    g = torch.Generator().manual_seed(seeding.derive(seed, "apnovo-init"))
    quiet = ("output_projection", "transition2")
    zero = ("f_theta", "skip", "aatype_head", "motif_head", "coords_unc", "seq_unc")
    with torch.no_grad():
        for name, module in model.named_modules():
            if not isinstance(module, Dense):
                continue
            fan_in = module.weights.shape[0]
            w = torch.randn(module.weights.shape, generator=g) / math.sqrt(fan_in)
            leaf = name.rsplit(".", 1)[-1]
            if leaf in zero:
                w.zero_()
            elif leaf in quiet:
                w *= QUIET_SCALE
            module.weights.copy_(w)
            if module.bias is not None:
                module.bias.zero_()


# ------------------------------------------------------------------------- loss
def make_input(b: dict[str, torch.Tensor], self_cond: torch.Tensor) -> DenoiserInput:
    """Denoiser input of a batch: ``x_t = x_0 + t eps`` (EDM), the masked aatype."""
    sigma = b["sigma"]
    xt = (b["x0"] + sigma.view(-1, 1, 1, 1) * b["eps"]) * b["atom_mask"][..., None]
    bsz, length = b["aatype_in"].shape
    return DenoiserInput(
        atom_positions=xt,
        atom_mask=b["atom_mask"],
        aatype=b["aatype_in"],
        residue_index=b["residue_index"],
        chain_index=b["chain_index"],
        sequence_mask=b["sequence_mask"],
        fixed_atom_mask=b["fixed_atom_mask"],
        fixed_seq_mask=b["fixed_seq_mask"],
        crop_cond_aatype=b["crop_cond_aatype"],
        crop_cond_positions=b["crop_cond_positions"],
        self_cond_positions=self_cond,
        ligand_charge=torch.zeros_like(b["sequence_mask"]),
        ligand_hybridization=torch.full(
            (bsz, length), -1, dtype=torch.long, device=xt.device
        ),
        t_struct=sigma,
        t_seq=sigma,
        unindexed_positions=b["unindexed_positions"],
        unindexed_atom_mask=b["unindexed_atom_mask"],
        unindexed_aatype=b["unindexed_aatype"],
        unindexed_aatype_mask=b["unindexed_aatype_mask"],
        unindexed_res_id=b["unindexed_res_id"],
        unindexed_chain=b["unindexed_chain"],
    )


def loss_terms(
    out: DenoiserOutput, b: dict[str, torch.Tensor], cfg: TrainConfig
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(loss, stats)`` of a denoiser output (assumed terms: module docstring)."""
    sigma, sd = b["sigma"], cfg.sigma_data
    free = b["atom_mask"] * (1.0 - b["fixed_atom_mask"])
    n_free = 3.0 * free.sum((1, 2)).clamp_min(1.0)
    mse = (((out.coords - b["x0"]) ** 2).sum(-1) * free).sum((1, 2)) / n_free
    lam = (sigma**2 + sd**2) / (sigma * sd) ** 2
    u_c = out.coords_uncertainty[:, 0]
    coord = (torch.exp(-u_c) * lam * mse + u_c).mean()

    target = b["masked"] * b["sequence_mask"]
    logp = torch.log_softmax(out.aatype_logits.float(), dim=-1)
    ce_pos = -logp.gather(-1, b["aatype0"][..., None])[..., 0]
    count = target.sum(1)
    ce = (ce_pos * target).sum(1) / count.clamp_min(1.0)
    has = (count > 0).to(ce.dtype)
    u_s = out.seq_uncertainty[:, 0]
    seq = ((torch.exp(-u_s) * ce + u_s) * has).sum() / has.sum().clamp_min(1.0)

    m_logp = torch.log_softmax(out.motif_logits.float(), dim=-1)
    m_ce = -m_logp.gather(-1, b["fixed_seq_mask"].long()[..., None])[..., 0]
    seq_mask = b["sequence_mask"]
    motif = ((m_ce * seq_mask).sum(1) / seq_mask.sum(1).clamp_min(1.0)).mean()

    loss = cfg.w_coord * coord + cfg.w_seq * seq + cfg.w_motif * motif
    hit = (out.aatype_logits.argmax(-1) == b["aatype0"]).to(ce.dtype)
    correct = (hit * target).sum() / target.sum().clamp_min(1.0)
    # the error of predicting the origin, and the error where the input still
    # carries the structure (low t)
    var0 = ((b["x0"] ** 2).sum(-1) * free).sum((1, 2)) / n_free
    low = (sigma < LOW_NOISE).to(mse.dtype)
    mse_low = (mse * low).sum() / low.sum().clamp_min(1.0)
    stats = torch.stack(
        [
            loss.detach(),
            coord.detach(),
            seq.detach(),
            motif.detach(),
            mse.mean().detach(),
            (ce * has).sum().detach() / has.sum().clamp_min(1.0),
            correct.detach(),
            var0.mean().detach(),
            mse_low.detach(),
            torch.zeros_like(loss.detach()),  # the gradient norm, filled by the step
        ]
    )
    return loss, stats


def forward_loss(
    model: APNovoDenoiser,
    b: dict[str, torch.Tensor],
    cfg: TrainConfig,
    *,
    self_cond: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward of one batch; ``self_cond``: a first pass feeds the second.

    The first pass runs without gradient: its prediction is the self-conditioning
    input of the pass that is trained.
    """
    zeros = torch.zeros_like(b["x0"])
    sc = zeros
    if self_cond:
        with torch.no_grad():
            first = model(make_input(b, zeros))
            sc = first.coords * b["atom_mask"][..., None]
    return loss_terms(model(make_input(b, sc)), b, cfg)


def learning_rate(step: int, cfg: TrainConfig) -> float:
    """Linear warm-up to ``lr``, then constant."""
    return cfg.lr * min(1.0, step / max(1, cfg.warmup))


def ema_weight(step: int, decay: float) -> float:
    """Weight of the new parameters in the EMA update (the ramp, then ``1 - decay``)."""
    return 1.0 - min(decay, (1.0 + step) / (10.0 + step))


# ---------------------------------------------------------------------- stepper
class Stepper:
    """One CUDA graph per self-conditioning case: the whole optimiser step."""

    def __init__(self, model: APNovoDenoiser, cfg: TrainConfig) -> None:
        self.model, self.cfg = model, cfg
        # the global default the forward contexts restore, and what the backward
        # GEMMs of autograd run under
        torch.backends.cuda.matmul.allow_tf32 = cfg.tf32_backward
        self.params = [p for p in model.parameters() if p.requires_grad]
        for p in self.params:
            p.grad = torch.zeros_like(p)
        self.grads = [p.grad for p in self.params]
        dev = self.params[0].device
        self.lr = torch.zeros((), device=dev)
        self.opt = torch.optim.AdamW(
            self.params,
            lr=self.lr,
            betas=cfg.betas,
            weight_decay=cfg.weight_decay,
            fused=True,
            capturable=True,
        )
        self.ema = [p.detach().clone() for p in self.params]
        self.ema_w = torch.zeros((), device=dev)
        self.window = torch.zeros(len(STATS), device=dev)
        self.buffers: dict[str, torch.Tensor] | None = None
        self.graphs: dict[bool, tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}
        self.pool = torch.cuda.graph_pool_handle() if cfg.graph else None
        self.step = 0
        self.ring: list[tuple[dict[str, torch.Tensor], torch.cuda.Event]] = []
        self.capture_seconds = 0.0

    def _init_optimizer(self) -> None:
        """Create the AdamW state (one step with lr 0 and zero gradients)."""
        self.opt.step()
        for state in self.opt.state.values():
            state["step"].zero_()
        self._drop_grads()

    def _drop_grads(self) -> None:
        """Start the next backward from fresh gradients (``grads_none``: autograd takes the new gradient tensors over, no accumulate kernel per
        parameter and no zeroing) or from zeroed buffers."""
        if self.cfg.grads_none:
            for p in self.params:
                p.grad = None
        else:
            torch._foreach_zero_(self.grads)

    def _update(self, stats: torch.Tensor) -> torch.Tensor:
        norm = torch.nn.utils.clip_grad_norm_(self.params, self.cfg.clip, foreach=True)
        self.opt.step()
        diff = torch._foreach_sub(  # noqa: SLF001
            [p.detach() for p in self.params], self.ema
        )
        torch._foreach_mul_(diff, self.ema_w)
        torch._foreach_add_(self.ema, diff)
        return torch.cat([stats[:-1], norm.detach().float().view(1)])

    def _body(self, *, sc: bool) -> torch.Tensor:
        self._drop_grads()
        loss, stats = forward_loss(self.model, self.buffers, self.cfg, self_cond=sc)
        loss.backward()
        return self._update(stats)

    def _capture(self, batch: dict[str, torch.Tensor], *, sc: bool) -> None:
        torch.cuda.synchronize()
        began = time.time()
        if self.buffers is None:
            self.buffers = {k: v.cuda() for k, v in batch.items() if k != "self_cond"}
            self._init_optimizer()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            # cuBLAS handles and lazy kernels; the optimiser is not part of the
            # warm-up: nothing trains
            for _ in range(2):
                loss, _ = forward_loss(self.model, self.buffers, self.cfg, self_cond=sc)
                loss.backward()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        with capture_graph(pool=self.pool, release_cache=False) as graph:
            out = self._body(sc=sc)
        torch.cuda.synchronize()
        self.graphs[sc] = (graph, out)
        self.capture_seconds += time.time() - began
        self._drop_grads()

    def precapture(self, batch: dict[str, torch.Tensor]) -> None:
        """Capture both graphs and make the pinned staging sets."""
        for sc in (False, True):
            self._capture(batch, sc=sc)
            print(f"graph self_cond={int(sc)}: captured", flush=True)
        for state in self.opt.state.values():
            state["step"].zero_()  # the capture did not train, but be exact
        torch.cuda.empty_cache()
        # pinned memory is allocated after the captures (cudaHostAlloc fails a
        # capture), so the batch copy is asynchronous for the host
        for _ in range(RING):
            host = {
                k: torch.empty_like(v).pin_memory()
                for k, v in batch.items()
                if k != "self_cond"
            }
            event = torch.cuda.Event()
            event.record()
            self.ring.append((host, event))

    def __call__(self, batch: dict[str, torch.Tensor]) -> None:
        """One optimiser step on ``batch``."""
        cfg = self.cfg
        sc = bool(batch["self_cond"])
        self.step += 1
        if not cfg.graph:
            self._eager(batch, sc=sc)
            return
        if self.buffers is None:
            self.precapture(batch)
        host, event = self.ring[self.step % len(self.ring)]
        event.synchronize()
        for name, value in host.items():
            value.copy_(batch[name])
            self.buffers[name].copy_(value, non_blocking=True)
        event.record()
        self.lr.fill_(learning_rate(self.step, cfg))
        self.ema_w.fill_(ema_weight(self.step, cfg.ema))
        graph, out = self.graphs[sc]
        graph.replay()
        self.window.add_(out)

    def _eager(self, batch: dict[str, torch.Tensor], *, sc: bool) -> None:
        if self.buffers is None:
            self.buffers = {k: v.cuda() for k, v in batch.items() if k != "self_cond"}
            self._init_optimizer()
        for name in self.buffers:
            self.buffers[name].copy_(batch[name])
        self.lr.fill_(learning_rate(self.step, self.cfg))
        self.ema_w.fill_(ema_weight(self.step, self.cfg.ema))
        self.window.add_(self._body(sc=sc))

    def ema_state(self) -> dict[str, torch.Tensor]:
        """Return the EMA parameters by name."""
        names = [n for n, p in self.model.named_parameters() if p.requires_grad]
        return dict(zip(names, self.ema, strict=True))


# -------------------------------------------------------------------------- run
def load_init(model: APNovoDenoiser, init: str) -> None:
    """Start from a checkpoint of this trainer or the release's own weights."""
    path = Path(init)
    if path.suffix == ".pt":
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
    else:
        load_flax_params(model, read_checkpoint(path))


def save(stepper: Stepper, step: int, path: Path) -> None:
    """Write model, EMA, step and configuration."""
    state = {
        "model": stepper.model.state_dict(),
        "ema": stepper.ema_state(),
        "step": step,
        "config": asdict(stepper.cfg),
    }
    torch.save(state, path)


def make_loader(cfg: TrainConfig, start: int) -> torch.utils.data.DataLoader:
    """Build the batch stream of a run, from batch number ``start``."""
    dcfg = data_lib.DataConfig(
        length=cfg.length, rows=cfg.rows, p_self_cond=cfg.p_self_cond
    )
    if cfg.data:
        source = data_lib.ShardSource(cfg.data)
    else:
        source = data_lib.SyntheticSource(cfg.synthetic, cfg.length, cfg.seed)
    stream = data_lib.Batches(source, dcfg, cfg.batch, cfg.seed, start=start)
    loader = torch.utils.data.DataLoader(
        stream,
        batch_size=None,
        num_workers=cfg.workers,
        pin_memory=False,
        prefetch_factor=4 if cfg.workers else None,
    )
    dl.configure_loader(loader, fork=True, unpinned=True)
    return loader


def log_row(
    stepper: Stepper, step: int, count: int, elapsed: float, wait: float
) -> dict:
    """Return the window's mean statistics (the one host sync of the window)."""
    values = stepper.window.tolist()
    row = {
        "step": step,
        **{n: v / count for n, v in zip(STATS, values, strict=True)},
    }
    if not math.isfinite(row["loss"]):
        message = f"step {step}: the loss is {row['loss']}"
        raise FloatingPointError(message)
    return row | {
        "lr": learning_rate(step, stepper.cfg),
        "ms_per_step": 1000 * elapsed / count,
        "data_wait_fraction": wait / elapsed,
    }


def format_row(row: dict) -> str:
    """One progress line."""
    return " ".join(
        f"{k}={v:.5g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()
    )


def train(cfg: TrainConfig) -> dict:
    """Train for ``cfg.steps`` steps; logs to ``out/log.jsonl``, ``out/last.pt``."""
    started = time.time()
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    seeding.seed_all(seeding.derive(cfg.seed, "process"))
    model = build_model(cfg)
    if cfg.init:
        load_init(model, cfg.init)
    millions = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"apnovo train: {millions:.1f} M parameters, backend {model.backend_name}, "
        f"attention materialised {cfg.attn_dtype}, batch {cfg.batch} x "
        f"{cfg.length}, motif rows {cfg.rows}, init {cfg.init or 'random'}",
        flush=True,
    )
    stepper = Stepper(model, cfg)
    step0 = 0
    last = out / "last.pt"
    if cfg.resume and last.is_file():
        state = torch.load(last, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        step0 = state["step"]
        print(f"resumed at step {step0} (the optimiser moments restart)", flush=True)
    stepper.step = step0

    loader = make_loader(cfg, step0)
    history: list[dict] = []
    log = (out / "log.jsonl").open("a")
    mark, in_window, wait = time.time(), 0, 0.0
    with dl.file_system_sharing():
        iterator = iter(loader)
        pending = next(iterator)
        if cfg.graph:
            stepper.precapture(pending)
            mark = time.time()
        for step in range(step0 + 1, cfg.steps + 1):
            before = time.time()
            batch = pending if pending is not None else next(iterator)
            pending = None
            wait += time.time() - before
            stepper(batch)
            in_window += 1
            if step % cfg.log_every == 0 or step == cfg.steps:
                row = log_row(stepper, step, in_window, time.time() - mark, wait)
                history.append(row)
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(format_row(row), flush=True)
                stepper.window.zero_()
                mark, in_window, wait = time.time(), 0, 0.0
            if cfg.save_every and step % cfg.save_every == 0:
                save(stepper, step, last)
    torch.cuda.synchronize()
    save(stepper, cfg.steps, last)
    return {
        "history": history,
        "seconds": time.time() - started,
        "capture_seconds": stepper.capture_seconds,
    }
