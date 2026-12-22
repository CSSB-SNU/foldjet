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

import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from foldjet_engine.modules.apnovo import (
    APNovoConfig,
    APNovoDenoiser,
    DenoiserInput,
    DenoiserOutput,
    load_flax_params,
)
from foldjet_engine.modules.apnovo.model import Dense, training_forward

from foldjet.design.apnovo import train_data as data_lib
from foldjet.design.apnovo.checkpoint import read_checkpoint
from foldjet.design.apnovo.fourier import FOURIER_BIAS, FOURIER_WEIGHT
from foldjet.design.training import checkpoint, logs, loop
from foldjet.design.training.graphs import GraphCache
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
    fresh_grads: bool = True  # gradients are autograd's own tensors, not accumulated
    fused_tail: bool = True  # clip + AdamW + EMA in one engine kernel pass
    # the self-conditioning pass without gradient runs the training kernels too
    fused_first_pass: bool = True
    # a log row is written one window late, so closing a window does not drain the
    # device queue
    async_log: bool = True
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
    g = seeding.make_generator(seeding.derive(seed, "apnovo-init"))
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
        with torch.no_grad(), training_forward(cfg.fused_first_pass):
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
        self.graphs = GraphCache(enabled=cfg.graph)
        self.step = 0
        self.ring: list[tuple[dict[str, torch.Tensor], torch.cuda.Event]] = []

    def _init_optimizer(self) -> None:
        """Create the AdamW state (one step with lr 0 and zero gradients)."""
        self.opt.step()
        for state in self.opt.state.values():
            state["step"].zero_()

    def _fused_tail(self) -> torch.Tensor | None:
        """Clip + AdamW + EMA in one pass, or None where it does not apply.

        This is the engine ``train_ops.optimizer_tail``.
        """
        from foldjet_engine.kernels.apnovo_step import train_ops  # noqa: PLC0415

        grads = [p.grad for p in self.params]
        if (
            not self.cfg.fused_tail
            or any(g is None or not g.is_contiguous() for g in grads)
            or not train_ops.usable(*self.params, *grads, *self.ema)
        ):
            return None
        states = [self.opt.state[p] for p in self.params]
        steps = [s["step"] for s in states]
        torch._foreach_add_(steps, 1.0)
        return train_ops.optimizer_tail(
            self.params,
            grads,
            [s["exp_avg"] for s in states],
            [s["exp_avg_sq"] for s in states],
            self.ema,
            steps[0],
            self.lr,
            self.ema_w,
            clip=self.cfg.clip,
            betas=self.cfg.betas,
            eps=1e-8,
            weight_decay=self.cfg.weight_decay,
        )

    def _update(self, stats: torch.Tensor) -> torch.Tensor:
        norm = self._fused_tail()
        if norm is not None:
            return torch.cat([stats[:-1], norm.detach().float().view(1)])
        norm = torch.nn.utils.clip_grad_norm_(self.params, self.cfg.clip, foreach=True)
        self.opt.step()
        diff = torch._foreach_sub(  # noqa: SLF001
            [p.detach() for p in self.params], self.ema
        )
        torch._foreach_mul_(diff, self.ema_w)
        torch._foreach_add_(self.ema, diff)
        return torch.cat([stats[:-1], norm.detach().float().view(1)])

    def _body(self, *, sc: bool) -> torch.Tensor:
        if self.cfg.fresh_grads:
            # autograd hands its own gradient tensors over (no zero fill, no
            # accumulate-into-zero add per parameter)
            for p in self.params:
                p.grad = None
        else:
            torch._foreach_zero_(self.grads)
        loss, stats = forward_loss(self.model, self.buffers, self.cfg, self_cond=sc)
        loss.backward()
        return self._update(stats)

    def _capture(self, batch: dict[str, torch.Tensor], *, sc: bool) -> None:
        def prepare() -> None:
            if self.buffers is None:
                self.buffers = {
                    k: v.cuda() for k, v in batch.items() if k != "self_cond"
                }
                self._init_optimizer()

        def warmup() -> None:
            # cuBLAS handles and lazy kernels; the optimiser is not part of the
            # warm-up: nothing trains
            loss, _ = forward_loss(self.model, self.buffers, self.cfg, self_cond=sc)
            loss.backward()

        self.graphs.capture(
            sc,
            lambda: self._body(sc=sc),
            warmup,
            warm=2,
            release_cache=False,
            prepare=prepare,
        )
        torch._foreach_zero_(self.grads)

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
        self.window.add_(self.graphs.replay(sc))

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
    checkpoint.save(path, stepper.model, step, stepper.cfg, ema=stepper.ema_state())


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
    return loop.make_loader(stream, workers=cfg.workers, prefetch=4)


class ApnovoTrainer(loop.Trainer):
    """The AP-novo run: the shared loop with this model's hooks."""

    def __init__(self, cfg: TrainConfig) -> None:
        self.config = self.cfg = cfg
        self.out = Path(cfg.out)
        self.workers = cfg.workers
        self.prepare_run()
        loop.seed_process(cfg.seed)
        self.model = build_model(cfg)
        if cfg.init:
            load_init(self.model, cfg.init)
        millions = sum(p.numel() for p in self.model.parameters()) / 1e6
        loop.announce(
            "apnovo",
            {"APNovoDenoiser": self.model.backend_name},
            detail=f"training, {millions:.1f} M parameters, "
            f"attention {cfg.attn_dtype}, batch {cfg.batch} x {cfg.length}, "
            f"motif rows {cfg.rows}, init {cfg.init or 'random'}",
        )
        self.stepper = Stepper(self.model, cfg)
        self.graphs = self.stepper.graphs
        # the window closed last, its row not yet written (async_log)
        self._owed: tuple | None = None

    def build_loader(self, step0: int) -> torch.utils.data.DataLoader:
        """Return the batch stream from batch ``step0``."""
        return make_loader(self.cfg, step0)

    def precapture(self, first: dict | None) -> None:
        """Capture the graphs before the first step."""
        if self.cfg.graph:
            self.stepper.precapture(first)

    def continues(self, step: int) -> bool:
        """Return whether another step runs."""
        return step < self.cfg.steps

    def step(self, batch: dict, step: int) -> None:  # noqa: ARG002
        """Run one optimiser step."""
        self.stepper(batch)

    def log_due(self, step: int) -> bool:
        """Return whether a row is logged after ``step``."""
        return step % self.cfg.log_every == 0 or step == self.cfg.steps

    def row(self, step: int, steps: int, timing: dict[str, float]) -> dict | None:
        """Close the window without draining the device queue.

        The window sums are copied to pinned memory behind the queued steps, and the
        row of the PREVIOUS window (whose copy is long done) is returned; the last one
        comes from :meth:`flush`. ``cfg.async_log`` False: the row now (a host sync).
        """
        if not self.cfg.async_log:
            return self._close(step, steps, timing, self.stepper.window.tolist())
        pinned = torch.empty(len(STATS), pin_memory=True)
        pinned.copy_(self.stepper.window, non_blocking=True)
        done = torch.cuda.Event()
        done.record()
        self.stepper.window.zero_()
        previous, self._owed = self._owed, (step, steps, timing, pinned, done)
        return (
            None
            if previous is None
            else self._close(*previous[:3], self._values(previous))
        )

    @staticmethod
    def _values(owed: tuple) -> list[float]:
        owed[4].synchronize()
        return owed[3].tolist()

    def _close(
        self, step: int, steps: int, timing: dict[str, float], values: list[float]
    ) -> dict:
        row = {
            "step": step,
            **{n: v / steps for n, v in zip(STATS, values, strict=True)},
        }
        logs.require_finite(step, row["loss"])
        if not self.cfg.async_log:
            self.stepper.window.zero_()
        return row | {"lr": learning_rate(step, self.cfg)} | timing

    def flush(self) -> list[dict]:
        """Return the row still owed after the last step."""
        owed, self._owed = self._owed, None
        return [] if owed is None else [self._close(*owed[:3], self._values(owed))]

    def after_step(self, step: int) -> float:
        """Do the periodic work; return the seconds the window skips."""
        if self.cfg.save_every and step % self.cfg.save_every == 0:
            self.save(self.out / "last.pt", step)
        return 0.0

    def save(self, path: Path, step: int) -> None:
        """Write the checkpoint ``path``."""
        save(self.stepper, step, path)

    def finish(self, step: int) -> dict:  # noqa: ARG002
        """Write the final checkpoint."""
        torch.cuda.synchronize()
        self.save(self.out / "last.pt", self.cfg.steps)
        return {}


def train(cfg: TrainConfig) -> dict:
    """Train for ``cfg.steps`` steps; logs to ``out/log.jsonl``, ``out/last.pt``."""
    started = time.time()
    trainer = ApnovoTrainer(cfg)
    step0, _ = trainer.resume(enabled=cfg.resume)
    if step0:
        print(f"resumed at step {step0} (the optimiser moments restart)", flush=True)
    trainer.stepper.step = step0
    _, history = trainer.fit(step0)
    trainer.finish(cfg.steps)
    return {
        "history": history,
        "seconds": time.time() - started,
        "capture_seconds": trainer.stepper.graphs.capture_seconds,
    }
