# ruff: noqa: E501, D102, D103, C408, PT018, CPY001, T201, PLC0415, FBT001, SLF001, PLR2004, PLR0913, ANN001, ANN202, ANN204, D101, D107, ERA001
"""AlphaProtein Novo training on the engine's denoiser: loss, one CUDA graph per step, optimiser, EMA, checkpoints.

The released code is inference only (no loss, no optimiser, no data), so the recipe is assembled from what the release fixes (the network, the EDM structure process
with ``sigma_data = 14.4``, the log-normal time distribution, the masked sequence process and its ``alpha(t)``, ``preprocess_diffusion_input``) and from standard
EDM / masked-diffusion training for the rest. ASSUMED, in one place (every one is a field of :class:`TrainConfig` or ``train_data.DataConfig``):

* structure loss: EDM-weighted squared error of the denoised coordinates over the free atoms, ``lambda(t) = (t^2 + sd^2) / (t sd)^2``, with the learned
  uncertainty of the network's ``coords_uncertainty`` head as the EDM log-variance ``u``: ``exp(-u) lambda mse + u`` (the head sees only the noise embedding, which is
  what EDM's ``u(sigma)`` is);
* sequence loss: cross-entropy of the aatype logits on the masked free residues, the same uncertainty form with ``seq_uncertainty``;
* motif loss: 2-class cross-entropy of ``motif_logits`` with "residue is a fixed motif residue" as target, weight ``w_motif = 0.1`` (the head's meaning is not
  documented upstream);
* self-conditioning: the previous prediction (stop-gradient) with probability 0.5, per step (two graphs, one forward more in the self-conditioned one);
* AdamW(0.9, 0.99), lr ``1e-4`` after a linear warm-up, global-norm clipping at 1, EMA 0.999 (with the ``(1+n)/(10+n)`` ramp);
* initialisation: LeCun-normal matrices, zero biases, output projections and heads small / zero (the checkpoint of the release can be the starting point instead).

The step (zero the gradients, forward, backward, clip, AdamW, EMA) is one CUDA graph per self-conditioning case, captured through
:func:`foldjet.models.execution.capture_graph`; the host only copies the batch, sets two scalars and replays. Attention is upstream's materialised-logit form
(torch SDPA with the mask in the bias was measured and is not faster: no gain, wrong masked-row gradients) in fp32 / TF32 by default (the pair-bias logits stay fp32 in training); ``attn_dtype="bf16"`` is upstream's inference precision.
"""


from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from foldjet_engine.modules.apnovo import APNovoConfig, APNovoDenoiser, DenoiserInput
from foldjet_engine.modules.apnovo.model import Dense

from foldjet.design.apnovo import train_data as data_lib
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


@dataclass
class TrainConfig:
    out: str
    data: str | None = None  # a directory of .npz structures; None: the synthetic set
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
    tf32_backward: bool = True  # the GEMMs of the backward on TF32 tensor cores (the forward follows each layer's own flag)
    graph: bool = True
    workers: int = 4
    log_every: int = 20
    save_every: int = 0
    init: str | None = (
        None  # a checkpoint of this trainer (.pt) or the directory of generator.bin.zst (terms accepted by the caller)
    )
    resume: bool = True


def model_config(cfg: TrainConfig) -> APNovoConfig:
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
    model = APNovoDenoiser(model_config(cfg), backend="pytorch")
    initialise(model, cfg.seed)
    return model.to(device).train()


def initialise(model: APNovoDenoiser, seed: int) -> None:
    """LeCun-normal matrices, zero biases; the residual outputs ``x0.1``; the output heads (coordinates, skip gate, logits, uncertainties) zero."""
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
                w *= 0.1
            module.weights.copy_(w)
            if module.bias is not None:
                module.bias.zero_()


# ---------------------------------------------------------------------------------------------------------------------- loss
def make_input(b: dict[str, torch.Tensor], self_cond: torch.Tensor) -> DenoiserInput:
    """The denoiser's input of a batch: ``x_t = x_0 + t eps`` (EDM) and the masked aatype."""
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
    out, b: dict[str, torch.Tensor], cfg: TrainConfig
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(loss, stats[8])`` of a denoiser output (see the module docstring for the assumed terms)."""
    sigma, sd = b["sigma"], cfg.sigma_data
    free = b["atom_mask"] * (1.0 - b["fixed_atom_mask"])
    err = ((out.coords - b["x0"]) ** 2).sum(-1) * free
    mse = err.sum((1, 2)) / (3.0 * free.sum((1, 2)).clamp_min(1.0))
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
    correct = (
        (out.aatype_logits.argmax(-1) == b["aatype0"]).to(ce.dtype) * target
    ).sum() / target.sum().clamp_min(1.0)
    var0 = ((b["x0"] ** 2).sum(-1) * free).sum((1, 2)) / (
        3.0 * free.sum((1, 2)).clamp_min(1.0)
    )  # the error of predicting the origin
    low = (sigma < 3.0).to(
        mse.dtype
    )  # the examples where the input still carries the structure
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
            loss.detach() * 0,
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
    """The training forward of one batch; ``self_cond``: the stop-gradient prediction of a first pass is the self-conditioning input."""
    zeros = torch.zeros_like(b["x0"])
    sc = zeros
    if self_cond:
        with torch.no_grad():
            first = model(make_input(b, zeros))
            sc = first.coords * b["atom_mask"][..., None]
    return loss_terms(model(make_input(b, sc)), b, cfg)


def learning_rate(step: int, cfg: TrainConfig) -> float:
    return cfg.lr * min(1.0, step / max(1, cfg.warmup))


def ema_weight(step: int, decay: float) -> float:
    return 1.0 - min(decay, (1.0 + step) / (10.0 + step))


# ---------------------------------------------------------------------------------------------------------------------- stepper
class Stepper:
    """Zero, forward, backward, clip, AdamW and EMA as one CUDA graph per self-conditioning case; ``__call__(batch)`` replays it."""

    def __init__(self, model: APNovoDenoiser, cfg: TrainConfig) -> None:
        self.model, self.cfg = model, cfg
        torch.backends.cuda.matmul.allow_tf32 = cfg.tf32_backward  # the global default the forward contexts restore, and what autograd's backward GEMMs run under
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

    # the state of AdamW is created by one step with lr 0 and zero gradients, so that the capture holds no allocation of state
    def _init_optimizer(self) -> None:
        self.opt.step()
        for state in self.opt.state.values():
            state["step"].zero_()

    def _update(self, stats: torch.Tensor) -> torch.Tensor:
        norm = torch.nn.utils.clip_grad_norm_(self.params, self.cfg.clip, foreach=True)
        self.opt.step()
        diff = torch._foreach_sub([p.detach() for p in self.params], self.ema)
        torch._foreach_mul_(diff, self.ema_w)
        torch._foreach_add_(self.ema, diff)
        return torch.cat([stats[:-1], norm.detach().float().view(1)])

    def _body(self, sc: bool) -> torch.Tensor:
        torch._foreach_zero_(self.grads)
        loss, stats = forward_loss(self.model, self.buffers, self.cfg, self_cond=sc)
        loss.backward()
        return self._update(stats)

    def _capture(self, sc: bool, batch: dict[str, torch.Tensor]) -> None:
        torch.cuda.synchronize()
        began = time.time()
        if self.buffers is None:
            self.buffers = {k: v.cuda() for k, v in batch.items() if k != "self_cond"}
            self._init_optimizer()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(
                2
            ):  # cuBLAS handles, lazy kernels; the optimiser is not part of the warm-up: nothing trains
                loss, _ = forward_loss(self.model, self.buffers, self.cfg, self_cond=sc)
                loss.backward()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        with capture_graph(pool=self.pool, release_cache=False) as graph:
            out = self._body(sc)
        torch.cuda.synchronize()
        self.graphs[sc] = (graph, out)
        self.capture_seconds += time.time() - began
        # the warm-up and the capture left gradients and a step counter behind: put the optimiser state back
        torch._foreach_zero_(self.grads)

    def precapture(self, batch: dict[str, torch.Tensor]) -> None:
        for sc in (False, True):
            self._capture(sc, batch)
            print(f"graph self_cond={int(sc)}: captured", flush=True)
        for state in self.opt.state.values():
            state["step"].zero_()
        torch.cuda.empty_cache()
        self.pinned_ring(batch)

    def pinned_ring(self, batch: dict[str, torch.Tensor]) -> None:
        """Pinned staging sets (made after the captures: ``cudaHostAlloc`` fails a capture) so the batch copy is asynchronous for the host."""
        for _ in range(3):
            host = {
                k: torch.empty_like(v).pin_memory()
                for k, v in batch.items()
                if k != "self_cond"
            }
            event = torch.cuda.Event()
            event.record()
            self.ring.append((host, event))

    def __call__(self, batch: dict[str, torch.Tensor]) -> None:
        cfg = self.cfg
        sc = bool(batch["self_cond"])
        self.step += 1
        if not cfg.graph:
            return self._eager(batch, sc)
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

    def _eager(self, batch: dict[str, torch.Tensor], sc: bool) -> None:
        if self.buffers is None:
            self.buffers = {k: v.cuda() for k, v in batch.items() if k != "self_cond"}
            self._init_optimizer()
        for name in self.buffers:
            self.buffers[name].copy_(batch[name])
        self.lr.fill_(learning_rate(self.step, self.cfg))
        self.ema_w.fill_(ema_weight(self.step, self.cfg.ema))
        self.window.add_(self._body(sc))

    def ema_state(self) -> dict[str, torch.Tensor]:
        names = [n for n, p in self.model.named_parameters() if p.requires_grad]
        return dict(zip(names, self.ema, strict=True))


# ---------------------------------------------------------------------------------------------------------------------- run
def load_init(model: APNovoDenoiser, init: str) -> None:
    path = Path(init)
    if path.suffix == ".pt":
        model.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True)["model"]
        )
        return
    from foldjet_engine.modules.apnovo import load_flax_params

    from foldjet.design.apnovo.checkpoint import read_checkpoint

    load_flax_params(model, read_checkpoint(path))


def train(cfg: TrainConfig) -> dict:  # noqa: PLR0915
    started = time.time()
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    seeding.seed_all(seeding.derive(cfg.seed, "process"))
    model = build_model(cfg)
    if cfg.init:
        load_init(model, cfg.init)
    print(
        f"apnovo train: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters, backend {model.backend_name}, attention "
        f"materialised {cfg.attn_dtype}, batch {cfg.batch} x {cfg.length}, motif rows {cfg.rows}",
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

    dcfg = data_lib.DataConfig(
        length=cfg.length, rows=cfg.rows, p_self_cond=cfg.p_self_cond
    )
    source = (
        data_lib.ShardSource(cfg.data)
        if cfg.data
        else data_lib.SyntheticSource(cfg.synthetic, cfg.length, cfg.seed)
    )
    stream = data_lib.Batches(source, dcfg, cfg.batch, cfg.seed, start=step0)
    from foldjet.design import dataloader as dl

    loader = torch.utils.data.DataLoader(
        stream,
        batch_size=None,
        num_workers=cfg.workers,
        pin_memory=False,
        prefetch_factor=4 if cfg.workers else None,
    )
    dl.configure_loader(loader, fork=True, unpinned=True)

    history: list[dict] = []
    log = (out / "log.jsonl").open("a")
    mark, in_window, wait = time.time(), 0, 0.0
    with dl.file_system_sharing():
        iterator = iter(loader)
        first = next(iterator)
        if cfg.graph:
            stepper.precapture(first)
            mark = time.time()
        pending = first
        for step in range(step0 + 1, cfg.steps + 1):
            before = time.time()
            batch = pending if pending is not None else next(iterator)
            pending = None
            wait += time.time() - before
            stepper(batch)
            in_window += 1
            if step % cfg.log_every == 0 or step == cfg.steps:
                values = stepper.window.tolist()  # the one host sync of the window
                row = {
                    "step": step,
                    **{n: v / in_window for n, v in zip(STATS, values, strict=True)},
                }
                if not math.isfinite(row["loss"]):
                    message = f"step {step}: the loss is {row['loss']}"
                    raise FloatingPointError(message)
                elapsed = time.time() - mark
                row |= {
                    "lr": learning_rate(step, cfg),
                    "ms_per_step": 1000 * elapsed / in_window,
                    "data_wait_fraction": wait / elapsed,
                }
                history.append(row)
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(
                    " ".join(
                        f"{k}={v:.5g}" if isinstance(v, float) else f"{k}={v}"
                        for k, v in row.items()
                    ),
                    flush=True,
                )
                stepper.window.zero_()
                mark, in_window, wait = time.time(), 0, 0.0
            if cfg.save_every and step % cfg.save_every == 0:
                save(stepper, step, out / "last.pt")
    torch.cuda.synchronize()
    save(stepper, cfg.steps, last)
    return {
        "history": history,
        "seconds": time.time() - started,
        "capture_seconds": stepper.capture_seconds,
    }


def save(stepper: Stepper, step: int, path: Path) -> None:
    torch.save(
        {
            "model": stepper.model.state_dict(),
            "ema": stepper.ema_state(),
            "step": step,
            "config": asdict(stepper.cfg),
        },
        path,
    )
