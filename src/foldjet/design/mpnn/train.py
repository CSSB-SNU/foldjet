"""Train ProteinMPNN (foldjet-engine's module) on the unit DB cache.

The recipe is dauparas/ProteinMPNN ``training/``: 48 neighbours, 0.2 A backbone
noise, dropout 0.1, label smoothing 0.1 with the loss summed and divided by 2000,
Adam under the Noam schedule (factor 2, 4000 warmup steps), 10000-token batches,
teacher forcing. Mixed precision is bf16 (the original: fp16).

Every padded shape gets one CUDA graph of forward + backward; the optimizer step runs
outside it. ``--compile`` turns on ``torch.compile`` (off by default: it retraces every
padded shape, which the precapture would pay at start-up for 8 of the 32 shapes only).
"""
# ruff: noqa: T201 - progress lines of a long command

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from foldjet.design.mpnn.data import (
    Batches,
    Split,
    fixed_batches,
    padded_shapes,
    placeholder_batch,
)
from foldjet.design.training import checkpoint, logs, loop
from foldjet.design.training.graphs import GraphCache
from foldjet.utils import seed

try:
    from foldjet_engine.modules.mpnn import ProteinMPNN, ProteinMPNNConfig
    from foldjet_engine.modules.mpnn.dauparas import load_dauparas_state_dict
    from foldjet_engine.modules.mpnn.ligand import LigandMPNN, LigandMPNNConfig
    from foldjet_engine.modules.mpnn.ligand_dauparas import load_ligand_state_dict
except ImportError as error:  # pragma: no cover - depends on the installed engine
    _MESSAGE = "ProteinMPNN needs a foldjet-engine with modules.mpnn (`design` branch)"
    raise ImportError(_MESSAGE) from error

INPUTS = (
    "backbone",
    "sequence",
    "residue_mask",
    "residue_index",
    "chain_index",
    "decoding_order",
    "patch_index",
)
LIGAND_INPUTS = ("ligand_coordinates", "ligand_types", "ligand_mask")
FIRST_LOG = 100  # an early line, before the first full window


@dataclass
class TrainConfig:
    """Everything a run depends on."""

    cache: str
    output: str
    hours: float = 2.0
    max_steps: int = 1_000_000
    tokens: int = 10_000
    length_step: int = 128  # the training bucket: token-count padding multiple
    max_length: int = 4096
    neighbors: int = 48
    noise: float = 0.2
    dropout: float = 0.1
    smoothing: float = 0.1
    warmup: int = 4000
    factor: float = 2.0
    backend: str = "triton"
    compile: bool = False  # torch.compile retraces per padded shape (14 s for the first, then 1.5 s each, eager past dynamo's 8-entry cache)
    graph: bool = True
    precapture: bool = True  # capture every padded shape before the first step
    workers: int = 6
    seed: int = 0
    log_every: int = 500
    validate_every: int = 5000
    validation_clusters: int = 3000
    model: str = "protein"  # "ligand": LigandMPNN, needs `mpnn-prepare --ligands`
    atoms: int = 25  # ligand atoms per residue (LigandMPNN)
    init_from: str | None = None  # a released .pt, or a checkpoint of this trainer
    resume: bool = True


def model_defaults(kind: str) -> tuple[int, float]:
    """``(neighbours, backbone noise in A)`` of ``"protein"`` / ``"ligand"`` (the originals' recipes)."""
    return (32, 0.1) if kind == "ligand" else (48, 0.2)


def initialise(model: torch.nn.Module) -> None:
    """Start like the original: Xavier uniform matrices, torch's Linear biases."""
    for module in model.modules():
        weight = getattr(module, "weight", None)
        bias = getattr(module, "bias", None)
        if not isinstance(weight, torch.nn.Parameter):
            continue
        if weight.dim() > 1:
            torch.nn.init.xavier_uniform_(weight)
            if isinstance(bias, torch.nn.Parameter):
                bound = 1 / math.sqrt(weight.shape[1])
                torch.nn.init.uniform_(bias, -bound, bound)
        else:
            torch.nn.init.ones_(weight)
            if isinstance(bias, torch.nn.Parameter):
                torch.nn.init.zeros_(bias)


def build_model(config: TrainConfig) -> torch.nn.Module:
    """Make a freshly initialised ProteinMPNN (or LigandMPNN)."""
    seed.seed_all(seed.derive(config.seed, "init"))
    if config.model == "ligand":
        model = LigandMPNN(
            LigandMPNNConfig(
                k_neighbors=config.neighbors,
                neighbor_scale=30,
                coordinate_noise=config.noise,
                dropout=config.dropout,
                atom_context_num=config.atoms,
            ),
            backend=config.backend,
        )
    else:
        model = ProteinMPNN(
            ProteinMPNNConfig(
                k_neighbors=config.neighbors,
                neighbor_scale=30,
                coordinate_noise=config.noise,
                dropout=config.dropout,
            ),
            backend=config.backend,
        )
    initialise(model)
    return model


def model_inputs(batch: dict) -> tuple[list, dict]:
    """``(positional, keyword)`` arguments of the model's forward for one batch."""
    return (
        [batch[name] for name in INPUTS],
        {name: batch[name] for name in LIGAND_INPUTS if name in batch},
    )


def noam_rate(step: int, *, factor: float, warmup: int, width: int = 128) -> float:
    """Learning rate of the Noam schedule at ``step`` (from 1)."""
    return factor * width**-0.5 * min(step**-0.5, step * warmup**-1.5)


def losses(
    log_probabilities: torch.Tensor, batch: dict, smoothing: float
) -> torch.Tensor:
    """``[smoothed sum, nll sum, correct, scored]`` over the designed residues."""
    log_probabilities = log_probabilities.float()
    mask = batch["loss_mask"] * batch["residue_mask"]
    picked = log_probabilities.gather(-1, batch["sequence"][..., None])[..., 0]
    classes = log_probabilities.shape[-1]
    # (onehot + s/C) / (1 + s), the original's smoothing
    smoothed = -(picked + smoothing / classes * log_probabilities.sum(-1))
    smoothed = smoothed / (1 + smoothing)
    correct = (log_probabilities.argmax(-1) == batch["sequence"]).float()
    return torch.stack(
        [
            (smoothed * mask).sum(),
            -(picked * mask).sum(),
            (correct * mask).sum(),
            mask.sum(),
        ]
    )


class Stepper:
    """Forward + backward into ``p.grad``, one CUDA graph per padded shape."""

    def __init__(self, model: torch.nn.Module, config: TrainConfig) -> None:
        self.model = model
        self.config = config
        self.parameters = list(model.parameters())
        for parameter in self.parameters:
            parameter.grad = torch.zeros_like(parameter)
        self.graphs = GraphCache(enabled=config.graph)
        self.buffers: dict[tuple[int, int], dict[str, torch.Tensor]] = {}

        def forward(*arguments: torch.Tensor, **ligand: torch.Tensor) -> torch.Tensor:
            return model(*arguments, **ligand, return_log_prob=True)

        self.forward = (
            torch.compile(forward, dynamic=False) if config.compile else forward
        )

    def _run(self, batch: dict) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            arguments, ligand = model_inputs(batch)
            log_probabilities = self.forward(*arguments, **ligand)
        sums = losses(log_probabilities, batch, self.config.smoothing)
        (sums[0] / 2000.0).backward()
        return sums.detach()

    def _zero(self) -> None:
        torch._foreach_zero_([p.grad for p in self.parameters])

    def __call__(self, batch: dict) -> torch.Tensor:
        """Fill the gradients of one batch; returns the sums of ``losses``."""
        if not self.config.graph:
            batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
            self._zero()
            return self._run(batch)
        key = tuple(batch["sequence"].shape)
        if key not in self.graphs:
            self._capture(key, batch)
        for name, value in self.buffers[key].items():
            value.copy_(batch[name], non_blocking=True)
        self._zero()
        return self.graphs.replay(key).clone()

    def precapture(self) -> int:
        """Capture every padded shape the loader can reach (longest first); returns the count."""
        config = self.config
        atoms = config.atoms if config.model == "ligand" else 0
        shapes = padded_shapes(
            tokens=config.tokens, step=config.length_step, max_length=config.max_length
        )
        for index, shape in enumerate(shapes):
            key = (shape.batch, shape.length)
            if key not in self.graphs:
                batch = placeholder_batch(shape, seed=config.seed, atoms=atoms)
                # One eager step warms the cuBLAS handles and the autograd engine; the other
                # shapes are captured straight (a warm-up and a replay of each was 25.8 s of GPU
                # work that trains nothing, now 4 s of host-only capture), and the allocator keeps
                # its blocks between captures (no empty_cache at each entry).
                self._capture(
                    key, batch, warmup=1 if index == 0 else 0, release_cache=False
                )
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        return len(shapes)

    def _capture(
        self,
        key: tuple[int, int],
        batch: dict,
        warmup: int = 3,
        *,
        release_cache: bool = True,
    ) -> None:
        before = self.graphs.capture_seconds

        def prepare() -> None:
            self.buffers[key] = {k: v.cuda() for k, v in batch.items() if v.dim()}

        # thread_local: the loader's pin-memory thread also calls CUDA
        self.graphs.capture(
            key,
            lambda: self._run(self.buffers[key]),
            lambda: self._run(self.buffers[key]),
            warm=warmup,
            release_cache=release_cache,
            prepare=prepare,
        )
        print(
            f"graph {key[0]}x{key[1]}: {self.graphs.capture_seconds - before:.1f} s",
            flush=True,
        )

    @property
    def capture_seconds(self) -> float:
        """Host seconds spent capturing."""
        return self.graphs.capture_seconds


@torch.no_grad()
def validate(model: torch.nn.Module, batches: list, smoothing: float) -> dict:
    """Perplexity and recovery of the fixed validation set, without backbone noise."""
    model.eval()
    totals = torch.zeros(2, 4, dtype=torch.float64, device="cuda")
    for novel, batch in batches:
        inputs = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            arguments, ligand = model_inputs(inputs)
            log_probabilities = model(*arguments, **ligand, return_log_prob=True)
        totals[int(novel)] += losses(log_probabilities, inputs, smoothing).double()
    model.train()
    out = {}
    for name, row in (("valid", totals.sum(0)), ("novel", totals[1])):
        _, nll, correct, count = row.tolist()
        if count:
            out[f"{name}_perplexity"] = math.exp(nll / count)
            out[f"{name}_recovery"] = correct / count
            out[f"{name}_residues"] = int(count)
    return out


def load_weights(model: torch.nn.Module, path: str) -> None:
    """Load a released ``.pt`` or a checkpoint of this trainer."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "num_edges" in state:
        if isinstance(model, LigandMPNN):
            load_ligand_state_dict(model, state["model_state_dict"])
        else:
            load_dauparas_state_dict(model, state["model_state_dict"])
    else:
        model.load_state_dict(state["model"])


def validation_set(config: TrainConfig) -> list:
    """Draw the validation batches of ``config``."""
    return fixed_batches(
        Split(Path(config.cache) / "valid"),
        tokens=config.tokens,
        step=config.length_step,
        max_length=config.max_length,
        clusters=config.validation_clusters,
        atoms=config.atoms if config.model == "ligand" else 0,
    )


def evaluate(config: TrainConfig) -> dict:
    """Validate ``config.init_from`` (e.g. a released checkpoint)."""
    model = build_model(config)
    if config.init_from:
        load_weights(model, config.init_from)
    return validate(model.cuda(), validation_set(config), config.smoothing)


class MPNNTrainer(loop.Trainer):
    """The MPNN run: the shared loop with this model's stepper, Noam Adam, validation and checkpoints."""

    wants_first_batch = False  # the shapes are precaptured from placeholder batches

    def __init__(self, config: TrainConfig) -> None:
        self.config = config
        self.out = Path(config.output)
        self.started = time.time()
        self.prepare_run()
        self.split = Split(Path(config.cache) / "train")
        self.valid = validation_set(config)
        print(
            f"train: {len(self.split.unit_chains)} units, {self.split.clusters} clusters, "
            f"{len(self.split.residue_type)} residues; validation: {len(self.valid)} batches; "
            f"loaded in {time.time() - self.started:.0f} s",
            flush=True,
        )
        self.model = build_model(config)
        if config.init_from:
            load_weights(self.model, config.init_from)
        self.model.cuda().train()
        seed.seed_all(
            seed.derive(config.seed, "process")
        )  # the run's own stream, whatever the build drew
        counts: dict[str, int] = {}
        for _, module in self.model.named_modules():
            backend = getattr(module, "backend", None)
            if backend is not None:
                counts[str(backend)] = counts.get(str(backend), 0) + 1
        loop.announce(
            "mpnn-train",
            {
                type(self.model).__name__: ", ".join(
                    f"{b} x {n}" for b, n in sorted(counts.items())
                )
            },
            detail="engine MPNN kernels",
            triton="the MPNN family's own backend (Triton only, by design)",
        )
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=0.0, betas=(0.9, 0.98), eps=1e-9, fused=True
        )
        self.stepper = Stepper(self.model, config)
        self.graphs = self.stepper.graphs
        self.window = torch.zeros(4, dtype=torch.float64, device="cuda")
        self.seen, self.epoch, self.rate = 0, 0, 0.0
        self.deadline = self.started + config.hours * 3600

    def resume(self, *, enabled: bool) -> tuple[int, dict | None]:
        """Resume the model and the optimiser from ``last.pt``."""
        step, state = super().resume(enabled=enabled)
        if state is not None:
            self.optimizer.load_state_dict(state["optimizer"])
            print(f"resumed at step {step}", flush=True)
        return step, state

    def build_loader(self, step0: int) -> torch.utils.data.DataLoader:
        """Return the batch stream from batch ``step0``."""
        config = self.config
        return loop.make_loader(
            Batches(
                self.split,
                tokens=config.tokens,
                step=config.length_step,
                max_length=config.max_length,
                seed=seed.derive(config.seed, "data", step0),
                atoms=config.atoms if config.model == "ligand" else 0,
            ),
            workers=config.workers,
            prefetch=8,
        )

    def precapture(self, first: dict | None) -> None:  # noqa: ARG002
        """Capture the graphs before the first step."""
        if self.config.graph and self.config.precapture:
            began = time.time()
            count = self.stepper.precapture()
            print(
                f"precapture: {count} graphs in {time.time() - began:.1f} s", flush=True
            )

    def continues(self, step: int) -> bool:
        """Return whether another step runs."""
        return step < self.config.max_steps and time.time() < self.deadline

    def step(self, batch: dict, step: int) -> None:
        """Run one optimiser step."""
        config = self.config
        self.epoch = int(batch.pop("epoch"))
        self.seen += int(batch["residue_mask"].sum())
        sums = self.stepper(batch)
        self.rate = noam_rate(step, factor=config.factor, warmup=config.warmup)
        for group in self.optimizer.param_groups:
            group["lr"] = self.rate
        self.optimizer.step()
        self.window += sums.double()

    def log_due(self, step: int) -> bool:
        """Return whether a row is logged after ``step``."""
        return step % self.config.log_every == 0 or step == FIRST_LOG

    def row(self, step: int, steps: int, timing: dict[str, float]) -> dict:
        """Return the window's log row and reset the window."""
        smoothed, nll, correct, count = self.window.tolist()
        logs.require_finite(step, smoothed)
        elapsed = steps * timing["ms_per_step"] / 1000
        row = {
            "step": step,
            "epoch": self.epoch,
            "minutes": (time.time() - self.started) / 60,
            "lr": self.rate,
            "train_perplexity": math.exp(nll / count),
            "train_recovery": correct / count,
            "ms_per_step": timing["ms_per_step"],
            "data_wait_fraction": timing["data_wait_fraction"],
            "residues_per_second": self.seen / elapsed,
            "graphs": len(self.stepper.graphs),
        }
        self.window.zero_()
        self.seen = 0
        return row

    def after_step(self, step: int) -> float:
        """Do the periodic work; return the seconds the window skips."""
        if step % self.config.validate_every:
            return 0.0
        before = time.time()
        self.record(
            {
                "step": step,
                "minutes": (time.time() - self.started) / 60,
                **self.validation(),
            }
        )
        self.save(self.out / "last.pt", step)
        self.save(self.out / f"step{step:07d}.pt", step)
        return time.time() - before

    def validation(self) -> dict:
        """Return the validation numbers."""
        return validate(self.model, self.valid, self.config.smoothing)

    def save(self, path: Path, step: int) -> None:
        """Write the checkpoint ``path``."""
        checkpoint.save(
            path, self.model, step, self.config, optimizer=self.optimizer.state_dict()
        )

    def finish(self, step: int) -> dict:
        """Write the final checkpoint."""
        self.record(
            {
                "step": step,
                "minutes": (time.time() - self.started) / 60,
                "final": 1,
                **self.validation(),
            }
        )
        self.save(self.out / "last.pt", step)
        return {}


def train(config: TrainConfig) -> None:
    """Train until ``hours`` or ``max_steps``, logging to ``output/log.jsonl``."""
    trainer = MPNNTrainer(config)
    step, _ = trainer.resume(enabled=config.resume)
    step, _ = trainer.fit(step)
    trainer.finish(step)
