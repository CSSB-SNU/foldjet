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

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from foldjet.design.mpnn.data import (
    Batches,
    Split,
    fixed_batches,
    padded_shapes,
    placeholder_batch,
)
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
        self.graphs: dict[tuple[int, int], tuple] = {}
        self.pool = torch.cuda.graph_pool_handle() if config.graph else None
        self.stream = torch.cuda.Stream()
        self.capture_seconds = 0.0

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
        graph, buffers, out = self.graphs[key]
        for name, value in buffers.items():
            value.copy_(batch[name], non_blocking=True)
        self._zero()
        graph.replay()
        return out.clone()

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
                self._capture(key, batch, warmup=1 if index == 0 else 0, release_cache=False)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        return len(shapes)

    def _capture(
        self, key: tuple[int, int], batch: dict, warmup: int = 3, *, release_cache: bool = True
    ) -> None:
        torch.cuda.synchronize()  # queued steps are not capture time
        start = time.time()
        buffers = {k: v.cuda() for k, v in batch.items() if v.dim()}
        torch.cuda.synchronize()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for _ in range(warmup):
                self._run(buffers)
        torch.cuda.synchronize()
        from foldjet.models.execution import capture_graph  # noqa: PLC0415

        # thread_local: the loader's pin-memory thread also calls CUDA
        with capture_graph(pool=self.pool, release_cache=release_cache) as graph:
            out = self._run(buffers)
        self.graphs[key] = (graph, buffers, out)
        seconds = time.time() - start
        self.capture_seconds += seconds
        print(f"graph {key[0]}x{key[1]}: {seconds:.1f} s", flush=True)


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


def train(config: TrainConfig) -> None:  # noqa: C901, PLR0915 - one loop
    """Train until ``hours`` or ``max_steps``, logging to ``output/log.jsonl``."""
    started = time.time()
    output = Path(config.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(asdict(config), indent=2))
    log = (output / "log.jsonl").open("a")

    def record(entry: dict) -> None:
        log.write(json.dumps(entry) + "\n")
        log.flush()
        print(
            " ".join(
                f"{k}={v:.5g}" if isinstance(v, float) else f"{k}={v}"
                for k, v in entry.items()
            ),
            flush=True,
        )

    split = Split(Path(config.cache) / "train")
    valid = validation_set(config)
    print(
        f"train: {len(split.unit_chains)} units, {split.clusters} clusters, "
        f"{len(split.residue_type)} residues; validation: {len(valid)} batches; "
        f"loaded in {time.time() - started:.0f} s",
        flush=True,
    )

    model = build_model(config)
    if config.init_from:
        load_weights(model, config.init_from)
    model.cuda().train()
    seed.seed_all(seed.derive(config.seed, "process"))  # the run's own stream, whatever the build drew
    for name, module in model.named_modules():
        backend = getattr(module, "backend", None)
        if backend is not None:
            print(f"backend {name or 'model'}: {backend}", flush=True)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.0, betas=(0.9, 0.98), eps=1e-9, fused=True
    )
    step = 0
    last = output / "last.pt"
    if config.resume and last.is_file():
        state = torch.load(last, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step = state["step"]
        print(f"resumed at step {step}", flush=True)

    def save(path: Path) -> None:
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": step,
                "config": asdict(config),
            },
            path,
        )

    from foldjet.design import dataloader as _dl  # noqa: PLC0415

    loader = torch.utils.data.DataLoader(
        Batches(
            split,
            tokens=config.tokens,
            step=config.length_step,
            max_length=config.max_length,
            seed=seed.derive(config.seed, "data", step),
            atoms=config.atoms if config.model == "ligand" else 0,
        ),
        batch_size=None,
        num_workers=config.workers,
        pin_memory=False,
        prefetch_factor=8 if config.workers else None,
    )
    _dl.configure_loader(loader, fork=True, unpinned=True)
    stepper = Stepper(model, config)
    deadline = started + config.hours * 3600
    window = torch.zeros(4, dtype=torch.float64, device="cuda")
    mark, waited, seen, steps_in_window, captured = time.time(), 0.0, 0, 0, 0.0
    with _dl.file_system_sharing():
        iterator = iter(loader)
        if config.graph and config.precapture:
            began = time.time()
            count = stepper.precapture()
            print(f"precapture: {count} graphs in {time.time() - began:.1f} s", flush=True)
            mark, captured = time.time(), stepper.capture_seconds
        while step < config.max_steps and time.time() < deadline:
            before = time.time()
            batch = next(iterator)
            waited += time.time() - before
            epoch = int(batch.pop("epoch"))
            seen += int(batch["residue_mask"].sum())
            sums = stepper(batch)
            step += 1
            rate = noam_rate(step, factor=config.factor, warmup=config.warmup)
            for group in optimizer.param_groups:
                group["lr"] = rate
            optimizer.step()
            window += sums.double()
            steps_in_window += 1

            if step % config.log_every == 0 or step == FIRST_LOG:
                smoothed, nll, correct, count = window.tolist()
                elapsed = time.time() - mark - (stepper.capture_seconds - captured)
                if not math.isfinite(smoothed):
                    message = f"step {step}: the loss is {smoothed}"
                    raise FloatingPointError(message)
                record(
                    {
                        "step": step,
                        "epoch": epoch,
                        "minutes": (time.time() - started) / 60,
                        "lr": rate,
                        "train_perplexity": math.exp(nll / count),
                        "train_recovery": correct / count,
                        "ms_per_step": 1000 * elapsed / steps_in_window,
                        "data_wait_fraction": waited / elapsed,
                        "residues_per_second": seen / elapsed,
                        "graphs": len(stepper.graphs),
                    }
                )
                window.zero_()
                mark, waited, seen, steps_in_window = time.time(), 0.0, 0, 0
                captured = stepper.capture_seconds

            if step % config.validate_every == 0:
                before = time.time()
                numbers = validate(model, valid, config.smoothing)
                record({"step": step, "minutes": (time.time() - started) / 60, **numbers})
                save(last)
                save(output / f"step{step:07d}.pt")
                mark += time.time() - before

    numbers = validate(model, valid, config.smoothing)
    record(
        {"step": step, "minutes": (time.time() - started) / 60, "final": 1, **numbers}
    )
    save(last)
