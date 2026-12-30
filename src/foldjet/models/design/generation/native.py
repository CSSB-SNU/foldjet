"""Unified native backbone & all-atom design generation engine (zero upstream deps).

One pipeline for RFD4-Proteina, PXDesign, and BoltzGen:
  1. Parse a plain YAML/JSON design spec (no Hydra, no OmegaConf, no Lightning).
  2. Read target structures with ``foldjet.data.structure`` (no biotite / atomworks / gemmi).
  3. Pad every design to ``foldjet.models.bucketing.DESIGN_TOKEN_BUCKET_SIZE`` (64 tokens)
     so variable-length binder runs share few buckets.
  4. Dispatch to a native ``DesignBackend`` built on ``foldjet_engine`` and
     ``foldjet.models.execution.capture_graph`` (one trunk graph replayed in a loop,
     never unrolled across recycle depths).
  5. Write mmCIF outputs asynchronously via ``foldjet.data.structure`` while the GPU samples
     the next design.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
import yaml

from foldjet.models.bucketing import DESIGN_TOKEN_BUCKET_SIZE
from foldjet.models.design.generation.sampler_base import (
    DesignWriter,
    group_by_bucket,
    plan_designs,
    write_design_cif,
)
from foldjet.models.design.shared import registry
from foldjet.runtime.utils.seed import sample_seed, seed_all

__all__ = [
    "NATIVE_MODELS",
    "NOT_NATIVE",
    "DesignBackend",
    "DesignTask",
    "GeneratedDesign",
    "get_backend",
    "parse_design_spec",
    "register_backend",
    "run_native_generation",
    "write_design_cif",
]


@dataclasses.dataclass(frozen=True)
class DesignTask:
    """Unified, framework-free specification for a design generation run."""

    model: str
    weights: Path
    out_dir: Path
    num_designs: int = 16
    seed: int = 0
    num_steps: int = 60
    binder_min_len: int = 60
    binder_max_len: int = 120
    target_cif: Path | None = None
    target_chains: tuple[str, ...] = ()
    hotspots: tuple[tuple[str, int], ...] = ()
    name: str = "design"
    bucket_size: int = DESIGN_TOKEN_BUCKET_SIZE
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class GeneratedDesign:
    """Native output of one sampled design (ready for mmCIF export)."""

    design_id: str
    coords_ca: np.ndarray  # [L, 3] Angstroms
    coords_atom37: np.ndarray | None = None  # [L, 37, 3] Angstroms
    atom37_mask: np.ndarray | None = None  # [L, 37] bool
    sequence: str = ""
    chain_ids: list[str] | None = None
    residue_indices: np.ndarray | None = None
    plddt: np.ndarray | None = None


class DesignBackend(Protocol):
    """Protocol implemented by each native design model (RFD4, PXDesign, BoltzGen)."""

    name: str

    def load(self, weights: Path, device: torch.device) -> None:
        """Load model weights strictly onto ``device`` (no upstream package imports)."""
        ...

    def target_length(self, task: DesignTask) -> int:
        """Number of target tokens (0 for unconditional generation)."""
        ...

    def sample_one(
        self,
        task: DesignTask,
        *,
        design_idx: int,
        binder_len: int,
        bucket_len: int,
        device: torch.device,
    ) -> GeneratedDesign:
        """Sample a single design using ``bucket_len``-padded CUDA graphs."""
        ...


#: Models the native path (--spec/--weights/--out) serves.  PXDesign and BoltzGen are not here: their releases are not
#: AF3 folding models (see :data:`NOT_NATIVE`), so they run through their own command line.
NATIVE_MODELS = registry.native_models()

#: Why a model has no native path (checked against the release checkpoints, 2026-12-18).
NOT_NATIVE = registry.native_refusals()

_BACKENDS: dict[str, type[Any]] = {}


def register_backend(name: str, cls: type[Any]) -> None:
    """Register a native design backend by canonical model name."""
    _BACKENDS[name.lower()] = cls


def get_backend(name: str) -> DesignBackend:
    """Instantiate a registered native design backend."""
    key = name.lower()
    if key not in _BACKENDS:
        # Lazy registration of built-in native backends
        if key == "rfd4":
            from foldjet.models.design.generation import rfd4_native

            register_backend("rfd4", rfd4_native.NativeRFD4Backend)
        elif key == "genie3":
            from foldjet.models.design.models.genie3 import backend as genie3_backend

            register_backend("genie3", genie3_backend.NativeGenie3Backend)
        elif key in NOT_NATIVE:
            msg = f"{key} has no native generation path: {NOT_NATIVE[key]}. Use: foldjet design generate {key} -- <its own command line>"
            raise ValueError(msg)
    if key not in _BACKENDS:
        available = ", ".join(sorted({*_BACKENDS, *NATIVE_MODELS}))
        msg = f"Unknown native design model {name!r} (available: {available})"
        raise ValueError(msg)
    return _BACKENDS[key]()


def _parse_len_range(val: Any) -> tuple[int, int]:
    if isinstance(val, int):
        return (val, val)
    if isinstance(val, (list, tuple)) and len(val) == 2:
        return (int(val[0]), int(val[1]))
    s = str(val).strip()
    if "-" in s:
        lo, hi = s.split("-", 1)
        return (int(lo), int(hi))
    n = int(s)
    return (n, n)


def parse_design_spec(
    spec_path: Path,
    *,
    model: str,
    weights: Path,
    out_dir: Path,
    num_designs: int = 16,
    seed: int = 0,
    num_steps: int | None = None,
) -> DesignTask:
    """Parse RFD4 / BoltzGen / PXDesign YAML or JSON specs without Hydra/OmegaConf."""
    raw_text = spec_path.read_text()
    data = (
        json.loads(raw_text)
        if spec_path.suffix == ".json"
        else yaml.safe_load(raw_text)
    )
    if not isinstance(data, dict):
        msg = f"Expected mapping in design spec {spec_path}"
        raise ValueError(msg)

    base_dir = spec_path.parent
    target_cif: Path | None = None
    target_chains: list[str] = []
    hotspots: list[tuple[str, int]] = []
    min_len, max_len = 80, 120
    name = spec_path.stem

    # 1. RFD4 condition_spec YAML dialect
    if "designs" in data and isinstance(data["designs"], dict):
        name, entry = next(iter(data["designs"].items()))
        if isinstance(entry, dict):
            if "input" in entry:
                p = Path(entry["input"])
                target_cif = p if p.is_absolute() else (base_dir / p).resolve()
            for item in entry.get("chains", []) or entry.get("entities", []) or []:
                if isinstance(item, dict):
                    if "length" in item:
                        min_len, max_len = _parse_len_range(item["length"])
                    if "chain" in item:
                        target_chains.append(str(item["chain"]))
            if "length" in entry:
                min_len, max_len = _parse_len_range(entry["length"])
    # 2. BoltzGen / PXDesign entities YAML dialect
    elif "entities" in data and isinstance(data["entities"], list):
        for ent in data["entities"]:
            if not isinstance(ent, dict):
                continue
            if "file" in ent and isinstance(ent["file"], dict):
                p = Path(ent["file"]["path"])
                target_cif = p if p.is_absolute() else (base_dir / p).resolve()
                for inc in ent["file"].get("include", []) or []:
                    if isinstance(inc, dict) and "chain" in inc:
                        cid = (
                            inc["chain"].get("id")
                            if isinstance(inc["chain"], dict)
                            else inc["chain"]
                        )
                        if cid:
                            target_chains.append(str(cid))
            elif "protein" in ent and isinstance(ent["protein"], dict):
                seq = str(ent["protein"].get("sequence", ""))
                if ".." in seq:
                    lo, hi = seq.split("..", 1)
                    min_len, max_len = int(lo), int(hi)
                elif seq.isdigit():
                    min_len = max_len = int(seq)
                elif len(seq) > 0:
                    min_len = max_len = len(seq)
    # 3. Direct flat spec
    else:
        if "target" in data or "target_cif" in data:
            p = Path(data.get("target_cif") or data["target"])
            target_cif = p if p.is_absolute() else (base_dir / p).resolve()
        if "binder_length" in data:
            min_len, max_len = _parse_len_range(data["binder_length"])
        elif "length" in data:
            min_len, max_len = _parse_len_range(data["length"])
        if "target_chains" in data:
            target_chains = [str(c) for c in data["target_chains"]]

    default_steps = {"rfd4": 60, "pxdesign": 200, "boltzgen": 200, "genie3": 100}.get(
        model.lower(), 60
    )
    return DesignTask(
        model=model.lower(),
        weights=weights,
        out_dir=out_dir,
        num_designs=num_designs,
        seed=seed,
        num_steps=num_steps if num_steps is not None else default_steps,
        binder_min_len=min_len,
        binder_max_len=max_len,
        target_cif=target_cif,
        target_chains=tuple(target_chains),
        hotspots=tuple(hotspots),
        name=name,
        extra=data,
    )


def run_native_generation(
    task: DesignTask,
    *,
    device: str | torch.device = "cuda",
    stage: Any = None,
) -> list[Path]:
    """Run the unified native generation pipeline for any registered model.

    ``stage``: a :class:`foldjet.models.design.shared.fused.SequenceStage` that takes every design as
    it is sampled (push form: this loop is the
    backend's, the stage runs on a thread beside it); the design files are written as
    without it.
    """
    dev = torch.device(device)
    backend = get_backend(task.model)
    backend.load(task.weights, dev)
    target_len = backend.target_length(task)

    # per-design binder lengths and the design bucket, sorted by bucket so one CUDA graph serves it back to back
    plan = plan_designs(
        num_designs=task.num_designs,
        seed=task.seed,
        binder_min_len=task.binder_min_len,
        binder_max_len=task.binder_max_len,
        target_len=target_len,
        bucket_size=task.bucket_size,
    )
    task.out_dir.mkdir(parents=True, exist_ok=True)

    def emit(design: GeneratedDesign, writer: DesignWriter) -> None:
        writer.submit(design, task.out_dir / f"{design.design_id}.cif")
        if stage is not None:
            from foldjet.models.design.shared.fused import structure_from_design

            chains = design.chain_ids or []
            binder = (
                (chains[-1],) if len(set(chains)) > 1 else ()
            )  # a design with a target: the last chain is the generated one
            from foldjet.models.design.shared.inputs import Options

            stage.paths[design.design_id] = str(
                task.out_dir / f"{design.design_id}.cif"
            )
            stage.offer(
                design.design_id,
                structure_from_design(design),
                Options(chains=binder) if binder else None,
            )

    if stage is not None:
        stage.start()
    with DesignWriter() as writer:
        if hasattr(backend, "sample_batch"):
            # identical (bucket_len, binder_len) form batched GPU diffusion chunks
            chunk_size = int(
                task.extra.get("batch_size", getattr(backend, "batch_size", 64))
            )
            # a backend that masks its padding (``pad_across_lengths``) batches the designs of one bucket whatever their lengths
            across = bool(getattr(backend, "pad_across_lengths", False))
            length_of = {design_idx: binder_len for _, design_idx, binder_len in plan}
            for (bucket_len, binder_len), idxs in group_by_bucket(
                plan, across_lengths=across
            ).items():
                for start in range(0, len(idxs), chunk_size):
                    sub = idxs[start : start + chunk_size]
                    seed_all(sample_seed(task.seed, sub[0]))
                    designs = backend.sample_batch(
                        task,
                        design_indices=sub,
                        binder_len=binder_len,
                        bucket_len=bucket_len,
                        device=dev,
                        **(
                            {"binder_lens": [length_of[i] for i in sub]}
                            if across
                            else {}
                        ),
                    )
                    for design in designs:
                        emit(design, writer)
        else:
            for bucket_len, design_idx, binder_len in plan:
                seed_all(sample_seed(task.seed, design_idx))
                design = backend.sample_one(
                    task,
                    design_idx=design_idx,
                    binder_len=binder_len,
                    bucket_len=bucket_len,
                    device=dev,
                )
                emit(design, writer)
        paths = writer.paths()
    if stage is not None:
        stage.finish()
    return paths
