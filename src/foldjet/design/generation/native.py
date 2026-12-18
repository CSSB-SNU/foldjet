"""Unified native backbone & all-atom design generation engine (zero upstream deps).

One pipeline for RFD4-Proteina, PXDesign, and BoltzGen:
  1. Parse a plain YAML/JSON design spec (no Hydra, no OmegaConf, no Lightning).
  2. Read target structures with ``foldjet.structure`` (no biotite / atomworks / gemmi).
  3. Pad every design to ``foldjet.models.bucketing.DESIGN_TOKEN_BUCKET_SIZE`` (64 tokens)
     so variable-length binder runs share few buckets.
  4. Dispatch to a native ``DesignBackend`` built on ``foldjet_engine`` and
     ``foldjet.models.execution.capture_graph`` (one trunk graph replayed in a loop,
     never unrolled across recycle depths).
  5. Write mmCIF outputs asynchronously via ``foldjet.structure`` while the GPU samples
     the next design.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import json
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
import yaml

from foldjet.models.bucketing import DESIGN_TOKEN_BUCKET_SIZE
from foldjet.utils.seed import numpy_generator, sample_seed, seed_all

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
NATIVE_MODELS = frozenset({"rfd4"})

#: Why a model has no native path (checked against the release checkpoints, 2026-12-18).
NOT_NATIVE = {
    "pxdesign": (
        "pxdesign_v0.1.0.pt holds a design-condition embedder and a Protenix diffusion module only (732 tensors, no trunk), "
        "which no registered folding family (protenix1 has the trunk) can load"
    ),
    "boltzgen": (
        "boltzgen1_*.ckpt is BoltzGen's own design model (4739 tensors: contact conditioning, design-mask and binding-type "
        "embeddings), not the boltz2 folding family; folding a poly-G binder with a folding model is not design"
    ),
}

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
            from foldjet.design.generation import rfd4_native  # noqa: PLC0415

            register_backend("rfd4", rfd4_native.NativeRFD4Backend)
        elif key in NOT_NATIVE:
            msg = f"{key} has no native generation path: {NOT_NATIVE[key]}. Use: foldjet design generate {key} -- <its own command line>"
            raise ValueError(msg)
    if key not in _BACKENDS:
        available = ", ".join(sorted(_BACKENDS)) or "rfd4"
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
    data = json.loads(raw_text) if spec_path.suffix == ".json" else yaml.safe_load(raw_text)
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
                        cid = inc["chain"].get("id") if isinstance(inc["chain"], dict) else inc["chain"]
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

    default_steps = {"rfd4": 60, "pxdesign": 200, "boltzgen": 200}.get(model.lower(), 60)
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


_AA1_TO_AA3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}


def write_design_cif(design: GeneratedDesign, path: Path) -> Path:
    """Write a minimal valid mmCIF file directly (zero biotite/atomworks/gemmi)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    coords = design.coords_ca
    n_res = coords.shape[0]
    seq = design.sequence if len(design.sequence) == n_res else ("G" * n_res)
    chains = design.chain_ids if design.chain_ids and len(design.chain_ids) == n_res else ["A"] * n_res
    res_ids = (
        design.residue_indices
        if design.residue_indices is not None and len(design.residue_indices) == n_res
        else np.arange(1, n_res + 1, dtype=np.int32)
    )
    bfactors = (
        design.plddt
        if design.plddt is not None and len(design.plddt) == n_res
        else np.full(n_res, 100.0, dtype=np.float32)
    )

    lines = [
        f"data_{design.design_id}",
        "#",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_asym_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    atom_id = 1
    chain_to_ent: dict[str, int] = {}
    for i in range(n_res):
        ch = chains[i]
        if ch not in chain_to_ent:
            chain_to_ent[ch] = len(chain_to_ent) + 1
        ent = chain_to_ent[ch]
        comp = _AA1_TO_AA3.get(seq[i], "GLY")
        rid = int(res_ids[i])
        bf = float(bfactors[i])
        x, y, z = float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2])
        lines.append(
            f"ATOM {atom_id} C CA . {comp} {ch} {ent} {rid} ? "
            f"{x:.3f} {y:.3f} {z:.3f} 1.00 {bf:.2f} {rid} {ch} 1"
        )
        atom_id += 1
    lines.append("#")
    path.write_text("\n".join(lines) + "\n")
    return path


def run_native_generation(
    task: DesignTask,
    *,
    device: str | torch.device = "cuda",
) -> list[Path]:
    """Run the unified native generation pipeline for any registered model."""
    dev = torch.device(device)
    backend = get_backend(task.model)
    backend.load(task.weights, dev)
    target_len = backend.target_length(task)

    # Deterministic per-design binder lengths and design 64-token bucketing
    plan: list[tuple[int, int, int]] = []  # (bucket_len, design_idx, binder_len)
    for i in range(task.num_designs):
        rng = numpy_generator(sample_seed(task.seed, i))
        b_len = (
            task.binder_min_len
            if task.binder_min_len == task.binder_max_len
            else int(rng.integers(task.binder_min_len, task.binder_max_len + 1))
        )
        total_len = target_len + b_len
        b_size = ((total_len + task.bucket_size - 1) // task.bucket_size) * task.bucket_size
        plan.append((b_size, i, b_len))

    # Group by bucket so one CUDA graph serves the entire bucket back-to-back
    plan.sort(key=lambda item: (item[0], item[1]))
    task.out_dir.mkdir(parents=True, exist_ok=True)

    written: list[concurrent.futures.Future[Path]] = []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=2, thread_name_prefix="foldjet-cif"
    ) as writer:
        if hasattr(backend, "sample_batch"):
            # Group identical (bucket_len, binder_len) into batched GPU diffusion chunks
            from collections import defaultdict  # noqa: PLC0415

            groups: dict[tuple[int, int], list[int]] = defaultdict(list)
            for bucket_len, design_idx, binder_len in plan:
                groups[(bucket_len, binder_len)].append(design_idx)
            chunk_size = int(task.extra.get("batch_size", 64))
            for (bucket_len, binder_len), idxs in groups.items():
                for start in range(0, len(idxs), chunk_size):
                    sub = idxs[start : start + chunk_size]
                    seed_all(sample_seed(task.seed, sub[0]))
                    designs = backend.sample_batch(
                        task,
                        design_indices=sub,
                        binder_len=binder_len,
                        bucket_len=bucket_len,
                        device=dev,
                    )
                    for design in designs:
                        out_path = task.out_dir / f"{design.design_id}.cif"
                        written.append(writer.submit(write_design_cif, design, out_path))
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
                out_path = task.out_dir / f"{design.design_id}.cif"
                written.append(writer.submit(write_design_cif, design, out_path))
        return [fut.result() for fut in written]
