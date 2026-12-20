# ruff: noqa: E501
"""Manifest + motif structure -> the sampler's inputs, with FoldJet's own parsers (no AlphaFold 3 data pipeline, no biotite / gemmi).

Ported: the manifest (``settings`` / ``defaults`` / ``designs``), ``motif_str`` (fixed protein segments of ONE input chain, designable length ranges, the ``|``
placement permutations, ``seq_length``), ``motif_atoms`` (tip-atom motifs), indexed conditioning, de novo diffusion. Not yet ported -- they raise
:class:`NotPorted` rather than guess: fixed ligand chains (per-atom ligand rows need the CCD's charges and hybridisations),
``unindexed_motif_residues``, ``reseq_residues``, partial diffusion, ``is_author_naming: false``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from foldjet.design.apnovo.constants import ATOM37_ORDER, RESIDUE_ATOM37_MASK, THREE_TO_INDEX, UNK
from foldjet.design.apnovo.sampler import BUCKET, Static
from foldjet.utils import seed as seeding

ATOMS = 37
UNINDEXED_ROWS = 8  # an all-masked key block: the cross-attention of a design without unindexed motif does not depend on how many padding keys it has


class NotPorted(NotImplementedError):  # noqa: N818
    """A manifest feature the native featuriser does not cover yet."""


@dataclass(frozen=True)
class Job:
    name: str
    input_file: Path
    motif_str: str
    motif_atoms: str
    num_designs: int
    seq_length: str | None
    seed_start: int
    num_sampling_steps: int


def read_manifest(path: str | Path) -> tuple[list[Job], dict]:
    """``(jobs, raw manifest)``; relative paths resolve against the manifest's directory, as upstream's do."""
    path = Path(path)
    raw = json.loads(path.read_text())
    defaults = raw.get("defaults", {})
    jobs = []
    for i, d in enumerate(raw["designs"]):
        merged = {**defaults, **d}
        for key in ("unindexed_motif_residues", "reseq_residues", "partial_diffusion_input_file", "partial_diffusion_num_steps"):
            if merged.get(key):
                message = f"{key} is not ported to the native featuriser yet"
                raise NotPorted(message)
        if merged.get("is_author_naming", True) is False:
            message = "is_author_naming: false is not ported to the native featuriser yet"
            raise NotPorted(message)
        jobs.append(
            Job(
                name=merged.get("name", f"job{i}"), input_file=(path.parent / merged["input_file"]).resolve(), motif_str=merged["motif_str"],
                motif_atoms=merged.get("motif_atoms", "") or "", num_designs=int(merged.get("num_designs", 1)), seq_length=merged.get("seq_length"),
                seed_start=int(merged.get("seed_start", 0)), num_sampling_steps=int(merged.get("num_sampling_steps", 1000)),
            )
        )
    return jobs, raw


def _is_designable(segment: str) -> bool:
    return re.fullmatch(r"\d+(-\d+)?", segment) is not None


def resolve_motif(motif_str: str, seq_length: str | None, rng: np.random.Generator) -> str:
    """Pick the placement permutation and the linker lengths: every designable range becomes one length, the total within ``seq_length``."""
    if "|" in motif_str:
        motifs, template = motif_str.split("|")
        motif_str = template.format(*rng.permutation(motifs.split(",")))
    chains = motif_str.split("/")
    if len(chains) != 1:
        message = "only the single designable protein chain is ported (a motif_str with ligand chains needs the CCD ligand features)"
        raise NotPorted(message)
    segments = chains[0].split(",")
    fixed = 0
    ranges: dict[int, tuple[int, int]] = {}
    for i, s in enumerate(segments):
        if _is_designable(s):
            lo, hi = (int(x) for x in s.split("-")) if "-" in s else (int(s), int(s))
            ranges[i] = (lo, hi)
        else:
            fixed += len(list(_residues(s)))
    lo_sum, hi_sum = (0, 10**9)
    if seq_length:
        lo_sum, hi_sum = ((int(x) for x in seq_length.split("-"))) if "-" in seq_length else (int(seq_length),) * 2
    for _ in range(10000):
        lengths = {i: int(rng.integers(lo, hi + 1)) for i, (lo, hi) in ranges.items()}
        if lo_sum <= fixed + sum(lengths.values()) <= hi_sum:
            break
    else:
        message = f"no linker lengths give a total of {seq_length}"
        raise ValueError(message)
    return ",".join(str(lengths[i]) if i in lengths else s for i, s in enumerate(segments))


def _residues(segment: str):  # noqa: ANN202
    m = re.fullmatch(r"([A-Za-z]+)(-?\d+)(?:-(-?\d+))?", segment)
    if m is None:
        message = f"cannot read motif segment {segment!r}"
        raise ValueError(message)
    chain, a, b = m.group(1), int(m.group(2)), m.group(3)
    for r in range(a, int(b) + 1 if b is not None else a + 1):
        yield chain, r


def source_residues(path: Path):  # noqa: ANN201
    """``{(chain, res_id): (aa index, atom37 positions [37, 3], mask [37])}`` of the protein residues of the first model (author numbering)."""
    from foldjet.structure import read_structure_file  # noqa: PLC0415

    t = read_structure_file(path)
    out: dict[tuple[str, int], tuple[int, np.ndarray, np.ndarray]] = {}
    for i in range(len(t)):
        if t.element[i] in ("H", "D") or float(t.occupancy[i]) <= 0:
            continue
        key = (str(t.chain_id[i]), int(t.res_id[i]))
        slot = ATOM37_ORDER.get(str(t.atom_name[i]))
        name = str(t.res_name[i])
        if slot is None:
            continue
        if key not in out:
            out[key] = (THREE_TO_INDEX.get(name, UNK), np.zeros((ATOMS, 3), np.float32), np.zeros(ATOMS, np.int32))
        _, pos, mask = out[key]
        if not mask[slot]:
            pos[slot], mask[slot] = t.coord[i], 1
    return out


@dataclass
class Prepared:
    """One design's features before batching (numpy, unpadded rows ``length``)."""

    length: int
    source: list[tuple[str, int] | None]
    aatype: np.ndarray
    atom_mask: np.ndarray  # super-all-atom mask [L, 37]
    fixed_atom_mask: np.ndarray
    fixed_seq_mask: np.ndarray
    crop_positions: np.ndarray  # centred + rotated motif coordinates [L, 37, 3]
    residue_index: np.ndarray
    center: np.ndarray
    rotation: np.ndarray


def prepare(job: Job, design_index: int, structure: dict, seed: int) -> Prepared:
    """One design: resample the linkers (a function of ``(seed, design index)``), then upstream's ``preprocess_diffusion_input`` (centre on the motif, random rotation)."""
    rng = seeding.numpy_rng(seed, "apnovo-linkers", design_index)
    motif = resolve_motif(job.motif_str, job.seq_length, rng)
    source: list[tuple[str, int] | None] = []
    for s in motif.split(","):
        if _is_designable(s):
            source += [None] * int(s)
        else:
            source += list(_residues(s))
    length = len(source)
    aatype = np.zeros(length, np.int64)
    pos = np.zeros((length, ATOMS, 3), np.float32)
    present = np.zeros((length, ATOMS), np.int32)
    fixed_seq = np.zeros(length, np.int32)
    for i, key in enumerate(source):
        if key is None:
            continue
        if key not in structure:
            message = f"motif residue {key} not found in {job.input_file}"
            raise ValueError(message)
        aa, p, m = structure[key]
        aatype[i], pos[i], present[i], fixed_seq[i] = aa, p, m, 1
    fixed_atom = present.copy()
    fixed_atom[fixed_seq == 0] = 0
    for group in job.motif_atoms.split():
        res, atoms = group.split(":")
        ((chain, rid),) = list(_residues(res))
        i = source.index((chain, rid))
        tip = np.zeros(ATOMS, np.int32)
        for a in atoms.split(","):
            tip[ATOM37_ORDER[a]] = 1
        fixed_atom[i] *= tip
    # regular -> super-all-atom: the residue's missing atoms sit on CA (protein rows: every slot is on)
    atom_mask = np.ones((length, ATOMS), np.int32)
    ca = ATOM37_ORDER["CA"]
    saa = np.where(present[..., None] > 0, pos, pos[:, ca : ca + 1])
    # centre on the fixed motif atoms; a random rotation (upstream's apply_so3_data_augmentation)
    centering = fixed_atom if fixed_atom.any() else atom_mask
    w = (centering * atom_mask)[..., None].astype(np.float64)
    center = (saa * w).sum((0, 1), keepdims=True) / (1e-6 + (np.ones_like(saa) * w).sum((0, 1), keepdims=True))
    saa = (saa - center) * atom_mask[..., None]
    g = seeding.numpy_rng(seed, "apnovo-rotation", design_index)
    v0, v1 = g.standard_normal(3), g.standard_normal(3)
    e0 = v0 / max(1e-10, np.linalg.norm(v0))
    v1 = v1 - e0 * (v1 @ e0)
    e1 = v1 / max(1e-10, np.linalg.norm(v1))
    rot = np.stack([e0, e1, np.cross(e0, e1)])
    saa = (saa @ rot).astype(np.float32) * atom_mask[..., None]
    residue_index = np.arange(1, length + 1, dtype=np.int64)
    return Prepared(length, source, aatype * fixed_seq, atom_mask, fixed_atom, fixed_seq, (saa * fixed_atom[..., None]).astype(np.float32), residue_index, center, rot)


def batch(designs: list[Prepared], device: torch.device) -> tuple[Static, torch.Tensor, int]:
    """Pad ``B`` designs to the design bucket (64 rows) and stack them: ``(Static, initial positions, padded length)``."""
    padded = -(-max(d.length for d in designs) // BUCKET) * BUCKET
    b = len(designs)

    def stack(name: str, dtype, shape: tuple[int, ...] = ()) -> torch.Tensor:  # noqa: ANN001
        out = np.zeros((b, padded, *shape), dtype)
        for i, d in enumerate(designs):
            out[i, : d.length] = getattr(d, name)
        return torch.as_tensor(out).to(device)

    def seq(d: Prepared) -> np.ndarray:
        return np.ones(d.length, np.float32)

    seq_mask = torch.zeros(b, padded, device=device)
    for i, d in enumerate(designs):
        seq_mask[i, : d.length] = torch.as_tensor(seq(d), device=device)
    zeros = lambda *s, dt=torch.float32: torch.zeros(b, *s, dtype=dt, device=device)  # noqa: E731
    k = UNINDEXED_ROWS
    static = Static(
        atom_mask=stack("atom_mask", np.float32, (ATOMS,)), sequence_mask=seq_mask, chain_index=zeros(padded, dt=torch.long),
        residue_index=stack("residue_index", np.int64), fixed_atom_mask=stack("fixed_atom_mask", np.float32, (ATOMS,)), fixed_seq_mask=stack("fixed_seq_mask", np.float32),
        crop_cond_positions=stack("crop_positions", np.float32, (ATOMS, 3)), crop_cond_aatype=stack("aatype", np.int64), ligand_charge=zeros(padded),
        ligand_hybridization=torch.full((b, padded), -1, dtype=torch.long, device=device), unindexed_positions=zeros(k, ATOMS, 3), unindexed_atom_mask=zeros(k, ATOMS),
        unindexed_aatype=zeros(k, dt=torch.long), unindexed_aatype_mask=zeros(k), unindexed_res_id=zeros(k, dt=torch.long), unindexed_chain=zeros(k, dt=torch.long),
    )
    return static, static.crop_cond_positions.clone(), padded
