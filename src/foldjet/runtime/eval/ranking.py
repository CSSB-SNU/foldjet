"""Sample ranking score of one fold's samples, computed from each sample's mmCIF.

    ranking_score = (0.8 ipTM + 0.2 pTM, or pTM for a single chain)
                    + 0.5 fraction_disordered - 100 has_clash

This is the published AlphaFold 3 ranking rule (Abramson et al. 2024, Supplementary
Section 5.9.3). ``fraction_disordered`` is the fraction of protein residues whose
relative solvent accessibility, windowed over 25 residues, exceeds 0.581
(AlphaFold-RSA); ``has_clash`` flags a polymer chain with more than 100 atoms, or
more than half of its atoms, within 1.1 A of another polymer atom.

The solvent accessibility is DSSP's surface calculation (Kabsch & Sander 1983), as
DSSP 4.4.7 computes it (https://github.com/PDB-REDO/dssp, BSD-2-Clause, Copyright (c)
2020 NKI/AVL, Netherlands Cancer Institute; this part is a port of it, notice in
licenses/THIRD_PARTY_NOTICES.md): probe 1.4 A, radii N 1.65, CA 1.87,
C 1.76, O 1.4 and 1.8 for every other non-hydrogen atom, 401 golden-spiral dots per
atom, one chain at a time, in single precision with DSSP's order of operations, so
the whole-A^2 accessibility is DSSP's own. As AlphaFold 3 reads DSSP's output, a
non-standard residue takes alanine's maximum area. AlphaFold 3 stores the coordinates
in single precision and gives DSSP no ``disulf`` bond (its bonds are all ``covale``),
so this module reads them in single precision and ignores ``_struct_conn``.

Only the ranking changes: no coordinate, pLDDT, PAE or pTM / ipTM value is touched.
"""

# SPDX-License-Identifier: MIT AND Apache-2.0 AND BSD-2-Clause
# The ranking score and its terms (MAX_ACCESSIBLE_SURFACE_AREA,
# windowed_solvent_accessible_area, fraction_disordered, has_clash,
# get_ranking_score, the weights) follow alphafold3/model/confidences.py
# (Copyright 2024 DeepMind Technologies Limited, Apache-2.0); the DSSP surface
# calculation is BSD-2-Clause (above); the rest is MIT.
from __future__ import annotations

import base64
import dataclasses
import logging
import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import spatial

from foldjet.data.constants import residue_names
from foldjet.data.featurise import cif as cif_text
from foldjet.runtime.eval import _dssp_dots

_LOG = logging.getLogger(__name__)

#: Maximum accessible surface area per residue, Sander & Rost 1994
#: (https://doi.org/10.1002/prot.340200303).
MAX_ACCESSIBLE_SURFACE_AREA = {
    "ALA": 106.0,
    "ARG": 248.0,
    "ASN": 157.0,
    "ASP": 163.0,
    "CYS": 135.0,
    "GLN": 198.0,
    "GLU": 194.0,
    "GLY": 84.0,
    "HIS": 184.0,
    "ILE": 169.0,
    "LEU": 164.0,
    "LYS": 205.0,
    "MET": 188.0,
    "PHE": 197.0,
    "PRO": 136.0,
    "SER": 130.0,
    "THR": 142.0,
    "TRP": 227.0,
    "TYR": 222.0,
    "VAL": 142.0,
}
_DEFAULT_MAX_AREA = MAX_ACCESSIBLE_SURFACE_AREA["ALA"]

_IPTM_WEIGHT = 0.8
_FRACTION_DISORDERED_WEIGHT = 0.5
_CLASH_PENALIZATION_WEIGHT = 100.0

PROTEIN = "polypeptide(L)"
_POLYMERS_FOR_CLASHES = frozenset(
    {PROTEIN, "polyribonucleotide", "polydeoxyribonucleotide"}
)

_F32 = np.float32

#: DSSP's atom radii and probe (single precision, as DSSP declares them). The
#: backbone atoms are summed in this order, then the side chain in file order.
_BACKBONE = ("N", "CA", "C", "O")
_BACKBONE_RADIUS = {
    "N": _F32(1.65),
    "CA": _F32(1.87),
    "C": _F32(1.76),
    "O": _F32(1.4),
}
_SIDE_RADIUS = _F32(1.8)
_WATER_RADIUS = _F32(1.4)
_DOTS_N = 200


def _surface_dots(n: int = _DOTS_N) -> tuple[np.ndarray, np.ndarray]:
    """DSSP's golden-section spiral of 2n + 1 unit vectors (float32, `_dssp_dots`).

    Also returns the running single-precision sum of the dot weight: entry k is
    DSSP's surface accumulator after k free dots.
    """
    count = 2 * n + 1
    raw = base64.b64decode("".join(_dssp_dots.DOTS_FLOAT32_LE_BASE64))
    dots = np.frombuffer(raw, dtype="<f4").astype(_F32).reshape(count, 3)
    weight = _F32(4 * math.pi / count)
    running = np.add.accumulate(
        np.concatenate([[_F32(0)], np.full(count, weight, dtype=_F32)])
    )
    return dots, running


_DOTS, _SURFACE_AFTER = _surface_dots()


@dataclass(frozen=True)
class SampleAtoms:
    """The atoms of one sample mmCIF (first model), with each chain's type."""

    chain_id: np.ndarray  # per atom: label_asym_id
    res_id: np.ndarray  # per atom: label_seq_id (0 for a non-polymer)
    res_name: np.ndarray
    atom_name: np.ndarray
    element: np.ndarray
    coords: np.ndarray  # (n, 3) float32, as AlphaFold 3 stores them
    chain_types: dict[str, str]  # label_asym_id -> entity_poly.type / entity.type
    sequences: dict[str, list[str]]  # polymer label_asym_id -> residue names

    @property
    def chains(self) -> list[str]:
        """Chain ids in file order."""
        return list(self.chain_types)

    def select(self, mask: np.ndarray) -> SampleAtoms:
        """Return only the atoms where ``mask`` is set (chains without atoms dropped)."""
        kept = dict.fromkeys(self.chain_id[mask].tolist())
        return dataclasses.replace(
            self,
            chain_id=self.chain_id[mask],
            res_id=self.res_id[mask],
            res_name=self.res_name[mask],
            atom_name=self.atom_name[mask],
            element=self.element[mask],
            coords=self.coords[mask],
            chain_types={c: t for c, t in self.chain_types.items() if c in kept},
        )

    def of_types(self, types: frozenset[str] | set[str]) -> SampleAtoms:
        """Return the atoms of chains whose type is in ``types``."""
        keep = {c for c, t in self.chain_types.items() if t in types}
        return self.select(np.isin(self.chain_id, list(keep)))


def read_sample(text: str) -> SampleAtoms:
    """Return the first model's atoms of a sample mmCIF, and its chain types."""
    data = cif_text.parse(text)
    models = data.get("_atom_site.pdbx_PDB_model_num")
    n = len(data["_atom_site.label_atom_id"])
    keep = np.ones(n, dtype=bool)
    if models:
        keep = np.asarray(models) == models[0]

    def column(name: str) -> np.ndarray:
        return np.asarray(data[f"_atom_site.{name}"], dtype=object)[keep]

    seq = column("label_seq_id")
    res_id = np.array([0 if s in (".", "?") else int(s) for s in seq], dtype=np.int64)
    coords = np.stack(
        [column(f"Cartn_{axis}").astype(np.float32) for axis in "xyz"], axis=-1
    )
    asym_entity = dict(
        zip(
            data.get("_struct_asym.id", []),
            data.get("_struct_asym.entity_id", []),
            strict=True,
        )
    )
    poly_type = dict(
        zip(
            data.get("_entity_poly.entity_id", []),
            data.get("_entity_poly.type", []),
            strict=True,
        )
    )
    entity_type = dict(
        zip(data.get("_entity.id", []), data.get("_entity.type", []), strict=True)
    )
    chain_id = column("label_asym_id")
    chain_types = {}
    for chain in [*asym_entity, *dict.fromkeys(chain_id.tolist())]:
        if chain in chain_types:
            continue
        entity = asym_entity.get(chain)
        chain_types[chain] = poly_type.get(entity) or entity_type.get(entity, "")
    sequences: dict[str, list[str]] = {}
    for asym, seq_id, mon in zip(
        data.get("_pdbx_poly_seq_scheme.asym_id", []),
        data.get("_pdbx_poly_seq_scheme.seq_id", []),
        data.get("_pdbx_poly_seq_scheme.mon_id", []),
        strict=True,
    ):
        del seq_id
        sequences.setdefault(asym, []).append(mon)
    return SampleAtoms(
        chain_id=chain_id,
        res_id=res_id,
        res_name=column("label_comp_id"),
        atom_name=column("label_atom_id"),
        element=column("type_symbol"),
        coords=coords,
        chain_types=chain_types,
        sequences=sequences,
    )


def _complete_residues(
    atoms: SampleAtoms,
) -> tuple[
    list[str],
    list[int],
    list[np.ndarray],
    list[np.ndarray],
    list[tuple[np.ndarray, np.ndarray]],
]:
    """DSSP's residues of one chain: names, numbers, atoms, radii and search boxes.

    Atoms of element H are dropped; a residue without N, CA, C and O is skipped. The
    atoms of a residue are N, CA, C, O, then the side chain in file order; its box
    spans every atom (incomplete residues' too) widened by radius + 2 probe radii.
    """
    atoms = atoms.select(np.array([e != "H" for e in atoms.element], dtype=bool))
    xyz = atoms.coords.astype(_F32)
    two_water = _F32(_F32(2) * _WATER_RADIUS)
    names: list[str] = []
    numbers: list[int] = []
    parts: list[np.ndarray] = []
    radii: list[np.ndarray] = []
    boxes: list[tuple[np.ndarray, np.ndarray]] = []
    for res in sorted(set(atoms.res_id.tolist())):
        idx = np.flatnonzero(atoms.res_id == res)
        backbone: dict[str, int] = {}
        side: list[int] = []
        r = np.array(
            [_BACKBONE_RADIUS.get(n, _SIDE_RADIUS) for n in atoms.atom_name[idx]],
            dtype=_F32,
        )
        pad = (r + two_water)[:, None]
        lo, hi = (xyz[idx] - pad).min(0), (xyz[idx] + pad).max(0)
        for i, n in zip(idx.tolist(), atoms.atom_name[idx].tolist(), strict=True):
            if n in _BACKBONE_RADIUS:
                backbone[n] = i  # a repeated name keeps the last, as in DSSP
            else:
                side.append(i)
        if len(backbone) < len(_BACKBONE):
            continue
        names.append(str(atoms.res_name[idx[0]]))
        numbers.append(int(res))
        parts.append(xyz[[backbone[n] for n in _BACKBONE] + side])
        radii.append(
            np.array(
                [_BACKBONE_RADIUS[n] for n in _BACKBONE] + [_SIDE_RADIUS] * len(side),
                dtype=_F32,
            )
        )
        boxes.append((lo, hi))
    return names, numbers, parts, radii, boxes


def residue_accessibility(
    atoms: SampleAtoms,
) -> tuple[list[str], np.ndarray, list[int]]:
    """Return DSSP's accessible surface (A^2, float32) of each complete residue.

    ``atoms`` is one protein chain. A residue counts only with its N, CA, C and O,
    as in DSSP; atoms of element H are ignored. Returns the residue names, the
    areas and the residue numbers (label_seq_id), in chain order.
    """
    names, numbers, parts, radii, boxes = _complete_residues(atoms)
    if not names:
        return [], np.zeros(0, dtype=_F32), []
    lo = np.stack([b[0] for b in boxes])
    hi = np.stack([b[1] for b in boxes])
    size = hi - lo
    extent = np.maximum(np.maximum(size[:, 0], size[:, 1]), size[:, 2])
    center = (lo + hi) / _F32(2)
    every = np.concatenate(parts)
    every_rw = np.concatenate(radii).astype(np.float64) + float(_WATER_RADIUS)
    sizes = np.array([len(p) for p in parts])
    start = np.concatenate([[0], np.cumsum(sizes)])
    owner = np.repeat(np.arange(len(parts)), sizes)  # residue of each atom
    area = np.zeros(len(names), dtype=_F32)
    # One residue's atoms at a time, every elementwise step as DSSP's per-atom loop
    # (same float32 / float64 operations); only the residue's area is accumulated in
    # atom order.
    for k in range(len(names)):
        reach = extent[k] + extent
        others = np.flatnonzero(_sq3(center[k][None, :] - center) < reach * reach)
        point, radius = parts[k], radii[k]  # (A, 3), (A,)
        # the residues whose box an atom's sphere touches, per atom: (A, O)
        boxed = (
            (point[:, None, :] + radius[:, None, None] >= lo[None, others])
            & (point[:, None, :] - radius[:, None, None] <= hi[None, others])
        ).all(-1)
        pick = np.concatenate([np.arange(start[j], start[j + 1]) for j in others])
        candidate = boxed[:, np.searchsorted(others, owner[pick])]  # (A, C)
        d = radius.astype(np.float64) + float(_WATER_RADIUS)
        distance = _sq3(point[:, None, :] - every[pick][None, :, :]).astype(np.float64)
        hit = (
            candidate
            & (distance < (d[:, None] + every_rw[pick][None, :]) ** 2)
            & (distance > 0.0001)
        )
        # the (atom, neighbour) pairs that can cover a dot, grouped by atom
        atom, column = np.nonzero(hit)
        near = pick[column]
        location = every[near] - point[atom]  # (P, 3)
        limit = every_rw[near] ** 2
        probe = radius + _WATER_RADIUS  # float32
        dots = _DOTS[None, :, :] * probe[:, None, None]  # (A, 401, 3)
        covered = ~(
            limit[:, None] < _sq3(dots[atom] - location[:, None, :]).astype(np.float64)
        )  # (P, 401): the pair's neighbour covers the dot
        free = np.full(len(point), len(_DOTS))
        if len(atom):
            first = np.flatnonzero(np.r_[True, atom[1:] != atom[:-1]])
            free[atom[first]] -= np.logical_or.reduceat(covered, first, axis=0).sum(-1)
        total = _F32(0)
        for count, p in zip(free.tolist(), probe, strict=True):
            total = _F32(total + _F32(_F32(_SURFACE_AFTER[count] * p) * p))
        area[k] = total
    return names, area, numbers


def _sq3(v: np.ndarray) -> np.ndarray:
    """Squared length of float32 vectors, summed x, y, z in that order (as DSSP)."""
    return (v[..., 0] * v[..., 0] + v[..., 1] * v[..., 1]) + v[..., 2] * v[..., 2]


def windowed_solvent_accessible_area(
    atoms: SampleAtoms, window: int = 25
) -> np.ndarray:
    """AlphaFold-RSA: per-residue relative ASA of one protein chain, windowed.

    The maximum area is a standard residue's own and alanine's for any other residue,
    as AlphaFold 3 maps DSSP's residue letter.
    """
    names, area, _ = residue_accessibility(atoms)
    accessible = np.floor(area.astype(np.float64) + 0.5)  # DSSP's whole A^2
    rasa = [
        min(acc / MAX_ACCESSIBLE_SURFACE_AREA.get(name, _DEFAULT_MAX_AREA), 1.0)
        for name, acc in zip(names, accessible, strict=True)
    ]
    half = (window - 1) // 2
    padded = np.pad(rasa, (half, half), "reflect")
    return np.convolve(padded, np.ones(window), "valid") / window


def fraction_disordered(
    atoms: SampleAtoms, rasa_disorder_cutoff: float = 0.581
) -> float:
    """Fraction of protein residues that are disordered (windowed rASA > cutoff).

    Chains with the same sequence reuse the first one's values.
    """
    atoms = atoms.of_types({PROTEIN})
    rasa: list[float] = []
    by_sequence: dict[str, np.ndarray] = {}
    for chain in atoms.chains:
        sequence = "".join(
            residue_names.one_letter(n, "X") for n in atoms.sequences.get(chain, [])
        )
        if sequence and sequence in by_sequence:
            rasa.extend(by_sequence[sequence])
            continue
        try:
            values = windowed_solvent_accessible_area(
                atoms.select(atoms.chain_id == chain)
            )
        except (ValueError, RuntimeError) as e:
            _LOG.warning("chain %s: rasa calculation failed: %s", chain, e)
            continue
        by_sequence[sequence] = values
        rasa.extend(values)
    if not rasa:
        return 0.0
    return float(np.mean(np.array(rasa) > rasa_disorder_cutoff))


def has_clash(
    atoms: SampleAtoms,
    cutoff_radius: float = 1.1,
    min_clashes_for_overlap: int = 100,
    min_fraction_for_overlap: float = 0.5,
) -> bool:
    """Whether a polymer chain overlaps another polymer atom too much (see module doc).

    An atom clashes when another polymer atom of a non-adjacent residue, or of
    another chain, lies within ``cutoff_radius``.
    """
    atoms = atoms.of_types(_POLYMERS_FOR_CLASHES)
    if not atoms.chains:
        return False
    tree = spatial.cKDTree(atoms.coords)
    clashes = np.zeros(len(atoms.coords), dtype=np.int32)
    for i, near in enumerate(
        tree.query_ball_point(atoms.coords, p=2.0, r=cutoff_radius)
    ):
        for j in near:
            if (
                abs(atoms.res_id[i] - atoms.res_id[j]) > 1
                or atoms.chain_id[i] != atoms.chain_id[j]
            ):
                clashes[i] = True
                break
    for chain in atoms.chains:
        mask = atoms.chain_id == chain
        total = int(mask.sum())
        if total == 0:
            continue
        count = int((clashes * mask).sum())
        if count > min_clashes_for_overlap or count / total > min_fraction_for_overlap:
            return True
    return False


def get_ranking_score(
    ptm: float, iptm: float, fraction_disordered_: float, has_clash_: bool
) -> float:
    """Return the ranking score; ipTM NaN (a single chain) ranks by pTM."""
    if np.isnan(iptm):
        average = ptm
    else:
        average = _IPTM_WEIGHT * iptm + (1.0 - _IPTM_WEIGHT) * ptm
    return (
        average
        + _FRACTION_DISORDERED_WEIGHT * fraction_disordered_
        - _CLASH_PENALIZATION_WEIGHT * has_clash_
    )


@dataclass(frozen=True)
class RankingTerms:
    """One sample's ranking score and the terms it is made of."""

    ptm: float
    iptm: float | None
    fraction_disordered: float
    has_clash: bool
    ranking_score: float

    def as_dict(self) -> dict:
        """Return the terms JSON-ready (ipTM None for a single chain)."""
        return asdict(self)


def ranking_terms(cif: str, ptm: float, iptm: float | None) -> RankingTerms:
    """Return the ranking terms of one sample mmCIF written by FoldJet.

    ``iptm`` None or NaN, or a structure with one chain, ranks by pTM.
    """
    atoms = read_sample(cif)
    single = (
        iptm is None
        or (isinstance(iptm, float) and math.isnan(iptm))
        or len(atoms.chains) == 1
    )
    disordered = fraction_disordered(atoms)
    clash = has_clash(atoms)
    ip = float("nan") if single else float(iptm)
    score = float(get_ranking_score(float(ptm), ip, disordered, clash))
    return RankingTerms(
        float(ptm), None if single else float(iptm), disordered, clash, score
    )


#: Where `rank_samples` ranks the samples of one call: None = in the calling thread,
#: else an object with ``map(fn, iterable)`` (a process pool, `set_executor`).
_EXECUTOR: Any = None


def set_executor(executor: Any) -> None:
    """Rank the samples of each `rank_samples` call on ``executor`` (e.g. a process pool).

    The rows are the same either way: a sample's terms depend on its own mmCIF only.
    The batch worker sets one so that the DSSP surface of a seed's samples runs in
    parallel instead of on its single decode thread. None restores in-thread ranking.
    The samples' mmCIF text is written on it too (`models.io.dense_atoms`).
    """
    global _EXECUTOR  # noqa: PLW0603 - one process-wide setting
    _EXECUTOR = executor


def executor() -> Any:
    """Return the executor `set_executor` set, None for in-thread work."""
    return _EXECUTOR


def _rank_one(job: tuple[int, str, float, float | None]) -> dict:
    """One sample's `RankingTerms.as_dict()`, or ``{"error": ...}``."""
    k, cif, ptm, iptm = job
    try:
        return ranking_terms(cif, ptm, iptm).as_dict()
    except Exception as e:
        _LOG.warning("ranking of sample %d failed: %s: %s", k, type(e).__name__, e)
        return {"error": f"{type(e).__name__}: {e}"[:300]}


def rank_samples(cifs, ptm, iptm=None) -> tuple[list[dict], int | None]:
    """Return the ranking terms of every sample and the index of the best one.

    ``ptm`` / ``iptm`` hold one value per sample (``iptm`` None for a single-chain
    output). Each row is `RankingTerms.as_dict()`, or ``{"error": ...}`` when the
    sample could not be ranked; the best sample is the highest ranking_score,
    the first on a tie, None if no sample was ranked.
    """
    jobs = [
        (k, cif, float(ptm[k]), None if iptm is None else float(iptm[k]))
        for k, cif in enumerate(cifs)
    ]
    if _EXECUTOR is not None and len(jobs) > 1:
        rows = list(_EXECUTOR.map(_rank_one, jobs))
    else:
        rows = [_rank_one(job) for job in jobs]
    ranked = [
        (r["ranking_score"], -k) for k, r in enumerate(rows) if "ranking_score" in r
    ]
    return rows, (-max(ranked)[1] if ranked else None)
