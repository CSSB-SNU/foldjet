"""Sample ranking score of one fold's samples, computed from each sample's mmCIF.

    ranking_score = (0.8 ipTM + 0.2 pTM, or pTM for a single chain)
                    + 0.5 fraction_disordered - 100 has_clash

This is the published AlphaFold 3 ranking rule (Abramson et al. 2024, Supplementary
Section 5.9.3). ``fraction_disordered`` is the fraction of protein residues whose
relative solvent accessibility, windowed over 25 residues, exceeds 0.581
(AlphaFold-RSA); ``has_clash`` flags a polymer chain with more than 100 atoms, or
more than half of its atoms, within 1.1 A of another polymer atom.

The solvent accessibility follows DSSP's own surface calculation (Kabsch & Sander
1983; the DSSP 4 constants): probe 1.4 A, radii N 1.65, CA 1.87, C 1.76, O 1.4 and
1.8 for every other heavy atom, 401 golden-spiral dots per atom, per chain. It is
computed here, not by running DSSP; the ranking agreement with DSSP is recorded in
the release notes.

Only the ranking changes: no coordinate, pLDDT, PAE or pTM / ipTM value is touched.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy import spatial

from foldjet.data.constants import residue_names
from foldjet.data.featurise import cif as cif_text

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

#: DSSP's atom radii and probe.
_BACKBONE_RADIUS = {"N": 1.65, "CA": 1.87, "C": 1.76, "O": 1.4}
_SIDE_RADIUS = 1.8
_WATER_RADIUS = 1.4
_DOTS_N = 200


def _surface_dots(n: int = _DOTS_N) -> tuple[np.ndarray, float]:
    """DSSP's golden-section spiral of 2n + 1 unit vectors, and each dot's weight."""
    count = 2 * n + 1
    golden = (1 + math.sqrt(5.0)) / 2
    i = np.arange(-n, n + 1, dtype=np.float64)
    lat = np.arcsin(2.0 * i / count)
    lon = np.fmod(i, golden) * 2 * math.pi / golden
    dots = np.stack(
        [np.sin(lon) * np.cos(lat), np.cos(lon) * np.cos(lat), np.sin(lat)], axis=-1
    )
    return dots, 4 * math.pi / count


_DOTS, _DOT_WEIGHT = _surface_dots()


@dataclass(frozen=True)
class SampleAtoms:
    """The atoms of one sample mmCIF (first model), with each chain's type."""

    chain_id: np.ndarray  # per atom: label_asym_id
    res_id: np.ndarray  # per atom: label_seq_id (0 for a non-polymer)
    res_name: np.ndarray
    atom_name: np.ndarray
    element: np.ndarray
    coords: np.ndarray  # (n, 3)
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
        [column(f"Cartn_{axis}").astype(np.float64) for axis in "xyz"], axis=-1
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


def residue_accessibility(atoms: SampleAtoms) -> tuple[list[str], np.ndarray]:
    """Return DSSP-style accessible surface (A^2) of each complete protein residue.

    ``atoms`` is one protein chain. A residue counts only with its N, CA, C and O,
    as in DSSP; hydrogens are ignored. Returns the residue names and the areas, in
    chain order.
    """
    heavy = np.array([e not in ("H", "D") for e in atoms.element], dtype=bool)
    atoms = atoms.select(heavy)
    residues: list[tuple[str, np.ndarray]] = []
    order = dict.fromkeys(atoms.res_id.tolist())
    for res in order:
        idx = np.flatnonzero(atoms.res_id == res)
        names = atoms.atom_name[idx].tolist()
        if all(b in names for b in _BACKBONE_RADIUS):
            residues.append((str(atoms.res_name[idx[0]]), idx))
    if not residues:
        return [], np.zeros(0)
    idx = np.concatenate([i for _, i in residues])
    owner = np.concatenate([np.full(len(i), k) for k, (_, i) in enumerate(residues)])
    xyz = atoms.coords[idx]
    radius = (
        np.array([_BACKBONE_RADIUS.get(n, _SIDE_RADIUS) for n in atoms.atom_name[idx]])
        + _WATER_RADIUS
    )
    tree = spatial.cKDTree(xyz)
    reach = radius.max()
    area = np.zeros(len(residues))
    for a in range(len(xyz)):
        near = np.asarray(tree.query_ball_point(xyz[a], radius[a] + reach), dtype=int)
        offset = xyz[near] - xyz[a]
        distance = np.einsum("ij,ij->i", offset, offset)
        hit = (distance < (radius[a] + radius[near]) ** 2) & (distance > 1e-4)
        offset, others = offset[hit], radius[near][hit] ** 2
        dots = _DOTS * radius[a]
        gap = ((dots[:, None, :] - offset[None, :, :]) ** 2).sum(-1)
        free = ~(others[None, :] > gap).any(axis=1)
        area[owner[a]] += free.sum() * _DOT_WEIGHT * radius[a] ** 2
    return [name for name, _ in residues], area


def windowed_solvent_accessible_area(
    atoms: SampleAtoms, window: int = 25
) -> np.ndarray:
    """AlphaFold-RSA: per-residue relative ASA of one protein chain, windowed."""
    names, area = residue_accessibility(atoms)
    accessible = np.floor(area + 0.5)  # DSSP reports whole square angstroms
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


def rank_samples(cifs, ptm, iptm=None) -> tuple[list[dict], int | None]:
    """Return the ranking terms of every sample and the index of the best one.

    ``ptm`` / ``iptm`` hold one value per sample (``iptm`` None for a single-chain
    output). Each row is `RankingTerms.as_dict()`, or ``{"error": ...}`` when the
    sample could not be ranked; the best sample is the highest ranking_score,
    the first on a tie, None if no sample was ranked.
    """
    rows: list[dict] = []
    for k, cif in enumerate(cifs):
        try:
            ip = None if iptm is None else float(iptm[k])
            rows.append(ranking_terms(cif, float(ptm[k]), ip).as_dict())
        except Exception as e:
            _LOG.warning("ranking of sample %d failed: %s: %s", k, type(e).__name__, e)
            rows.append({"error": f"{type(e).__name__}: {e}"[:300]})
    ranked = [
        (r["ranking_score"], -k) for k, r in enumerate(rows) if "ranking_score" in r
    ]
    return rows, (-max(ranked)[1] if ranked else None)
