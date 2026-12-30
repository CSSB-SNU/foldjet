"""Manifest + input structure -> the sampler's inputs, natively (no AlphaFold 3 data pipeline, no biotite / gemmi).

The behaviour of AP Novo's featuriser, written from its documented semantics and checked against it tensor by tensor
(``tools/design_measure/apnovo_features_parity.py`` against the upstream featuriser run in a private reference environment):

* the manifest (``defaults`` merge, ``seeds`` / ``seed_start``), ``motif_str`` (designable ranges, ``|`` placements, several chains: fixed protein chains and fixed ligand chains),
  ``seq_length``, ``motif_atoms``, ``reseq_residues``, ``unindexed_motif_residues``, ``is_author_naming``, partial diffusion;
* indexed conditioning, and the unindexed copy of every indexed motif residue (upstream always passes the motif residues of the designable chain as unindexed rows too,
  followed by the fixed ligand atoms);
* a fixed ligand chain is one token per heavy atom of its chemical component (atom order, element token, formal charge, hybridisation; see :mod:`ligand`);
* the centring on the fixed atoms and the random rotation of ``preprocess_diffusion_input``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from foldjet.models.design.generation.sampler_base import round_up, tight_rows
from foldjet.models.design.models.apnovo import ligand as ligand_lib
from foldjet.models.design.models.apnovo import mmcif
from foldjet.models.design.models.apnovo.constants import (
    ATOM37_ORDER,
    BACKBONE_ATOM37_MASK,
    THREE_TO_INDEX,
    UNK,
)
from foldjet.models.design.models.apnovo.sampler import Static
from foldjet.models.design.shared import connector
from foldjet.runtime.utils import seed as seeding

ATOMS = 37
ROW_BUCKET = (
    8  # unindexed (motif) rows are padded to a multiple of this; padding rows are inert
)
LIGAND_AATYPE_FLOOR = 21


class NotPorted(NotImplementedError):
    """A manifest feature the native featuriser does not cover."""


# ------------------------------------------------------------------------------------------------------------------ manifest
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
    reseq_residues: str = ""
    unindexed_motif_residues: str = ""
    is_author_naming: bool = True
    partial_diffusion_input_file: Path | None = None
    partial_diffusion_num_steps: int | None = None
    seeds: tuple[int, ...] | None = None

    @property
    def design_count(self) -> int:
        return len(self.seeds) if self.seeds is not None else self.num_designs

    def seed_for(self, i: int) -> int:
        return self.seeds[i] if self.seeds is not None else self.seed_start + i


def read_manifest(path: str | Path) -> tuple[list[Job], dict]:
    """``(jobs, raw manifest)``; relative paths resolve against the manifest's directory, as upstream's do."""
    path = Path(path)
    raw = json.loads(path.read_text())
    defaults = raw.get("defaults", {})
    jobs = []
    for i, d in enumerate(raw["designs"]):
        merged = {**defaults, **d}
        if "seeds" in d and "seed_start" not in d:
            merged.pop("seed_start", None)
        pd = merged.get("partial_diffusion_input_file")
        steps = merged.get("partial_diffusion_num_steps")
        if (pd is None) != (steps is None):
            message = f"job {merged.get('name', i)!r}: partial_diffusion_input_file and partial_diffusion_num_steps go together"
            raise ValueError(message)
        seeds = (
            tuple(int(s) for s in merged["seeds"])
            if merged.get("seeds") is not None
            else None
        )
        jobs.append(
            Job(
                name=merged.get("name", f"job{i}"),
                input_file=(path.parent / merged["input_file"]).resolve(),
                motif_str=merged["motif_str"],
                motif_atoms=merged.get("motif_atoms", "") or "",
                num_designs=int(merged.get("num_designs", 1)),
                seq_length=merged.get("seq_length"),
                seed_start=int(merged.get("seed_start", 0)),
                num_sampling_steps=int(merged.get("num_sampling_steps", 1000)),
                reseq_residues=merged.get("reseq_residues", "") or "",
                unindexed_motif_residues=merged.get("unindexed_motif_residues", "")
                or "",
                is_author_naming=bool(merged.get("is_author_naming", True)),
                partial_diffusion_input_file=(path.parent / pd).resolve()
                if pd
                else None,
                partial_diffusion_num_steps=int(steps) if steps else None,
                seeds=seeds,
            )
        )
    return jobs, raw


# ------------------------------------------------------------------------------------------------------------------ strings
ResTuple = tuple[str, int]


def split_chain(segment: str) -> tuple[str, str]:
    """``"AA12"`` -> ``("AA", "12")``, ``"A5-10"`` -> ``("A", "5-10")``."""
    if not segment:
        message = "empty chain segment"
        raise ValueError(message)
    i = 0
    while i < len(segment) and segment[i].isalpha():
        i += 1
    chain, res = segment[:i], segment[i:]
    if any(c.isalpha() for c in res):
        message = f'chain segment must look like "AA12" or "A5-10", got {segment}'
        raise ValueError(message)
    return chain, res


def ints(value: str) -> tuple[int, ...]:
    m = re.fullmatch(r"(-?\d+)(?:-(-?\d+))?", value)
    if m is None:
        message = f"cannot read residue numbers {value!r}"
        raise ValueError(message)
    lo, hi = int(m.group(1)), m.group(2)
    return tuple(range(lo, int(hi) + 1)) if hi is not None else (lo,)


def residue_pairs(residues: str):
    if not residues:
        return
    for part in residues.split(","):
        chain, res = split_chain(part)
        for r in ints(res):
            yield chain, r


def is_designable_segment(s: str) -> bool:
    return s[0].isnumeric()


def is_designable_chain(c: str) -> bool:
    return any(is_designable_segment(s) for s in c.split(","))


def _valid_sampled(motif: str) -> bool:
    if "|" in motif:
        return False
    return not any(
        is_designable_segment(s) and "-" in s
        for chain in motif.split("/")
        for s in chain.split(",")
    )


def _sample_sum(
    mins: dict[int, int],
    maxs: dict[int, int],
    rng: np.random.Generator,
    min_sum: int | None,
    max_sum: int | None,
) -> dict[int, int]:
    """Uniform in the ranges conditioned on the total (rejection sampling in increasing flexibility, the last part clipped): upstream's sampler."""
    min_sum = sum(mins.values()) if min_sum is None else min_sum
    max_sum = sum(maxs.values()) if max_sum is None else max_sum
    if not (0 <= min_sum <= max_sum):
        message = f"require 0 <= min_sum ({min_sum}) <= max_sum ({max_sum})"
        raise ValueError(message)
    if sum(mins.values()) > max_sum or sum(maxs.values()) < min_sum:
        message = f"cannot sample values in [{min_sum}, {max_sum}]: the possible range is [{sum(mins.values())}, {sum(maxs.values())}]"
        raise ValueError(message)
    order = sorted(mins, key=lambda i: maxs[i] - mins[i])
    while True:
        total, lengths = 0, {}
        for n, key in enumerate(order):
            lo, hi = mins[key], maxs[key]
            if n == len(order) - 1:
                lo, hi = max(lo, min_sum - total), min(hi, max_sum - total)
                if lo > hi:
                    total = -1
                    break
            lengths[key] = int(rng.integers(lo, hi + 1))
            total += lengths[key]
        if min_sum <= total <= max_sum:
            return lengths


def sample_designable_lengths(
    motif: str, rng: np.random.Generator, seq_length: str | None
) -> str:
    if _valid_sampled(motif):
        return motif
    if sum(is_designable_chain(c) for c in motif.split("/")) != 1:
        message = "the motif must have exactly 1 designable chain"
        raise ValueError(message)
    if "|" in motif:
        motifs, motif = motif.split("|")
        motif = motif.format(*rng.permutation(motifs.split(",")))
    min_sum = max_sum = None
    if seq_length:
        min_sum, max_sum = (
            (int(x) for x in seq_length.split("-"))
            if "-" in seq_length
            else (int(seq_length),) * 2
        )
    chains = []
    for chain in motif.split("/"):
        if is_designable_chain(chain):
            segs = chain.split(",")
            span: dict[int, tuple[int, int]] = {}
            for i, s in enumerate(segs):
                if is_designable_segment(s):
                    span[i] = (
                        tuple(int(x) for x in s.split("-"))
                        if "-" in s
                        else (int(s), int(s))
                    )  # type: ignore[assignment]
                else:
                    n = len(list(residue_pairs(s)))
                    span[i] = (n, n)
            got = _sample_sum(
                {k: v[0] for k, v in span.items()},
                {k: v[1] for k, v in span.items()},
                rng,
                min_sum,
                max_sum,
            )
            for i, n in got.items():
                if is_designable_segment(segs[i]):
                    segs[i] = str(n)
            chains.append(",".join(segs))
        else:
            chains.append(chain)
    return "/".join(chains)


def processed_motif(motif: str) -> str:
    """Upstream's ``get_processed_motif_str``: the ``|`` placeholders filled in the listed (not permuted) order."""
    if "|" in motif:
        motifs, template = motif.split("|")
        return template.format(*motifs.split(","))
    return motif


def extract_motifs(motif: str) -> str:
    """The fixed segments of the designable chain(s)."""
    out = []
    for chain in motif.split("/"):
        if is_designable_chain(chain):
            out += [s for s in chain.split(",") if not is_designable_segment(s)]
    return ",".join(out)


def _runs(ids: list[int]) -> list[str]:
    out, start, prev = [], None, None
    for i in ids:
        if start is None:
            start = i
        elif i - prev > 1:
            out.append(f"{start}" if start == prev else f"{start}-{prev}")
            start = i
        prev = i
    if start is not None:
        out.append(f"{start}" if start == prev else f"{start}-{prev}")
    return out


def renumber_motif(motif: str, mapping: dict[ResTuple, ResTuple]) -> str:
    """Replace residue ids of a motif string through ``mapping`` (author -> internal)."""
    if not motif:
        return motif

    def segment(s: str) -> str:
        ch, res = split_chain(s)
        new = [mapping[(ch, int(r))] for r in res.split("-")]
        if len({c for c, _ in new}) > 1:
            message = f"segment {s} maps to several chains: {new}"
            raise ValueError(message)
        return new[0][0] + "-".join(str(r) for _, r in new)

    prefix = None
    if "|" in motif:
        prefix, motif = motif.split("|")
        prefix = ",".join(segment(s) for s in prefix.split(","))
    out = "/".join(
        ",".join(segment(s) if s[0].isalpha() else s for s in c.split(","))
        for c in motif.split("/")
    )
    return f"{prefix}|{out}" if prefix else out


def renumber_atoms(motif_atoms: str, mapping: dict[ResTuple, ResTuple]) -> str:
    if not motif_atoms:
        return ""
    out = []
    for token in motif_atoms.split():
        res, atoms = token.split(":")
        ch, r = split_chain(res)
        nc, nr = mapping[(ch, int(r))]
        out.append(f"{nc}{nr}:{atoms}")
    return " ".join(out)


# ------------------------------------------------------------------------------------------------------------------ structure
@dataclass
class Residue:
    chain: str
    res_id: int
    name: str
    atoms: dict[str, np.ndarray]  # atom name -> xyz (first occurrence)
    polymer: bool


@dataclass
class Structure:
    """Residues of the first model in file order, with the internal (label) numbering AlphaFold 3's structure class uses and the author numbering mapped onto it."""

    residues: list[Residue]
    auth_to_internal: dict[ResTuple, ResTuple]
    components: ligand_lib.ComponentSource
    index: dict[ResTuple, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.index = {(r.chain, r.res_id): i for i, r in enumerate(self.residues)}

    def chain_kind(self, chain: str) -> str | None:
        for r in self.residues:
            if r.chain == chain:
                return "protein" if r.polymer else "ligand"
        return None

    def chain_residues(self, chain: str) -> list[Residue]:
        return [r for r in self.residues if r.chain == chain]


def read_structure(
    path: str | Path, components: ligand_lib.ComponentSource | None = None
) -> Structure:
    path = Path(path)
    s = mmcif.read_atom_site(path)
    residues: list[Residue] = []
    auth: dict[ResTuple, ResTuple] = {}
    last = None
    for i in range(len(s)):
        polymer = bool(s.seq[i] > 0)
        res_id = int(s.seq[i]) if polymer else 1
        key = (str(s.chain[i]), res_id, str(s.comp[i]), int(s.auth_seq[i]))
        if key != last:
            residues.append(Residue(key[0], res_id, key[2], {}, polymer))
            auth[(str(s.auth_chain[i]), int(s.auth_seq[i]))] = (key[0], res_id)
            last = key
        residues[-1].atoms.setdefault(str(s.atom[i]), s.xyz[i])
    own: dict[str, dict[str, list[str]]] = {}
    for block in mmcif.read_blocks(path).values():
        own.update(ligand_lib.split_components(block))
    source = components if components is not None else ligand_lib.ComponentSource()
    return Structure(residues, auth, source.for_file(own))


def atom37_of(residue: Residue) -> tuple[int, np.ndarray, np.ndarray]:
    """``(aatype, [37, 3], [37])`` of a protein residue: slots of the atom37 order, atoms outside it dropped."""
    pos = np.zeros((ATOMS, 3), np.float32)
    mask = np.zeros(ATOMS, np.int32)
    for name, xyz in residue.atoms.items():
        slot = ATOM37_ORDER.get(name)
        if slot is not None and not mask[slot]:
            pos[slot], mask[slot] = xyz, 1
    return THREE_TO_INDEX.get(residue.name, UNK), pos, mask


# ------------------------------------------------------------------------------------------------------------------ residue map
@dataclass
class Token:
    """One row of the design: a protein residue / ligand atom of the input (``source``), or a designable residue (``source is None``)."""

    source: ResTuple | None
    ligand_atom: str | None
    target_chain: int  # 1-based chain number of the design
    target_res: int
    reseq: bool = False


def residue_map(motif: str, struct: Structure, reseq: str) -> list[Token]:
    tokens: list[Token] = []
    for c, chain in enumerate(motif.split("/"), start=1):
        nxt = 1
        segs = chain.split(",")
        if any(
            not is_designable_segment(s)
            and struct.chain_kind(split_chain(s)[0]) == "ligand"
            for s in segs
        ):
            if "," in chain or "-" in chain:
                message = (
                    "ligand chains of the design must hold a single source residue"
                )
                raise ValueError(message)
            nxt = 0
        for s in segs:
            if is_designable_segment(s):
                n = int(s)
                tokens += [Token(None, None, c, nxt + k) for k in range(n)]
                nxt += n
                continue
            ch, res = split_chain(s)
            kind = struct.chain_kind(ch)
            if kind == "protein":
                ids = list(ints(res))
                tokens += [Token((ch, r), None, c, nxt + k) for k, r in enumerate(ids)]
                nxt += len(ids)
            elif kind == "ligand":
                residue = struct.chain_residues(ch)[0]
                block = struct.components.record(residue.name)
                names = ligand_lib.heavy_atom_names(block)
                tokens += [
                    Token((ch, int(res)), a, c, nxt + k) for k, a in enumerate(names)
                ]
                nxt += len(names)
            else:
                message = f"segment {s} is neither protein nor ligand"
                raise ValueError(message)
    wanted = list(residue_pairs(reseq))
    for t in tokens:
        if t.source is not None and t.ligand_atom is None and t.source in wanted:
            t.reseq = True
    return tokens


# ------------------------------------------------------------------------------------------------------------------ features
@dataclass
class Raw:
    """Upstream's ``DiffusionInput`` before preprocessing, ``L`` real rows and ``U`` real unindexed rows."""

    aatype: np.ndarray  # [L]
    atom_positions: np.ndarray  # [L, 37, 3]
    atom_mask: np.ndarray  # [L, 37]
    chain_index: np.ndarray
    residue_index: np.ndarray
    is_ligand: np.ndarray
    fixed_atom_mask: np.ndarray
    fixed_seq_mask: np.ndarray
    crop_positions: np.ndarray
    crop_aatype: np.ndarray
    ligand_charge: np.ndarray
    ligand_hybridization: np.ndarray
    ligand_atom: list[str | None]
    u_positions: np.ndarray  # [U, 37, 3]
    u_mask: np.ndarray
    u_aatype: np.ndarray
    u_aatype_mask: np.ndarray
    u_res_id: np.ndarray
    u_chain: np.ndarray
    tokens: list[Token] = field(default_factory=list)


def _ligand_rows(struct: Structure, chain: str) -> ligand_lib.LigandAtoms:
    residue = struct.chain_residues(chain)[0]
    return ligand_lib.ligand_atoms(
        residue.name, residue.atoms, struct.components.record(residue.name)
    )


def _atom_mask(motif_atoms: str, rows: dict[ResTuple, int]) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    for token in motif_atoms.split():
        res, atoms = token.split(":")
        ch, r = split_chain(res)
        i = rows[(ch, int(r))]
        m = out.setdefault(i, np.zeros(ATOMS, np.int64))
        for a in atoms.split(","):
            m[ATOM37_ORDER[a]] = 1
    return out


def featurize(
    sampled: str,
    struct: Structure,
    *,
    motif_atoms: str,
    reseq: str,
    unindexed: str,
    motif_for_unindexed: str,
    partial: Structure | None = None,
) -> Raw:
    """Upstream's ``to_diffusion_input`` (``max_num_res`` unpadded). ``sampled``/``motif_atoms``/``reseq``/``unindexed`` are in internal numbering."""
    tokens = residue_map(sampled, struct, reseq)
    n = len(tokens)
    aatype = np.zeros(n, np.int64)
    pos = np.zeros((n, ATOMS, 3), np.float64)
    amask = np.ones((n, ATOMS), np.int64)
    fixed_atom = np.zeros((n, ATOMS), np.int64)
    fixed_seq = np.zeros(n, np.int64)
    crop = np.zeros((n, ATOMS, 3), np.float64)
    crop_aa = np.zeros(n, np.int64)
    is_lig = np.zeros(n, np.int64)
    charge = np.zeros(n, np.int64)
    hyb = np.full(n, -1, np.int64)
    atom_names: list[str | None] = [None] * n
    chain = np.array([t.target_chain for t in tokens], np.int64)
    resi = np.array([t.target_res for t in tokens], np.int64)

    # fixed protein residues (and reseq residues: their atoms first, trimmed below)
    for i, t in enumerate(tokens):
        if t.source is None or t.ligand_atom is not None:
            continue
        if t.source not in struct.index:
            message = f"motif residue {t.source} not found in the input structure"
            raise ValueError(message)
        aa, p, m = atom37_of(struct.residues[struct.index[t.source]])
        fixed_seq[i], fixed_atom[i], crop[i], crop_aa[i] = 1, m, p, aa
        pos[i], amask[i], aatype[i] = p, m, aa
    # fixed ligand chains
    ligand_tokens = [i for i, t in enumerate(tokens) if t.ligand_atom is not None]
    done: list[str] = []
    for i in ligand_tokens:
        ch = tokens[i].source[0]
        if ch in done:
            continue
        done.append(ch)
        rows = [j for j in ligand_tokens if tokens[j].source[0] == ch]
        lig = _ligand_rows(struct, ch)
        if len(rows) != len(lig.names):
            message = (
                f"ligand chain {ch}: {len(rows)} tokens for {len(lig.names)} atoms"
            )
            raise ValueError(message)
        for k, j in enumerate(rows):
            pos[j] = 0
            pos[j, 0] = lig.xyz[k]
            amask[j] = 0
            amask[j, 0] = lig.mask[k]
            aatype[j] = lig.aatype[k]
            is_lig[j] = 1
            fixed_atom[j] = amask[j]
            fixed_seq[j] = 1
            charge[j], hyb[j] = lig.charge[k], lig.hybridization[k]
            crop[j] = pos[j]
            crop_aa[j] = lig.aatype[k]
            atom_names[j] = lig.names[k]
    # protein-token index of every source residue
    rows_of = {
        t.source: i
        for i, t in enumerate(tokens)
        if t.source is not None and t.ligand_atom is None
    }
    # reseq: backbone only, aatype 0 (indexed mode; unindexed mode applies it to the unindexed rows)
    use_unindexed = bool(unindexed)
    if motif_atoms and not use_unindexed:
        for i, m in _atom_mask(motif_atoms, rows_of).items():
            fixed_atom[i] *= m
            crop[i] *= m[:, None]
            pos[i] *= m[:, None]
    if reseq and not use_unindexed:
        for ch, r in residue_pairs(reseq):
            i = rows_of[(ch, r)]
            fixed_seq[i] = 0
            fixed_atom[i] *= BACKBONE_ATOM37_MASK
            crop[i] *= BACKBONE_ATOM37_MASK[:, None]
            crop_aa[i] = 0
            aatype[i] = 0
            pos[i] *= BACKBONE_ATOM37_MASK[:, None]
    # the unindexed rows
    motif_residues = unindexed or extract_motifs(processed_motif(motif_for_unindexed))
    u_pos = u_mask = u_aa = u_aam = u_res = u_chain = None
    if motif_residues:
        umap = residue_map(motif_residues, struct, reseq)
        prot = [t for t in umap if t.ligand_atom is None and t.source is not None]
        ligs = [i for i in range(n) if is_lig[i]]
        k = len(prot) + len(ligs)
        u_pos = np.zeros((k, ATOMS, 3), np.float64)
        u_mask = np.zeros((k, ATOMS), np.int64)
        u_aa = np.zeros(k, np.int64)
        u_aam = np.zeros(k, np.int64)
        u_res = np.zeros(k, np.int64)
        u_chain = np.zeros(k, np.int64)
        chain_ids = sorted({t.source[0] for t in prot})
        urow = {}
        for j, t in enumerate(prot):
            if t.source not in struct.index:
                message = f"unindexed motif residue {t.source} not found in the input structure"
                raise ValueError(message)
            aa, p, m = atom37_of(struct.residues[struct.index[t.source]])
            u_pos[j], u_mask[j], u_aa[j], u_aam[j] = p, m, aa, 1
            u_res[j], u_chain[j] = t.source[1], chain_ids.index(t.source[0]) + 1
            urow[t.source] = j
        if motif_atoms:
            for j, m in _atom_mask(motif_atoms, urow).items():
                u_pos[j] *= m[:, None]
                u_mask[j] = m
        if reseq:
            for ch, r in residue_pairs(reseq):
                j = urow[(ch, r)]
                u_mask[j] *= BACKBONE_ATOM37_MASK
                u_pos[j] *= BACKBONE_ATOM37_MASK[:, None]
                u_aa[j], u_aam[j] = 0, 0
        for q, i in enumerate(ligs):
            j = len(prot) + q
            u_pos[j], u_mask[j], u_aa[j], u_aam[j] = pos[i], amask[i], aatype[i], 1
    if u_pos is None:
        u_pos = np.zeros((0, ATOMS, 3))
        u_mask = np.zeros((0, ATOMS), np.int64)
        u_aa = u_aam = u_res = u_chain = np.zeros(0, np.int64)

    raw = Raw(
        aatype,
        pos,
        amask,
        chain,
        resi,
        is_lig,
        fixed_atom,
        fixed_seq,
        crop,
        crop_aa,
        charge,
        hyb,
        atom_names,
        u_pos,
        u_mask,
        u_aa,
        u_aam,
        u_res,
        u_chain,
        tokens,
    )
    if partial is not None:
        _apply_partial(
            raw,
            partial,
            struct,
            motif_atoms=motif_atoms,
            reseq=reseq,
            use_unindexed=use_unindexed,
        )
    return raw


def _kabsch(
    source: np.ndarray, target: np.ndarray, src_mask: np.ndarray, fixed: np.ndarray
) -> np.ndarray:
    """Rigidly align the partial-diffusion atoms onto the motif atoms (fixed ones): rotation by SVD when >= 3 fixed atoms, else a translation."""
    n = int(fixed.sum())
    if n == 0 or not src_mask.any():
        return source
    s, t = source.astype(np.float64), target.astype(np.float64)
    sf, tf = s[fixed], t[fixed]
    sc, tc = sf.mean(0), tf.mean(0)
    out = np.zeros_like(s)
    if n >= 3:
        u, _, vt = np.linalg.svd((sf - sc).T @ (tf - tc))
        rot = u @ np.diag([1.0, 1.0, float(np.sign(np.linalg.det(u @ vt)))]) @ vt
        out[src_mask] = (s[src_mask] - sc) @ rot + tc
    else:
        out[src_mask] = s[src_mask] + (tc - sc)
    return out.astype(source.dtype)


def _tokenize_structure(
    struct: Structure,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[ResTuple]]:
    """Tokens of a whole structure (protein residues, ligand atoms) in chain order: ``aatype, atom37 positions, atom37 mask`` -- upstream's ``Protein.from_structure``."""
    aa, pos, mask, keys = [], [], [], []
    seen: list[str] = []
    for r in struct.residues:
        if r.chain in seen and not r.polymer:
            continue
        if r.polymer:
            a, p, m = atom37_of(r)
            (
                aa.append(a),
                pos.append(p),
                mask.append(m),
                keys.append((r.chain, r.res_id)),
            )
        else:
            seen.append(r.chain)
            lig = _ligand_rows(struct, r.chain)
            for k in range(len(lig.names)):
                p, m = np.zeros((ATOMS, 3), np.float32), np.zeros(ATOMS, np.int32)
                p[0], m[0] = lig.xyz[k], lig.mask[k]
                (
                    aa.append(int(lig.aatype[k])),
                    pos.append(p),
                    mask.append(m),
                    keys.append((r.chain, r.res_id)),
                )
    return (
        np.array(aa, np.int64),
        np.array(pos, np.float64),
        np.array(mask, np.int64),
        keys,
    )


def _apply_partial(
    raw: Raw,
    partial: Structure,
    struct: Structure,
    *,
    motif_atoms: str,
    reseq: str,
    use_unindexed: bool,
) -> None:
    aa, pos, mask, _ = _tokenize_structure(partial)
    n = len(raw.aatype)
    if len(aa) != n:
        message = (
            f"the partial-diffusion structure has {len(aa)} tokens, the design {n}"
        )
        raise ValueError(message)
    target_mask = raw.atom_mask.copy()
    fixed = (raw.fixed_atom_mask * target_mask * mask).astype(bool)
    aligned = _kabsch(pos, raw.atom_positions, mask.astype(bool), fixed)
    raw.atom_positions = aligned
    raw.aatype = aa
    raw.atom_mask = mask
    # partial diffusion keeps every atom and the sequence of motif / reseq residues (no trimming of the starting structure); the conditioning masks stay as built
    del motif_atoms, reseq, use_unindexed, struct


# ------------------------------------------------------------------------------------------------------------------ preprocessing
def regular_to_super_all_atom(
    pos: np.ndarray, mask: np.ndarray, is_ligand: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Missing atoms of a protein row sit on its CA (and count as present when the CA is); ligand rows are left as they are."""
    ca = ATOM37_ORDER["CA"]
    place = np.repeat(pos[:, ca : ca + 1], ATOMS, axis=1)
    new_pos = pos * mask[..., None] + place * (1 - mask[..., None])
    new_mask = mask + mask[:, ca : ca + 1] * (1 - mask)
    lig = is_ligand.astype(bool)
    return np.where(lig[:, None, None], pos, new_pos), np.where(
        lig[:, None], mask, new_mask
    )


@dataclass
class Prepared:
    """One design after preprocessing (upstream's ``preprocess_diffusion_input``), unpadded."""

    length: int
    raw: Raw
    atom_mask: np.ndarray  # super-all-atom mask [L, 37]
    positions: np.ndarray  # centred + rotated, zeroed outside the fixed atoms unless partial diffusion [L, 37, 3]
    crop_positions: np.ndarray
    crop_aatype: np.ndarray
    u_positions: np.ndarray
    center: np.ndarray
    rotation: np.ndarray
    sampled_motif: str
    partial: bool


def random_rotation(seed: int, design: int) -> np.ndarray:
    g = seeding.numpy_rng(seed, "apnovo-rotation", design)
    v0, v1 = g.standard_normal(3), g.standard_normal(3)
    e0 = v0 / max(1e-10, np.linalg.norm(v0))
    v1 = v1 - e0 * (v1 @ e0)
    e1 = v1 / max(1e-10, np.linalg.norm(v1))
    return np.stack([e0, e1, np.cross(e0, e1)])


def preprocess(
    raw: Raw, rotation: np.ndarray, *, zero_all_nonfixed: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Centre on the fixed atoms (all atoms when none are fixed), rotate; the unindexed rows get the same transform."""
    saa, saa_mask = regular_to_super_all_atom(
        raw.atom_positions, raw.atom_mask, raw.is_ligand
    )
    centering = raw.fixed_atom_mask if raw.fixed_atom_mask.any() else saa_mask
    w = (centering * saa_mask)[..., None].astype(np.float64)
    center = (saa * w).sum((0, 1)) / (1e-6 + (np.ones_like(saa) * w).sum((0, 1)))
    saa = (saa - center) * saa_mask[..., None]
    saa = (saa @ rotation) * saa_mask[..., None]
    if zero_all_nonfixed:
        saa = saa * raw.fixed_atom_mask[..., None]
    crop = saa * raw.fixed_atom_mask[..., None]
    crop_aa = raw.aatype * raw.fixed_seq_mask
    upos = ((raw.u_positions - center) @ rotation) * raw.u_mask[..., None]
    return saa, saa_mask, crop, crop_aa, upos, center


def prepare(
    job: Job,
    design_index: int,
    struct: Structure,
    seed: int,
    partial: Structure | None = None,
    *,
    rotation: np.ndarray | None = None,
    sampled: str | None = None,
) -> Prepared:
    """One design: resample the linkers with ``default_rng(seed of the design)`` as upstream, build the features, preprocess.

    ``rotation`` and ``sampled`` exist for the comparison with the reference featuriser; normally the rotation is a function of ``(seed, design index)``.
    """
    design_seed = job.seed_for(design_index)
    to_internal = struct.auth_to_internal if job.is_author_naming else None
    motif = (
        job.motif_str
        if to_internal is None
        else renumber_motif(job.motif_str, to_internal)
    )
    atoms = (
        job.motif_atoms
        if to_internal is None
        else renumber_atoms(job.motif_atoms, to_internal)
    )
    reseq = (
        job.reseq_residues
        if to_internal is None
        else renumber_motif(job.reseq_residues, to_internal)
    )
    unindexed = (
        job.unindexed_motif_residues
        if to_internal is None
        else renumber_motif(job.unindexed_motif_residues, to_internal)
    )
    if sampled is None:
        rng = seeding.default_rng(
            design_seed
        )  # upstream's own value for this design, not a child of it
        sampled = sample_designable_lengths(motif, rng, job.seq_length)
        sampled = _drop_missing(sampled, struct)
    raw = featurize(
        sampled,
        struct,
        motif_atoms=atoms,
        reseq=reseq,
        unindexed=unindexed,
        motif_for_unindexed=motif,
        partial=partial,
    )
    rot = random_rotation(seed, design_index) if rotation is None else rotation
    saa, saa_mask, crop, crop_aa, upos, center = preprocess(
        raw, rot, zero_all_nonfixed=partial is None
    )
    return Prepared(
        len(raw.aatype),
        raw,
        saa_mask.astype(np.int32),
        saa.astype(np.float32),
        crop.astype(np.float32),
        crop_aa,
        upos.astype(np.float32),
        center,
        rot,
        sampled,
        partial is not None,
    )


def _drop_missing(sampled: str, struct: Structure) -> str:
    """Residues of a motif segment the input structure does not resolve are removed from the motif string."""
    chains = []
    for chain in sampled.split("/"):
        segs = []
        for s in chain.split(","):
            if is_designable_segment(s):
                segs.append(s)
                continue
            ch, res = split_chain(s)
            keep = [r for r in ints(res) if (ch, r) in struct.index]
            segs.append(",".join(ch + x for x in _runs(keep)))
        chains.append(",".join(segs))
    return "/".join(chains)


# ------------------------------------------------------------------------------------------------------------------ batching
def batch(
    designs: list[Prepared],
    device: torch.device,
    *,
    pinned: bool = False,
    tight: bool | None = None,
) -> tuple[Static, torch.Tensor, torch.Tensor, int]:
    """Pad ``B`` designs to the tight extent (a multiple of 8 rows; the design bucket of 64 when ``tight`` is off) and their motif rows to a multiple of 8, and stack them: ``(Static, initial positions, initial aatype, padded length)``; ``pinned``: the uploads go through pinned memory and do not wait (the host thread that builds the next batch must not wait for the card to finish the previous one); the initial state is what ``preprocess_diffusion_input`` hands to the sampler (the motif for a de novo run, the aligned input structure for partial diffusion)."""
    padded = tight_rows(
        max(d.length for d in designs),
        tight=connector.tight_extent_on() if tight is None else tight,
    )  # the rows past a design's length are inert (the engine's ``apnovo`` module): rows to a multiple of 8, not the 64 bucket (``design.tight_extent=0`` or ``tight=False``: the bucket)
    k = max(ROW_BUCKET, round_up(max(len(d.raw.u_aatype) for d in designs), ROW_BUCKET))
    b = len(designs)

    def up(a: np.ndarray) -> torch.Tensor:
        t = torch.as_tensor(a)
        return t.pin_memory().to(device, non_blocking=True) if pinned else t.to(device)

    def rows(
        name: str, dtype, shape: tuple[int, ...] = (), *, source=lambda d: d, size=None
    ) -> torch.Tensor:
        out = np.zeros((b, size or padded, *shape), dtype)
        for i, d in enumerate(designs):
            v = getattr(source(d), name)
            out[i, : len(v)] = v
        return up(out)

    seq_mask = np.zeros((b, padded), np.float32)
    hyb = np.zeros((b, padded), np.int64)
    for i, d in enumerate(designs):
        seq_mask[i, : d.length] = 1
        hyb[i, : d.length] = d.raw.ligand_hybridization
    raw = lambda n, dt, sh=(), size=None: rows(
        n, dt, sh, source=lambda d: d.raw, size=size
    )
    static = Static(
        atom_mask=rows("atom_mask", np.float32, (ATOMS,)),
        sequence_mask=up(seq_mask),
        chain_index=raw("chain_index", np.int64),
        residue_index=raw("residue_index", np.int64),
        fixed_atom_mask=raw("fixed_atom_mask", np.float32, (ATOMS,)),
        fixed_seq_mask=raw("fixed_seq_mask", np.float32),
        crop_cond_positions=rows("crop_positions", np.float32, (ATOMS, 3)),
        crop_cond_aatype=rows("crop_aatype", np.int64),
        ligand_charge=raw("ligand_charge", np.float32),
        ligand_hybridization=up(hyb),
        unindexed_positions=rows("u_positions", np.float32, (ATOMS, 3), size=k),
        unindexed_atom_mask=raw("u_mask", np.float32, (ATOMS,), size=k),
        unindexed_aatype=raw("u_aatype", np.int64, size=k),
        unindexed_aatype_mask=raw("u_aatype_mask", np.float32, size=k),
        unindexed_res_id=raw("u_res_id", np.int64, size=k),
        unindexed_chain=raw("u_chain", np.int64, size=k),
    )
    return (
        static,
        rows("positions", np.float32, (ATOMS, 3)),
        rows("aatype", np.int64, source=lambda d: d.raw),
        padded,
    )
