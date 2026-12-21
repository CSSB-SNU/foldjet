# ruff: noqa: E501, D102, D103, C408, PT018, CPY001, T201, PLC0415, FBT001, SLF001, PLR2004, PLR0913, ANN001, ANN202, ANN204, D101, D107, ERA001
"""Training examples of AlphaProtein Novo: structure shards or a synthetic generator, motif conditioning, the forward noising of both tracks, batching.

What is ASSUMED (nothing of it is public: the release is inference code only, see ``docs/guides/DESIGN.md`` "AlphaProtein Novo training"):

* the data are protein chains as atom37 arrays (``prepare`` writes them from mmCIF with the native reader of :mod:`foldjet.design.apnovo.features`), one contiguous
  crop of at most ``length`` residues per example;
* the conditioning: with probability ``p_no_motif`` none, else 1..``max_segments`` contiguous motif segments of 1..``max_segment`` residues (at most
  ``max_motif_fraction`` of the crop) whose atoms (all atoms, or backbone + CB with probability ``1 - p_side_chain``) and residue types are fixed; with probability
  ``p_unindexed`` the segments are *unindexed*: they are taken out of the indexed rows and handed to the model as motif rows (``rows`` of them, atoms as they are,
  original residue numbers) -- the model has to place them;
* the structure is centred on the motif (all atoms when there is none) and rotated by a uniform random rotation -- upstream's ``preprocess_diffusion_input`` /
  ``apply_so3_data_augmentation``, which is released;
* the diffusion time is shared by the two tracks, ``t ~ LogNormal(1.7, 2.0)`` clipped to ``[0.01, 100]`` (the sampler's timestep distribution and
  ``masked_sequence_alpha``'s own parameters, both released); structure: ``x_t = x_0 + t * eps`` on every atom (the sampler also noises the motif atoms to the
  current level); sequence: every free residue is masked with probability ``1 - alpha(t)`` (``alpha`` is the released unmasking schedule), residues of the
  fixed motif keep their type.

Every example and every batch is a pure function of ``(seed, batch index)`` (:mod:`foldjet.utils.seed`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from foldjet.design.apnovo.constants import ATOM37_ORDER, RESIDUE_ATOM37_MASK
from foldjet.design.apnovo.sampler import MASK_TOKEN, SamplingConfig, sequence_alpha
from foldjet.utils import seed as seeding

ATOMS = 37
CA = ATOM37_ORDER["CA"]
BACKBONE_PLUS_CB = np.zeros(ATOMS, np.float32)
for _a in ("N", "CA", "C", "O", "CB"):
    BACKBONE_PLUS_CB[ATOM37_ORDER[_a]] = 1


@dataclass(frozen=True)
class DataConfig:
    length: int = 128  # the training bucket: every example is padded to it
    rows: int = 32  # unindexed motif rows (padded)
    p_no_motif: float = 0.1
    p_unindexed: float = 0.5
    max_segments: int = 4
    max_segment: int = 12
    max_motif_fraction: float = 0.4
    p_side_chain: float = 0.5
    lognormal_mean: float = 1.7
    lognormal_std: float = 2.0
    tmin: float = 0.01
    tmax: float = 100.0
    p_self_cond: float = 0.5


# ---------------------------------------------------------------------------------------------------------------------- sources
def synthetic_chain(rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
    """A smooth random chain with a type-dependent side-chain layout: coordinates are a function of the (learnable) sequence and the trace."""
    steps = rng.standard_normal((n, 3))
    smooth = np.cumsum(steps, axis=0) * 0.25
    direction = np.stack(
        [
            np.cos(smooth[:, 0]) * np.cos(smooth[:, 1]),
            np.sin(smooth[:, 0]) * np.cos(smooth[:, 1]),
            np.sin(smooth[:, 1]),
        ],
        axis=-1,
    )
    ca = np.cumsum(3.8 * direction, axis=0)
    ahead = np.vstack([direction[1:], direction[-1:]])
    normal = np.cross(direction, ahead + 1e-3 * rng.standard_normal((n, 3)))
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True) + 1e-9
    binormal = np.cross(direction, normal)
    aatype = ((np.arange(n) // 3) * 7 + rng.integers(0, 2, n)) % 20
    table = (
        np.random.default_rng(1234).standard_normal((20, ATOMS, 3)) * 1.6
    )  # the fixed side-chain geometry of a type
    off = table[aatype]
    pos = (
        ca[:, None]
        + off[..., 0, None] * direction[:, None]
        + off[..., 1, None] * normal[:, None]
        + off[..., 2, None] * binormal[:, None]
    )
    mask = RESIDUE_ATOM37_MASK[aatype].astype(np.float32)
    pos[:, CA] = ca
    return {
        "aatype": aatype.astype(np.int64),
        "pos": (pos * mask[..., None]).astype(np.float32),
        "mask": mask,
        "res_id": np.arange(n, dtype=np.int64),
        "chain": np.zeros(n, np.int64),
    }


class SyntheticSource:
    """``count`` synthetic chains of 60..``length`` residues (a fixed set: a run that overfits it shows the loss going down)."""

    def __init__(self, count: int, length: int, seed: int) -> None:
        self.count, self.length, self.seed = count, length, seed

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, i: int) -> dict[str, np.ndarray]:
        rng = seeding.numpy_rng(self.seed, "apnovo-synthetic", i % self.count)
        return synthetic_chain(rng, int(rng.integers(60, self.length + 1)))


class ShardSource:
    """A directory of ``*.npz`` structures written by :func:`prepare` (arrays ``aatype``, ``pos``, ``mask``, ``res_id``, ``chain``)."""

    def __init__(self, directory: str | Path) -> None:
        self.files = sorted(Path(directory).glob("*.npz"))
        if not self.files:
            msg = f"no .npz structures in {directory} (build them with `foldjet design train --model apnovo --prepare CIF...`)"
            raise ValueError(msg)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int) -> dict[str, np.ndarray]:
        with np.load(self.files[i % len(self.files)]) as z:
            return {k: z[k] for k in ("aatype", "pos", "mask", "res_id", "chain")}


def prepare(cifs: list[Path], out: Path, *, min_residues: int = 20) -> int:
    """Write the protein residues of each mmCIF (atom37, all chains of the first model) as one ``.npz``; returns how many were written."""
    from foldjet.design.apnovo.features import atom37_of, read_structure

    out.mkdir(parents=True, exist_ok=True)
    written = 0
    for path in cifs:
        residues = [r for r in read_structure(path).residues if r.polymer]
        if len(residues) < min_residues:
            continue
        rows = [atom37_of(r) for r in residues]
        chains = {c: i for i, c in enumerate(dict.fromkeys(r.chain for r in residues))}
        np.savez_compressed(
            out / f"{path.name.split('.')[0]}.npz",
            aatype=np.array([a for a, _, _ in rows], np.int64),
            pos=np.stack([p for _, p, _ in rows]),
            mask=np.stack([m for _, _, m in rows]).astype(np.float32),
            res_id=np.array([r.res_id for r in residues], np.int64),
            chain=np.array([chains[r.chain] for r in residues], np.int64),
        )
        written += 1
    return written


# ---------------------------------------------------------------------------------------------------------------------- example
def random_rotation(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    q = q * np.sign(np.diag(r))
    return q * np.linalg.det(q)


def sample_time(rng: np.random.Generator, cfg: DataConfig) -> float:
    return float(
        np.clip(
            math.exp(cfg.lognormal_mean + cfg.lognormal_std * rng.standard_normal()),
            cfg.tmin,
            cfg.tmax,
        )
    )


def motif_segments(n: int, rng: np.random.Generator, cfg: DataConfig) -> np.ndarray:
    """Boolean ``[n]``: the residues of the motif (empty with probability ``p_no_motif``)."""
    chosen = np.zeros(n, bool)
    if rng.random() < cfg.p_no_motif or n < 8:
        return chosen
    budget = max(1, int(cfg.max_motif_fraction * n))
    for _ in range(int(rng.integers(1, cfg.max_segments + 1))):
        size = int(rng.integers(1, cfg.max_segment + 1))
        start = int(rng.integers(0, n - size + 1))
        if chosen.sum() + size > budget:
            break
        chosen[start : start + size] = True
    return chosen


def build_example(
    structure: dict[str, np.ndarray], rng: np.random.Generator, cfg: DataConfig
) -> dict[str, np.ndarray]:
    """One padded example: clean target, conditioning, the noise of both tracks and its level (see the module docstring)."""
    n_all = len(structure["aatype"])
    n = min(n_all, cfg.length)
    start = int(rng.integers(0, n_all - n + 1))
    sl = slice(start, start + n)
    aatype, pos, mask = (
        structure["aatype"][sl],
        structure["pos"][sl],
        structure["mask"][sl],
    )
    res_id, chain = structure["res_id"][sl], structure["chain"][sl]

    # super-all-atom: a missing atom of a present residue sits on its CA and counts as present
    have_ca = mask[:, CA : CA + 1] > 0
    sa_mask = np.where(have_ca, np.maximum(mask, 1.0), mask).astype(np.float32)
    sa_pos = (
        pos * mask[..., None] + pos[:, CA : CA + 1] * (sa_mask - mask)[..., None]
    ).astype(np.float32)

    motif = motif_segments(n, rng, cfg)
    unindexed = bool(motif.any()) and rng.random() < cfg.p_unindexed
    side = rng.random(n) < cfg.p_side_chain
    motif_atoms = (
        np.where(side[:, None], sa_mask, sa_mask * BACKBONE_PLUS_CB) * motif[:, None]
    )
    fixed_atom = np.zeros_like(sa_mask) if unindexed else motif_atoms.astype(np.float32)
    fixed_seq = np.zeros(n, np.float32) if unindexed else motif.astype(np.float32)

    # centre on the motif (all atoms without one), rotate
    centring = motif_atoms if motif.any() else sa_mask
    w = centring[..., None]
    centre = (sa_pos * w).sum((0, 1)) / (1e-6 + (np.ones_like(sa_pos) * w).sum((0, 1)))
    rot = random_rotation(rng)
    x0 = ((sa_pos - centre) @ rot * sa_mask[..., None]).astype(np.float32)

    rows = cfg.rows
    upos = np.zeros((rows, ATOMS, 3), np.float32)
    umask = np.zeros((rows, ATOMS), np.float32)
    uaa = np.zeros(rows, np.int64)
    uvalid = np.zeros(rows, np.float32)
    ures = np.zeros(rows, np.int64)
    uchain = np.zeros(rows, np.int64)
    if unindexed:
        idx = np.nonzero(motif)[0][:rows]
        upos[: len(idx)] = x0[idx] * motif_atoms[idx][..., None]
        umask[: len(idx)] = motif_atoms[idx]
        uaa[: len(idx)], uvalid[: len(idx)] = aatype[idx], 1
        ures[: len(idx)], uchain[: len(idx)] = res_id[idx], chain[idx]

    length = cfg.length

    def pad(a: np.ndarray, dtype=None) -> np.ndarray:
        out = np.zeros((length, *a.shape[1:]), dtype or a.dtype)
        out[:n] = a
        return out

    seq_mask = pad(np.ones(n, np.float32))
    atom_mask = pad(sa_mask)
    fixed_atom_p, fixed_seq_p = pad(fixed_atom), pad(fixed_seq)
    x0_p = pad(x0)

    t = sample_time(rng, cfg)
    alpha = float(sequence_alpha(torch.tensor(t), SamplingConfig()))
    masked = (rng.random(length) < 1.0 - alpha) & (seq_mask > 0) & (fixed_seq_p == 0)
    aa_p = pad(aatype)
    aa_in = np.where(masked, MASK_TOKEN, aa_p) * (seq_mask > 0)
    eps = rng.standard_normal((length, ATOMS, 3)).astype(np.float32)

    return {
        "x0": x0_p,
        "atom_mask": atom_mask,
        "aatype0": aa_p,
        "aatype_in": aa_in.astype(np.int64),
        "masked": masked.astype(np.float32),
        "residue_index": pad(res_id),
        "chain_index": pad(chain),
        "sequence_mask": seq_mask,
        "fixed_atom_mask": fixed_atom_p,
        "fixed_seq_mask": fixed_seq_p,
        "crop_cond_positions": x0_p * fixed_atom_p[..., None],
        "crop_cond_aatype": (aa_p * fixed_seq_p).astype(np.int64),
        "unindexed_positions": upos,
        "unindexed_atom_mask": umask,
        "unindexed_aatype": uaa,
        "unindexed_aatype_mask": uvalid,
        "unindexed_res_id": ures,
        "unindexed_chain": uchain,
        "sigma": np.float32(t),
        "eps": eps,
    }


class Batches(torch.utils.data.IterableDataset):
    """Infinite stream of batches ``{name: [B, ...]}``; batch ``k`` is a function of ``(seed, k)``, whichever worker builds it."""

    def __init__(
        self,
        source: SyntheticSource | ShardSource,
        cfg: DataConfig,
        batch: int,
        seed: int,
        start: int = 0,
    ) -> None:
        self.source, self.cfg, self.batch, self.seed, self.start = (
            source,
            cfg,
            batch,
            seed,
            start,
        )

    def make(self, k: int) -> dict[str, torch.Tensor]:
        rng = seeding.numpy_rng(self.seed, "apnovo-batch", k)
        picks = rng.integers(0, len(self.source), self.batch)
        examples = [build_example(self.source[int(i)], rng, self.cfg) for i in picks]
        out = {
            name: torch.from_numpy(np.stack([e[name] for e in examples]))
            for name in examples[0]
        }
        out["self_cond"] = torch.tensor(float(rng.random() < self.cfg.p_self_cond))
        return out

    def __iter__(self):  # noqa: ANN204
        info = torch.utils.data.get_worker_info()
        first, stride = (0, 1) if info is None else (info.id, info.num_workers)
        k = self.start + first
        while True:
            yield self.make(k)
            k += stride


def placeholder(cfg: DataConfig, batch: int) -> dict[str, torch.Tensor]:
    """One valid batch (shapes and dtypes of the stream) for graph capture."""
    return Batches(SyntheticSource(4, cfg.length, 0), cfg, batch, 0).make(0)
