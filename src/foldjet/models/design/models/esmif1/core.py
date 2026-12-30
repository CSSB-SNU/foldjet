"""ESM-IF1 inputs and weights: the released checkpoint, a backbone read as the original reads it, and the packed encoder batch.

The model is :mod:`foldjet_engine.modules.esm_if1` (the released ``esm_if1_gvp4_t16_142M_UR50`` state dict loads into it as it is).
Weights are not redistributed: the checkpoint is a file the user downloaded from Meta and gives by path; its licence notice
(:mod:`foldjet.models.design.shared.terms`, the one registry of every design model's weights terms) is shown on first load. The weights are MIT:
nothing has to be accepted.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from foldjet.models.design.generation.sequence_base import round_up
from foldjet.models.design.shared import report, terms
from foldjet.models.design.shared.loading import read_state, warm_the_card
from foldjet.models.design.shared.residues import THREE_TO_ONE
from foldjet.models.design.shared.structure import (
    BUCKET,
    _backbone_atoms,
    _is_protein,
    _residue_codes,
    read_atoms,
)

try:
    from foldjet_engine.modules.esm_if1 import ESMIF1, ESMIF1Config, pack_coordinates
except ImportError as error:  # pragma: no cover - depends on the installed engine
    _MESSAGE = (
        "ESM-IF1 needs a foldjet-engine with modules.esm_if1 (its `design` branch; the released 1.0.1 has none): "
        "see docs/guides/DESIGN.md"
    )
    raise ImportError(_MESSAGE) from error


#: Padding rows between chains of a complex, as the original's ``_concatenate_coords``.
CHAIN_GAP = 10


def _rename(name: str) -> str:
    """The released file keeps the names of the authors' internal code; ``esm.pretrained`` maps them to the open-source module names."""
    for old, new in (
        ("W_v", "embed_graph.embed_node"),
        ("W_e", "embed_graph.embed_edge"),
        ("embed_scores.0", "embed_confidence"),
        ("embed_score.", "embed_graph.embed_confidence."),
        ("seq_logits_projection.", ""),
        ("embed_ingraham_features", "embed_dihedrals"),
        ("embed_gvp_in_local_frame.0", "embed_gvp_output"),
        ("embed_features_in_local_frame.0", "embed_gvp_input_features"),
    ):
        name = name.replace(old, new)
    return name


def load_model(
    checkpoint: str | Path, *, device: str | torch.device = "cuda", quiet: bool = False
) -> ESMIF1:
    """The released model on ``device`` (fp32 parameters, eval). The checkpoint is read with ``weights_only=True``
    (only its argparse namespace is allowed besides tensors).
    """
    if not quiet:  # MIT weights: the notice is printed, nothing has to be accepted (foldjet.models.design.shared.terms)
        terms.require(
            "esmif1", accepted=True, weights=Path(checkpoint).parent, once=True
        )
    from foldjet_engine.kernels import esm_if1_step as kernels

    # the CUDA context and the four libraries come up beside the file read
    loaders = (
        kernels._ext,
        kernels._attn_ext,
        kernels._cross_ext,
        kernels._segment_ext,
    )
    warming = warm_the_card(device, *loaders)
    torch.serialization.add_safe_globals([argparse.Namespace])
    data = read_state(
        str(checkpoint)
    )  # memory-mapped: the tensors are read straight out of the file by the copy to the card
    config = ESMIF1Config.from_args(data["args"])
    state = {
        _rename(k): v
        for k, v in data["model"].items()
        if "version" not in k and not k.endswith("._float_tensor")
    }
    with torch.device(
        device
    ):  # built on the card: no random initialisation of 142M parameters on the host just to overwrite it
        model = ESMIF1(config)
    model.load_state_dict(state, strict=True)
    if warming is not None:
        warming.join()
    model.eval().requires_grad_(False)
    backend = model.connect(
        device
    )  # the decoding step runs on the engine kernels where the card has them
    if not quiet:
        report.say_backends(
            "esmif1",
            {"decoding step": backend},
            detail="engine esm_if1_step kernels" if backend == "cuda" else "torch ops",
        )
    return model


@dataclass(frozen=True)
class Backbone:
    """One design problem: the target chain first, the other chains behind it (``CHAIN_GAP`` NaN rows between), as the original builds it."""

    coords: np.ndarray  # [L_all, 3, 3] N, CA, C; NaN where missing
    target_length: int
    sequence: str  # native sequence of the target chain
    chain: str
    name: str = ""

    @property
    def length(self) -> int:
        return self.coords.shape[0]


def read_chains(
    path: str | Path, chains: tuple[str, ...] = ()
) -> dict[str, tuple[np.ndarray, str]]:
    """``{chain: (coords [L, 3, 3] with NaN for a missing atom, native sequence)}`` in sorted chain order, as the original's
    ``load_complex_coords``.

    One residue per protein residue with a CA atom (the project's reader: zero-occupancy atoms dropped, an insertion code is a residue of
    its own). Differences to the original's biotite reader: a residue without a CA atom is not a residue here, and an atom is missing when
    it is absent from the file.
    """
    atoms = read_atoms(path)
    atoms = atoms[atoms.occupancy > 0]
    if chains:
        wanted = set(chains)
        found = set(atoms.chain_id.astype(str))
        for c in chains:
            if c not in found:
                message = f"{path}: chain {c} not found"
                raise ValueError(message)
        atoms = atoms[np.isin(atoms.chain_id, list(wanted))]
    protein = _is_protein(atoms)
    ca = np.flatnonzero(protein & (atoms.atom_name == "CA"))
    if len(ca) == 0:
        message = f"{path}: no protein residue with a CA atom"
        raise ValueError(message)
    codes = _residue_codes(atoms)
    row = np.full(int(codes.max()) + 1, -1, np.int64)
    row[codes[ca]] = np.arange(len(ca))
    backbone, present = _backbone_atoms(atoms, protein, row, codes)
    coords = backbone[:, :3].copy()
    coords[~present[:, :3]] = np.nan
    chain_id = atoms.chain_id[ca].astype(str)
    sequence = np.array([THREE_TO_ONE.get(name, "X") for name in atoms.res_name[ca]])
    out = {}
    for c in np.unique(chain_id):
        mask = chain_id == c
        out[str(c)] = (coords[mask], "".join(sequence[mask]))
    return out


def backbone_of(
    chains: dict[str, tuple[np.ndarray, str]], target: str, name: str = ""
) -> Backbone:
    """The original's ``_concatenate_coords``: ``target`` first, the other chains in order, ``CHAIN_GAP`` NaN rows between."""
    gap = np.full((CHAIN_GAP, 3, 3), np.nan, dtype=np.float32)
    parts = [chains[target][0]]
    for c, (xyz, _) in chains.items():
        if c != target:
            parts += [gap, xyz]
    return Backbone(
        np.concatenate(parts).astype(np.float32),
        chains[target][0].shape[0],
        chains[target][1],
        target,
        name,
    )


def bucket_length(length: int, multiple: int = BUCKET) -> int:
    """Encoder rows of a backbone of ``length`` residues: the two legacy rows added, then up to a whole bucket."""
    return round_up(length + 2, multiple)


def pack(
    backbones: list[Backbone], device: str | torch.device, length: int | None = None
):
    """``(coords [B, T, 3, 3], confidence [B, T], padding_mask [B, T])`` on ``device``, ``T`` a whole number of buckets."""
    total = (
        max(bucket_length(b.length) for b in backbones) if length is None else length
    )
    coords, confidence, padding = pack_coordinates(
        [torch.from_numpy(b.coords) for b in backbones], length=total
    )
    return coords.to(device), confidence.to(device), padding.to(device)
