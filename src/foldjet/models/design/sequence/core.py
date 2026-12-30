"""What MPNN scoring and MPNN sampling share: one encoder pass and one score.

ProteinMPNN and LigandMPNN put a sequence on a backbone two ways -- score a sequence
that already exists, or decode one position at a time -- and the second **is** the
first, one position at a time: the conditional log-probabilities a decode emits agree
with a teacher-forced :meth:`score_sequence` pass over the finished sequence to rms
5.5e-5. So the two paths are one capability, and these are the statements they have
in common:

* which positions count (:func:`counted_positions`) -- the chains a run names,
  intersected with the residues that exist, less any position held fixed. Scoring
  calls them the scored ones and sampling the designed ones; they are built the same
  way and the ones that do not count are decoded first either way;
* what a ligand model needs beside the backbone (:func:`ligand_inputs`);
* the encoder pass (:func:`encode`), which is run once per structure in both;
* the teacher-forced score (:func:`log_probabilities`,
  :func:`negative_log_likelihood`), which sampling runs on its own finished sequences
  exactly as the original scores its samples;
* the random decoding orders (:func:`decoding_orders`) and the residue encoding
  (:func:`encode_sequence`).

What is deliberately NOT shared: the decode itself. Sampling owns a CUDA-graphed
one-position step, a logit bias, an omission mask and a temperature; scoring owns an
average over several decoding orders. Neither has anything to say to the other.

MPNN takes no *connector* from :mod:`foldjet.models.design.shared.connector`, and must not: a
connector exists to put the engine's kernels under an upstream model running in this
process, and there is no upstream model here. It does take that module's bucket
(``BUCKET``, ``pad_to``, through :func:`foldjet.models.design.shared.structure.bucketed`), because
the length a kernel sees is one question for the whole package and one answer to it
is better than two. :mod:`foldjet_engine.modules.mpnn` **is** the
model, and the released checkpoint loads straight into it -- which is also why this
capability has no spec. ProteinMPNN and LigandMPNN are told apart by the contents of
the file a run is given (:func:`foldjet.models.design.models.mpnn.load_model`), so the model is
already data and a table of rows would only repeat the checkpoint.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from foldjet.models.design.shared.structure import ALPHABET, nearest_ligand_atoms
from foldjet.runtime.utils import seed as seeding

if TYPE_CHECKING:
    from collections.abc import Sequence

    from foldjet.models.design.shared.structure import Structure

__all__ = [
    "ALPHABET",
    "counted_positions",
    "decoding_orders",
    "encode",
    "encode_sequence",
    "ligand_inputs",
    "log_probabilities",
    "negative_log_likelihood",
    "on_device",
]

#: The residue index an unknown amino-acid letter takes.
UNKNOWN = 20


def on_device(
    array: np.ndarray, device: torch.device, dtype: torch.dtype | None = None
) -> torch.Tensor:
    """One of a structure's arrays as a ``[1, ...]`` batch on ``device``."""
    return torch.as_tensor(array, dtype=dtype, device=device)[None]


def counted_positions(
    structure: Structure,
    chains: tuple[str, ...] = (),
    *,
    fixed: np.ndarray | None = None,
    what: str = "scored",
) -> np.ndarray:
    """``[L]`` mask of the positions a run counts, the original's ``chain_mask``.

    ``chains`` limits it to those chains (default: every chain), ``fixed`` holds
    further positions at the structure's own residue. ``what`` names the mask in the
    refusal a run with nothing left gets ("scored", "designed").
    """
    length = len(structure.sequence)
    unknown = set(chains) - set(structure.chain_id)
    if unknown:
        message = f"no such chain: {', '.join(sorted(unknown))}"
        raise ValueError(message)
    chosen = np.isin(structure.chain_id, chains) if chains else np.ones(length, bool)
    counted = chosen & structure.residue_mask
    if fixed is not None:
        if fixed.shape != (length,):
            message = f"the fixed-position mask is {fixed.shape}, not ({length},)"
            raise ValueError(message)
        counted = counted & ~fixed.astype(bool)
        if not counted.any():
            message = f"no position is {what}: every chain is fixed or masked"
            raise ValueError(message)
    return counted


def decoding_orders(
    counted: torch.Tensor,
    orders: int,
    seed: int,
    indices: Sequence[int] | None = None,
) -> torch.Tensor:
    """Draw ``[orders, L]`` random orders, uncounted residues ahead of counted ones.

    Order ``k`` belongs to sample ``indices[k]`` (default ``range(orders)``) and is a
    function of ``(seed, that index)`` only, so the first order is the same whether
    one or sixteen are asked for (docs/guides/DESIGN_SEED.md section 3).
    """
    noise = seeding.sample_noise(
        seed,
        range(orders) if indices is None else indices,
        (counted.numel(),),
        stream="order",
    ).abs()
    return torch.argsort((counted.float().cpu() + 0.0001) * noise).to(counted.device)


def encode_sequence(sequence: str, length: int) -> torch.Tensor:
    """Residue indices of ``sequence``, which must have ``length`` letters."""
    if len(sequence) != length:
        message = f"the sequence has {len(sequence)} residues, the structure {length}"
        raise ValueError(message)
    return torch.tensor(
        [ALPHABET.index(a) if a in ALPHABET else UNKNOWN for a in sequence]
    )


def ligand_inputs(
    model: torch.nn.Module, structure: Structure, device: torch.device
) -> dict[str, torch.Tensor]:
    """Pick the nearest ligand atoms a LigandMPNN needs; nothing for a ProteinMPNN."""
    from foldjet_engine.modules.mpnn import LigandMPNN

    if not isinstance(model, LigandMPNN):
        return {}
    coordinates, types, atom_mask = nearest_ligand_atoms(
        structure, model.config.atom_context_num
    )
    return {
        "ligand_coordinates": on_device(coordinates, device),
        "ligand_types": on_device(types, device),
        "ligand_mask": on_device(atom_mask, device),
    }


def encode(
    model: torch.nn.Module, structure: Structure, device: torch.device
) -> object:
    """One encoder pass over a backbone: the part neither path repeats per sequence."""
    return model.encode_backbone(
        structure.device_backbone.to(device)
        if structure.device_backbone is not None
        else on_device(structure.backbone, device),
        on_device(structure.residue_mask, device, torch.float32),
        on_device(structure.residue_index, device),
        on_device(structure.chain_index, device),
        **ligand_inputs(model, structure, device),
    )


def log_probabilities(
    model: torch.nn.Module,
    encoded: object,
    tokens: torch.Tensor,
    order: torch.Tensor,
    patch: torch.Tensor,
) -> torch.Tensor:
    """``[B, L, 21]`` teacher-forced log-probabilities of ``tokens`` under ``order``.

    The one statement both paths end on: sampling scores its finished sequences this
    way because the original does, and scoring is nothing else.
    """
    return model.score_sequence(
        encoded, tokens, order, patch, return_log_prob=True
    ).float()


def negative_log_likelihood(
    scores: torch.Tensor, tokens: torch.Tensor, counted: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pick the log-probabilities of ``tokens`` and average their NLL over ``counted``.

    ``scores [B, L, 21]``, ``tokens [B, L]``, ``counted [B, L]`` or ``[L]``.
    """
    picked = scores.gather(-1, tokens[..., None])[..., 0]
    counted = counted.to(picked.dtype)
    total = counted.sum(-1).clamp(min=1)
    return picked, -(picked * counted).sum(-1) / total
