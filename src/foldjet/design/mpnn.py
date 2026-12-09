"""ProteinMPNN / LigandMPNN sequence scoring with the released weights.

The modules are foldjet-engine's. The score of a sequence given a backbone is the
original's: teacher-forced log-probabilities under a random decoding order, in which
the residues of the chains that are not scored come first. No sequence is generated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from foldjet.design.structure import ALPHABET, nearest_ligand_atoms

if TYPE_CHECKING:
    from pathlib import Path

    from foldjet.design.structure import Structure

try:
    from foldjet_engine.modules.mpnn import LigandMPNN, ProteinMPNN, ProteinMPNNConfig
    from foldjet_engine.modules.mpnn.dauparas import load_dauparas_state_dict
    from foldjet_engine.modules.mpnn.ligand_dauparas import (
        ligand_config_from_checkpoint,
        load_ligand_state_dict,
    )
except ImportError as error:  # pragma: no cover - depends on the installed engine
    _MESSAGE = (
        "ProteinMPNN / LigandMPNN need a foldjet-engine with modules.mpnn (its "
        "`design` branch; the released 1.0.1 has "
        "none): see docs/guides/DESIGN.md"
    )
    raise ImportError(_MESSAGE) from error


@dataclass(frozen=True)
class Score:
    """One sequence's score.

    ``log_probabilities [L, 21]`` is the mean over the decoding orders (``ALPHABET``
    order), ``scored [L]`` marks the residues that count, and
    ``negative_log_likelihood`` of ``sequence`` is averaged over those.
    """

    sequence: str
    log_probabilities: np.ndarray
    scored: np.ndarray
    negative_log_likelihood: float


def load_model(
    checkpoint: str | Path,
    *,
    backend: str = "triton",
    device: str | torch.device = "cuda",
) -> torch.nn.Module:
    """Load a released checkpoint, in eval mode on ``backend``.

    ProteinMPNN (``v_48_*.pt``, vanilla or soluble) and LigandMPNN
    (``ligandmpnn_v_32_*.pt``) are told apart by their contents. The engine raises
    ``BackendUnsupported`` rather than falling back.
    """
    released = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "model_state_dict" not in released or "num_edges" not in released:
        message = f"{checkpoint}: not a released ProteinMPNN / LigandMPNN checkpoint"
        raise ValueError(message)
    if "atom_context_num" in released:
        model = LigandMPNN(ligand_config_from_checkpoint(released), backend=backend)
        load_ligand_state_dict(model, released["model_state_dict"])
    else:
        config = ProteinMPNNConfig(
            k_neighbors=int(released["num_edges"]), neighbor_scale=30
        )
        model = ProteinMPNN(config, backend=backend)
        load_dauparas_state_dict(model, released["model_state_dict"])
    return model.to(device).eval()


def decoding_orders(scored: torch.Tensor, orders: int, seed: int) -> torch.Tensor:
    """Draw ``[orders, L]`` random orders, unscored residues ahead of scored ones."""
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(orders, scored.numel(), generator=generator).abs()
    return torch.argsort((scored.float().cpu() + 0.0001) * noise).to(scored.device)


def encode_sequence(sequence: str, length: int) -> torch.Tensor:
    """Residue indices of ``sequence``, which must have ``length`` letters."""
    if len(sequence) != length:
        message = f"the sequence has {len(sequence)} residues, the structure {length}"
        raise ValueError(message)
    return torch.tensor([ALPHABET.index(a) if a in ALPHABET else 20 for a in sequence])


@torch.no_grad()
def score(
    model: torch.nn.Module,
    structure: Structure,
    sequences: list[str] | None = None,
    *,
    scored_chains: tuple[str, ...] = (),
    orders: int = 1,
    seed: int = 0,
) -> list[Score]:
    """Score ``sequences`` (default: the structure's own) on ``structure``.

    Each sequence covers every residue, in file order. ``scored_chains`` limits the
    average to those chains and decodes the others first.
    """
    device = next(model.parameters()).device
    length = len(structure.sequence)
    unknown = set(scored_chains) - set(structure.chain_id)
    if unknown:
        message = f"no such chain: {', '.join(sorted(unknown))}"
        raise ValueError(message)

    def tensor(array: np.ndarray, dtype: torch.dtype | None = None) -> torch.Tensor:
        return torch.as_tensor(array, dtype=dtype, device=device)[None]

    mask = tensor(structure.residue_mask, torch.float32)
    chain = (
        np.isin(structure.chain_id, scored_chains)
        if scored_chains
        else np.ones(length, bool)
    )
    scored = tensor(chain & structure.residue_mask)
    order = decoding_orders(scored[0], orders, seed)
    patch = torch.arange(length, device=device)[None]

    inputs = {}
    if isinstance(model, LigandMPNN):
        coordinates, types, atom_mask = nearest_ligand_atoms(
            structure, model.config.atom_context_num
        )
        inputs = {
            "ligand_coordinates": tensor(coordinates),
            "ligand_types": tensor(types),
            "ligand_mask": tensor(atom_mask),
        }

    results = []
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        encoded = model.encode_backbone(
            tensor(structure.backbone),
            mask,
            tensor(structure.residue_index),
            tensor(structure.chain_index),
            **inputs,
        )
        for sequence in sequences or [structure.sequence]:
            tokens = encode_sequence(sequence, length).to(device)[None]
            total = 0.0
            for k in range(orders):
                total = (
                    total
                    + model.score_sequence(
                        encoded, tokens, order[k : k + 1], patch, return_log_prob=True
                    ).float()
                )
            log_probabilities = total[0] / orders
            picked = log_probabilities.gather(-1, tokens[0, :, None])[:, 0]
            nll = -(picked * scored[0]).sum() / scored[0].sum().clamp(min=1)
            results.append(
                Score(
                    sequence,
                    log_probabilities.cpu().numpy(),
                    scored[0].cpu().numpy(),
                    float(nll),
                )
            )
    return results
