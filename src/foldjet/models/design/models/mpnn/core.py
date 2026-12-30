"""ProteinMPNN / LigandMPNN sequence scoring with the released weights.

The modules are foldjet-engine's. The score of a sequence given a backbone is the
original's: teacher-forced log-probabilities under a random decoding order, in which
the residues of the chains that are not scored come first. No sequence is generated.

Scoring and sampling (:mod:`foldjet.models.design.models.mpnn.generate`) are one capability: the
mask, the ligand inputs, the encoder pass and the teacher-forced score they both run
are :mod:`foldjet.models.design.sequence.core`, and what is here is scoring's own -- the
average over several decoding orders, and the :class:`Score` it packs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from foldjet.models.design.generation.sequence_base import announce_backend
from foldjet.models.design.sequence.core import (
    counted_positions,
    decoding_orders,
    encode,
    encode_sequence,
    log_probabilities,
    negative_log_likelihood,
    on_device,
)
from foldjet.models.design.shared.structure import BUCKET, bucketed

if TYPE_CHECKING:
    from pathlib import Path

    from foldjet.models.design.shared.structure import Structure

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
    state: dict | None = None,
) -> torch.nn.Module:
    """Load a released checkpoint, in eval mode on ``backend``.

    ProteinMPNN (``v_48_*.pt``, vanilla or soluble) and LigandMPNN
    (``ligandmpnn_v_32_*.pt``) are told apart by their contents. The engine raises
    ``BackendUnsupported`` rather than falling back.
    """
    if state is None and str(checkpoint).endswith(
        ".npz"
    ):  # BindCraft2's Haiku ProteinMPNN variants
        from foldjet.models.design.models.mpnn.haiku import released_state

        state = released_state(str(checkpoint))
    released = (
        torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state is None
        else state
    )
    if "model_state_dict" not in released or "num_edges" not in released:
        message = f"{checkpoint}: not a released ProteinMPNN / LigandMPNN checkpoint"
        raise ValueError(message)
    name = "ligandmpnn" if "atom_context_num" in released else "proteinmpnn"
    if name == "ligandmpnn":
        model = LigandMPNN(ligand_config_from_checkpoint(released), backend=backend)
        load_ligand_state_dict(model, released["model_state_dict"])
    else:
        config = ProteinMPNNConfig(
            k_neighbors=int(released["num_edges"]),
            neighbor_scale=30,
            ca_only="W_v.weight" in released["model_state_dict"],
        )
        model = ProteinMPNN(config, backend=backend)
        load_dauparas_state_dict(model, released["model_state_dict"])
    announce_backend(
        name,
        {type(model).__name__: backend},
        detail="engine MPNN kernels",
        triton_detail="the family's own engine kernels (RTX 5090 / A5000; Triton by design)",
    )
    return model.to(device).eval()


#: Decoding orders from which the capture pays for itself. Below it the capture (a few
#: milliseconds: three warm-up passes and the record) costs more than the launches it
#: saves; measured on an RTX 5090, break-even is near 10 orders for a 3464-residue
#: backbone and below 10 for a 354-residue one.
GRAPH_FROM_ORDERS = 16


def _graphed(device: torch.device, orders: int) -> bool:
    """Is one capture worth it? Only on CUDA, and only for enough orders to replay."""
    return device.type == "cuda" and orders >= GRAPH_FROM_ORDERS


class _Orders:
    """One scoring pass as a CUDA graph, replayed once per decoding order.

    A teacher-forced pass over one order is a few hundred microseconds of kernels behind
    about twenty launches, so the eager loop of ``--orders`` spends most of its time
    between kernels (measured on an RTX 5090, 3464 residues, 500 orders: 0.32 s of
    kernels inside a 0.70 s GPU phase). The order the pass reads lives in a fixed
    buffer, the sum of the passes in another, so one capture serves every order of every
    sequence: the loop becomes a device-side copy and a replay.
    """

    def __init__(
        self, model: torch.nn.Module, encoded: object, patch: torch.Tensor
    ) -> None:
        self.model, self.encoded, self.patch = model, encoded, patch
        self.order: torch.Tensor | None = None
        self.tokens: torch.Tensor | None = None
        self.total: torch.Tensor | None = None
        self.graph = None

    def _capture(self, tokens: torch.Tensor, order: torch.Tensor) -> None:
        from foldjet.models.design.models.mpnn.generate import uncached_autocast
        from foldjet.models.design.shared.graphs import capture_step

        self.order = order[0:1].clone()
        self.tokens = tokens.clone()

        def warm(
            _index: int,
        ) -> None:  # the kernels compile and their configs are read here
            self.total = torch.zeros_like(
                log_probabilities(
                    self.model, self.encoded, self.tokens, self.order, self.patch
                )
            )

        def body() -> None:
            self.total.add_(
                log_probabilities(
                    self.model, self.encoded, self.tokens, self.order, self.patch
                )
            )

        self.graph, _ = capture_step(
            body, warmup=3, warm=warm, around=uncached_autocast()
        )

    def __call__(self, tokens: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
        """Sum the teacher-forced passes of ``tokens`` over every row of ``order``."""
        if self.graph is None:
            self._capture(tokens, order)
        self.tokens.copy_(tokens)
        self.total.zero_()
        for k in range(order.shape[0]):
            self.order.copy_(order[k : k + 1])
            self.graph.replay()
        return self.total.clone()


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

    The residues are padded up to a whole design bucket before the model, as
    :mod:`foldjet.models.design.models.mpnn.generate` pads them and for the same reason; the padding
    is masked off, scored by nobody and dropped from every result.
    """
    device = next(model.parameters()).device
    length = len(structure.sequence)
    padded_structure = bucketed(structure, BUCKET)
    padded = len(padded_structure.sequence)
    pad = padded - length

    counted = counted_positions(structure, scored_chains)
    scored = on_device(np.pad(counted.astype(np.float32), (0, pad)), device)
    # drawn at the structure's own length, then the padding appended: the bucket must
    # move neither the RNG stream nor a real residue's place in the order
    order = decoding_orders(torch.as_tensor(counted, device=device), orders, seed)
    if pad:
        tail = torch.arange(length, padded, device=device)
        order = torch.cat([order, tail[None].expand(orders, pad)], dim=1)
    patch = torch.arange(padded, device=device)[None]

    results = []
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        encoded = encode(model, padded_structure, device)
        replay = _Orders(model, encoded, patch) if _graphed(device, orders) else None
        for sequence in sequences or [structure.sequence]:
            tokens = encode_sequence(sequence + "X" * pad, padded).to(device)[None]
            if replay is not None:
                total = replay(tokens, order)
            else:
                total = 0.0
                for k in range(orders):
                    # one decoding order at a time, as the original averages them
                    total = total + log_probabilities(
                        model, encoded, tokens, order[k : k + 1], patch
                    )
            scores = total / orders
            _, nll = negative_log_likelihood(scores, tokens, scored)
            results.append(
                Score(
                    sequence,
                    scores[0, :length].cpu().numpy(),
                    scored[0, :length].cpu().numpy(),
                    float(nll[0]),
                )
            )
    return results
