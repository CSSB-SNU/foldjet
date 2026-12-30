"""Caliby sequence design: a backbone (or an ensemble of conformations of it) in, sequences and their Potts energies out.

One call is: the Potts model of each conformation (:class:`~foldjet.models.design.models.caliby.core.CalibyNetwork`, once per input), the ensemble's models
averaged into one, then ``sequences`` draws from it in one batch (:class:`~foldjet.models.design.models.caliby.sampler.PottsSampler`). A residue kept fixed
(another chain, ``fixed``, not in ``redesigned``) is an input of the network (its identity enters the node embedding) and never changes; the
others enter as the gap token. The structure is padded to the design bucket (64 residues) before the network, as every other sequence path pads.

**Ensembles.** Conformations of one chain set, aligned residue for residue (the same residue numbers and chains), share one sequence: the
original averages their Potts parameters (a geometric mean of the per-conformation distributions). Here the conformations' coupling lists are
concatenated along the neighbour axis with weight ``1 / M``, which is the same sum as the original's dense ``L x L`` accumulation without
building it; a position missing from any conformation is masked in all of them, as there.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from foldjet.models.design.generation.sequence_base import (
    announce_backend,
    chain_fasta,
    require_positive_temperature,
)
from foldjet.models.design.models.caliby.core import (
    N_STATES,
    STATE_LETTERS,
    UNKNOWN,
    CalibyNetwork,
    PottsParameters,
    gather_nodes,
    random_released_state,
    read_state,
    tokens_of,
)
from foldjet.models.design.models.caliby.sampler import PottsSampler
from foldjet.models.design.sequence.core import counted_positions
from foldjet.models.design.shared.structure import BUCKET, bucketed, host_backbone

if TYPE_CHECKING:
    from pathlib import Path

    from foldjet.models.design.shared.structure import Structure

#: Sweeps, temperature and penalty of the original's ``inference.yaml``.
DEFAULT_SWEEPS = 500
DEFAULT_TEMPERATURE = 0.01
#: ``graph=True`` replays the sweeps as CUDA graphs only up to this many sequences per call, by compute capability (``GRAPH_MAX_SEQUENCES``; default
#: :data:`GRAPH_MAX_DEFAULT`); the graphs are kept between calls (``sampler.GRAPH_CACHE``: a call of the same shape binds its model into the kept block and
#: replays). Measured (231 residues, 500 sweeps, 7 reps alternating eager / a graph captured by every call / kept graphs in one process, sessions of 6 calls,
#: cold and 2nd dropped, medians; ``tools/design_measure/caliby_cache_ab.py``), graph captured by every call over eager: RTX 5090 1.54x at 1, 1.50x at 2, 1.40x at
#: 4, 1.24x at 8, 1.02x at 16, 0.85x at 32; A5000 (slower host: eager is launch-bound) 2.34x at 1, 2.22x at 2, 1.37x at 8, 0.88x at 32. Kept graphs over eager: 5090 2.52x at 1,
#: 2.39x at 2, 2.15x at 4, 1.80x at 8, 1.36x at 16, 1.03x at 32; A5000 5.4x, 4.7x, 2.0x (at 8), 1.06x at 32. A call that captures its own graph loses beyond 8 sequences
#: to eager, but a kept graph does not: 5090 at 106 residues, kept graphs over eager 1.80x at 16 and 1.37x at 32 (354 residues: 1.04x / 1.06x), and the command over 32 backbones (``design sample``) at 16 / 32 sequences went from 80 / 90 % steady (eager is host-bound) to 100 %, 6.07 -> 4.24 s and 7.47 -> 6.17 s; A5000 54 / 80 % -> 100 %, 27 -> 13.6 s and 32 -> 23.9 s. So the limit is 32 on every card (beyond it eager).
GRAPH_MAX_DEFAULT = 32
GRAPH_MAX_SEQUENCES: dict[tuple[int, int], int] = {}


def graph_limit(device: torch.device) -> int:
    """How many sequences per call still run as CUDA graphs on ``device`` (see :data:`GRAPH_MAX_SEQUENCES`)."""
    if device.type != "cuda":
        return 0
    return GRAPH_MAX_SEQUENCES.get(
        torch.cuda.get_device_capability(device), GRAPH_MAX_DEFAULT
    )


@dataclass(frozen=True)
class Design:
    """One sampled sequence: one letter per residue of the structure (file order), the Potts energy it has under the model (lower is better)."""

    sequence: str
    designed: np.ndarray
    energy: float
    recovery: float


def load_model(
    checkpoint: str | Path | None = None,
    *,
    backend: str = "auto",
    device: str | torch.device = "cuda",
    precision: str = "fp32",
    random_seed: int | None = None,
    dtype: torch.dtype = torch.float32,
) -> CalibyNetwork:
    """The released network on ``device``.

    ``precision="fp32"`` (default) runs the encoder in the original's arithmetic on the engine's reference ops; ``"bf16"`` runs it on the
    engine's MPNN kernels where the card has them (sm_86 / sm_120: ``auto``), the decoder and the Potts head always in fp32 (the Potts
    energies are divided by a temperature of 0.01). ``random_seed`` builds the released architecture with random weights (tests and weight-free
    timing); a checkpoint is never needed for the shapes.
    """
    from foldjet.models.design.shared.mpnn_backend import mpnn_backend

    device = torch.device(device)
    if precision not in {"fp32", "bf16"}:
        message = f"precision {precision!r}: fp32 or bf16"
        raise ValueError(message)
    if precision == "fp32":
        chosen = "pytorch"
    else:
        chosen = mpnn_backend(device) if backend == "auto" else backend
    network = CalibyNetwork(backend="pytorch")
    state = (
        random_released_state(random_seed)
        if checkpoint is None
        else read_state(checkpoint)
    )
    if checkpoint is None and random_seed is None:
        message = "load_model needs a checkpoint, or random_seed for random weights"
        raise ValueError(message)
    network.load_released(state)
    network = network.to(device=device, dtype=dtype)
    network.set_backend(chosen)
    announce_backend(
        "caliby",
        {"CalibyEncoder": chosen},
        detail="engine MPNN encoder layers; decoder, Potts head and sampler: torch ops (cuBLAS GEMMs, one CUDA graph per 50 sweeps)",
        triton_detail="the MPNN family's own engine kernels (RTX 5090 / A5000; Triton by design)"
        if chosen == "triton"
        else None,
    )
    return network


def upload(array: np.ndarray, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """``array`` on ``device``, enqueued behind the card's work and not waited for (pinned staging; a pageable copy returns only when the card has drained)."""
    host = torch.as_tensor(np.ascontiguousarray(array)).to(dtype)
    return (
        host.pin_memory().to(device, non_blocking=True)
        if device.type == "cuda"
        else host.to(device)
    )


def _arrays(structure: Structure, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "backbone": upload(host_backbone(structure), torch.float32, device),
        "mask": upload(structure.residue_mask, torch.float32, device),
        "index": upload(structure.residue_index, torch.long, device),
        "chain": upload(structure.chain_index, torch.long, device),
    }


def aggregate(members: list[PottsParameters]) -> PottsParameters:
    """One Potts model from the models of several aligned conformations: fields and couplings averaged (module docstring)."""
    if len(members) == 1:
        return members[0]
    count = len(members)
    present = torch.stack([m.node_mask for m in members]).prod(
        0
    )  # [1, L]: a position every conformation has
    field = torch.stack([m.field for m in members]).sum(0) / count
    pair = present.unsqueeze(-1)
    couplings, indices, masks = [], [], []
    for member in members:
        neighbors = gather_nodes(pair, member.neighbor_indices).squeeze(-1)
        keep = member.edge_mask * present.unsqueeze(-1) * neighbors
        couplings.append(member.coupling_t * keep[..., None, None] / count)
        indices.append(member.neighbor_indices)
        masks.append(keep)
    return PottsParameters(
        field=field * present.unsqueeze(-1),
        coupling_t=torch.cat(couplings, 2),
        neighbor_indices=torch.cat(indices, 2),
        node_mask=present,
        edge_mask=torch.cat(masks, 2),
    )


def _allowed(tokens: np.ndarray, designable: np.ndarray, omit: str) -> np.ndarray:
    """``[L, 22]`` bool: a designed position may take any of the twenty amino acids not omitted (``X`` and the gap never); another keeps its own."""
    length = len(tokens)
    free = np.zeros((length, N_STATES), bool)
    free[:, :20] = True
    for letter in omit:
        if letter in STATE_LETTERS[:20]:
            free[:, STATE_LETTERS.index(letter)] = False
    own = np.zeros((length, N_STATES), bool)
    own[np.arange(length), tokens] = True
    return np.where(designable[:, None], free, own)


class _Host:
    """The :class:`~foldjet.models.design.shared.fused.Download` of tensors that are already on the host (the CPU path)."""

    def __init__(self, *tensors: torch.Tensor) -> None:
        self._arrays = [t.numpy() for t in tensors]

    def arrays(self) -> list[np.ndarray]:
        return self._arrays


@dataclass
class Pending:
    """A backbone whose sampling is enqueued on the card and whose sequences are on their way to the host (:func:`start`); :meth:`result` waits for them."""

    structure: Structure
    designable: np.ndarray
    download: object

    def result(self) -> list[Design]:
        """The designs (waits for the copies of the tokens and energies)."""
        tokens, energy = self.download.arrays()  # type: ignore[attr-defined]
        length = len(self.structure.sequence)
        native = np.array(list(self.structure.sequence))
        designs = []
        for row in range(len(tokens)):
            letters = "".join(STATE_LETTERS[t] for t in tokens[row, :length])
            recovery = float(
                (np.array(list(letters)) == native)[self.designable].mean()
            )
            designs.append(
                Design(letters, self.designable, float(energy[row]), recovery)
            )
        return designs


def generate(*args: object, **kwargs: object) -> list[Design]:
    """:func:`start` and wait: the designs of one backbone (same arguments)."""
    return start(*args, **kwargs).result()  # type: ignore[arg-type]


@torch.no_grad()
def start(
    model: CalibyNetwork,
    structure: Structure,
    *,
    ensemble: tuple[Structure, ...] = (),
    sequences: int = 1,
    temperature: float = DEFAULT_TEMPERATURE,
    sweeps: int = DEFAULT_SWEEPS,
    designed_chains: tuple[str, ...] = (),
    fixed: np.ndarray | None = None,
    omit: str = "X",
    bias: dict[str, float] | None = None,
    regularize: str = "lcp",
    seed: int = 0,
    graph: bool = True,
) -> list[Design]:
    """``sequences`` designs of ``structure`` (``ensemble``: further conformations of it that condition the same sequence).

    ``designed_chains`` limits the design to those chains (default every chain); ``fixed [L]`` keeps positions; ``omit`` is the amino acids no sample
    may use; ``bias`` adds ``value`` to the log-odds of a letter at every designed position (the field gets ``-value``); ``regularize`` is the
    low-complexity penalty (``lcp``) or none. Sample ``s`` of backbone seed ``seed`` is a function of ``(seed, s)`` only.
    """
    require_positive_temperature(temperature, name="caliby")
    if regularize not in {"lcp", "none"}:
        message = f"regularize {regularize!r}: lcp or none"
        raise ValueError(message)
    device = next(model.parameters()).device
    length = len(structure.sequence)
    for other in ensemble:
        if (
            len(other.sequence) != length
            or not np.array_equal(other.residue_index, structure.residue_index)
            or not np.array_equal(other.chain_index, structure.chain_index)
        ):
            message = "an ensemble member must have the primary structure's residues: the same residue numbers and chains, in the same order"
            raise ValueError(message)
    designable = counted_positions(
        structure, designed_chains, fixed=fixed, what="designed"
    )
    padded = [bucketed(s, BUCKET) for s in (structure, *ensemble)]
    total = len(padded[0].sequence)
    pad = total - length
    token_row = np.array(tokens_of(structure.sequence) + [UNKNOWN] * pad)
    designable_row = np.concatenate([designable, np.zeros(pad, bool)])
    conditioned = upload(
        ~designable_row & np.concatenate([structure.residue_mask, np.zeros(pad, bool)]),
        torch.float32,
        device,
    )
    sequence_in = upload(token_row, torch.long, device)

    members = []
    for item in padded:
        parts = _arrays(item, device)
        members.append(
            model.potts_parameters(
                parts["backbone"][None],
                parts["mask"][None],
                parts["index"][None],
                parts["chain"][None],
                sequence_in[None],
                conditioned[None],
            )
        )
    potts = aggregate(members)
    field = potts.field[0]
    if bias:
        shift = torch.zeros(N_STATES, dtype=field.dtype, device=device)
        for letter, value in bias.items():
            shift[STATE_LETTERS.index(letter)] = float(value)
        field = field - upload(designable_row, torch.bool, device).unsqueeze(-1) * shift
    present = potts.node_mask[0]
    chain = padded[0].chain_index
    numbered = upload(chain - chain.min() + 1, torch.long, device) * present.long()
    sampler = PottsSampler(
        field, potts.coupling_t[0], potts.neighbor_indices[0], numbered
    )
    allowed = upload(_allowed(token_row, designable_row, omit), torch.bool, device)
    first = upload(token_row, torch.long, device)
    tokens, energy = sampler.sample(
        first,
        allowed,
        sweeps=sweeps,
        temperature=temperature,
        penalty=regularize == "lcp",
        seed=seed,
        indices=list(range(sequences)),
        graph=graph and sequences <= graph_limit(device),
    )
    if tokens.is_cuda:
        from foldjet.models.design.shared.fused import Download

        return Pending(structure, designable, Download(tokens, energy))
    return Pending(structure, designable, _Host(tokens, energy))


def fasta(
    structure: Structure, designs: list[Design], *, name: str, temperature: float
) -> str:
    """The designs as FASTA, chains split by ``/``; the header carries the Potts energy as ``score`` (lower is better)."""
    return chain_fasta(
        structure.chain_index,
        structure.sequence,
        (
            (
                f"{name}, T={temperature}, sample={i}, U={d.energy:.4f}, seq_recovery={d.recovery:.4f}",
                d.sequence,
            )
            for i, d in enumerate(designs, start=1)
        ),
        native_header=f"{name}, T={temperature}, native",
    )
