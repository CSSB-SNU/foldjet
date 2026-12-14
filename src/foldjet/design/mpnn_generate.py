"""ProteinMPNN / LigandMPNN autoregressive sequence generation, released weights.

The modules are foldjet-engine's and the semantics are the original's ``sample``: one
encoder pass per backbone, then one decoding step per residue in a random order, each
step choosing one position of every sequence of the batch from
``softmax((logits + bias) / temperature)``. Positions that are not designed keep the
structure's own residue and are decoded first, exactly as in the original.

A step runs on ``[B, 1, K]`` tensors -- the engine's decoder preactivation kernel, its
message reduction, the residual transition and the output head -- and the whole step is
replayed from one CUDA graph, so the decode costs no host work per residue. The
neighbour tables the preactivation gathers from span every position; only the query row
is the decoded one. The teacher-forced score of a finished sequence is
:meth:`ProteinMPNN.score_sequence` under that sequence's own decoding order, as the
original scores its samples.

The RNG stream is not the original's: the decoding orders are drawn from ``seed`` the
way :mod:`foldjet.design.mpnn` draws its scoring orders, and the amino acids from
torch's own generator. The distribution is the original's, a run is not.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

from foldjet.design.mpnn import LigandMPNN, decoding_orders, encode_sequence
from foldjet.design.structure import ALPHABET, nearest_ligand_atoms

if TYPE_CHECKING:
    from foldjet_engine.modules.mpnn import EncodedMPNN

    from foldjet.design.structure import Structure

#: The original omits unknown residues from every sample.
DEFAULT_OMIT = "X"
#: The original's penalty on an omitted amino acid, subtracted from the scaled logits.
OMIT_PENALTY = 1e8
#: Neighbours the engine's message kernels are built for (``NodeMessageUpdate``).
_KERNEL_NEIGHBORS = 48


@dataclass(frozen=True)
class Design:
    """One generated sequence.

    ``sequence`` has one letter per residue of the structure, in file order;
    ``designed`` marks the positions this run chose (the rest are the structure's own);
    ``log_probabilities [L, 21]`` are the step's own conditional log-probabilities and
    ``probabilities [L, 21]`` the sampling probabilities they were drawn from (both in
    ``ALPHABET`` order, zero where nothing was designed); ``negative_log_likelihood`` is
    the teacher-forced score of ``sequence`` over the designed positions, under its own
    decoding order.
    """

    sequence: str
    designed: np.ndarray
    log_probabilities: np.ndarray
    probabilities: np.ndarray
    decoding_order: np.ndarray
    negative_log_likelihood: float
    recovery: float


def logit_bias(
    length: int,
    *,
    amino_acids: dict[str, float] | None = None,
    per_position: np.ndarray | None = None,
) -> np.ndarray:
    """``[L, 21]`` bias on the logits: one value per amino acid, plus a table."""
    bias = np.zeros((length, len(ALPHABET)), np.float32)
    for letter, value in (amino_acids or {}).items():
        if letter not in ALPHABET:
            message = f"no such amino acid: {letter}"
            raise ValueError(message)
        bias[:, ALPHABET.index(letter)] += value
    if per_position is not None:
        if per_position.shape != bias.shape:
            message = f"the per-position bias is {per_position.shape}, not {bias.shape}"
            raise ValueError(message)
        bias += per_position.astype(np.float32)
    return bias


def fixed_positions(
    structure: Structure, specifications: tuple[str, ...]
) -> np.ndarray:
    """``[L]`` mask of the positions named by ``CHAIN:number[,first-last]`` entries.

    The numbers are the structure's own residue numbers as the parser gives them, so a
    chain with insertion codes is renumbered the way the original's parser renumbers it.
    """
    fixed = np.zeros(len(structure.sequence), bool)
    for specification in specifications:
        chain, _, ranges = specification.partition(":")
        if not ranges:
            message = f"{specification!r}: a fixed-position entry reads CHAIN:1,5-9"
            raise ValueError(message)
        if chain not in set(structure.chain_id):
            message = f"no such chain: {chain}"
            raise ValueError(message)
        on_chain = structure.chain_id == chain
        for part in ranges.split(","):
            first, _, last = part.partition("-")
            try:
                window = range(int(first), int(last or first) + 1)
            except ValueError as error:
                message = f"{part!r}: a position is a number or first-last"
                raise ValueError(message) from error
            chosen = on_chain & np.isin(structure.residue_index, list(window))
            if not chosen.any():
                message = f"{chain}:{part} names no residue of the structure"
                raise ValueError(message)
            fixed |= chosen
    return fixed


def omission(letters: str) -> np.ndarray:
    """``[21]`` indicator of the amino acids no sample may use."""
    unknown = set(letters) - set(ALPHABET)
    if unknown:
        message = f"no such amino acid: {', '.join(sorted(unknown))}"
        raise ValueError(message)
    return np.array([a in letters for a in ALPHABET], np.float32)


def _expand(encoded: EncodedMPNN, batch: int) -> EncodedMPNN:
    """Copy the one-backbone encoder result ``batch`` times (a row per sequence)."""

    def copies(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.expand(batch, *tensor.shape[1:]).contiguous()

    return replace(
        encoded,
        node_states=copies(encoded.node_states),
        edge_states=copies(encoded.edge_states),
        neighbor_indices=copies(encoded.neighbor_indices),
        residue_mask=copies(encoded.residue_mask),
        edge_mask=copies(encoded.edge_mask),
    )


def _preactivation(
    projection: torch.nn.Module,
    edge_states: torch.Tensor,
    query: torch.Tensor,
    sequence: torch.Tensor,
    encoder: torch.Tensor,
    flat_indices: torch.Tensor,
    future: torch.Tensor,
    past: torch.Tensor,
    *,
    triton: bool,
) -> torch.Tensor:
    """``q[t] + (f + p) E We^T + p S[n] + f enc[n]`` for one decoded position per row.

    This is the engine's packed decoder projection
    (``modules.mpnn.layers.PackedDecoderProjection``) with the query row and the
    neighbour tables apart: ``query`` is ``[B, 1, 128]`` of the decoded positions while
    ``sequence`` / ``encoder`` are ``[B * L, 128]`` node tables the neighbours index.
    The module cannot be called with those shapes -- its forward computes all three
    tables from one node tensor -- so the step uses the same kernel underneath.
    """
    if triton:
        from foldjet_engine.kernels.mpnn_decoder_preact.triton import (  # noqa: PLC0415
            triton_decoder_preact,
        )

        width = projection.node_width
        return triton_decoder_preact(
            edge_states,
            query,
            sequence,
            encoder,
            flat_indices,
            projection.weight[:, width : width + projection.edge_width],
            future.reshape(-1).float(),
            past.reshape(-1).float(),
        )
    width, edge_width = projection.node_width, projection.edge_width
    weight = projection.weight
    edges = F.linear(edge_states, weight[:, width : width + edge_width])
    shape = (*edge_states.shape[:-1], sequence.shape[-1])
    neighbor_sequence = sequence[flat_indices.reshape(-1)].view(shape)
    neighbor_encoder = encoder[flat_indices.reshape(-1)].view(shape)
    future, past = future.to(edges.dtype), past.to(edges.dtype)
    total = query.unsqueeze(2) + (future + past) * edges
    return (
        total
        + past * neighbor_sequence.to(edges.dtype)
        + future * neighbor_encoder.to(edges.dtype)
    )


class _Decode:
    """The autoregressive state of a batch of sequences, and the step that advances it.

    Every tensor a step reads or writes is allocated once, so the step can be captured
    in a CUDA graph and replayed; the step index lives on the device and the step
    advances it itself.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        encoded: EncodedMPNN,
        *,
        native: torch.Tensor,
        designable: torch.Tensor,
        bias: torch.Tensor,
        omit: torch.Tensor,
        temperature: float,
        triton: bool,
        argmax: bool = False,
    ) -> None:
        from foldjet_engine.modules.mpnn import build_decoding_masks  # noqa: PLC0415

        self.model = model
        self.encoded = encoded
        self.layers = list(model.decoder.layers)
        self.scale = self.layers[
            0
        ].neighbor_scale  # the layers' own divisor (30 released)
        self.temperature = temperature
        self.argmax = argmax
        self.triton = triton
        # the engine's message kernels take exactly 48 neighbours;
        # LigandMPNN's 32 take the reference reduction instead
        self.fused_message = triton and model.config.k_neighbors == _KERNEL_NEIGHBORS
        self.build_decoding_masks = build_decoding_masks

        batch, length = encoded.residue_mask.shape
        width = model.config.node_width
        device = encoded.edge_states.device
        self.batch, self.length = batch, length
        self.rows = torch.arange(batch, device=device)
        self.offsets = (self.rows * length)[:, None]
        self.patch = (
            torch.arange(length, device=device).expand(batch, length).contiguous()
        )

        self.native = native
        self.designable = designable
        self.bias = bias
        self.omit = omit

        # the decoding order and the masks it implies: refreshed in place by restart()
        self.order = torch.zeros((batch, length), dtype=torch.int64, device=device)
        self.future = torch.zeros(
            (batch, length, encoded.edge_mask.shape[-1], 1), device=device
        )
        self.past = torch.zeros_like(self.future)

        # the node tables the neighbours are read from: the original's h_V_stack[0..2]
        encoder_nodes = encoded.node_states
        self.node = [
            encoder_nodes,
            *[torch.zeros_like(encoder_nodes) for _ in self.layers[1:]],
        ]
        # the node side of the packed projection, by blocks, as the engine's own
        # PackedDecoderProjection node_side method computes them
        self.query_weight, self.query_bias, self.pair_weight, self.encoder_table = (
            [],
            [],
            [],
            [],
        )
        with torch.autocast(device.type, enabled=False):
            for layer in self.layers:
                projection = layer.node_message.input_projection
                node_width, edge_width = projection.node_width, projection.edge_width
                start = node_width + edge_width
                self.query_weight.append(
                    projection.weight[:, :node_width].float().contiguous()
                )
                self.query_bias.append(projection.bias.float().contiguous())
                self.pair_weight.append(
                    projection.weight[:, start:].float().contiguous()
                )
                neighbor_weight = (
                    projection.weight[:, start + node_width :].float().contiguous()
                )
                self.encoder_table.append(
                    F.linear(encoder_nodes.float(), neighbor_weight)
                    .reshape(batch * length, width)
                    .contiguous()
                )
        self.sequence_table = [torch.zeros_like(table) for table in self.encoder_table]

        self.sampled = torch.zeros((batch, length), dtype=torch.int64, device=device)
        self.probabilities = torch.zeros((batch, length, len(ALPHABET)), device=device)
        self.log_probabilities = torch.zeros_like(self.probabilities)
        self.position = torch.zeros((1,), dtype=torch.int64, device=device)
        self.graph: torch.cuda.CUDAGraph | None = None

    def restart(self, order: torch.Tensor) -> None:
        """Take a new decoding order and put the state back to the first step."""
        self.order.copy_(order)
        future, past = self.build_decoding_masks(
            self.encoded.neighbor_indices,
            self.encoded.residue_mask,
            self.order,
            self.patch,
            0,
            self.encoded.edge_mask,
        )
        self.future.copy_(future.to(self.future.dtype))
        self.past.copy_(past.to(self.past.dtype))
        self.reset()

    def reset(self) -> None:
        """Clear everything a decode writes (the encoder's own tables stay)."""
        for table in self.node[1:]:
            table.zero_()
        # W_seq h_S + W_nbr h_V_stack[l]: with h_S zero that is the encoder table at
        # level 0, and zero above it
        self.sequence_table[0].copy_(self.encoder_table[0])
        for table in self.sequence_table[1:]:
            table.zero_()
        self.sampled.zero_()
        self.probabilities.zero_()
        self.log_probabilities.zero_()
        self.position.zero_()

    def step(self) -> None:
        """Decode one position of every sequence."""
        model, rows = self.model, self.rows
        batch, length = self.batch, self.length
        at = self.order.gather(1, self.position.expand(batch, 1))[:, 0]
        neighbors = self.encoded.neighbor_indices[rows, at]
        flat = (neighbors + self.offsets).unsqueeze(1).contiguous()
        edges = self.encoded.edge_states[rows, at].unsqueeze(1).contiguous()
        future = self.future[rows, at].unsqueeze(1)
        past = self.past[rows, at].unsqueeze(1)
        edge_mask = self.encoded.edge_mask[rows, at].unsqueeze(1)
        residue_mask = self.encoded.residue_mask[rows, at].unsqueeze(1)

        states = None
        for level, layer in enumerate(self.layers):
            message = layer.node_message
            current = self.node[level][rows, at].unsqueeze(1)
            with torch.autocast(current.device.type, enabled=False):
                query = F.linear(
                    current.float(), self.query_weight[level], self.query_bias[level]
                )
            preactivation = _preactivation(
                message.input_projection,
                edges,
                query,
                self.sequence_table[level],
                self.encoder_table[level],
                flat,
                future,
                past,
                triton=self.triton,
            )
            if self.fused_message:
                states = message(current, preactivation, edge_mask, self.scale)
            else:
                reduced = message.reduced_hidden_features(
                    preactivation, edge_mask, self.scale
                )
                scale = edge_mask.sum(dim=-1, keepdim=True) / self.scale
                states = message.apply_reduced_hidden(current, reduced, scale)
            states = layer.node_transition(states, residue_mask)
            if level + 1 < len(self.layers):
                self.node[level + 1][rows, at] = states[:, 0]

        log_probabilities = model.output_projection(states, return_log_prob=True)
        log_probabilities = log_probabilities[:, 0].float()
        scaled = (
            log_probabilities + self.bias[rows, at]
        ) / self.temperature - self.omit * OMIT_PENALTY
        probabilities = torch.softmax(scaled, dim=-1)
        drawn = (
            probabilities.argmax(dim=-1)
            if self.argmax
            else torch.multinomial(probabilities, 1)[:, 0]
        )
        designable = self.designable[rows, at]
        chosen = torch.where(designable > 0, drawn, self.native[rows, at])
        self.sampled[rows, at] = chosen
        self.probabilities[rows, at] = designable[:, None] * probabilities
        self.log_probabilities[rows, at] = designable[:, None] * log_probabilities

        # the sequence embedding of the choice enters only the neighbour tables, whose
        # row for this position is final once it and the layers' states are written
        features = model.sequence_embedding(chosen[:, None])
        with torch.autocast(features.device.type, enabled=False):
            for level in range(len(self.layers)):
                pair = torch.cat(
                    [features[:, 0].float(), self.node[level][rows, at].float()], dim=-1
                )
                self.sequence_table[level].view(batch, length, -1)[rows, at] = F.linear(
                    pair, self.pair_weight[level]
                )
        self.position += 1

    def capture(self) -> None:
        """Record one step as a CUDA graph (the state is put back afterwards)."""
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.step()
        torch.cuda.current_stream().wait_stream(stream)
        self.reset()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.step()
        self.reset()
        self.graph = graph

    def run(self) -> None:
        """Decode every position."""
        for _ in range(self.length):
            if self.graph is None:
                self.step()
            else:
                self.graph.replay()


def _ligand_inputs(
    model: torch.nn.Module, structure: Structure, device: torch.device
) -> dict:
    if not isinstance(model, LigandMPNN):
        return {}
    coordinates, types, atom_mask = nearest_ligand_atoms(
        structure, model.config.atom_context_num
    )

    def tensor(array: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(array, device=device)[None]

    return {
        "ligand_coordinates": tensor(coordinates),
        "ligand_types": tensor(types),
        "ligand_mask": tensor(atom_mask),
    }


def _designable_positions(
    structure: Structure, designed_chains: tuple[str, ...], fixed: np.ndarray | None
) -> np.ndarray:
    """``[L]`` mask of the positions a run decides, the original's ``chain_mask``."""
    length = len(structure.sequence)
    unknown = set(designed_chains) - set(structure.chain_id)
    if unknown:
        message = f"no such chain: {', '.join(sorted(unknown))}"
        raise ValueError(message)
    chosen = (
        np.isin(structure.chain_id, designed_chains)
        if designed_chains
        else np.ones(length, bool)
    )
    designable = chosen & structure.residue_mask
    if fixed is not None:
        if fixed.shape != (length,):
            message = f"the fixed-position mask is {fixed.shape}, not ({length},)"
            raise ValueError(message)
        designable = designable & ~fixed.astype(bool)
    if not designable.any():
        message = "no position is designed: every chain is fixed or masked"
        raise ValueError(message)
    return designable


def _collect(
    model: torch.nn.Module, decode: _Decode, designable: np.ndarray
) -> list[Design]:
    """Score a finished batch the way the original scores its samples, and pack it."""
    sampled = decode.sampled
    scores = model.score_sequence(
        decode.encoded, sampled, decode.order, decode.patch, return_log_prob=True
    ).float()
    picked = scores.gather(-1, sampled[:, :, None])[:, :, 0]
    counted = decode.designable
    total = counted.sum(-1).clamp(min=1)
    nll = -(picked * counted).sum(-1) / total
    matched = ((sampled == decode.native) * counted).sum(-1) / total
    letters = sampled.cpu().numpy()
    probabilities = decode.probabilities.float().cpu().numpy()
    conditional = decode.log_probabilities.float().cpu().numpy()
    order = decode.order.cpu().numpy()
    return [
        Design(
            sequence="".join(ALPHABET[index] for index in letters[row]),
            designed=designable,
            log_probabilities=conditional[row],
            probabilities=probabilities[row],
            decoding_order=order[row],
            negative_log_likelihood=float(nll[row]),
            recovery=float(matched[row]),
        )
        for row in range(decode.batch)
    ]


@torch.no_grad()
def generate(
    model: torch.nn.Module,
    structure: Structure,
    *,
    sequences: int = 1,
    temperature: float = 0.1,
    designed_chains: tuple[str, ...] = (),
    fixed: np.ndarray | None = None,
    omit: str = DEFAULT_OMIT,
    bias: np.ndarray | None = None,
    seed: int = 0,
    batch: int = 0,
    orders: np.ndarray | None = None,
    argmax: bool = False,
    graph: bool = True,
    precision: str = "bf16",
) -> list[Design]:
    """Sample ``sequences`` sequences for ``structure``, the original's ``sample``.

    ``designed_chains`` limits the design to those chains (default: every chain) and
    ``fixed [L]`` keeps further positions at the structure's own residue; both are
    decoded before the designed ones, as in the original. ``bias [L, 21]`` is added to
    the logits and ``omit`` names the amino acids no sample may use. ``batch`` sequences
    are decoded at once (default: all of them). Every sequence gets its own decoding
    order, as both originals draw one; ``orders [sequences, L]`` gives them instead.
    ``argmax`` takes the most probable amino acid at every step rather than a draw.
    ``precision`` ``"fp32"`` drops the bf16 autocast of the scoring path (the original's
    own arithmetic; the Triton kernels have no fp32 range and raise there).
    """
    device = next(model.parameters()).device
    length = len(structure.sequence)
    if precision not in {"bf16", "fp32"}:
        message = f"precision {precision!r}: 'bf16' or 'fp32'"
        raise ValueError(message)
    if temperature <= 0:
        message = (
            f"temperature {temperature}: the original's sampling needs a positive one"
        )
        raise ValueError(message)
    batch = batch or sequences
    designable = _designable_positions(structure, designed_chains, fixed)
    if orders is not None and orders.shape != (sequences, length):
        message = f"the decoding orders are {orders.shape}, not ({sequences}, {length})"
        raise ValueError(message)

    native = encode_sequence(structure.sequence, length).to(device)
    designable_t = torch.as_tensor(designable, dtype=torch.float32, device=device)
    bias_t = torch.as_tensor(
        bias if bias is not None else np.zeros((length, len(ALPHABET)), np.float32),
        dtype=torch.float32,
        device=device,
    )
    omit_t = torch.as_tensor(omission(omit), device=device)

    def tensor(array: np.ndarray, dtype: torch.dtype | None = None) -> torch.Tensor:
        return torch.as_tensor(array, dtype=dtype, device=device)[None]

    autocast = device.type == "cuda" and precision == "bf16"
    triton = model.backend == "triton" and device.type == "cuda"
    designs: list[Design] = []
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=autocast):
        encoded = model.encode_backbone(
            tensor(structure.backbone),
            tensor(structure.residue_mask, torch.float32),
            tensor(structure.residue_index),
            tensor(structure.chain_index),
            **_ligand_inputs(model, structure, device),
        )
        decode: _Decode | None = None
        width = 0
        drawn = 0
        while drawn < sequences:
            count = min(batch, sequences - drawn)
            if decode is None or count != width:
                expanded = _expand(encoded, count)
                decode = _Decode(
                    model,
                    expanded,
                    native=native[None].expand(count, length).contiguous(),
                    designable=designable_t[None].expand(count, length).contiguous(),
                    bias=bias_t[None].expand(count, length, len(ALPHABET)).contiguous(),
                    omit=omit_t,
                    temperature=temperature,
                    triton=triton,
                    argmax=argmax,
                )
                width = count
                if graph and device.type == "cuda":
                    decode.capture()
            if orders is not None:
                drawn_orders = torch.as_tensor(
                    orders[drawn : drawn + count], dtype=torch.int64, device=device
                )
            else:
                drawn_orders = decoding_orders(
                    torch.as_tensor(designable, device=device), count, seed + drawn
                )
            decode.restart(drawn_orders.contiguous())
            decode.run()
            designs.extend(_collect(model, decode, designable))
            drawn += count
    return designs


def fasta(
    structure: Structure, designs: list[Design], *, name: str, temperature: float
) -> str:
    """Write the designs as FASTA, chains split by ``/`` as the original writes them."""
    breaks = np.flatnonzero(np.diff(structure.chain_index)) + 1

    def chained(sequence: str) -> str:
        parts, start = [], 0
        for stop in (*breaks, len(sequence)):
            parts.append(sequence[start:stop])
            start = stop
        return "/".join(parts)

    lines = [f">{name}, T={temperature}, native", chained(structure.sequence)]
    for index, design in enumerate(designs, start=1):
        lines.append(
            f">{name}, T={temperature}, sample={index}, "
            f"score={design.negative_log_likelihood:.4f}, "
            f"seq_recovery={design.recovery:.4f}"
        )
        lines.append(chained(design.sequence))
    return "\n".join(lines) + "\n"
