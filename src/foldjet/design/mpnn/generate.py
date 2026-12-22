"""ProteinMPNN / LigandMPNN autoregressive sequence generation, released weights.

The modules are foldjet-engine's and the semantics are the original's ``sample``: one
encoder pass per backbone, then one decoding step per residue in a random order, each
step choosing one position of every sequence of the batch from
``softmax((logits + bias) / temperature)``. Positions that are not designed keep the
structure's own residue and are decoded first, exactly as in the original.

The residues are padded up to a whole design bucket
(:func:`foldjet.design.structure.bucketed`, 64) before the encoder, so the kernels and
the captured graph see one of a handful of lengths rather than whatever a file holds.
The padding is masked off and decoded by nobody: it changes no real position's
neighbours, no real position's residue, and -- being appended to every decoding order
rather than drawn into it -- not one number of the RNG stream either.

A step runs on ``[B, 1, K]`` tensors -- the decoder projection in its decoding-step form
(``PackedDecoderProjection.decode_step()``), the message reduction, the residual
transition and the output head -- and the whole step is replayed from one CUDA graph, so
the decode costs no host work per residue. The neighbour tables the step gathers from
span every position; only the query row is the decoded one. The teacher-forced score of
a finished sequence is :meth:`ProteinMPNN.score_sequence` under that sequence's own
decoding order, as the original scores its samples.

The RNG stream is not the original's: the decoding orders are drawn from ``seed`` the
way :mod:`foldjet.design.mpnn` draws its scoring orders, and the amino acids from
torch's own generator. The distribution is the original's, a run is not.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
import torch

from foldjet.utils import seed as seeding
from foldjet.design.generation.sequence_base import fasta_text, require_positive_temperature
from foldjet.design.sequence.core import (
    counted_positions,
    decoding_orders,
    encode,
    encode_sequence,
    log_probabilities,
    negative_log_likelihood,
)
from foldjet.design.structure import ALPHABET, BUCKET, bucketed

if TYPE_CHECKING:
    from collections.abc import Iterator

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


@contextlib.contextmanager
def uncached_autocast() -> Iterator[None]:
    """Keep autocast's weight-cast cache out of a CUDA-graph capture.

    The warm-up before it is covered too.

    ``torch.autocast`` caches the bf16 copy of every fp32 weight it casts, for the life
    of the OUTERMOST autocast context. A cast made while a
    graph is captured is allocated from that graph's private pool; the cache then hands
    the same tensor to a LATER capture (another bucket,
    another width) as an operand, and when the outer context ends the cache is cleared
    and the tensor freed -- the earlier graphs still read
    it on every replay, from a block the pool has given back (compute-sanitizer:
    "Invalid __global__ read ... in nvjet_tst_64x8_..._bias"
    inside ``cuGraphLaunch``; an illegal memory access after the first groups of a
    ``design sample --num 8`` run on the H100, where the pytorch
    backend casts fp32 weights per call). Inside this context casts are neither stored
    nor reused, so a graph owns its casts. It keeps the
    caller's autocast (enabled, dtype) as it is, and does nothing when there is none.
    """
    if not torch.is_autocast_enabled("cuda"):
        yield
        return
    with torch.autocast(
        "cuda",
        dtype=torch.get_autocast_dtype("cuda"),
        enabled=True,
        cache_enabled=False,
    ):
        yield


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
        # the engine's message kernels take exactly 48 neighbours;
        # LigandMPNN's 32 take the reference reduction instead
        self.fused_message = triton and model.config.k_neighbors == _KERNEL_NEIGHBORS
        self.build_decoding_masks = build_decoding_masks

        batch, length = encoded.residue_mask.shape
        device = encoded.edge_states.device
        self.batch, self.length = batch, length
        self.rows = torch.arange(batch, device=device)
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
        # the decoder projection in its decoding-step form: one query row per sequence,
        # the two neighbour tables [B, L, 128] apart from it (the engine's
        # PackedDecoderProjection.decode_step; the parameters are the layer's own)
        self.projection = [
            layer.node_message.input_projection.decode_step(
                backend="triton" if triton else "pytorch"
            )
            for layer in self.layers
        ]
        # the encoder-node table each step's future-masked neighbours are read from,
        # in fp32 as the projection's own node side computes it under bf16 autocast
        self.encoder_table = [
            step.encoder_term(encoder_nodes.float()) for step in self.projection
        ]
        self.sequence_table = [torch.zeros_like(table) for table in self.encoder_table]

        # the draws of every step, handed in as Gumbel noise per sample and position, so
        # a replayed graph reads a buffer and not the generator's moving Philox offset
        self.gumbel = torch.zeros((batch, length, len(ALPHABET)), device=device)
        self.sampled = torch.zeros((batch, length), dtype=torch.int64, device=device)
        self.probabilities = torch.zeros((batch, length, len(ALPHABET)), device=device)
        self.log_probabilities = torch.zeros_like(self.probabilities)
        self.position = torch.zeros((1,), dtype=torch.int64, device=device)
        self.graph: torch.cuda.CUDAGraph | None = None

    def load(
        self,
        encoded: EncodedMPNN,
        *,
        native: torch.Tensor,
        designable: torch.Tensor,
        bias: torch.Tensor,
    ) -> None:
        """Put other backbones' tensors into the buffers a captured graph reads.

        Every tensor a step touches keeps its address, so a graph captured for one set of
        backbones replays for the next of the same padded length and width. Row ``r`` of
        each argument is the data of the backbone sequence ``r`` belongs to.
        """
        for name in (
            "node_states",
            "edge_states",
            "neighbor_indices",
            "residue_mask",
            "edge_mask",
        ):
            getattr(self.encoded, name).copy_(getattr(encoded, name))
        self.native.copy_(native)
        self.designable.copy_(designable)
        self.bias.copy_(bias)
        nodes = self.encoded.node_states.float()
        for table, step in zip(self.encoder_table, self.projection, strict=True):
            table.copy_(step.encoder_term(nodes))

    def restart(
        self, order: torch.Tensor, gumbel: torch.Tensor | None = None
    ) -> None:
        """Take a new decoding order and put the state back to the first step."""
        self.order.copy_(order)
        if gumbel is not None:
            self.gumbel.copy_(gumbel)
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
        batch = self.batch
        at = self.order.gather(1, self.position.expand(batch, 1))[:, 0]
        neighbors = self.encoded.neighbor_indices[rows, at].unsqueeze(1).contiguous()
        edges = self.encoded.edge_states[rows, at].unsqueeze(1).contiguous()
        future = self.future[rows, at].unsqueeze(1)
        past = self.past[rows, at].unsqueeze(1)
        edge_mask = self.encoded.edge_mask[rows, at].unsqueeze(1)
        residue_mask = self.encoded.residue_mask[rows, at].unsqueeze(1)

        states = None
        currents = []
        for level, layer in enumerate(self.layers):
            message = layer.node_message
            # the row this layer reads is final once the layer below has written it,
            # so the sequence table below takes the same tensor rather than a gather
            current = self.node[level][rows, at].unsqueeze(1)
            currents.append(current)
            preactivation = self.projection[level](
                current.float(),
                edges,
                self.sequence_table[level],
                self.encoder_table[level],
                neighbors,
                future,
                past,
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
            else (scaled + self.gumbel[rows, at]).argmax(dim=-1)
        )
        designable = self.designable[rows, at]
        chosen = torch.where(designable > 0, drawn, self.native[rows, at])
        self.sampled[rows, at] = chosen
        self.probabilities[rows, at] = designable[:, None] * probabilities
        self.log_probabilities[rows, at] = designable[:, None] * log_probabilities

        # the sequence embedding of the choice enters only the neighbour tables, whose
        # row for this position is final once it and the layers' states are written
        features = model.sequence_embedding(chosen[:, None]).float()
        for level, step in enumerate(self.projection):
            self.sequence_table[level][rows, at] = step.sequence_term(
                features, currents[level].float()
            )[:, 0]
        self.position += 1

    def capture(self) -> None:
        """Record one step as a CUDA graph (the state is put back afterwards).

        ``capture_error_mode="thread_local"`` as every other capture in the package:
        torch's default ("global") makes a capture fail any CUDA call issued by any
        *other* thread of the process, so a pinned-memory loader or a writer thread
        running beside a decode would kill the capture, intermittently.
        """
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.step()
        torch.cuda.current_stream().wait_stream(stream)
        self.reset()
        from foldjet.models.execution import capture_graph  # noqa: PLC0415

        with uncached_autocast(), capture_graph() as graph:
            self.step()
        self.reset()
        self.graph = graph

    def run(self, steps: int | None = None) -> None:
        """Decode ``steps`` positions (default every one the tensors hold).

        A bucketed run passes the real residue count: the padded positions sit at the
        end of every decoding order, are designed by nobody and are read by no real
        position's neighbour list, so stepping over them would only cost time. The
        *shapes* are the bucket's, which is what the launch configurations and the
        captured graph are keyed by; the step count is the structure's.
        """
        for _ in range(self.length if steps is None else steps):
            if self.graph is None:
                self.step()
            else:
                self.graph.replay()


def _designable_positions(
    structure: Structure, designed_chains: tuple[str, ...], fixed: np.ndarray | None
) -> np.ndarray:
    """``[L]`` mask of the positions a run decides, the original's ``chain_mask``.

    The same mask scoring builds (``sequence.core.counted_positions``); a run
    that designs nothing is refused here even when no position was held fixed,
    because a sample with nothing to sample is a mistake where a score of nothing is
    merely empty.
    """
    designable = counted_positions(
        structure, designed_chains, fixed=fixed, what="designed"
    )
    if not designable.any():
        message = "no position is designed: every chain is fixed or masked"
        raise ValueError(message)
    return designable


def _collect(
    model: torch.nn.Module, decode: _Decode, designable: np.ndarray, length: int
) -> list[Design]:
    """Score a finished batch the way the original scores its samples, and pack it.

    ``length`` is the structure's own residue count: the bucket's padding is scored
    with the batch (it counts for nothing, being designed by nobody) and dropped here,
    so a design holds the residues the file holds.
    """
    sampled = decode.sampled
    scores = log_probabilities(
        model, decode.encoded, sampled, decode.order, decode.patch
    )
    counted = decode.designable
    total = counted.sum(-1).clamp(min=1)
    _, nll = negative_log_likelihood(scores, sampled, counted)
    matched = ((sampled == decode.native) * counted).sum(-1) / total
    letters = sampled[:, :length].cpu().numpy()
    probabilities = decode.probabilities[:, :length].float().cpu().numpy()
    conditional = decode.log_probabilities[:, :length].float().cpu().numpy()
    order = decode.order[:, :length].cpu().numpy()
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

    Every array here is the structure's own length; the model runs on the bucketed
    length and the designs come back trimmed, so a caller never sees the padding.
    """
    device = next(model.parameters()).device
    length = len(structure.sequence)
    if precision not in {"bf16", "fp32"}:
        message = f"precision {precision!r}: 'bf16' or 'fp32'"
        raise ValueError(message)
    require_positive_temperature(temperature)
    batch = batch or sequences
    designable = _designable_positions(structure, designed_chains, fixed)
    if orders is not None and orders.shape != (sequences, length):
        message = f"the decoding orders are {orders.shape}, not ({sequences}, {length})"
        raise ValueError(message)

    # the model sees a whole bucket; everything per position is padded to it, and the
    # padding is designed by nobody, so it changes no real position's result
    padded_structure = bucketed(structure, BUCKET)
    padded = len(padded_structure.sequence)
    pad = padded - length

    native = encode_sequence(padded_structure.sequence, padded).to(device)
    designable_t = torch.as_tensor(
        np.pad(designable.astype(np.float32), (0, pad)), device=device
    )
    bias_t = torch.zeros((padded, len(ALPHABET)), device=device)
    if bias is not None:
        bias_t[:length] = torch.as_tensor(bias, dtype=torch.float32, device=device)
    omit_t = torch.as_tensor(omission(omit), device=device)
    # the bucket's rows go last in every decoding order, after every real residue
    tail = torch.arange(length, padded, device=device)

    autocast = device.type == "cuda" and precision == "bf16"
    triton = model.backend == "triton" and device.type == "cuda"
    designs: list[Design] = []
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=autocast):
        encoded = encode(model, padded_structure, device)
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
                    native=native[None].expand(count, padded).contiguous(),
                    designable=designable_t[None].expand(count, padded).contiguous(),
                    bias=bias_t[None].expand(count, padded, len(ALPHABET)).contiguous(),
                    omit=omit_t,
                    temperature=temperature,
                    triton=triton,
                    argmax=argmax,
                )
                width = count
                if graph and device.type == "cuda":
                    decode.capture()
            indices = range(drawn, drawn + count)
            if orders is not None:
                drawn_orders = torch.as_tensor(
                    orders[drawn : drawn + count], dtype=torch.int64, device=device
                )
            else:
                # drawn at the structure's own length: the bucket must not move the
                # RNG stream, so the padding is appended rather than ordered
                drawn_orders = decoding_orders(
                    torch.as_tensor(designable, device=device), count, seed, indices
                )
            if pad:
                drawn_orders = torch.cat(
                    [drawn_orders, tail[None].expand(count, pad)], dim=1
                )
            # the amino-acid draws are per sample too, at the structure's own length:
            # the bucket pads them with zeros and never moves a real position's noise
            noise = None
            if not argmax:
                noise = seeding.sample_gumbel(
                    seed, indices, (length, len(ALPHABET)), device=device
                )
                noise = torch.nn.functional.pad(noise, (0, 0, 0, pad))
            decode.restart(drawn_orders.contiguous(), noise)
            decode.run(length)
            designs.extend(_collect(model, decode, designable, length))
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

    records = [(f"{name}, T={temperature}, native", chained(structure.sequence))]
    records.extend(
        (
            f"{name}, T={temperature}, sample={index}, "
            f"score={design.negative_log_likelihood:.4f}, "
            f"seq_recovery={design.recovery:.4f}",
            chained(design.sequence),
        )
        for index, design in enumerate(designs, start=1)
    )
    return fasta_text(records)
