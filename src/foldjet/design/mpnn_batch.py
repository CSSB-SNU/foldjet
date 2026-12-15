"""ProteinMPNN / LigandMPNN over many backbones in one process.

``foldjet design sample`` and ``design score`` used to take one structure per process, so
every backbone paid the interpreter, the imports, the checkpoint, the CUDA context, the
kernel and graph set-up and the structure read. At the scale the models are used at
(8-20 sequences for each of hundreds to tens of thousands of backbones) that fixed cost is
most of the run. Here one model serves every backbone, and:

* **Bucketed batches.** Backbones are grouped by padded length (the design bucket, 64
  residues) and ``items`` of one bucket are decoded together, ``rows = items x sequences``
  to a step. A group is always the same width (a short last group repeats its first
  backbone; the repeats are dropped), so there is one captured decoding graph per bucket
  and every group of that bucket replays it: the backbone-dependent tensors are copied
  into the buffers the graph reads (:meth:`_Decode.load`).
* **One seed contract.** Backbone ``name`` runs with ``backbone_seed(seed, name)``, and
  inside it sample ``i`` is the single-structure path's sample ``i``: its decoding order and
  its draws are functions of ``(backbone seed, i)`` only. A backbone's sequences therefore do
  not depend on which backbones shared its batch, nor on their order. (The arithmetic of a
  batch of ``W`` rows may tile differently from a batch of 8, so a draw that is a near tie in
  bf16 can differ; see docs/guides/DESIGN.md for the measured agreement.)
* **Overlap.** The reads run in forked helpers ahead of the card
  (:class:`foldjet.design._prefetch.Readahead`); the host prepares the next group while the
  card decodes the current one.

``sample_many`` and ``score_many`` take ``(index, name, Structure | ReadError)`` triples
and call ``emit`` once per backbone, in the order backbones finish, with a result that
carries the error of a backbone that could not be run instead of stopping the others.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np
import torch

from foldjet.design import mpnn_generate as _generate
from foldjet.design.inputs import backbone_seed
from foldjet.design.sequence.core import (
    counted_positions,
    decoding_orders,
    encode_sequence,
    log_probabilities,
    negative_log_likelihood,
)
from foldjet.design.structure import ALPHABET, BUCKET, bucketed, nearest_ligand_atoms

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from foldjet.design.structure import Structure

#: Rows (sequences) one decoding batch holds when ``items`` is left to this module.
AUTO_ROWS = 256
#: Padded residues x rows one batch may hold: the decode state is ``rows x padded x 48 x 128``.
ROW_BUDGET = 65536
#: Captured graphs kept (one per bucket and width); the least recently used is dropped.
GRAPHS_KEPT = 8
_FIELDS = ("node_states", "edge_states", "neighbor_indices", "residue_mask", "edge_mask")


@dataclass
class Timing:
    """Host seconds by stage, and the card's span over the launched work."""

    waiting: float = 0.0  # blocked on the readers
    admitting: float = 0.0  # per-backbone host work (masks, orders, draws)
    preparing: float = 0.0  # per-group host work (stacking, encoder)
    launching: float = 0.0  # enqueueing the decode
    finishing: float = 0.0  # waiting for the card and copying results out
    emitting: float = 0.0  # the caller's emit (building the result files)
    card: float = 0.0  # CUDA-event span of every launch, summed
    groups: int = 0
    captures: int = 0
    backbones: int = 0
    failed: int = 0
    extra: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, float]:
        """Plain numbers for a log or a JSON line."""
        return {
            key: (round(value, 4) if isinstance(value, float) else value)
            for key, value in self.__dict__.items()
            if key != "extra"
        } | self.extra


@dataclass(frozen=True)
class Failure:
    """A backbone that was not run: ``reason`` is the reader's or the validator's own message."""

    index: int
    name: str
    reason: str


@dataclass(frozen=True)
class Sampled:
    """One backbone's ``num`` designs."""

    index: int
    name: str
    seed: int
    structure: Structure
    designs: list[_generate.Design]


@dataclass(frozen=True)
class Scored:
    """One backbone's own sequence scored: ``log_probabilities [L, 21]`` only if asked for."""

    index: int
    name: str
    seed: int
    structure: Structure
    negative_log_likelihood: float
    scored: np.ndarray
    log_probabilities: np.ndarray | None


def rows_per_batch(padded: int, per_item: int, items: int) -> int:
    """Backbones in one batch of bucket length ``padded`` with ``per_item`` rows each.

    ``items`` > 0 is the caller's number (capped by the row budget); 0 aims at
    :data:`AUTO_ROWS` rows.
    """
    wanted = items if items > 0 else max(1, AUTO_ROWS // max(1, per_item))
    return max(1, min(wanted, ROW_BUDGET // (padded * max(1, per_item))))


def _width(full: int, count: int, captured: bool) -> int:
    """Backbones a group of ``count`` is run as: the bucket's full width, or a power of two.

    A short last group of a bucket reuses the full width when a graph for it exists (it
    repeats the first backbone, the repeats are dropped); otherwise a capture would cost
    more than the padding, so it runs at the smallest power of two that holds it.
    """
    if count >= full or captured:
        return full
    return min(full, 1 << (count - 1).bit_length())


def _encode_group(
    model: torch.nn.Module, structures: list[Structure], device: torch.device
) -> object:
    """One encoder pass over equally long (bucketed) backbones, one row each."""
    from foldjet_engine.modules.mpnn import LigandMPNN  # noqa: PLC0415

    def stacked(
        get: Callable[[Structure], np.ndarray], dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        return torch.as_tensor(
            np.stack([get(s) for s in structures]), dtype=dtype, device=device
        )

    ligand = {}
    if isinstance(model, LigandMPNN):
        atoms = [nearest_ligand_atoms(s, model.config.atom_context_num) for s in structures]
        ligand = {
            "ligand_coordinates": torch.as_tensor(np.stack([a[0] for a in atoms]), device=device),
            "ligand_types": torch.as_tensor(np.stack([a[1] for a in atoms]), device=device),
            "ligand_mask": torch.as_tensor(np.stack([a[2] for a in atoms]), device=device),
        }
    return model.encode_backbone(
        stacked(lambda s: s.backbone),
        stacked(lambda s: s.residue_mask, torch.float32),
        stacked(lambda s: s.residue_index),
        stacked(lambda s: s.chain_index),
        **ligand,
    )


def _rows(encoded: object, index: torch.Tensor) -> object:
    return replace(
        encoded, **{f: getattr(encoded, f).index_select(0, index) for f in _FIELDS}
    )


@dataclass
class _Item:
    index: int
    name: str
    seed: int
    structure: Structure
    padded: Structure
    designable: np.ndarray  # [L] the positions this item decides (or scores)
    bias: np.ndarray | None = None
    orders: torch.Tensor | None = None  # [num, P] on the CPU
    noise: torch.Tensor | None = None  # [num, P, 21]


@dataclass
class _Flight:
    """A launched group: results still on the card."""

    items: list[_Item]
    snapshots: list[dict[str, torch.Tensor]]
    begin: torch.cuda.Event | None
    end: torch.cuda.Event | None
    started: float


class _Pipeline:
    """Group arriving backbones by bucket and run each full group (see the module docstring).

    ``admit(item_without_payload)`` validates a backbone and builds its host-side data
    (raising ``ValueError`` fails that backbone only); ``launch(items)`` enqueues a group
    and returns a flight; ``finish(flight)`` waits for it and emits. The host admits and
    prepares group ``k + 1`` while the card runs group ``k``.
    """

    def __init__(
        self,
        stream: Iterable[tuple[int, str, object]],
        *,
        seed: int,
        size: Callable[[int], int],
        admit: Callable[[int, str, int, Structure], _Item],
        launch: Callable[[list[_Item], int], _Flight],
        finish: Callable[[_Flight], None],
        failed: Callable[[Failure], None],
        timing: Timing,
    ) -> None:
        self.stream, self.seed, self.size = stream, seed, size
        self.admit, self.launch, self.finish = admit, launch, finish
        self.failed, self.timing = failed, timing

    def run(self) -> None:
        from foldjet.design._prefetch import ReadError  # noqa: PLC0415

        timing = self.timing
        pending: dict[int, list[_Item]] = {}
        flying: _Flight | None = None

        def go(items: list[_Item], padded: int) -> None:
            nonlocal flying
            if flying is not None:
                started = time.perf_counter()
                self.finish(flying)
                timing.finishing += time.perf_counter() - started
                flying = None
            started = time.perf_counter()
            flying = self.launch(items, padded)
            timing.launching += time.perf_counter() - started
            timing.groups += 1

        iterator = iter(self.stream)
        while True:
            started = time.perf_counter()
            try:
                index, name, structure = next(iterator)
            except StopIteration:
                timing.waiting += time.perf_counter() - started
                break
            timing.waiting += time.perf_counter() - started
            if isinstance(structure, ReadError):
                timing.failed += 1
                self.failed(Failure(index, name, str(structure)))
                continue
            started = time.perf_counter()
            try:
                item = self.admit(
                    index, name, backbone_seed(self.seed, name), structure
                )
            except (ValueError, RuntimeError) as error:
                timing.admitting += time.perf_counter() - started
                timing.failed += 1
                self.failed(Failure(index, name, str(error)))
                continue
            timing.admitting += time.perf_counter() - started
            padded = len(item.padded.sequence)
            group = pending.setdefault(padded, [])
            group.append(item)
            if len(group) >= self.size(padded):
                pending.pop(padded)
                go(group, padded)
        for padded in sorted(pending):
            go(pending[padded], padded)
        if flying is not None:
            started = time.perf_counter()
            self.finish(flying)
            timing.finishing += time.perf_counter() - started


def _events(device: torch.device) -> tuple[object, object]:
    if device.type != "cuda":
        return None, None
    return torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)


def _padded_tail(order: torch.Tensor, length: int, padded: int) -> torch.Tensor:
    """The bucket's residues go last in every decoding order (``[n, length]`` -> ``[n, padded]``)."""
    if padded == length:
        return order
    tail = torch.arange(length, padded)
    return torch.cat([order, tail[None].expand(order.shape[0], padded - length)], dim=1)


@torch.no_grad()
def sample_many(  # noqa: PLR0913, PLR0915
    model: torch.nn.Module,
    stream: Iterable[tuple[int, str, object]],
    emit: Callable[[Sampled | Failure], None],
    *,
    seed: int = 0,
    sequences: int = 1,
    temperature: float = 0.1,
    designed_chains: tuple[str, ...] = (),
    fixed: tuple[str, ...] = (),
    omit: str = _generate.DEFAULT_OMIT,
    amino_acids: dict[str, float] | None = None,
    batch: int = 0,
    items: int = 0,
    argmax: bool = False,
    graph: bool = True,
    precision: str = "bf16",
    probabilities: bool = False,
) -> Timing:
    """Sample ``sequences`` sequences for every backbone of ``stream``.

    ``batch`` is the sequences of one backbone decoded at once (0: all of them) and
    ``items`` the backbones of one bucket decoded together (0: enough for about
    :data:`AUTO_ROWS` rows). The remaining options are :func:`mpnn_generate.generate`'s.
    ``probabilities`` keeps the per-position tables (``--probs``); without it the designs
    carry empty ones.
    """
    if precision not in {"bf16", "fp32"}:
        message = f"precision {precision!r}: 'bf16' or 'fp32'"
        raise ValueError(message)
    if temperature <= 0:
        message = (
            f"temperature {temperature}: the original's sampling needs a positive one"
        )
        raise ValueError(message)
    device = next(model.parameters()).device
    chunk = min(batch or sequences, sequences)
    cuda = device.type == "cuda"
    autocast = cuda and precision == "bf16"
    triton = model.backend == "triton" and cuda
    omit_t = torch.as_tensor(_generate.omission(omit), device=device)
    timing = Timing()
    decodes: OrderedDict[tuple[int, int], _generate._Decode] = OrderedDict()  # noqa: SLF001
    nothing = np.zeros((0, len(ALPHABET)), np.float32)

    def size(padded: int) -> int:
        return rows_per_batch(padded, chunk, items)

    def admit(index: int, name: str, item_seed: int, structure: Structure) -> _Item:
        keep = _generate.fixed_positions(structure, fixed) if fixed else None
        designable = _generate._designable_positions(  # noqa: SLF001
            structure, designed_chains, keep
        )
        length = len(structure.sequence)
        padded = bucketed(structure, BUCKET)
        bias = (
            _generate.logit_bias(length, amino_acids=amino_acids)
            if amino_acids
            else None
        )
        # drawn at the structure's own length, the padding appended: as ``generate`` draws
        indices = range(sequences)
        orders = _padded_tail(
            decoding_orders(torch.as_tensor(designable), sequences, item_seed, indices),
            length,
            len(padded.sequence),
        )
        noise = None
        if not argmax:
            from foldjet.utils import seed as seeding  # noqa: PLC0415

            drawn = seeding.sample_gumbel(item_seed, indices, (length, len(ALPHABET)))
            noise = torch.nn.functional.pad(
                drawn, (0, 0, 0, len(padded.sequence) - length)
            )
        return _Item(
            index, name, item_seed, structure, padded, designable, bias, orders, noise
        )

    def decode_for(
        padded: int, width: int, enc: object, native: torch.Tensor,
        designable: torch.Tensor, bias: torch.Tensor,
    ) -> _generate._Decode:  # noqa: SLF001
        key = (padded, width)
        decode = decodes.get(key)
        if decode is None:
            decode = _generate._Decode(  # noqa: SLF001
                model,
                enc,
                native=native,
                designable=designable,
                bias=bias,
                omit=omit_t,
                temperature=temperature,
                triton=triton,
                argmax=argmax,
            )
            if graph and cuda:
                decode.capture()
                timing.captures += 1
            decodes[key] = decode
            while len(decodes) > GRAPHS_KEPT:
                decodes.popitem(last=False)
        else:
            decodes.move_to_end(key)
            decode.load(enc, native=native, designable=designable, bias=bias)
        return decode

    def launch(group: list[_Item], padded: int) -> _Flight:
        started = time.perf_counter()
        count = len(group)
        wide = _width(size(padded), count, (padded, size(padded) * chunk) in decodes)
        full = group + [group[0]] * (wide - count)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=autocast):
            encoded = _encode_group(model, [i.padded for i in full], device)
            native = torch.stack(
                [encode_sequence(i.padded.sequence, padded) for i in full]
            ).to(device)
            designable = torch.as_tensor(
                np.stack(
                    [np.pad(i.designable.astype(np.float32), (0, padded - len(i.designable))) for i in full]
                ),
                device=device,
            )
            bias = torch.zeros((wide, padded, len(ALPHABET)), device=device)
            for row, i in enumerate(full):
                if i.bias is not None:
                    bias[row, : len(i.bias)] = torch.as_tensor(i.bias, device=device)
            orders = torch.stack([i.orders for i in full])
            noises = None if argmax else torch.stack([i.noise for i in full])
            steps = max(len(i.structure.sequence) for i in group)
            timing.preparing += time.perf_counter() - started
            begin, end = _events(device)
            if begin is not None:
                begin.record()
            snapshots = []
            for first in range(0, sequences, chunk):
                howmany = min(chunk, sequences - first)
                # slot s of an item holds sample first + s; a slot past the last sample
                # repeats the first one (decoded, dropped)
                slot = torch.arange(chunk)
                sample = first + torch.where(slot < howmany, slot, torch.zeros_like(slot))
                item_of = torch.arange(wide).repeat_interleave(chunk)
                sample_of = sample.repeat(wide)
                device_item = item_of.to(device)
                decode = decode_for(
                    padded,
                    wide * chunk,
                    _rows(encoded, device_item),
                    native.index_select(0, device_item),
                    designable.index_select(0, device_item),
                    bias.index_select(0, device_item),
                )
                decode.restart(
                    orders[item_of, sample_of].to(device).contiguous(),
                    None if noises is None else noises[item_of, sample_of].to(device),
                )
                decode.run(steps)
                scores = log_probabilities(
                    model, decode.encoded, decode.sampled, decode.order, decode.patch
                )
                _, nll = negative_log_likelihood(scores, decode.sampled, decode.designable)
                total = decode.designable.sum(-1).clamp(min=1)
                matched = ((decode.sampled == decode.native) * decode.designable).sum(-1) / total
                snapshot = {
                    "sampled": decode.sampled.clone(),
                    "order": decode.order.clone(),
                    "nll": nll,
                    "matched": matched,
                    "first": first,
                    "howmany": howmany,
                }
                if probabilities:
                    snapshot["probabilities"] = decode.probabilities.clone()
                    snapshot["log_probabilities"] = decode.log_probabilities.clone()
                snapshots.append(snapshot)
            if end is not None:
                end.record()
        return _Flight(group, snapshots, begin, end, started)

    def finish(flight: _Flight) -> None:
        group = flight.items
        results: list[list[_generate.Design | None]] = [[None] * sequences for _ in group]
        if flight.end is not None:
            flight.end.synchronize()
            timing.card += flight.begin.elapsed_time(flight.end) / 1000
        for snapshot in flight.snapshots:
            letters = snapshot["sampled"].cpu().numpy()
            order = snapshot["order"].cpu().numpy()
            nll = snapshot["nll"].cpu().numpy()
            matched = snapshot["matched"].cpu().numpy()
            tables = (
                (
                    snapshot["probabilities"].float().cpu().numpy(),
                    snapshot["log_probabilities"].float().cpu().numpy(),
                )
                if probabilities
                else None
            )
            for j, item in enumerate(group):
                length = len(item.structure.sequence)
                for s in range(snapshot["howmany"]):
                    row = j * chunk + s
                    results[j][snapshot["first"] + s] = _generate.Design(
                        sequence="".join(ALPHABET[k] for k in letters[row, :length]),
                        designed=item.designable,
                        log_probabilities=tables[1][row, :length] if tables else nothing,
                        probabilities=tables[0][row, :length] if tables else nothing,
                        decoding_order=order[row, :length],
                        negative_log_likelihood=float(nll[row]),
                        recovery=float(matched[row]),
                    )
        started = time.perf_counter()
        for item, designs in zip(group, results, strict=True):
            timing.backbones += 1
            emit(Sampled(item.index, item.name, item.seed, item.structure, designs))
        timing.emitting += time.perf_counter() - started

    def failed(failure: Failure) -> None:
        emit(failure)

    _Pipeline(
        stream,
        seed=seed,
        size=size,
        admit=admit,
        launch=launch,
        finish=finish,
        failed=failed,
        timing=timing,
    ).run()
    return timing


@torch.no_grad()
def score_many(  # noqa: PLR0913
    model: torch.nn.Module,
    stream: Iterable[tuple[int, str, object]],
    emit: Callable[[Scored | Failure], None],
    *,
    seed: int = 0,
    scored_chains: tuple[str, ...] = (),
    orders: int = 1,
    items: int = 0,
    probabilities: bool = False,
) -> Timing:
    """Score every backbone's own sequence (what ``design score STRUCTURE`` prints by default).

    Backbones of one bucket are scored together, ``items`` at a time (0: 32), each averaged
    over ``orders`` decoding orders drawn from its :func:`backbone_seed`.
    """
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    timing = Timing()

    def size(padded: int) -> int:
        return max(1, min(items or 32, ROW_BUDGET // padded))

    def admit(index: int, name: str, item_seed: int, structure: Structure) -> _Item:
        counted = counted_positions(structure, scored_chains)
        length = len(structure.sequence)
        padded = bucketed(structure, BUCKET)
        drawn = _padded_tail(
            decoding_orders(torch.as_tensor(counted), orders, item_seed),
            length,
            len(padded.sequence),
        )
        return _Item(index, name, item_seed, structure, padded, counted, None, drawn)

    def launch(group: list[_Item], padded: int) -> _Flight:
        started = time.perf_counter()
        wide = _width(size(padded), len(group), False)
        full = group + [group[0]] * (wide - len(group))
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cuda):
            encoded = _encode_group(model, [i.padded for i in full], device)
            tokens = torch.stack(
                [encode_sequence(i.padded.sequence, padded) for i in full]
            ).to(device)
            counted = torch.as_tensor(
                np.stack(
                    [np.pad(i.designable.astype(np.float32), (0, padded - len(i.designable))) for i in full]
                ),
                device=device,
            )
            order = torch.stack([i.orders for i in full]).to(device)
            patch = torch.arange(padded, device=device)[None].expand(wide, padded)
            begin, end = _events(device)
            timing.preparing += time.perf_counter() - started
            if begin is not None:
                begin.record()
            total = 0.0
            for k in range(orders):
                total = total + log_probabilities(
                    model, encoded, tokens, order[:, k].contiguous(), patch
                )
            scores = total / orders
            _, nll = negative_log_likelihood(scores, tokens, counted)
            if end is not None:
                end.record()
        snapshot = {"nll": nll, "counted": counted}
        if probabilities:
            snapshot["scores"] = scores
        return _Flight(group, [snapshot], begin, end, started)

    def finish(flight: _Flight) -> None:
        if flight.end is not None:
            flight.end.synchronize()
            timing.card += flight.begin.elapsed_time(flight.end) / 1000
        snapshot = flight.snapshots[0]
        nll = snapshot["nll"].cpu().numpy()
        table = snapshot["scores"].float().cpu().numpy() if probabilities else None
        started = time.perf_counter()
        for row, item in enumerate(flight.items):
            length = len(item.structure.sequence)
            timing.backbones += 1
            emit(
                Scored(
                    item.index,
                    item.name,
                    item.seed,
                    item.structure,
                    float(nll[row]),
                    item.designable,
                    None if table is None else table[row, :length],
                )
            )
        timing.emitting += time.perf_counter() - started

    _Pipeline(
        stream,
        seed=seed,
        size=size,
        admit=admit,
        launch=launch,
        finish=finish,
        failed=emit,
        timing=timing,
    ).run()
    return timing
