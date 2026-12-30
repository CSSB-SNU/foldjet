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
  (:class:`foldjet.models.design.shared.prefetch.Readahead`); the host prepares the next group while the
  card decodes the current one.

``sample_many`` and ``score_many`` take ``(index, name, Structure | ReadError)`` triples
and call ``emit`` once per backbone, in the order backbones finish, with a result that
carries the error of a backbone that could not be run instead of stopping the others.
"""

from __future__ import annotations

import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np
import torch

from foldjet.models.design.generation.sequence_base import require_positive_temperature
from foldjet.models.design.models.mpnn import generate as _generate
from foldjet.models.design.models.mpnn.fast import FastRef, Shape, gather
from foldjet.models.design.sequence.core import (
    counted_positions,
    decoding_orders,
    encode_sequence,
    log_probabilities,
    negative_log_likelihood,
)
from foldjet.models.design.shared.inputs import Options, backbone_seed
from foldjet.models.design.shared.structure import (
    ALPHABET,
    BUCKET,
    bucketed,
    host_backbone,
    is_trace,
    ligand_neighbours,
    nearest_ligand_atoms,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping

    from foldjet.models.design.shared.structure import Structure

#: Rows (sequences) one decoding batch holds when ``items`` is left to this module.
AUTO_ROWS = 256
#: Padded residues x rows one batch may hold: the decode state is ``rows x padded x 48 x 128``.
ROW_BUDGET = 65536
#: Captured graphs kept (one per bucket and width); the least recently used is dropped.
GRAPHS_KEPT = 8
#: Launched groups kept in flight: the host enqueues group k + 1 before it waits for group k.
DEPTH = 2
#: Groups a preparing thread may build ahead of the launching thread (score).
PREPARED = 6
_FIELDS = (
    "node_states",
    "edge_states",
    "neighbor_indices",
    "residue_mask",
    "edge_mask",
)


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
    """Backbones a group is run as: always the bucket's full width (a constant of the bucket).

    The rounding of a kernel depends on the shape it runs at (tile configuration, GEMM
    algorithm), so a backbone must see the same shape whatever else is in the run: a short
    group repeats its first backbone up to the full width and drops the repeats. Sample ``i``
    of a backbone is then a function of ``(seed, i)`` only, bit for bit, for any number of
    backbones in the run and any order.
    """
    return full


def _ligand_atoms(
    model: torch.nn.Module, padded: Structure, source: Structure | None = None
) -> tuple | None:
    """The nearest ligand atoms of every residue (LigandMPNN only), chosen once per backbone."""
    from foldjet_engine.modules.mpnn import LigandMPNN

    if not isinstance(model, LigandMPNN):
        return None
    count = model.config.atom_context_num
    ready = getattr(
        source, "ligand_atoms_ready", None
    )  # chosen by a reader helper (see prepare_ligand_atoms)
    if ready is not None and ready[0] == count:
        return nearest_ligand_atoms(padded, count, ready[1])
    return nearest_ligand_atoms(padded, count)


def prepare_ligand_atoms(count: int) -> Callable[[Structure], None]:
    """A reader-helper hook choosing the nearest ligand atoms (``count`` per residue) of a structure.

    It runs in the forked helpers, in parallel; ``_ligand_atoms`` uses the result when the
    model's context size is ``count`` and the structure arrives unchanged.
    """

    def prepare(index: int, structure: Structure) -> None:
        if len(structure.ligand_types):
            neighbours = ligand_neighbours(bucketed(structure, BUCKET), count)
            object.__setattr__(structure, "ligand_atoms_ready", (count, neighbours))

    return prepare


def prepare_score_orders(
    names: list[str],
    *,
    seed: int,
    chains: tuple[str, ...],
    orders: int,
    skip: set[str],
) -> Callable[[int, Structure], None]:
    """A reader-helper hook drawing each backbone's decoding orders (``score_many`` with its default options).

    Backbone ``names[i]`` draws from :func:`backbone_seed`, as :func:`score_many` does itself; names in
    ``skip`` (those with options of their own) are left to it. The draws are identical wherever they are
    made, so the output does not depend on this hook running.
    """

    def prepare(index: int, structure: Structure) -> None:
        name = names[index]
        if name in skip:
            return
        counted = counted_positions(structure, chains)
        padded = len(bucketed(structure, BUCKET).sequence)
        drawn = _padded_tail(
            decoding_orders(
                torch.as_tensor(counted), orders, backbone_seed(seed, name)
            ),
            len(structure.sequence),
            padded,
        )
        tokens = encode_sequence(bucketed(structure, BUCKET).sequence, padded)
        counted_padded = np.pad(counted.astype(np.float32), (0, padded - len(counted)))
        object.__setattr__(
            structure,
            "score_orders_ready",
            (
                (seed, tuple(chains), orders, name),
                counted,
                drawn.numpy(),
                (tokens.numpy(), counted_padded),
            ),
        )

    return prepare


def _up(
    value: object,
    device: torch.device,
    dtype: torch.dtype | None = None,
    *,
    stage: bool = False,
) -> torch.Tensor:
    """``value`` on ``device`` without making the host wait for the card.

    A copy from pageable memory first waits for everything queued on the stream, which
    would hold the host back until the running group has finished; a pinned source makes it
    an asynchronous copy, so the next group is prepared and enqueued while the card works.
    """
    tensor = torch.as_tensor(value, dtype=dtype)
    if device.type != "cuda":
        return tensor if stage else tensor.to(device)
    pinned = tensor.contiguous().pin_memory()
    return pinned if stage else pinned.to(device, non_blocking=True)


def _backbones(structures: list[Structure], device: torch.device) -> torch.Tensor:
    """Return the group's ``[B, L, 4, 3]`` coordinates.

    They are stacked on the card when every structure holds them there (no host copy, no
    upload).
    """
    if all(s.device_backbone is not None for s in structures):
        return torch.stack([s.device_backbone.to(device) for s in structures])
    return _up(np.stack([host_backbone(s) for s in structures]), device)


def _encode_group(
    model: torch.nn.Module,
    structures: list[Structure],
    device: torch.device,
    atoms: list | None = None,
) -> object:
    """One encoder pass over equally long (bucketed) backbones, one row each."""
    from foldjet_engine.modules.mpnn import LigandMPNN

    def stacked(
        get: Callable[[Structure], np.ndarray], dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        return _up(np.stack([get(s) for s in structures]), device, dtype)

    ca_only = bool(getattr(getattr(model, "config", None), "ca_only", False))
    if not ca_only:
        for each in structures:
            if is_trace(each):
                message = "a Calpha-only structure (no N, C or O) needs a Calpha-only MPNN checkpoint (--variant ca_v_48_020), not the full-backbone model"
                raise ValueError(message)
    ligand = {}
    if isinstance(model, LigandMPNN):
        if atoms is None:
            atoms = [
                nearest_ligand_atoms(s, model.config.atom_context_num)
                for s in structures
            ]
        ligand = {
            "ligand_coordinates": _up(np.stack([a[0] for a in atoms]), device),
            "ligand_types": _up(np.stack([a[1] for a in atoms]), device),
            "ligand_mask": _up(np.stack([a[2] for a in atoms]), device),
        }
    return model.encode_backbone(
        _backbones(structures, device),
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
    key: tuple = ()  # what a group shares: bucket, sequences, temperature, omit (sample); bucket, orders (score)
    num: int = 1  # sequences (sample) or decoding orders (score)
    atoms: tuple | None = (
        None  # (coordinates, types, mask) of the nearest ligand atoms (LigandMPNN)
    )
    staged: tuple | None = (
        None  # (tokens [P], counted [P] float32) built by a reader helper (score)
    )
    fast: FastRef | None = None  # a backbone waiting in a shared slot (see mpnn_fast)


@dataclass
class _Flight:
    """A launched group: results still on the card."""

    items: list[_Item]
    snapshots: list[dict[str, torch.Tensor]]
    begin: torch.cuda.Event | None
    end: torch.cuda.Event | None
    started: float
    ready: torch.cuda.Event | None = (
        None  # the results are in pinned host memory once this is done
    )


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
        size: Callable[[tuple], int],
        admit: Callable[[int, str, int, Structure], _Item],
        launch: Callable[..., _Flight],
        finish: Callable[[_Flight], None],
        failed: Callable[[Failure], None],
        timing: Timing,
        prepare: Callable[[list[_Item], tuple], object] | None = None,
        pools: tuple[int, int] | None = None,
    ) -> None:
        self.stream, self.seed, self.size = stream, seed, size
        self.admit, self.launch, self.finish = admit, launch, finish
        self.failed, self.timing, self.prepare = failed, timing, prepare
        self.pools = (
            pools  # (helpers, slots per helper) of a shared-slot reader, else None
        )

    def _groups(self) -> Iterator[tuple[str, object, object, object]]:
        """Read, admit and group the backbones: ``("fail", Failure, None, None)`` or ``("group", items, key, payload)``.

        With ``prepare`` this runs in a thread of its own (see :meth:`run`), so a group's host
        data (stacking, padding, pinned buffers) is built while the main thread launches the
        previous one.
        """
        from foldjet.models.design.shared.prefetch import ReadError

        timing = self.timing
        pending: dict[tuple, list[_Item]] = {}

        occupied = [0] * (self.pools[0] if self.pools else 0)

        def ready(items: list[_Item], key: tuple) -> tuple[str, object, object, object]:
            for i in items:
                if i.fast is not None and self.pools is not None:
                    occupied[i.fast.slot % self.pools[0]] -= 1
            started = time.perf_counter()
            payload = None if self.prepare is None else self.prepare(items, key)
            timing.preparing += time.perf_counter() - started
            return ("group", items, key, payload)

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
                yield ("fail", Failure(index, name, str(structure)), None, None)
                continue
            started = time.perf_counter()
            try:
                item = self.admit(
                    index,
                    name,
                    structure.seed
                    if isinstance(structure, FastRef)
                    else backbone_seed(self.seed, name),
                    structure,
                )
            except (ValueError, RuntimeError) as error:
                timing.admitting += time.perf_counter() - started
                timing.failed += 1
                yield ("fail", Failure(index, name, str(error)), None, None)
                continue
            timing.admitting += time.perf_counter() - started
            if self.pools is not None and item.fast is not None:
                occupied[item.fast.slot % self.pools[0]] += 1
            group = pending.setdefault(item.key, [])
            group.append(item)
            if len(group) >= self.size(item.key):
                pending.pop(item.key)
                yield ready(group, item.key)
            if self.pools is not None and item.fast is not None:
                crowded = self._crowded(occupied)
                while crowded is not None and pending:
                    # a helper's slots are nearly all held by groups that are not full: run the one holding most
                    key = max(
                        pending,
                        key=lambda k: sum(
                            1
                            for i in pending[k]
                            if i.fast is not None
                            and i.fast.slot % self.pools[0] == crowded
                        ),
                    )
                    yield ready(pending.pop(key), key)
                    crowded = self._crowded(occupied)
        for key in sorted(pending, key=repr):
            yield ready(pending[key], key)

    def _crowded(self, occupied: list[int]) -> int | None:
        helpers, pool = self.pools
        worst = max(range(helpers), key=lambda w: occupied[w])
        return worst if occupied[worst] >= pool - 2 else None

    def _threaded(self) -> Iterator[tuple[str, object, object, object]]:
        """:meth:`_groups` produced by a thread, a few groups ahead of the consumer."""
        import queue
        import threading

        buffer: queue.Queue = queue.Queue(maxsize=PREPARED)
        stop = threading.Event()

        def produce() -> None:
            try:
                for message in self._groups():
                    while not stop.is_set():
                        try:
                            buffer.put(message, timeout=0.1)
                            break
                        except queue.Full:
                            continue
                    if stop.is_set():
                        return
                buffer.put(("end", None, None, None))
            except BaseException as error:  # noqa: BLE001  (re-raised in the consumer)
                buffer.put(("error", error, None, None))

        thread = threading.Thread(target=produce, name="foldjet-prepare", daemon=True)
        thread.start()
        try:
            while True:
                message = buffer.get()
                if message[0] == "end":
                    return
                if message[0] == "error":
                    raise message[1]
                yield message
        finally:
            stop.set()
            thread.join(timeout=5)

    def run(self) -> None:
        timing = self.timing
        flying: deque[_Flight] = deque()

        def settle(keep: int) -> None:
            while len(flying) > keep:
                started = time.perf_counter()
                self.finish(flying.popleft())
                timing.finishing += time.perf_counter() - started

        messages = self._threaded() if self.prepare is not None else self._groups()
        for kind, first, key, payload in messages:
            if kind == "fail":
                self.failed(first)
                continue
            # the next group is enqueued before the previous one is waited for, so the
            # card never idles while the host prepares (DEPTH groups stay in flight)
            started = time.perf_counter()
            flying.append(
                self.launch(first, key)
                if self.prepare is None
                else self.launch(first, key, payload)
            )
            timing.launching += time.perf_counter() - started
            timing.groups += 1
            settle(DEPTH)
        settle(0)


def _download(snapshots: list[dict], device: torch.device) -> torch.cuda.Event | None:
    """Start copying every result tensor to pinned host memory behind the group, return the event.

    A blocking ``.cpu()`` made after the next group was enqueued would wait for that group as
    well (it is queued ahead of the copy), so the host would stall until the card is idle.
    """
    if device.type != "cuda":
        return None
    for snapshot in snapshots:
        for name, value in list(snapshot.items()):
            if torch.is_tensor(value):
                host = torch.empty(value.shape, dtype=value.dtype, pin_memory=True)
                host.copy_(value, non_blocking=True)
                snapshot[name] = host
    event = torch.cuda.Event()
    event.record()
    return event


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


def _without_ligand(structure: Structure, given: Options) -> Structure:
    """The structure as the backbone asks for it: ``ligand: false`` leaves LigandMPNN no atom context."""
    if given.ligand is not False:
        return structure
    return replace(
        structure,
        ligand_coordinates=structure.ligand_coordinates[:0],
        ligand_types=structure.ligand_types[:0],
    )


def _designable(
    structure: Structure,
    chains: tuple[str, ...],
    fixed: tuple[str, ...],
    redesigned: tuple[str, ...],
) -> np.ndarray:
    """The positions a backbone designs: its chains, minus ``fixed``, within ``redesigned`` if given."""
    keep = _generate.fixed_positions(structure, fixed) if fixed else None
    if redesigned:
        outside = ~_generate.fixed_positions(structure, redesigned)
        keep = outside if keep is None else keep | outside
    return _generate._designable_positions(structure, chains, keep)


@torch.no_grad()
def sample_many(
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
    options: Mapping[str, Options] | None = None,
) -> Timing:
    """Sample sequences for every backbone of ``stream``.

    ``sequences``, ``temperature``, ``designed_chains``, ``fixed``, ``omit`` and
    ``amino_acids`` are the run's settings; ``options[name]`` overrides them for one
    backbone. ``batch`` is the sequences of one backbone decoded at once (0: all of them)
    and ``items`` the backbones of one group decoded together (0: enough for about
    :data:`AUTO_ROWS` rows). Backbones share a group only when they share the bucket, the
    number of sequences, the temperature and the omitted amino acids (those are baked into
    a captured graph); ``probabilities`` keeps the per-position tables (``--probs``).
    ``batch=1``-wide groups (``items=1``) reproduce the single-structure call bit for bit.
    """
    if precision not in {"bf16", "fp32"}:
        message = f"precision {precision!r}: 'bf16' or 'fp32'"
        raise ValueError(message)
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    autocast = cuda and precision == "bf16"
    triton = model.backend == "triton" and cuda
    timing = Timing()
    decodes: OrderedDict[tuple, _generate._Decode] = OrderedDict()
    omissions: dict[str, torch.Tensor] = {}
    nothing = np.zeros((0, len(ALPHABET)), np.float32)

    def chunk_of(num: int) -> int:
        return min(batch or num, num)

    def size(key: tuple) -> int:
        return rows_per_batch(key[0], chunk_of(key[1]), items)

    def admit(index: int, name: str, item_seed: int, structure: Structure) -> _Item:
        given = (options or {}).get(name, Options())
        structure = _without_ligand(structure, given)
        num = given.num or sequences
        temp = given.temperature or temperature
        letters = given.omit if given.omit is not None else omit
        if num < 1:
            message = f"{name}: num {num}"
            raise ValueError(message)
        require_positive_temperature(temp, name=name)
        _generate.omission(letters)
        item_seed = given.seed if given.seed is not None else item_seed
        designable = _designable(
            structure,
            designed_chains if given.chains is None else given.chains,
            (*fixed, *given.fixed),
            given.redesigned,
        )
        length = len(structure.sequence)
        padded = bucketed(structure, BUCKET)
        merged = {**(amino_acids or {}), **(given.bias or {})}
        bias = _generate.logit_bias(length, amino_acids=merged) if merged else None
        # drawn at the structure's own length, the padding appended: as ``generate`` draws
        indices = range(num)
        orders = _padded_tail(
            decoding_orders(torch.as_tensor(designable), num, item_seed, indices),
            length,
            len(padded.sequence),
        )
        noise = None
        if not argmax:
            from foldjet.runtime.utils import seed as seeding

            drawn = seeding.sample_gumbel(item_seed, indices, (length, len(ALPHABET)))
            noise = torch.nn.functional.pad(
                drawn, (0, 0, 0, len(padded.sequence) - length)
            )
        atoms = _ligand_atoms(model, padded, structure)
        return _Item(
            index, name, item_seed, structure, padded, designable, bias, orders, noise,
            (len(padded.sequence), num, temp, letters), num, atoms=atoms,
        )  # fmt: skip

    def decode_for(
        key: tuple,
        width: int,
        enc: object,
        native: torch.Tensor,
        designable: torch.Tensor,
        bias: torch.Tensor,
    ) -> _generate._Decode:
        graph_key = (*key, width)
        decode = decodes.get(graph_key)
        if decode is None:
            if key[3] not in omissions:
                omissions[key[3]] = torch.as_tensor(
                    _generate.omission(key[3]), device=device
                )
            decode = _generate._Decode(
                model,
                enc,
                native=native,
                designable=designable,
                bias=bias,
                omit=omissions[key[3]],
                temperature=key[2],
                triton=triton,
                argmax=argmax,
            )
            if graph and cuda:
                decode.capture()
                timing.captures += 1
            decodes[graph_key] = decode
            while len(decodes) > GRAPHS_KEPT:
                decodes.popitem(last=False)
        else:
            decodes.move_to_end(graph_key)
            decode.load(enc, native=native, designable=designable, bias=bias)
        return decode

    def launch(group: list[_Item], key: tuple) -> _Flight:
        started = time.perf_counter()
        padded, sequences_, _, _ = key
        chunk = chunk_of(sequences_)
        count = len(group)
        wide = _width(size(key), count, (*key, size(key) * chunk) in decodes)
        full = group + [group[0]] * (wide - count)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=autocast):
            encoded = _encode_group(
                model,
                [i.padded for i in full],
                device,
                [i.atoms for i in full] if full[0].atoms is not None else None,
            )
            native = _up(
                torch.stack([encode_sequence(i.padded.sequence, padded) for i in full]),
                device,
            )
            designable = _up(
                np.stack(
                    [
                        np.pad(
                            i.designable.astype(np.float32),
                            (0, padded - len(i.designable)),
                        )
                        for i in full
                    ]
                ),
                device,
            )
            bias_host = torch.zeros((wide, padded, len(ALPHABET)))
            for row, i in enumerate(full):
                if i.bias is not None:
                    bias_host[row, : len(i.bias)] = torch.as_tensor(i.bias)
            bias = _up(bias_host, device)
            orders = torch.stack([i.orders for i in full])
            noises = None if argmax else torch.stack([i.noise for i in full])
            steps = max(len(i.structure.sequence) for i in group)
            timing.preparing += time.perf_counter() - started
            begin, end = _events(device)
            if begin is not None:
                begin.record()
            snapshots = []
            for first in range(0, sequences_, chunk):
                howmany = min(chunk, sequences_ - first)
                # slot s of an item holds sample first + s; a slot past the last sample
                # repeats the first one (decoded, dropped)
                slot = torch.arange(chunk)
                sample = first + torch.where(
                    slot < howmany, slot, torch.zeros_like(slot)
                )
                item_of = torch.arange(wide).repeat_interleave(chunk)
                sample_of = sample.repeat(wide)
                device_item = _up(item_of, device)
                decode = decode_for(
                    key,
                    wide * chunk,
                    _rows(encoded, device_item),
                    native.index_select(0, device_item),
                    designable.index_select(0, device_item),
                    bias.index_select(0, device_item),
                )
                decode.restart(
                    _up(orders[item_of, sample_of], device),
                    None if noises is None else _up(noises[item_of, sample_of], device),
                )
                decode.run(steps)
                scores = log_probabilities(
                    model, decode.encoded, decode.sampled, decode.order, decode.patch
                )
                _, nll = negative_log_likelihood(
                    scores, decode.sampled, decode.designable
                )
                total = decode.designable.sum(-1).clamp(min=1)
                matched = ((decode.sampled == decode.native) * decode.designable).sum(
                    -1
                ) / total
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
        return _Flight(
            group, snapshots, begin, end, started, _download(snapshots, device)
        )

    def finish(flight: _Flight) -> None:
        group = flight.items
        sequences_ = group[0].num
        chunk = chunk_of(sequences_)
        results: list[list[_generate.Design | None]] = [
            [None] * sequences_ for _ in group
        ]
        if flight.ready is not None:
            flight.ready.synchronize()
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
                        log_probabilities=tables[1][row, :length]
                        if tables
                        else nothing,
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
    if cuda:
        stats = torch.cuda.memory_stats()
        timing.extra["alloc_retries"] = stats.get("num_alloc_retries", 0)
        timing.extra["peak_gb"] = round(
            stats.get("allocated_bytes.all.peak", 0) / 2**30, 1
        )
        timing.extra["reserved_gb"] = round(
            stats.get("reserved_bytes.all.peak", 0) / 2**30, 1
        )
    return timing


def _score_inputs(
    model: torch.nn.Module,
    full: list[_Item],
    padded: int,
    device: torch.device,
    *,
    stage: bool = False,
) -> dict[str, torch.Tensor]:
    """The tensors one scoring group reads (the keys a graph copies into).

    ``stage`` builds them in pinned host memory (by a preparing thread); :func:`_upload`
    then puts them on ``device`` without a host wait.
    """
    from foldjet_engine.modules.mpnn import LigandMPNN

    def up(value: object, dtype: torch.dtype | None = None) -> torch.Tensor:
        return _up(value, device, dtype, stage=stage)

    def stacked(
        get: Callable[[Structure], np.ndarray], dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        return up(np.stack([get(i.padded) for i in full]), dtype)

    fields = {
        "backbone": stacked(host_backbone),
        "residue_mask": stacked(lambda s: s.residue_mask, torch.float32),
        "residue_index": stacked(lambda s: s.residue_index),
        "chain_index": stacked(lambda s: s.chain_index),
        "tokens": up(
            torch.stack(
                [
                    i.staged[0]
                    if i.staged
                    else encode_sequence(i.padded.sequence, padded)
                    for i in full
                ]
            )
        ),
        "counted": up(
            np.stack(
                [
                    i.staged[1]
                    if i.staged
                    else np.pad(
                        i.designable.astype(np.float32), (0, padded - len(i.designable))
                    )
                    for i in full
                ]
            )
        ),
        "order": up(torch.stack([i.orders for i in full])),
    }
    if isinstance(model, LigandMPNN):
        atoms = [i.atoms for i in full]
        for k, name in enumerate(("ligand_coordinates", "ligand_types", "ligand_mask")):
            fields[name] = up(np.stack([a[k] for a in atoms]))
    return fields


_UPLOAD_AS = {
    "residue_mask": torch.float32,
    "counted": torch.float32,
    "ligand_types": torch.int64,
    "ligand_mask": torch.float32,
}


def _upload(
    fields: dict[str, torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    """Staged (pinned) tensors on ``device``, asynchronously; compact stored types widened there."""
    return {
        k: v.to(device, non_blocking=device.type == "cuda").to(
            _UPLOAD_AS.get(k, v.dtype)
        )
        for k, v in fields.items()
    }


def _score_forward(
    model: torch.nn.Module, fields: dict[str, torch.Tensor], orders: int, *, cuda: bool
) -> dict[str, torch.Tensor]:
    """Encoder, ``orders`` teacher-forced passes and the negative log likelihood of one group."""
    ligand = {k: v for k, v in fields.items() if k.startswith("ligand_")}
    wide, padded = fields["tokens"].shape
    with torch.autocast("cuda" if cuda else "cpu", dtype=torch.bfloat16, enabled=cuda):
        encoded = model.encode_backbone(
            fields["backbone"], fields["residue_mask"], fields["residue_index"],
            fields["chain_index"], **ligand,
        )  # fmt: skip
        patch = torch.arange(padded, device=fields["tokens"].device)[None].expand(
            wide, padded
        )
        total = 0.0
        for k in range(orders):
            total = total + log_probabilities(
                model,
                encoded,
                fields["tokens"],
                fields["order"][:, k].contiguous(),
                patch,
            )
        scores = total / orders
        _, nll = negative_log_likelihood(scores, fields["tokens"], fields["counted"])
    return {"nll": nll, "scores": scores}


class _ScoreStep:
    """One captured scoring group (encoder + every order + the likelihood) for a bucket and width.

    The host's per-group work shrinks to copying the group's tensors into the graph's input
    buffers and one replay, so the card is not left waiting for the Python launch of the
    ~40 kernels of the encoder and of every decoder pass.
    """

    def __init__(
        self, model: torch.nn.Module, fields: dict[str, torch.Tensor], orders: int
    ) -> None:
        self.inputs = {k: v.clone() for k, v in fields.items()}
        from foldjet.models.design.models.mpnn.generate import uncached_autocast
        from foldjet.models.design.shared.graphs import capture_step

        # one warm-up (compiles / tunes) on a side stream, then the capture with autocast's weight-cast cache out of it
        self.graph, self.outputs = capture_step(
            lambda: _score_forward(model, self.inputs, orders, cuda=True),
            warmup=1,
            around=uncached_autocast(),
            synchronize=False,
        )

    def run(self, fields: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        for name, value in fields.items():
            self.inputs[name].copy_(value)
        self.graph.replay()
        return {k: v.clone() for k, v in self.outputs.items()}


@torch.no_grad()
def score_many(
    model: torch.nn.Module,
    stream: Iterable[tuple[int, str, object]],
    emit: Callable[[Scored | Failure], None],
    *,
    seed: int = 0,
    scored_chains: tuple[str, ...] = (),
    orders: int = 1,
    items: int = 0,
    probabilities: bool = False,
    graph: bool = True,
    options: Mapping[str, Options] | None = None,
    reader: object | None = None,
) -> Timing:
    """Score every backbone's own sequence (what ``design score STRUCTURE`` prints by default).

    Backbones of one bucket and one number of orders are scored together, ``items`` at a
    time (0: 32), each averaged over its ``orders`` decoding orders drawn from its
    :func:`backbone_seed`. ``options[name]`` gives one backbone its own ``chains`` (the
    scored chains), ``fixed`` (residues left out of the score), ``redesigned`` (only
    these residues count), ``orders`` and ``seed``.
    """
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    timing = Timing()
    steps: OrderedDict[tuple, _ScoreStep] = OrderedDict()

    def size(key: tuple) -> int:
        return max(1, min(items or 32, ROW_BUDGET // key[0]))

    def admit(index: int, name: str, item_seed: int, structure: Structure) -> _Item:
        if isinstance(
            structure, FastRef
        ):  # drawn and padded by a reader helper, waiting in a slot
            return _Item(
                index, name, item_seed, Shape(structure.length, structure.ligand_atoms), None,
                structure.scored, None, None, key=(structure.padded, orders), num=orders, fast=structure,
            )  # fmt: skip
        given = (options or {}).get(name, Options())
        structure = _without_ligand(structure, given)
        count = given.orders or orders
        item_seed = given.seed if given.seed is not None else item_seed
        keep = (
            _generate.fixed_positions(structure, given.fixed) if given.fixed else None
        )
        if given.redesigned:
            outside = ~_generate.fixed_positions(structure, given.redesigned)
            keep = outside if keep is None else keep | outside
        padded = bucketed(structure, BUCKET)
        atoms = _ligand_atoms(model, padded, structure)
        ready = getattr(
            structure, "score_orders_ready", None
        )  # drawn by a reader helper
        if (
            ready is not None
            and given == Options()
            and ready[0] == (seed, tuple(scored_chains), orders, name)
        ):
            counted = ready[1]
            drawn = torch.from_numpy(
                ready[2]
            )  # numpy crosses the pipe much faster than a tensor
            staged = (torch.from_numpy(ready[3][0]), ready[3][1])
        else:
            staged = None
            counted = counted_positions(
                structure,
                scored_chains if given.chains is None else given.chains,
                fixed=keep,
            )
            drawn = _padded_tail(
                decoding_orders(torch.as_tensor(counted), count, item_seed),
                len(structure.sequence),
                len(padded.sequence),
            )
        return _Item(
            index, name, item_seed, structure, padded, counted, None, drawn,
            key=(len(padded.sequence), count), num=count, atoms=atoms, staged=staged,
        )  # fmt: skip

    def prepare(group: list[_Item], key: tuple) -> dict[str, torch.Tensor]:
        if (
            group[0].fast is not None
        ):  # rows copied out of the shared slots, which are then free
            wide = _width(size(key), len(group), False)
            full = group + [group[0]] * (wide - len(group))
            fields = gather(reader.arena, [i.fast.slot for i in full], key[0])
            reader.release([i.fast.slot for i in group])
            return fields
        # runs in the preparing thread: the group's host tensors, pinned
        wide = _width(size(key), len(group), False)
        full = group + [group[0]] * (wide - len(group))
        return _score_inputs(model, full, key[0], device, stage=cuda)

    def launch(
        group: list[_Item], key: tuple, staged: dict[str, torch.Tensor]
    ) -> _Flight:
        started = time.perf_counter()
        orders = key[1]
        wide = len(staged["tokens"])
        fields = _upload(staged, device)
        begin, end = _events(device)
        if begin is not None:
            begin.record()
        step = steps.get((*key, wide))
        if step is None and graph and cuda:
            step = _ScoreStep(model, fields, orders)
            timing.captures += 1
            steps[(*key, wide)] = step
            while len(steps) > GRAPHS_KEPT:
                steps.popitem(last=False)
        elif step is not None:
            steps.move_to_end((*key, wide))
        if step is not None:
            snapshot = step.run(fields)
        else:
            snapshot = {
                k: v.clone()
                for k, v in _score_forward(model, fields, orders, cuda=cuda).items()
            }
        if end is not None:
            end.record()
        return _Flight(
            group, [snapshot], begin, end, started, _download([snapshot], device)
        )

    def finish(flight: _Flight) -> None:
        if flight.ready is not None:
            flight.ready.synchronize()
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
        prepare=prepare,
        pools=None
        if reader is None
        else (reader.workers, reader.arena.slots // reader.workers),
    ).run()
    return timing
