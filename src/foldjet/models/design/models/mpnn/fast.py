"""Reader helpers that hand a score run's backbones over in shared memory.

``design score --list`` over many backbones with the run's default options spends most of its
host time in the parent: unpickling each structure from a helper, padding it, drawing its orders,
stacking it into a group. Here the helpers do all of that and write the finished backbone into a
*slot* of a shared arena (an anonymous ``MAP_SHARED`` mapping made before the fork); the parent
receives only ``(index, slot)``, groups by bucket from the message alone, and builds a group by
copying the slots' rows into pinned buffers. Nothing per backbone is unpickled in the parent.

A slot holds what :func:`foldjet.models.design.models.mpnn.batch._score_inputs` stacks, with the same values:
the bucketed backbone, masks, residue and chain indices, the tokens, the counted mask, the
decoding orders and (LigandMPNN) the nearest ligand atoms. A helper waits for its next slot to
be free; the parent frees a slot as soon as the group holding it has been copied out.
A backbone longer than the arena's rows, or a read that failed, is reported in the message and
handled by the parent in the ordinary way.
"""

from __future__ import annotations

import contextlib
import mmap
import os
import signal
import struct
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from foldjet.models.design.sequence.core import (
    counted_positions,
    decoding_orders,
    encode_sequence,
)
from foldjet.models.design.shared.connector import round_up
from foldjet.models.design.shared.inputs import backbone_seed
from foldjet.models.design.shared.prefetch import ReadError, read_backbone
from foldjet.models.design.shared.structure import (
    BUCKET,
    bucketed,
    host_backbone,
    nearest_ligand_atoms,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

    from foldjet.models.design.shared.structure import Structure

#: Residues a slot holds (a longer backbone goes the ordinary way).
ROWS = 1024
_MESSAGE = struct.Struct(
    "<qqqq"
)  # index, slot, status, extra (text length for an error)
_OK, _ERROR, _LONG = 0, 1, 2


@dataclass(frozen=True)
class FastRef:
    """A backbone waiting in a slot of the arena."""

    slot: int
    length: int
    padded: int
    seed: int
    ligand_atoms: int
    scored: int


class _Sized:
    """Stands in for a sequence or atom array where only ``len`` is asked."""

    def __init__(self, length: int) -> None:
        self.length = length

    def __len__(self) -> int:
        return self.length


class Shape:
    """What the summary row needs of a backbone: its residues and ligand atoms."""

    def __init__(self, length: int, ligand_atoms: int) -> None:
        self.sequence = _Sized(length)
        self.ligand_types = _Sized(ligand_atoms)


class Arena:
    """The shared slots: ``slots`` rows of :data:`ROWS` residues, ``orders`` decoding orders each."""

    def __init__(self, slots: int, orders: int, ligand_count: int | None) -> None:
        self.slots, self.orders, self.ligand_count = slots, orders, ligand_count
        rows = ROWS
        spec: dict[str, tuple[type, tuple[int, ...]]] = {
            "backbone": (np.float32, (slots, rows, 4, 3)),
            "residue_mask": (np.uint8, (slots, rows)),
            "residue_index": (np.int64, (slots, rows)),
            "chain_index": (np.int64, (slots, rows)),
            "tokens": (np.int64, (slots, rows)),
            "counted": (np.uint8, (slots, rows)),
            "order": (np.int64, (slots, orders, rows)),
            "meta": (np.int64, (slots, 4)),
            "flag": (np.uint8, (slots,)),
        }
        if ligand_count:
            spec |= {
                "ligand_coordinates": (np.float32, (slots, rows, ligand_count, 3)),
                "ligand_types": (np.int16, (slots, rows, ligand_count)),
                "ligand_mask": (np.uint8, (slots, rows, ligand_count)),
            }
        offsets, total = {}, 0
        for name, (dtype, shape) in spec.items():
            offsets[name] = total
            total += -(-int(np.prod(shape)) * np.dtype(dtype).itemsize // 64) * 64
        self._mapping = mmap.mmap(
            -1, total
        )  # shared with every helper forked afterwards
        self.fields = {
            name: np.frombuffer(
                self._mapping, dtype, int(np.prod(shape)), offsets[name]
            ).reshape(shape)
            for name, (dtype, shape) in spec.items()
        }


def _fill(
    arena: Arena,
    slot: int,
    structure: Structure,
    name: str,
    *,
    seed: int,
    chains: tuple[str, ...],
) -> int:
    """Write one backbone into ``slot``; returns its padded length (0: too long for a slot)."""
    counted = counted_positions(structure, chains)
    padded = bucketed(structure, BUCKET)
    rows = len(padded.sequence)
    if rows > ROWS:
        return 0
    item_seed = backbone_seed(seed, name)
    length = len(structure.sequence)
    drawn = decoding_orders(torch.as_tensor(counted), arena.orders, item_seed)
    if rows != length:
        tail = torch.arange(length, rows)[None].expand(arena.orders, -1)
        drawn = torch.cat([drawn, tail], dim=1)
    fields = arena.fields
    fields["backbone"][slot, :rows] = host_backbone(padded)
    fields["residue_mask"][slot, :rows] = padded.residue_mask
    fields["residue_index"][slot, :rows] = padded.residue_index
    fields["chain_index"][slot, :rows] = padded.chain_index
    fields["tokens"][slot, :rows] = encode_sequence(padded.sequence, rows).numpy()
    fields["counted"][slot, :length] = counted
    fields["counted"][slot, length:rows] = 0
    fields["order"][slot, :, :rows] = drawn.numpy()
    atoms = 0
    if arena.ligand_count:
        coordinates, types, mask = nearest_ligand_atoms(padded, arena.ligand_count)
        fields["ligand_coordinates"][slot, :rows] = coordinates
        fields["ligand_types"][slot, :rows] = types
        fields["ligand_mask"][slot, :rows] = mask
        atoms = len(structure.ligand_types)
    fields["meta"][slot] = (length, item_seed, atoms, int(counted.sum()))
    return rows


class FastReader:
    """Helpers filling the arena with the backbones of ``paths``; iterate for ``(index, ref | ReadError | Structure)``.

    Backbone ``i`` is read by helper ``i % workers`` into one of that helper's slots, in
    order, and announced to the parent in a small message. Construct before any CUDA context
    or thread exists (the helpers are forked).
    """

    def __init__(
        self,
        paths: Sequence[str | Path],
        names: Sequence[str],
        arena: Arena,
        *,
        workers: int,
        seed: int,
        chains: tuple[str, ...],
    ) -> None:
        self.paths, self.names, self.arena = list(paths), list(names), arena
        self.workers = max(1, min(workers, len(self.paths), arena.slots))
        self._pipes: list[int] = []
        self._pids: list[int] = []
        self._seed, self._chains = seed, chains
        for w in range(self.workers):
            read_end, write_end = os.pipe()
            pid = os.fork()
            if pid == 0:
                self._helper(w, read_end, write_end)
            os.close(write_end)
            self._pipes.append(read_end)
            self._pids.append(pid)

    @property
    def capacity(self) -> int:
        """Backbones that can wait in the arena at once."""
        return self.arena.slots

    def _helper(self, w: int, read_end: int, write_end: int) -> None:
        status = 1
        try:
            for fd in (*self._pipes, read_end):
                os.close(fd)
            torch.set_num_threads(1)
            mine = list(range(w, self.arena.slots, self.workers))
            flag = self.arena.fields["flag"]
            turn = 0
            for index in range(w, len(self.paths), self.workers):
                name = self.names[index]
                try:
                    structure = read_backbone(self.paths[index])
                except Exception as error:  # noqa: BLE001  (reported per file)
                    self._tell(
                        write_end, index, -1, _ERROR, f"{type(error).__name__}: {error}"
                    )
                    continue
                slot = -1
                while (
                    slot < 0
                ):  # any free slot of this helper's pool (a held one must not block the rest)
                    for step in range(len(mine)):
                        candidate = mine[(turn + step) % len(mine)]
                        if not flag[candidate]:
                            slot = candidate
                            break
                    else:
                        time.sleep(5e-5)
                try:
                    rows = _fill(
                        self.arena,
                        slot,
                        structure,
                        name,
                        seed=self._seed,
                        chains=self._chains,
                    )
                except (ValueError, RuntimeError) as error:
                    self._tell(write_end, index, -1, _ERROR, str(error))
                    continue
                if rows == 0:
                    self._tell(write_end, index, -1, _LONG, "")
                    continue
                flag[slot] = 1
                turn += 1
                self._tell(write_end, index, slot, _OK, "")
            status = 0
        except BaseException:  # noqa: BLE001, S110  (the parent notices a short pipe)
            pass
        finally:
            os._exit(status)

    @staticmethod
    def _tell(sink: int, index: int, slot: int, status: int, text: str) -> None:
        raw = text.encode()
        view = memoryview(_MESSAGE.pack(index, slot, status, len(raw)) + raw)
        while view:
            view = view[os.write(sink, view) :]

    def _exactly(self, source: int, count: int) -> bytes | None:
        chunks: list[bytes] = []
        while count:
            piece = os.read(source, count)
            if not piece:
                return None
            chunks.append(piece)
            count -= len(piece)
        return b"".join(chunks)

    def __iter__(self) -> Iterator[tuple[int, object]]:
        fields = self.arena.fields["meta"]
        try:
            for index, path in enumerate(self.paths):
                source = self._pipes[index % self.workers]
                head = self._exactly(source, _MESSAGE.size)
                if head is None:  # a helper that died: read it here
                    try:
                        yield index, read_backbone(path)
                    except Exception as error:  # noqa: BLE001
                        yield index, ReadError(f"{type(error).__name__}: {error}")
                    continue
                _, slot, status, size = _MESSAGE.unpack(head)
                if status == _ERROR:
                    text = (self._exactly(source, size) or b"").decode()
                    yield index, ReadError(text)
                elif status == _LONG:
                    yield index, read_backbone(path)
                else:
                    length, seed, atoms, scored = (int(v) for v in fields[slot])
                    padded = round_up(length)
                    yield index, FastRef(slot, length, padded, seed, atoms, scored)
        finally:
            self.close()

    def release(self, slots: Sequence[int]) -> None:
        """Free slots whose rows have been copied out."""
        self.arena.fields["flag"][list(slots)] = 0

    def close(self) -> None:
        """End the helpers (idempotent)."""
        for fd in self._pipes:
            with contextlib.suppress(OSError):
                os.close(fd)
        self._pipes = []
        for pid in self._pids:
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGTERM)
            with contextlib.suppress(ChildProcessError, OSError):
                os.waitpid(pid, 0)
        self._pids = []


def gather(arena: Arena, slots: Sequence[int], rows: int) -> dict[str, torch.Tensor]:
    """The staged (pinned) tensors of a group: the rows of ``slots``, each cut to ``rows`` residues."""
    out: dict[str, torch.Tensor] = {}
    names = [
        "backbone",
        "residue_mask",
        "residue_index",
        "chain_index",
        "tokens",
        "counted",
    ]
    if arena.ligand_count:
        names += ["ligand_coordinates", "ligand_types", "ligand_mask"]
    for name in (*names, "order"):
        source = arena.fields[name]
        trailing = source.shape[2:] if name != "order" else ()
        shape = (
            (len(slots), arena.orders, rows)
            if name == "order"
            else (len(slots), rows, *trailing)
        )
        pinned = torch.empty(
            shape,
            dtype=torch.from_numpy(np.zeros(1, source.dtype)).dtype,
            pin_memory=torch.cuda.is_available(),
        )
        target = pinned.numpy()
        for j, slot in enumerate(slots):
            target[j] = (
                source[slot, :, :rows] if name == "order" else source[slot, :rows]
            )
        out[name] = pinned
    return out
