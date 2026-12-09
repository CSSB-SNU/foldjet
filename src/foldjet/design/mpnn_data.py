"""ProteinMPNN training data from the unit DB (``psk_design_db/unit_pdb``).

``prepare`` reads the units once and writes only what the model needs (the N, CA, C, O
of every protein residue, its type and its position in the chain) as flat arrays;
``Split`` holds them in memory and ``Batches`` cuts them into padded batches.

The sampling follows dauparas/ProteinMPNN ``training/``: one sample per sequence
cluster and epoch, the chosen chain (and its homologues) is designed, the other
protein chains are visible context, chains are shuffled, chain breaks add 100 to the
residue index and His tags are cut. Differences: the unit DB gives contact
neighbourhoods rather than whole assemblies, clusters and homologues are at 40 %
identity (not 30 % / 70 %), and residues without a complete backbone are dropped
instead of masked.
"""
# ruff: noqa: T201 - progress lines of a long command

from __future__ import annotations

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from foldjet.design.structure import ALPHABET

if TYPE_CHECKING:
    from collections.abc import Iterator

BACKBONE = ("N", "CA", "C", "O")
MIN_RESIDUES = 4  # the original drops shorter chains
FIELDS = {
    "coordinates": np.float32,  # [residues, 4, 3]
    "residue_type": np.uint8,  # [residues]
    "position": np.int32,  # [residues], 0-based in the chain
    "chain_residues": np.int32,  # [chains], stored residues
    "chain_length": np.int32,  # [chains], sequence length
    "chain_cluster": np.int32,  # [chains]
    "unit_chains": np.int32,  # [units]
    "unit_novel": np.uint8,  # [units], no protein cluster of it is in train
}


def tag_range(sequence: str) -> tuple[int, int]:
    """``[start, stop)`` of ``sequence`` without its His tag (the original's rules)."""
    start, stop = 0, len(sequence)
    tag = "HHHHHH"
    if sequence[-6:] == tag:
        stop -= 6
    for cut in range(1, 5):
        if sequence[-6 - cut : -cut] == tag:
            stop = len(sequence) - 6 - cut
    for offset in range(5):
        if sequence[offset : offset + 6] == tag:
            start = offset + 6
    return start, max(start, stop)


def unit_chains(record: dict) -> list[tuple]:
    """``(node, length, coordinates, residue_type, position)`` per protein chain."""
    nodes, residues, atoms = record["nodes"], record["residues"], record["atoms"]
    names = np.asarray(atoms["atom_name"]).astype(str)
    atom_residue = np.asarray(atoms["res"], dtype=np.int64)
    xyz = np.asarray(atoms["xyz"], dtype=np.float32)
    count = len(residues["node"])
    coordinates = np.full((count, 4, 3), np.nan, np.float32)
    for slot, name in enumerate(BACKBONE):
        rows = names == name
        coordinates[atom_residue[rows], slot] = xyz[rows]
    complete = np.isfinite(coordinates).all((1, 2))
    parents = np.asarray(residues["parent"]).astype(str)
    residue_type = np.array(
        [ALPHABET.index(p) if len(p) == 1 and p in ALPHABET else 20 for p in parents],
        np.uint8,
    )
    node = np.asarray(residues["node"], dtype=np.int64)
    position = np.asarray(residues["cif_idx"], dtype=np.int64) - 1

    chains = []
    for index, (kind, key) in enumerate(zip(nodes["kind"], nodes["key"], strict=True)):
        if str(kind) != "protein":
            continue
        sequence = str(key).removeprefix("P:")
        start, stop = tag_range(sequence)
        rows = np.flatnonzero(
            (node == index) & complete & (position >= start) & (position < stop)
        )
        if len(rows) < MIN_RESIDUES:
            continue
        rows = rows[np.argsort(position[rows], kind="stable")]
        chains.append(
            (
                index,
                stop - start,
                coordinates[rows],
                residue_type[rows],
                (position[rows] - start).astype(np.int32),
            )
        )
    return chains


def _write_shard(task: tuple[str, str, list]) -> int:
    import lmdb  # noqa: PLC0415 - worker import
    from biomol.core.utils import load_bytes  # noqa: PLC0415 - worker import

    database, directory, units = task
    parts: dict[str, list] = {name: [] for name in FIELDS}
    env = lmdb.open(database, readonly=True, lock=False, readahead=False)
    with env.begin() as transaction:
        for unit_id, clusters, novel in units:
            raw = transaction.get(unit_id.encode())
            if raw is None:
                continue
            chains = unit_chains(load_bytes(bytes(raw)))
            if not chains:
                continue
            for node, length, coordinates, residue_type, position in chains:
                parts["coordinates"].append(coordinates)
                parts["residue_type"].append(residue_type)
                parts["position"].append(position)
                parts["chain_residues"].append(len(position))
                parts["chain_length"].append(length)
                parts["chain_cluster"].append(clusters[node])
            parts["unit_chains"].append(len(chains))
            parts["unit_novel"].append(novel)
    env.close()
    Path(directory).mkdir(parents=True, exist_ok=True)
    flat = {"coordinates", "residue_type", "position"}
    for name, dtype in FIELDS.items():
        if parts[name]:
            array = (
                np.concatenate(parts[name]) if name in flat else np.array(parts[name])
            )
            np.save(Path(directory) / f"{name}.npy", array.astype(dtype))
    return len(parts["unit_chains"])


def select_units(
    root: Path, resolution: float
) -> dict[str, list[tuple[str, list[int], int]]]:
    """``(unit_id, cluster per node, novel)`` of the train and valid units."""
    with (root / "split.tsv").open() as handle:
        split = {
            row["unit_id"]: (row["split"], row["novel_protein"])
            for row in csv.DictReader(handle, delimiter="\t")
            if row["split"] in ("train", "valid")
        }
    cluster_ids: dict[str, int] = {}
    selected: dict[str, list] = {"train": [], "valid": []}
    with (root / "manifest_full.tsv").open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row["unit_id"] not in split or row["n_protein"] == "0":
                continue
            if not row["resolution"] or float(row["resolution"]) > resolution:
                continue
            name, novel = split[row["unit_id"]]
            clusters = []
            for node, cluster in enumerate(row["node_c40"].split("|")):
                # a protein without a cluster is its own, per sequence
                key = cluster or row["node_hashes"].split("|")[node]
                clusters.append(cluster_ids.setdefault(key, len(cluster_ids)))
            selected[name].append((row["unit_id"], clusters, int(novel == "True")))
    return selected


def prepare(
    root: str | Path,
    output: str | Path,
    *,
    resolution: float = 3.5,
    workers: int = 16,
    limit: int | None = None,
) -> dict[str, int]:
    """Write the cache of ``root`` (the DB's ``lmdb`` directory) under ``output``."""
    root, output = Path(root), Path(output)
    selected = select_units(root, resolution)
    written = {}
    for split, units in selected.items():
        units = units[:limit] if limit else units  # noqa: PLW2901
        shards = max(1, min(len(units), workers * 8))
        bounds = np.linspace(0, len(units), shards + 1).astype(int)
        tasks = [
            (
                str(root / "unit_pdb.lmdb"),
                str(output / split / f"{i:04d}"),
                units[bounds[i] : bounds[i + 1]],
            )
            for i in range(shards)
        ]
        with ProcessPoolExecutor(workers) as pool:
            done = 0
            for i, count in enumerate(pool.map(_write_shard, tasks)):
                done += count
                if i % max(1, shards // 10) == 0:
                    print(f"{split}: shard {i + 1}/{shards}, {done} units", flush=True)
        written[split] = done
    (output / "cache.json").write_text(
        json.dumps({"resolution": resolution, "units": written}, indent=2)
    )
    return written


class Split:
    """One split of the cache, in memory."""

    def __init__(self, directory: str | Path) -> None:
        shards = sorted(p for p in Path(directory).iterdir() if p.is_dir())
        shards = [p for p in shards if (p / "unit_chains.npy").is_file()]
        if not shards:
            message = f"{directory}: no cache (run `foldjet design mpnn-prepare`)"
            raise FileNotFoundError(message)
        for name, dtype in FIELDS.items():
            mapped = [np.load(p / f"{name}.npy", mmap_mode="r") for p in shards]
            array = np.empty((sum(len(m) for m in mapped), *mapped[0].shape[1:]), dtype)
            offset = 0
            for part in mapped:
                array[offset : offset + len(part)] = part
                offset += len(part)
            setattr(self, name, array)
        self.chain_start = np.concatenate([[0], np.cumsum(self.chain_residues)])
        self.unit_start = np.concatenate([[0], np.cumsum(self.unit_chains)])
        chain_unit = np.repeat(np.arange(len(self.unit_chains)), self.unit_chains)
        self.unit_residues = np.add.reduceat(self.chain_residues, self.unit_start[:-1])
        # cluster -> its chains
        order = np.argsort(self.chain_cluster, kind="stable")
        _, first = np.unique(self.chain_cluster[order], return_index=True)
        self.members = order
        self.member_start = np.concatenate([first, [len(order)]])
        self.chain_unit = chain_unit

    @property
    def clusters(self) -> int:
        """Sequence clusters with at least one chain."""
        return len(self.member_start) - 1

    def epoch(self, rng: np.random.Generator, max_length: int) -> np.ndarray:
        """One chain of every cluster, shuffled; units over ``max_length`` skipped."""
        low, high = self.member_start[:-1], self.member_start[1:]
        chains = self.members[rng.integers(low, high)]
        chains = chains[self.unit_residues[self.chain_unit[chains]] <= max_length]
        return rng.permutation(chains)

    def sample(self, chain: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        """Build the unit of ``chain``, designing it and its homologues."""
        unit = self.chain_unit[chain]
        chains = np.arange(self.unit_start[unit], self.unit_start[unit + 1])
        rng.shuffle(chains)
        parts: dict[str, list] = {
            "backbone": [],
            "sequence": [],
            "residue_index": [],
            "chain_index": [],
            "designed": [],
        }
        offset = 0
        for number, c in enumerate(chains):
            rows = slice(self.chain_start[c], self.chain_start[c + 1])
            size = rows.stop - rows.start
            parts["backbone"].append(self.coordinates[rows])
            parts["sequence"].append(self.residue_type[rows])
            parts["residue_index"].append(offset + 100 * number + self.position[rows])
            parts["chain_index"].append(np.full(size, number + 1))
            designed = self.chain_cluster[c] == self.chain_cluster[chain]
            parts["designed"].append(np.full(size, designed))
            offset += self.chain_length[c]
        return {name: np.concatenate(value) for name, value in parts.items()}


@dataclass(frozen=True)
class Shape:
    """The padded size of one batch."""

    batch: int
    length: int


def plan(
    split: Split,
    chains: np.ndarray,
    *,
    tokens: int,
    step: int,
    rng: np.random.Generator,
    pool: int = 4096,
) -> list[tuple[Shape, np.ndarray]]:
    """Group ``chains`` of similar length into batches of at most ``tokens``.

    The padded length is a multiple of ``step`` and the batch size follows from it,
    so every length has one shape (a short batch is filled with empty rows).
    """
    batches = []
    for first in range(0, len(chains), pool):
        group = chains[first : first + pool]
        lengths = split.unit_residues[split.chain_unit[group]]
        order = np.argsort(lengths, kind="stable")
        start = 0
        while start < len(order):
            stop = start + 1
            while stop < len(order):
                padded = -(-int(lengths[order[stop]]) // step) * step
                if padded * (stop - start + 1) > tokens:
                    break
                stop += 1
            padded = -(-int(lengths[order[stop - 1]]) // step) * step
            shape = Shape(max(1, tokens // padded), padded)
            batches.append((shape, group[order[start:stop]]))
            start = stop
    return [batches[i] for i in rng.permutation(len(batches))]


def collate(
    split: Split, shape: Shape, chains: np.ndarray, rng: np.random.Generator
) -> dict[str, torch.Tensor]:
    """Pad one batch, with a random decoding order per row.

    ``residue_mask`` marks real residues, ``loss_mask`` the designed ones; the
    visible residues are decoded before the designed ones.
    """
    rows, length = shape.batch, shape.length
    out = {
        "backbone": np.zeros((rows, length, 4, 3), np.float32),
        "sequence": np.zeros((rows, length), np.int64),
        "residue_mask": np.zeros((rows, length), np.float32),
        "residue_index": np.zeros((rows, length), np.int64),
        "chain_index": np.zeros((rows, length), np.int64),
        "loss_mask": np.zeros((rows, length), np.float32),
    }
    for row, chain in enumerate(chains):
        item = split.sample(chain, rng)
        size = len(item["sequence"])
        for name in ("backbone", "sequence", "residue_index", "chain_index"):
            out[name][row, :size] = item[name]
        out["residue_mask"][row, :size] = 1.0
        out["loss_mask"][row, :size] = item["designed"]
    noise = np.abs(rng.standard_normal((rows, length), np.float32))
    out["decoding_order"] = np.argsort((out["loss_mask"] + 0.0001) * noise, axis=1)
    out["patch_index"] = np.broadcast_to(np.arange(length), (rows, length)).copy()
    return {name: torch.from_numpy(value) for name, value in out.items()}


class Batches(torch.utils.data.IterableDataset):
    """Epoch after epoch of training batches; worker ``i`` of ``n`` takes every n-th."""

    def __init__(
        self,
        split: Split,
        *,
        tokens: int,
        step: int,
        max_length: int,
        seed: int,
    ) -> None:
        self.split = split
        self.tokens = tokens
        self.step = step
        self.max_length = max_length
        self.seed = seed

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        info = torch.utils.data.get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        epoch = 0
        while True:
            shared = np.random.default_rng((self.seed, epoch))
            chains = self.split.epoch(shared, self.max_length)
            batches = plan(
                self.split, chains, tokens=self.tokens, step=self.step, rng=shared
            )
            own = np.random.default_rng((self.seed, epoch, worker + 1))
            for shape, group in batches[worker::workers]:
                batch = collate(self.split, shape, group, own)
                batch["epoch"] = torch.tensor(epoch)
                yield batch
            epoch += 1


def fixed_batches(
    split: Split,
    *,
    tokens: int,
    step: int,
    max_length: int,
    clusters: int,
    seed: int = 0,
) -> list[tuple[bool, dict[str, torch.Tensor]]]:
    """Draw the validation set: the same ``(novel, batch)`` list on every call.

    ``novel`` batches hold only units none of whose protein clusters is in train.
    """
    rng = np.random.default_rng(seed)
    chains = split.epoch(rng, max_length)[:clusters]
    novel = split.unit_novel[split.chain_unit[chains]].astype(bool)
    out = []
    for flag in (False, True):
        group = chains[novel == flag]
        if len(group):
            for shape, members in plan(split, group, tokens=tokens, step=step, rng=rng):
                out.append((flag, collate(split, shape, members, rng)))
    return out
