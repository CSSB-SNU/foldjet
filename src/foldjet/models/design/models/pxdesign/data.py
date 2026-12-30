"""PXDesign training data: a few-structure smoke set built with PXDesign's own featurizer.

PXDesign's release featurizes a design TASK (target chains with crop / hotspots, a binder length) with
``pxdesign.data.infer_data_pipeline``; it has no label side. A training example is the same task read off a
complex: the target chain(s) are the condition, a binder chain of the same entry is the generated chain, and the
label is the complex's own coordinates. :func:`example` runs upstream's own ``InferenceDataset`` on the task
(so the features are exactly what the design condition embedder sees at inference: restype with the design mask,
hotspot, conditional template, ...), then reads the label per atom of the featurized array:

* condition atoms: the coordinates the featurizer placed (from the same file);
* design atoms: looked up by (residue order, atom name) in the binder chain of the entry; atoms the entry lacks
  get ``coordinate_mask`` 0.

Smoke data: the PDL1 example input (``examples/PDL1_quick_start.yaml``, 5o45) with a binder-shaped chain of the
same entry as stand-in, and a few PDB entries given by the user (``--cif``) with ``target:binder`` chain pairs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence


def task_dict(
    name: str,
    cif: Path,
    target_chain: str,
    binder_length: int,
    *,
    crop: str | None = None,
    hotspots: Sequence[int] = (),
) -> dict[str, Any]:
    """The design task as upstream's input YAML dict (``pxdesign.utils.inputs.parse_yaml_to_json`` reads it)."""
    chain: dict[str, Any] = {}
    if crop:
        chain["crop"] = [crop]
    if hotspots:
        chain["hotspots"] = list(hotspots)
    return {
        "target": {"file": str(cif), "chains": {target_chain: chain}},
        "binder_length": binder_length,
        "name": name,
    }


def binder_atoms(
    cif: Path, chain: str, window: tuple[int, int] | None = None
) -> tuple[list[tuple[int, str]], np.ndarray]:
    """``[(residue order, atom name)]`` and coordinates of ``chain`` in ``cif`` (polymer atoms only; ``window``: residue ids lo..hi)."""
    from foldjet.data.structure.io import read_cif

    table = read_cif(cif, model=1, use_author_fields=False)
    mask = (table.chain_id == chain) & ~table.hetero
    if window is not None:
        mask &= (table.res_id >= window[0]) & (table.res_id <= window[1])
    res_ids = table.res_id[mask]
    atom_names = table.atom_name[mask]
    order: dict[int, int] = {}
    keys = []
    for res_id in res_ids:
        order.setdefault(int(res_id), len(order))
        keys.append(order[int(res_id)])
    return list(zip(keys, atom_names.tolist(), strict=True)), np.asarray(
        table.coord[mask], dtype=np.float32
    )


def label_for(
    atom_array: Any,
    design_chain: str,
    cif: Path,
    binder_chain: str,
    binder_window: tuple[int, int] | None = None,
) -> dict[str, torch.Tensor]:
    """Per-atom label of the featurized array: condition atoms keep their coordinates, design atoms come from the binder."""
    coord = np.asarray(atom_array.coord, dtype=np.float32).copy()
    mask = np.ones(len(coord), dtype=np.float32)
    keys, found = binder_atoms(cif, binder_chain, binder_window)
    table = {k: found[i] for i, k in enumerate(keys)}
    design = np.flatnonzero(atom_array.chain_id == design_chain)
    first = int(atom_array.res_id[design[0]]) if len(design) else 0
    for i in design:
        k = (int(atom_array.res_id[i]) - first, str(atom_array.atom_name[i]))
        if k in table:
            coord[i] = table[k]
        else:
            mask[i] = 0.0
    return {
        "coordinate": torch.from_numpy(coord),
        "coordinate_mask": torch.from_numpy(mask),
    }


def example(
    cif: Path,
    target_chain: str,
    binder_chain: str,
    *,
    crop: str | None = None,
    hotspots: Sequence[int] = (),
    binder_window: tuple[int, int] | None = None,
    workdir: Path,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """One ``(input_feature_dict, label)`` from a complex entry (upstream's featurizer on the task)."""
    keys, _ = binder_atoms(cif, binder_chain, binder_window)
    length = keys[-1][0] + 1
    task = task_dict(
        f"{cif.stem}_{target_chain}{binder_chain}",
        cif,
        target_chain,
        length,
        crop=crop,
        hotspots=hotspots,
    )
    import yaml

    from pxdesign.data.infer_data_pipeline import InferenceDataset
    from pxdesign.utils.infer import convert_to_bioassembly_dict
    from pxdesign.utils.inputs import parse_yaml_to_json

    workdir.mkdir(parents=True, exist_ok=True)
    yml = workdir / f"{task['name']}.yaml"
    yml.write_text(yaml.safe_dump({k: v for k, v in task.items() if k != "name"}))
    json_path = workdir / f"{task['name']}.json"
    parsed = parse_yaml_to_json(str(yml), str(json_path))
    entry = (
        parsed[0] if isinstance(parsed, list) else json.loads(json_path.read_text())[0]
    )
    convert_to_bioassembly_dict(
        entry, str(workdir)
    )  # writes <stem>.pkl.gz, points structure_file at it
    json_path.write_text(json.dumps([entry]))
    data, atom_array, error = InferenceDataset(str(json_path))[0]
    if error:
        raise ValueError(error)
    design_chain = str(atom_array.chain_id[-1])
    label = label_for(atom_array, design_chain, cif, binder_chain, binder_window)
    return data["input_feature_dict"], label


def build(entries: Sequence[tuple[Path, str, str, str | None]], out: Path) -> list[str]:
    """Write the smoke set: ``out/<name>.pt`` per ``(cif, target chain, binder chain, crop)``; returns the names."""
    out.mkdir(parents=True, exist_ok=True)
    names = []
    for cif, target, binder, crop in entries:
        feats, label = example(cif, target, binder, crop=crop, workdir=out / "tasks")
        name = f"{cif.stem}_{target}{binder}"
        torch.save({"feats": feats, "label": label}, out / f"{name}.pt")
        names.append(name)
    (out / "index.json").write_text(json.dumps(names))
    return names


def load(path: Path, device: str = "cuda") -> list[tuple[dict, dict]]:
    """The smoke set under ``path`` as ``(feats, label)`` pairs on ``device`` (the dataloader replaces this for real runs)."""
    items = []
    for name in json.loads((path / "index.json").read_text()):
        blob = torch.load(path / f"{name}.pt", weights_only=False)
        feats = {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in blob["feats"].items()
        }
        label = {k: v.to(device) for k, v in blob["label"].items()}
        items.append((feats, label))
    return items


def parse_entry(text: str) -> tuple[str, str, str | None]:
    """``"A:B"`` or ``"A:B:1-116"`` -> (target chain, binder chain, crop)."""
    parts = text.split(":")
    if len(parts) not in (2, 3):
        msg = f"{text!r}: expected TARGET:BINDER[:CROP]"
        raise ValueError(msg)
    return parts[0], parts[1], parts[2] if len(parts) == 3 else None


# ---------------------------------------------------------------------------------------------------------------------
# Real PDB path: complexes from a directory of mmCIF files, cached as shards, read by a DataLoader.
#
# Training examples are MY construction (the report gives no recipe for them): the binder is a protein chain of 30-250
# residues that touches another protein chain (the target), the target is cropped to a contiguous residue window around
# the interface so that target + binder fit ``crop`` tokens, and up to three interface residues of the target are
# hotspots (drawn from ``derive(seed, entry)``).
# ---------------------------------------------------------------------------------------------------------------------

#: contacts (heavy-atom pairs closer than 5 A) a chain pair needs to count as an interface
MIN_CONTACTS = 30
BINDER_LENGTHS = (30, 150)


def select_pair(
    cif: Path, seed: int, crop: int = 640
) -> tuple[str, str, str, list[int], tuple[int, int]] | None:
    """``(target chain, binder chain, target crop, hotspots, binder window)`` of an entry, or None without a usable interface.

    The pair is the two protein chains with the most atom contacts (< 5 A); the binder is the chain with fewer residues
    cut to a window of at most ``BINDER_LENGTHS[1]`` residues around its contacts.
    """
    from foldjet.data.structure.aw_metrics import filter_amino_acids
    from foldjet.data.structure.geom import CellList
    from foldjet.data.structure.io import read_cif
    from foldjet.runtime.utils import seed as seeds

    array = read_cif(
        cif, model=1, use_author_fields=False
    )  # native AtomTable: the columns used below
    array = array[~array.hetero & filter_amino_acids(array)]
    chains = {str(c): array[array.chain_id == c] for c in np.unique(array.chain_id)}
    best = None
    for b, binder in chains.items():
        for t, target in chains.items():
            n_b, n_t = len(set(binder.res_id)), len(set(target.res_id))
            if t == b or n_b < BINDER_LENGTHS[0] or n_t < 20 or n_b > n_t:
                continue
            hits = CellList(target, 5.0).get_atoms(binder.coord, 5.0)
            touching = (
                (hits >= 0).any(axis=1)
                if hits.ndim == 2
                else np.zeros(len(binder), dtype=bool)
            )
            contacts = int((hits >= 0).sum()) if hits.size else 0
            if contacts >= MIN_CONTACTS and (best is None or contacts > best[0]):
                best = (
                    contacts,
                    t,
                    b,
                    sorted({int(r) for r in binder.res_id}),
                    binder.res_id[touching],
                )
    if best is None:
        return None
    _, t, b, b_res, b_touch = best
    centre_b = int(np.median(b_touch)) if len(b_touch) else b_res[len(b_res) // 2]
    n_b = min(len(b_res), BINDER_LENGTHS[1])
    at_b = min(range(len(b_res)), key=lambda i: abs(b_res[i] - centre_b))
    lo_b = max(0, min(at_b - n_b // 2, len(b_res) - n_b))
    b_window = (b_res[lo_b], b_res[lo_b + n_b - 1])
    target, binder = chains[t], chains[b]
    binder = binder[(binder.res_id >= b_window[0]) & (binder.res_id <= b_window[1])]
    hits = CellList(binder, 8.0).get_atoms(target.coord, 8.0)
    near = (
        np.flatnonzero((hits >= 0).any(axis=1))
        if hits.ndim == 2
        else np.array([], dtype=int)
    )
    interface = sorted({int(r) for r in target.res_id[near]})
    residues = sorted({int(r) for r in target.res_id})
    budget = max(crop - n_b, 20)
    centre = (
        interface[len(interface) // 2] if interface else residues[len(residues) // 2]
    )
    at = residues.index(centre)
    lo = max(0, min(at - budget // 2, len(residues) - budget))
    window = residues[lo : lo + budget]
    rng = seeds.numpy_rng(seed, "hotspots", cif.stem)
    inside = [r for r in interface if window[0] <= r <= window[-1]]
    take = min(3, len(inside))
    hotspots = (
        sorted(int(r) for r in rng.choice(inside, size=take, replace=False))
        if take
        else []
    )
    return t, b, f"{window[0]}-{window[-1]}", hotspots, b_window


def _build_one(args: tuple[str, str, int, int]) -> str | None:
    cif_path, out, seed, crop = args
    cif = Path(cif_path)
    try:
        pair = select_pair(cif, seed, crop)
        if pair is None:
            return None
        t, b, window, hotspots, b_window = pair
        name = f"{cif.stem}_{t}{b}"
        feats, label = example(
            cif,
            t,
            b,
            crop=window,
            hotspots=hotspots,
            binder_window=b_window,
            workdir=Path(out) / "tasks" / name,
        )
        feats = dict(feats)
        feats["distogram_rep_index"] = feats["distogram_rep_atom_mask"].nonzero()[:, 0]
        torch.save({"feats": feats, "label": label}, Path(out) / f"{name}.pt")
        return name
    except Exception as error:  # noqa: BLE001 - one bad entry must not stop a shard build
        print(f"skip {cif.stem}: {str(error)[:200]}", flush=True)
        return None


def build_real(
    cifs: Sequence[Path], out: Path, *, seed: int, crop: int = 640, workers: int = 12
) -> list[str]:
    """Featurize ``cifs`` into ``out/<entry>_<target><binder>.pt`` shards (a process pool); returns the shard names."""
    import multiprocessing as mp

    out.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(workers) as pool:
        names = [
            n
            for n in pool.imap_unordered(
                _build_one, [(str(c), str(out), seed, crop) for c in cifs]
            )
            if n
        ]
    names.sort()
    (out / "index.json").write_text(json.dumps(names))
    return names


class ShardSet(torch.utils.data.Dataset):
    """The shards under ``root`` as ``(features, label)`` CPU tensors (memory-mapped reads, no pinned memory).

    ``pad``: every example grown to its 64-token bucket with the atom capacity of :mod:`foldjet.models.design.models.pxdesign.pad`
    (shards whose atoms do not fit the capacity are left out, counted in ``skipped``).
    """

    def __init__(
        self, root: Path, limit: int | None = None, *, pad: bool = False
    ) -> None:
        from foldjet.models.design.models.pxdesign import pad as pxdesign_pad

        self.root = Path(root)
        self.pad = pad
        names = json.loads((self.root / "index.json").read_text())[:limit]
        self.skipped = 0
        if pad:
            kept = []
            for name in names:
                feats = torch.load(
                    self.root / f"{name}.pt", mmap=True, weights_only=False
                )["feats"]
                tokens = pxdesign_pad.token_bucket(int(feats["token_index"].numel()))
                if int(feats["ref_pos"].shape[0]) < pxdesign_pad.atom_capacity(tokens):
                    kept.append(name)
            self.skipped, names = len(names) - len(kept), kept
        self.names = names

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, i: int) -> tuple[dict, dict]:
        blob = torch.load(
            self.root / f"{self.names[i]}.pt", mmap=True, weights_only=False
        )
        if not self.pad:
            return blob["feats"], blob["label"]
        from foldjet.models.design.models.pxdesign import pad as pxdesign_pad

        return pxdesign_pad.pad_example(blob["feats"], blob["label"])  # type: ignore[return-value]  # fits: checked in __init__


def epoch_order(n: int, seed: int, epoch: int) -> list[int]:
    """The visiting order of epoch ``epoch``: a function of ``(seed, epoch)`` only."""
    from foldjet.runtime.utils import seed as seeds

    return [int(i) for i in seeds.numpy_rng(seed, "order", epoch).permutation(n)]


def loader(
    root: Path,
    *,
    seed: int,
    epochs: int,
    workers: int = 3,
    prefetch: int = 8,
    limit: int | None = None,
    pad: bool = False,
) -> Iterator[tuple[dict, dict]]:
    """``epochs`` passes over the shards through ``workers`` fork workers (``prefetch`` examples ahead each)."""
    from foldjet.models.design.shared import dataloader as _dl

    data = ShardSet(root, limit, pad=pad)
    order = [i for e in range(epochs) for i in epoch_order(len(data), seed, e)]
    dl = torch.utils.data.DataLoader(
        data,
        batch_size=None,
        sampler=order,
        num_workers=workers,
        prefetch_factor=prefetch if workers else None,
        pin_memory=False,
        persistent_workers=False,
    )
    _dl.configure_loader(dl, fork=True, unpinned=True)
    with _dl.file_system_sharing():
        yield from dl


def plain_cifs(cif_dir: Path, count: int, scratch: Path, seed: int = 0) -> list[Path]:
    """``count`` entries of ``cif_dir`` as plain ``.cif`` paths (``.cif.gz`` unpacked under ``scratch/cif``).

    ``cif_dir`` is a PDB mirror (``<two characters>/<id>.cif.gz``) or a flat directory; the entries are one random file of
    each of ``count`` random sub-directories (a function of ``seed``), so that the sample spreads over the whole mirror.
    """
    import gzip
    import shutil

    from foldjet.runtime.utils import seed as seeds

    root = Path(cif_dir)
    rng = seeds.numpy_rng(seed, "entries")
    subdirs = sorted(p for p in root.iterdir() if p.is_dir())
    found: list[Path] = []
    if subdirs:
        for i in rng.permutation(len(subdirs)):
            files = sorted(subdirs[int(i)].glob("*.cif*"))
            if files:
                found.append(files[int(rng.integers(len(files)))])
            if len(found) >= count:
                break
    else:
        found = sorted(root.glob("*.cif*"))[:count]
    plain = []
    (scratch / "cif").mkdir(parents=True, exist_ok=True)
    for path in found:
        if path.suffix == ".gz":
            target = scratch / "cif" / path.name[: -len(".gz")]
            if not target.exists():
                with gzip.open(path, "rb") as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
            plain.append(target)
        else:
            plain.append(path)
    return plain
