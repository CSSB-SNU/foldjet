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
# ruff: noqa: PLC0415 - the upstream packages are optional

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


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


def binder_atoms(cif: Path, chain: str) -> tuple[list[tuple[int, str]], np.ndarray]:
    """``[(residue order, atom name)]`` and coordinates of ``chain`` in ``cif`` (biotite, polymer atoms only)."""
    import biotite.structure.io.pdbx as pdbx

    array = pdbx.get_structure(pdbx.CIFFile.read(str(cif)), model=1)
    array = array[(array.chain_id == chain) & ~array.hetero]
    order: dict[int, int] = {}
    keys = []
    for res_id in array.res_id:
        order.setdefault(int(res_id), len(order))
        keys.append(order[int(res_id)])
    return list(zip(keys, array.atom_name.tolist(), strict=True)), np.asarray(array.coord, dtype=np.float32)


def label_for(
    atom_array: Any,  # noqa: ANN401
    design_chain: str,
    cif: Path,
    binder_chain: str,
) -> dict[str, torch.Tensor]:
    """Per-atom label of the featurized array: condition atoms keep their coordinates, design atoms come from the binder."""
    coord = np.asarray(atom_array.coord, dtype=np.float32).copy()
    mask = np.ones(len(coord), dtype=np.float32)
    keys, found = binder_atoms(cif, binder_chain)
    table = {k: found[i] for i, k in enumerate(keys)}
    design = np.flatnonzero(atom_array.chain_id == design_chain)
    first = int(atom_array.res_id[design[0]]) if len(design) else 0
    for i in design:
        k = (int(atom_array.res_id[i]) - first, str(atom_array.atom_name[i]))
        if k in table:
            coord[i] = table[k]
        else:
            mask[i] = 0.0
    return {"coordinate": torch.from_numpy(coord), "coordinate_mask": torch.from_numpy(mask)}


def example(
    cif: Path,
    target_chain: str,
    binder_chain: str,
    *,
    crop: str | None = None,
    hotspots: Sequence[int] = (),
    workdir: Path,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """One ``(input_feature_dict, label)`` from a complex entry (upstream's featurizer on the task)."""

    keys, _ = binder_atoms(cif, binder_chain)
    length = keys[-1][0] + 1
    task = task_dict(f"{cif.stem}_{target_chain}{binder_chain}", cif, target_chain, length, crop=crop, hotspots=hotspots)
    import yaml
    from pxdesign.data.infer_data_pipeline import InferenceDataset
    from pxdesign.utils.infer import convert_to_bioassembly_dict
    from pxdesign.utils.inputs import parse_yaml_to_json

    workdir.mkdir(parents=True, exist_ok=True)
    yml = workdir / f"{task['name']}.yaml"
    yml.write_text(yaml.safe_dump({k: v for k, v in task.items() if k != "name"}))
    json_path = workdir / f"{task['name']}.json"
    parsed = parse_yaml_to_json(str(yml), str(json_path))
    entry = parsed[0] if isinstance(parsed, list) else json.loads(json_path.read_text())[0]
    convert_to_bioassembly_dict(entry, str(workdir))  # writes <stem>.pkl.gz, points structure_file at it
    json_path.write_text(json.dumps([entry]))
    data, atom_array, error = InferenceDataset(str(json_path))[0]
    if error:
        raise ValueError(error)
    design_chain = str(atom_array.chain_id[-1])
    label = label_for(atom_array, design_chain, cif, binder_chain)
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
        feats = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in blob["feats"].items()}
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
