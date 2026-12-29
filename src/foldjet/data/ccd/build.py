# Optional chemistry/model dependencies load only at their execution boundary.
# ruff: noqa: PLC0415
"""Build MiniWorld CCDMol records from ``components.cif``.

A record holds the heavy-atom view MiniWorld reads plus the full CIF categories in
its metadata. Reference conformers are not stored: featurisation generates them
from those fields (``foldjet.data.featurise.ref``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import lmdb
import numpy as np
from biomol.core import EdgeFeature, FeatureContainer, IndexTable, NodeFeature

from foldjet.data.ccd.lmdb_store import SCHEMA
from foldjet.data.ccd.mol import CCDMol
from foldjet.structure.cif import CIFBlock, CIFFile

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, Sequence


logger = logging.getLogger(__name__)

SERIALIZATION = "biomol-zstd-with-content-size"


def _text_value(value: str) -> str:
    """One value in the whitespace convention of the stored ``ccd_cif`` fields.

    The records keep a ``;`` text field as Biotite reads it (every line stripped,
    empty continuation lines dropped); only such fields contain a newline.
    """
    if "\n" not in value:
        return value
    first, *rest = value.split("\n")
    return "\n".join([first.strip(), *(s for s in map(str.strip, rest) if s)])


def record(name: str, fields: Mapping[str, Sequence[str]]) -> CCDMol:
    """Keep canonical heavy atoms in views and lossless raw chemistry in metadata.

    ``fields`` is one component as ``foldjet.data.featurise.cif`` parses it
    (``{"_category.item": [values]}``). Where the stored fields' text whitespace
    differs from it, the parsed value is kept in ``af3_text_overrides``.
    """
    parsed = {key: list(value) for key, value in fields.items() if key != "data_"}
    raw = {key: [_text_value(v) for v in value] for key, value in parsed.items()}

    def values(
        category: str, column: str, length: int = 0, default: str = "?"
    ) -> np.ndarray:
        """Compute values."""
        return np.asarray(
            raw.get(f"_{category}.{column}", [default] * length), dtype=str
        )

    all_ids = values("chem_comp_atom", "atom_id")
    element = values("chem_comp_atom", "type_symbol", len(all_ids))
    keep = ~np.isin(element, ["H", "D"])
    ids = all_ids[keep]
    n = len(ids)
    nodes: dict[str, NodeFeature | EdgeFeature] = {
        "id": NodeFeature(ids),
        "element": NodeFeature(element[keep]),
    }
    for feature, column in [
        ("aromatic", "pdbx_aromatic_flag"),
        ("stereo", "pdbx_stereo_config"),
        ("charge", "charge"),
    ]:
        nodes[feature] = NodeFeature(
            values("chem_comp_atom", column, len(all_ids))[keep]
        )
    nodes["model_xyz"] = NodeFeature(
        np.stack(
            [
                values("chem_comp_atom", f"model_Cartn_{axis}", len(all_ids))[keep]
                for axis in "xyz"
            ],
            axis=-1,
        )
    )
    index = {name: i for i, name in enumerate(ids)}
    src_names = values("chem_comp_bond", "atom_id_1")
    dst_names = values("chem_comp_bond", "atom_id_2")
    bond_keep = np.asarray(
        [a in index and b in index for a, b in zip(src_names, dst_names, strict=True)],
        dtype=bool,
    )
    src = np.array([index[a] for a in src_names[bond_keep]], dtype=np.int64)
    dst = np.array([index[a] for a in dst_names[bond_keep]], dtype=np.int64)
    for feature, column in [
        ("bond_type", "value_order"),
        ("bond_aromatic", "pdbx_aromatic_flag"),
        ("bond_stereo", "pdbx_stereo_config"),
    ]:
        nodes[feature] = EdgeFeature(
            value=values("chem_comp_bond", column, len(src_names))[bond_keep],
            src_indices=src,
            dst_indices=dst,
        )
    metadata = {
        "ccd_cif": raw,
        "af3_text_overrides": {
            key: value for key, value in parsed.items() if value != raw[key]
        },
    }
    residue = {
        "id": NodeFeature(values("chem_comp", "name", 1)),
        "formula": NodeFeature(values("chem_comp", "formula", 1)),
    }
    index_table = (
        IndexTable.from_parents(
            np.zeros(n, dtype=np.int64), np.zeros(1, dtype=np.int64)
        )
        if n
        else IndexTable(
            atom_to_res=np.zeros(0, dtype=np.int64),
            res_to_chain=np.zeros(1, dtype=np.int64),
            res_atom_indptr=np.zeros(2, dtype=np.int64),
            res_atom_indices=np.zeros(0, dtype=np.int64),
            chain_res_indptr=np.array([0, 1]),
            chain_res_indices=np.array([0]),
        )
    )
    return CCDMol(
        FeatureContainer(nodes),
        FeatureContainer(residue),
        FeatureContainer({"id": NodeFeature(np.asarray([name]))}),
        index_table,
        metadata,
    )


def sha256(path: Path) -> str:
    """Compute sha256."""
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@contextmanager
def staged(destination: Path) -> Iterator[Path]:
    """Yield a temporary sibling directory that becomes ``destination`` on success."""
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=destination.name + ".building-", dir=destination.parent)
    )
    try:
        yield temporary
        temporary.rename(destination)
    except BaseException:
        shutil.rmtree(temporary)
        raise


def write_database(
    directory: Path,
    records: Iterable[tuple[str, bytes]],
    *,
    entries: int,
    sources: Mapping[str, str],
    component_sets: Mapping[str, list[str]],
) -> None:
    """Write ``records`` (CCD code, ``CCDMol.to_bytes()``) and the manifest.

    ``component_sets`` may be filled while ``records`` is consumed.
    """
    # One sync at the end: the directory is staged, so a partial write is discarded.
    env = lmdb.open(str(directory), map_size=32 * 1024**3, sync=False)
    done = 0
    try:
        txn = env.begin(write=True)
        try:
            for name, value in records:
                txn.put(name.encode(), value)
                done += 1
                if done % 256 == 0:
                    txn.commit()
                    txn = env.begin(write=True)
                    logger.info("%s", f"CCD {done}/{entries}")
        except BaseException:
            txn.abort()
            raise
        txn.commit()
        env.sync(True)  # noqa: FBT003 - lmdb's `force`, positional only
    finally:
        env.close()
    if done != entries:
        msg = f"Expected {entries} CCD entries, wrote {done}"
        raise ValueError(msg)
    manifest = {
        "schema": SCHEMA,
        "serialization": SERIALIZATION,
        "entries": entries,
        "sources": dict(sources),
        "files": {
            "data": {"path": "data.mdb", "sha256": sha256(directory / "data.mdb")}
        },
        "chemical_component_sets": dict(component_sets),
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def prepare(components: Path, destination: Path) -> None:
    """Build atomically; old databases and source assets are never overwritten."""
    from foldjet.data.featurise import cif as cif_text

    destination = destination.expanduser().resolve()
    with staged(destination) as temporary:
        blocks = cif_text.parse_blocks(components.read_text())
        glycans: dict[str, list[str]] = {"glycans_linking": [], "glycans_other": []}

        def records() -> Iterator[tuple[str, bytes]]:
            for name, fields in blocks.items():
                kind = (fields.get("_chem_comp.type") or [""])[0].lower()
                if "saccharide" in kind:
                    key = "glycans_linking" if "linking" in kind else "glycans_other"
                    glycans[key].append(name)
                yield name, record(name, fields).to_bytes()

        write_database(
            temporary,
            records(),
            entries=len(blocks),
            sources={"components_sha256": sha256(components)},
            component_sets=glycans,
        )
