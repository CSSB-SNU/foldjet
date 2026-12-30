"""A minimal valid BoltzGen training dataset, built from a few mmCIF files.

Upstream's training reads ``training_data/{targets,msa,mols}`` (several hundred GB of
RCSB structures and MSAs, released on Hugging Face). A run that only has to *time* or
smoke-test the training step needs a dataset of the same layout, not the PDB: this builds
one from mmCIF files with upstream's own parser (``boltzgen.data.parse.mmcif``), so the
featurizer, cropper, selector and every tensor shape downstream are upstream's.

What it writes, under ``out``::

    targets/manifest.json            upstream's Manifest of the records
    targets/records/<id>.json        one Record per structure
    targets/structures/<id>.npz      the parsed Structure
    msa/                             empty: every chain has ``msa_id = -1`` (no MSA), which
                                     upstream's loader turns into a single-sequence MSA
    mols/<CCD>.pkl                   only the molecules the structures and the featurizer need

It is **not** a training set: a handful of structures, no MSAs, no clustering beyond one
cluster per chain. Its job is a valid input for upstream's ``TrainingDataModule``.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

#: Residues the featurizer loads for every run, whatever the structure holds.
_CANONICAL = [
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
    "UNK",
    "A",
    "C",
    "G",
    "U",
    "N",
    "DA",
    "DC",
    "DG",
    "DT",
    "DN",
]


def _components(cif: Path) -> set[str]:
    """The chemical component ids a mmCIF file mentions."""
    from foldjet.data.structure import cifdict

    block = cifdict.parse(cif.read_bytes())
    return {c.upper() for c in block.get("_chem_comp.id", [])}


def extract_mols(zip_path: Path, out: Path, codes: Iterable[str]) -> list[str]:
    """Write ``<CCD>.pkl`` for ``codes`` (and the canonical residues) out of upstream's ``mols.zip``."""
    out.mkdir(parents=True, exist_ok=True)
    wanted = {c.upper() for c in codes} | set(_CANONICAL)
    missing = []
    with zipfile.ZipFile(zip_path) as archive:
        names = {Path(n).name: n for n in archive.namelist() if n.endswith(".pkl")}
        for code in sorted(wanted):
            member = names.get(f"{code}.pkl")
            if member is None:
                missing.append(code)
                continue
            (out / f"{code}.pkl").write_bytes(archive.read(member))
    return missing


def build(cifs: Iterable[Path], out: Path, mols_zip: Path) -> list[str]:
    """Build the smoke dataset under ``out`` from ``cifs``; returns the record ids."""
    import numpy as np

    from boltzgen.data.data import (
        ChainInfo,
        InterfaceInfo,
        Manifest,
        Record,
        StructureInfo,
    )
    from boltzgen.data.parse.mmcif import parse_mmcif

    cifs = [Path(c) for c in cifs]
    moldir = out / "mols"
    codes: set[str] = set()
    for cif in cifs:
        codes |= _components(cif)
    extract_mols(mols_zip, moldir, codes)
    targets = out / "targets"
    for sub in ("records", "structures"):
        (targets / sub).mkdir(parents=True, exist_ok=True)
    (out / "msa").mkdir(parents=True, exist_ok=True)
    records = []
    for cif in cifs:
        parsed = parse_mmcif(str(cif), moldir=str(moldir))
        structure = parsed.data
        chains = [
            ChainInfo(
                chain_id=index,
                chain_name=str(chain["name"]),
                mol_type=int(chain["mol_type"]),
                cluster_id=f"{cif.stem}_{index}",
                msa_id=-1,
                num_residues=int(chain["res_num"]),
                valid=True,
                entity_id=int(chain["entity_id"]),
            )
            for index, chain in enumerate(structure.chains)
        ]
        interfaces = [
            InterfaceInfo(int(i["chain_1"]), int(i["chain_2"]), valid=True)
            for i in structure.interfaces
        ]
        info = parsed.info
        record = Record(
            id=cif.stem,
            structure=StructureInfo(
                resolution=info.resolution,
                method=info.method,
                deposited=info.deposited,
                released=info.released,
                revised=info.revised,
                num_chains=len(chains),
                num_interfaces=len(interfaces),
            ),
            chains=chains,
            interfaces=interfaces,
        )
        structure.dump(targets / "structures" / f"{cif.stem}.npz")
        record.dump(targets / "records" / f"{cif.stem}.json")
        records.append(record)
    Manifest(records).dump(targets / "manifest.json")
    del np
    (out / "SMOKE.json").write_text(json.dumps({"cifs": [c.name for c in cifs]}))
    return [r.id for r in records]
