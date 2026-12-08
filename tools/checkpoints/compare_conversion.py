"""Convert a cached release and compare its records with the locked blob.

    python tools/checkpoints/compare_conversion.py protenix1 --out /scratch/conv

Runs ``python -m foldjet.models.checkpoints.convert`` (the production path) on
the model's original release into ``--out``, then streams both blobs record
by record and compares names, dtypes, shapes and bytes (SHA-256 per record, one
record in memory at a time). Reports whether the files are byte-identical and
which lock entry the new blob matches. Exit status 0 iff every record is equal
(with ``--allow-new-records``: every old record equal, new ones listed).

The originals and the locked blobs are read from ``--cache``
(``~/.cache/foldforge/checkpoints`` by default), never written.
"""

# ruff: noqa: T201 - the printed lines are the report

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from foldjet.models.checkpoints.lock import conversion_pins, pins, sha256

#: model -> (original release under the cache, locked blob under the cache).
#: None: the original is not in the cache; pass --checkpoint.
ORACLES: dict[str, tuple[str | None, str]] = {
    "intellifold2": (
        "intellifold2/release/intellifold_v2.pt",
        "intellifold2/intellifold2.bin.zst",
    ),
    "protenix1": (
        "protenix/release/checkpoint/protenix_base_default_v1.0.0.pt",
        "protenix/protenix1.bin.zst",
    ),
    "protenix2": (None, "protenix/protenix2.bin.zst"),
    "opendde": ("opendde/opendde.pt", "opendde/opendde.bin.zst"),
    "openfold3": ("openfold3/release/of3-p2-155k.pt", "openfold3/openfold3.bin.zst"),
    "openbind0": (
        "openfold3/release/of3-ob-2025-06-30-174k.pt",
        "openfold3/openbind0.bin.zst",
    ),
    "boltz2": ("boltz2/release/boltz2_conf.ckpt", "boltz2/boltz2.bin.zst"),
    "rosettafold3": (
        "rosettafold3/release/rf3_foundry_01_24_latest_remapped.ckpt",
        "rosettafold3/rosettafold3.bin.zst",
    ),
    "chai1": ("chai1/release", "chai1/chai1.bin.zst"),
    # esmfold2/release in the cache is a different (sharded, renamed) layout.
    "esmfold2": (None, "esmfold2/esmfold2.bin.zst"),
    "esmfold2_fast": (None, "esmfold2-fast/esmfold2_fast.bin.zst"),
}


@dataclass(frozen=True)
class Record:
    """What is compared of one record."""

    dtype: str
    shape: tuple[int, ...]
    digest: str


def index(path: Path) -> tuple[list[str], dict[str, Record]]:
    """Record keys in file order and ``key -> Record``, streaming the blob."""
    import torch

    from foldjet.models.checkpoints.converters.records import iter_blob

    order, records = [], {}
    for scope, name, tensor in iter_blob(path):
        key = f"{scope}/{name}"
        data = tensor.reshape(-1).view(torch.uint8).numpy()
        digest = hashlib.sha256(memoryview(data)).hexdigest()
        if key in records:
            message = f"{path}: duplicate record {key}"
            raise ValueError(message)
        order.append(key)
        records[key] = Record(str(tensor.dtype), tuple(tensor.shape), digest)
    return order, records


def sidecars(model: str) -> dict[str, str]:
    """Extra files the converter of ``model`` writes: name -> pinned SHA-256."""
    from foldjet.models.checkpoints.download import catalog

    return {
        item["name"]: item["sha256"]
        for spec in catalog()["models"].values()
        if spec.get("converter") == model
        for item in spec.get("extras", [])
        if not item.get("url") and not item.get("repo")
    }


def compare_sidecar(locked: Path, produced: Path, pinned: str) -> bool:
    """Compare a ``.npz`` sidecar entry by entry, then its file hash; True if equal."""
    import numpy as np

    with np.load(locked) as old, np.load(produced) as new:
        names = list(old.files)
        equal = names == list(new.files)
        print(f"sidecar {locked.name}: {len(names)} vs {len(new.files)} arrays")
        for name in sorted(set(names) | set(new.files)):
            if name not in old.files or name not in new.files:
                print(f"  {'missing' if name in old.files else 'extra':9s} {name}")
                equal = False
                continue
            a, b = old[name], new[name]
            if (a.dtype, a.shape) != (b.dtype, b.shape) or a.tobytes() != b.tobytes():
                print(f"  differs   {name}: {a.dtype}{a.shape} vs {b.dtype}{b.shape}")
                equal = False
    old_hash, new_hash = sha256(locked), sha256(produced)
    print(f"  locked   sha256 {old_hash} (pinned: {old_hash == pinned})")
    print(f"  produced sha256 {new_hash} (pinned: {new_hash == pinned})")
    print(f"  byte-identical files: {old_hash == new_hash}")
    return equal


def lock_status(path: Path, digest: str) -> str:
    """Which lock file pins ``path``'s name at ``digest``, if any."""
    matches = [
        label
        for label, table in (
            ("checkpoints.lock", pins()),
            ("conversions.lock", conversion_pins()),
        )
        if (pin := table.get(path.name)) is not None and pin.sha256 == digest
    ]
    return " and ".join(matches) if matches else "no lock entry"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("model", choices=sorted(ORACLES))
    parser.add_argument("--out", type=Path, required=True, help="scratch output dir")
    parser.add_argument(
        "--cache", type=Path, default=Path("~/.cache/foldforge/checkpoints")
    )
    parser.add_argument("--checkpoint", type=Path, help="original release (override)")
    parser.add_argument("--blob", type=Path, help="locked blob to compare against")
    parser.add_argument("--reference", type=Path, help="external key maps (unported)")
    parser.add_argument(
        "--skip-convert", action="store_true", help="compare an existing --out blob"
    )
    parser.add_argument(
        "--allow-new-records",
        action="store_true",
        help="records only in the new blob are listed, not a failure (chai1)",
    )
    args = parser.parse_args(argv)
    cache = args.cache.expanduser()
    original, locked = ORACLES[args.model]
    checkpoint = args.checkpoint or (cache / original if original else None)
    blob = args.blob or cache / locked
    produced = args.out / Path(locked).name
    if not args.skip_convert:
        if checkpoint is None:
            parser.error(f"{args.model}: no cached original; pass --checkpoint")
        command = [
            sys.executable,
            "-m",
            "foldjet.models.checkpoints.convert",
            "--model",
            args.model,
            "--checkpoint",
            str(checkpoint),
            "--out",
            str(args.out),
        ]
        if args.reference is not None:
            command += ["--reference", str(args.reference)]
        print("$", " ".join(command), flush=True)
        subprocess.run(command, check=True)  # noqa: S603 - explicit arguments

    old_order, old = index(blob)
    new_order, new = index(produced)
    missing = [key for key in old_order if key not in new]
    extra = [key for key in new_order if key not in old]
    different = [key for key in old_order if key in new and old[key] != new[key]]
    print(f"locked   {blob}: {len(old)} records")
    print(f"produced {produced}: {len(new)} records")
    for label, keys in (("missing", missing), ("extra", extra)):
        for key in keys:
            print(f"  {label:9s} {key}")
    for key in different:
        a, b = old[key], new[key]
        what = "bytes" if (a.dtype, a.shape) == (b.dtype, b.shape) else "layout"
        print(f"  {what:9s} {key}: {a.dtype}{a.shape} vs {b.dtype}{b.shape}")
    shared_order = [key for key in new_order if key in old]
    print(f"record order identical: {shared_order == old_order}")
    old_hash, new_hash = sha256(blob), sha256(produced)
    print(
        f"locked   sha256 {old_hash} size {blob.stat().st_size} "
        f"({lock_status(blob, old_hash)})"
    )
    print(
        f"produced sha256 {new_hash} size {produced.stat().st_size} "
        f"({lock_status(produced, new_hash)})"
    )
    print(f"byte-identical files: {old_hash == new_hash}")
    equal = not missing and not different and (args.allow_new_records or not extra)
    for name, pinned in sidecars(args.model).items():
        if (blob.parent / name).exists():
            equal = (
                compare_sidecar(blob.parent / name, args.out / name, pinned) and equal
            )
    print(f"RESULT {args.model}: records {'EQUAL' if equal else 'DIFFER'}")
    return 0 if equal else 1


if __name__ == "__main__":
    raise SystemExit(main())
