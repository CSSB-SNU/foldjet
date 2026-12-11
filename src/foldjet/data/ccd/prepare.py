# Native AF3 feature dependencies are loaded only for preparation.
# ruff: noqa: PLC0415
"""Download, prepare or verify the shared CCD database, outside the weight directories.

``download`` fetches the two pinned source files (the wwPDB chemical component
dictionary and its RDKit molecules, as OpenDDE / Protenix ship them), checks their
SHA-256 and prepares the database at the default path; ``prepare`` builds it from
local copies of the same files.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from foldjet.data.ccd.build import prepare
from foldjet.progress import spinner

#: The CCD sources every released FoldJet database was built from (Hugging Face,
#: aurekaresearch/OpenDDE at the revision of its pinned checkpoint). The hashes are
#: the ``sources`` of the database manifest.
SOURCE_REPO = "aurekaresearch/OpenDDE"
SOURCE_REVISION = "eddd563ce96571f784012edd8f045181c8f8627d"
COMPONENTS = (
    "common/components.cif",
    "bb31ae5cf6c8bc669924313077cb4231ee5ffefd3a20118cd14f3ec89f8bb6a5",
    490777362,
)
RDKIT = (
    "common/components.cif.rdkit_mol.pkl",
    "d1cfb71f5993a3ebea7c47877022d7f597bbfbaf86e28a4770e957da6c50cd35",
    142498117,
)


def _say(message: str) -> None:
    sys.stdout.write(message + "\n")
    sys.stdout.flush()


def download_sources(cache: Path) -> tuple[Path, Path]:
    """Fetch (or reuse) the two pinned CCD source files under ``cache``, checked."""
    from foldjet.models.checkpoints.download import Artifact, _fetch

    files = []
    for name, digest, size in (COMPONENTS, RDKIT):
        artifact = Artifact(
            name=name,
            sha256=digest,
            size=size,
            url=f"https://huggingface.co/{SOURCE_REPO}/resolve/{SOURCE_REVISION}/{name}",
            repo=SOURCE_REPO,
            revision=SOURCE_REVISION,
        )
        files.append(_fetch(artifact, cache, _say))
    return files[0], files[1]


def main(argv: list[str] | None = None) -> int:
    """Download, prepare or verify a local shared database."""
    from foldjet.data.ccd.database import CCDDatabase, default_path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("download", "prepare", "verify"))
    parser.add_argument("--components", type=Path, help="prepare: components.cif")
    parser.add_argument("--rdkit", type=Path, help="prepare: its RDKit pickle")
    parser.add_argument(
        "--out", type=Path, help="database to create; default: FOLDJET_CCD_DB or cache"
    )
    parser.add_argument("--ccd-db", type=Path, help="verify: the database")
    parser.add_argument(
        "--cache",
        type=Path,
        help="download: where the source files are kept; default: next to the database",
    )
    args = parser.parse_args(argv)
    out = (args.out or default_path()).expanduser()
    if args.action == "download":
        if out.exists():
            _say(f"{out} exists; verifying it")
        else:
            components, rdkit = download_sources(args.cache or out.parent / "sources")
            _say(f"Preparing {out} (several minutes)")
            from rdkit import RDLogger

            # per-molecule hydrogen notes, not errors
            RDLogger.DisableLog("rdApp.warning")
            with spinner("Building the CCD database"):
                prepare(components, rdkit, out)
        with spinner("Checking the CCD database"):
            CCDDatabase(out).verify()
        _say(f"CCD database ready: {out}")
    elif args.action == "prepare":
        if args.components is None or args.rdkit is None:
            parser.error("prepare requires --components and --rdkit (or use download)")
        prepare(args.components, args.rdkit, out)
    else:
        CCDDatabase(args.ccd_db or default_path()).verify()
    return 0
