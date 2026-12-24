# Native AF3 feature dependencies are loaded only for preparation.
# ruff: noqa: PLC0415
"""Download, prepare or verify the shared CCD database, outside the weight directories.

``download`` installs the pinned prebuilt database at the default path; where none is
pinned or it cannot be fetched, it downloads the pinned wwPDB ``components.cif``,
checks its SHA-256 and builds the database locally. ``prepare`` builds it from a
local ``components.cif``. ``pack`` writes the download archive of a database.
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.error
from pathlib import Path

from foldjet.data.ccd import prebuilt
from foldjet.data.ccd.build import prepare
from foldjet.models.checkpoints.download import NetworkUnavailableError
from foldjet.progress import spinner

#: The wwPDB chemical component dictionary every released FoldJet database was built
#: from (the copy in Hugging Face aurekaresearch/OpenDDE at this revision). The hash
#: is the ``components_sha256`` of the database manifest.
SOURCE_REPO = "aurekaresearch/OpenDDE"
SOURCE_REVISION = "eddd563ce96571f784012edd8f045181c8f8627d"
COMPONENTS = (
    "common/components.cif",
    "bb31ae5cf6c8bc669924313077cb4231ee5ffefd3a20118cd14f3ec89f8bb6a5",
    490777362,
)


def _say(message: str) -> None:
    sys.stdout.write(message + "\n")
    sys.stdout.flush()


def download_components(cache: Path) -> Path:
    """Fetch (or reuse) the pinned ``components.cif`` under ``cache``, checked."""
    from foldjet.models.checkpoints.download import Artifact, _fetch

    name, digest, size = COMPONENTS
    artifact = Artifact(
        name=name,
        sha256=digest,
        size=size,
        url=f"https://huggingface.co/{SOURCE_REPO}/resolve/{SOURCE_REVISION}/{name}",
        repo=SOURCE_REPO,
        revision=SOURCE_REVISION,
    )
    return _fetch(artifact, cache, _say)


#: Tries of the 91 MB prebuilt download before the 490 MB download and local build.
PREBUILT_ATTEMPTS = 3


def _fetch_prebuilt(cache: Path) -> Path:
    """Fetch the prebuilt archive; a dropped connection is tried again (it resumes)."""
    for attempt in range(1, PREBUILT_ATTEMPTS):
        try:
            return prebuilt.fetch(cache, _say)
        except urllib.error.HTTPError:
            raise
        except (
            urllib.error.URLError,
            ConnectionError,
            TimeoutError,
            NetworkUnavailableError,
        ) as error:
            _say(f"Download interrupted ({error}); trying again")
            time.sleep(2 * attempt)
    return prebuilt.fetch(cache, _say)


def _install_prebuilt(cache: Path, out: Path) -> bool:
    """Install the pinned prebuilt database; False when it has to be built instead."""
    if not prebuilt.published():
        return False
    import zstandard

    try:
        archive = _fetch_prebuilt(cache)
        with spinner("Installing the CCD database"):
            prebuilt.install(archive, out)
    except NetworkUnavailableError:
        raise  # no point in downloading the large file from the same host
    except (OSError, RuntimeError, ValueError, zstandard.ZstdError) as error:
        _say(f"The prebuilt CCD database could not be installed ({error})")
        return False
    return True


def _download(out: Path, cache: Path) -> None:
    if _install_prebuilt(cache, out):
        return
    components = download_components(cache)
    _say(f"Preparing {out} (a few minutes)")
    with spinner("Building the CCD database"):
        prepare(components, out)


def main(argv: list[str] | None = None) -> int:
    """Download, prepare, verify or pack a local shared database."""
    from foldjet.data.ccd.database import CCDDatabase, default_path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("download", "prepare", "verify", "pack"))
    parser.add_argument("--components", type=Path, help="prepare: components.cif")
    parser.add_argument(
        "--out",
        type=Path,
        help="database to create (default: FOLDJET_CCD_DB or cache); pack: the archive",
    )
    parser.add_argument("--ccd-db", type=Path, help="verify, pack: the database")
    parser.add_argument(
        "--archive",
        type=Path,
        help="download: install this local copy of the prebuilt archive",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        help="download: where downloaded files are kept; default: next to the database",
    )
    args = parser.parse_args(argv)
    if args.action == "pack":
        if args.out is None:
            parser.error("pack requires --out")
        prebuilt.pack(args.ccd_db or default_path(), args.out)
        return 0
    out = (args.out or default_path()).expanduser()
    if args.action == "download":
        if out.exists():
            _say(f"{out} exists; verifying it")
        elif args.archive is not None:
            with spinner("Installing the CCD database"):
                prebuilt.install(args.archive, out)
        else:
            _download(out, args.cache or out.parent / "sources")
        with spinner("Checking the CCD database"):
            CCDDatabase(out).verify()
        _say(f"CCD database ready: {out}")
    elif args.action == "prepare":
        if args.components is None:
            parser.error("prepare requires --components (or use download)")
        prepare(args.components, out)
    else:
        CCDDatabase(args.ccd_db or default_path()).verify()
    return 0
