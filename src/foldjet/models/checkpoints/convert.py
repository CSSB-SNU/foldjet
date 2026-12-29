"""Convert a released AF3-family checkpoint into the AF3 parameter blob.

Offline provenance step, not part of inference. Every model is converted by
FoldJet's own key maps (``foldjet.models.checkpoints.converters``, following
af3-any-model's converters; ``licenses/THIRD_PARTY_NOTICES.md``), writing
through FoldJet's record codec; release dimensions and sampler settings are
checked against FoldJet's specs. Nothing is fetched besides the release.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import os
import platform
from pathlib import Path

from foldjet.models.checkpoints.converters import REGISTRY

#: Every model a release converts to (``sources.json`` ``converter`` names).
MODELS = tuple(REGISTRY)


def _conversion_profile() -> None:
    """Select the supported CPU conversion profile before importing NumPy.

    FP32 affine folding uses BLAS: backend versions, ISA dispatch and thread
    partitioning can alter its rounding. The inference process never calls this.
    """
    expected = {"numpy": "2.5.3", "zstandard": "0.25.0"}
    for package, version in expected.items():
        actual = importlib.metadata.version(package)
        if actual != version:
            message = (
                f"CPU conversion profile requires {package}=={version}, got {actual}. "
                f"Install: pip install '{package}=={version}'"
            )
            raise RuntimeError(message)
    if platform.machine().lower() not in {"x86_64", "amd64"}:
        message = "The qualified CPU conversion profile requires x86-64 with AVX2."
        raise RuntimeError(message)
    os.environ["OPENBLAS_CORETYPE"] = "Haswell"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"


def main(argv: list[str] | None = None) -> int:
    """Convert one release in this dedicated interpreter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument(
        "--native",
        type=Path,
        help="write the miniworld-format file the loader reads here, and no "
        "<model>.bin.zst (sidecar files still go to --out)",
    )
    parser.add_argument(
        "--registered", help="the registered model name (required with --native)"
    )
    args = parser.parse_args(argv)
    _conversion_profile()
    from foldjet.models.checkpoints.converters import (  # noqa: PLC0415 - after the profile
        convert,
    )

    if args.native is not None:
        _to_native(args)
        return 0
    result = convert(args.model, args.checkpoint, args.out)
    print(f"{args.model}: {result}")  # noqa: T201 - CLI output contract
    return 0


def _to_native(args: argparse.Namespace) -> None:
    """Release -> miniworld-format file, with the blob held in memory only.

    The blob's bytes are hashed as they would have been written and must be the
    pinned conversion, as when the blob was a file.
    """
    from foldjet.models import entry  # noqa: PLC0415 - after the profile
    from foldjet.models.checkpoints import DEFAULT_FILES  # noqa: PLC0415
    from foldjet.models.checkpoints.converters import convert  # noqa: PLC0415
    from foldjet.models.checkpoints.converters.records import (  # noqa: PLC0415
        capture_blob,
    )
    from foldjet.models.checkpoints.lock import (  # noqa: PLC0415
        CheckpointMismatchError,
        accepted_pins,
    )
    from foldjet.models.checkpoints.miniworld import (  # noqa: PLC0415
        convert_haiku,
    )

    name = DEFAULT_FILES[args.registered]
    with capture_blob() as blob:
        convert(args.model, args.checkpoint, args.out)
    pin = accepted_pins(name)[-1]
    if (blob.sha256, blob.size) != (pin.sha256, pin.size):
        message = (
            f"Checksum mismatch: the conversion of {args.checkpoint} gives "
            f"{blob.sha256} ({blob.size} bytes); expected SHA-256 {pin.sha256}"
        )
        raise CheckpointMismatchError(message)
    print(f"{args.registered}: conversion matches {name} ({pin.sha256})")  # noqa: T201
    report = convert_haiku(
        blob.params,
        entry(args.registered).family or "alphafold3",
        args.native,
        source=name,
    )
    print(f"{args.registered}: {report}")  # noqa: T201 - CLI output contract


if __name__ == "__main__":
    raise SystemExit(main())
