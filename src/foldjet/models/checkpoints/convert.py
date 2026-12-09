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
                "Install: pip install -e '.[weights]' (in the FoldJet checkout)"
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
    args = parser.parse_args(argv)
    _conversion_profile()
    from foldjet.models.checkpoints.converters import (  # noqa: PLC0415 - after the profile
        convert,
    )

    result = convert(args.model, args.checkpoint, args.out)
    print(f"{args.model}: {result}")  # noqa: T201 - CLI output contract
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
