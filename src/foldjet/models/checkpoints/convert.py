"""Convert a released AF3-family checkpoint into the AF3 parameter blob.

Offline provenance step, not part of inference. A model listed in
``foldjet.models.checkpoints.converters.REGISTRY`` is converted by FoldJet's own
key maps. The models not ported yet still use the Apache-2.0 converters of
sokrypton/alphafold3 (branch af3-any-model), passed with --reference: imported,
never copied, writing through FoldJet's own record codec. Release dimensions
and sampler settings are checked against FoldJet's specs without importing
JAX, Haiku or the reference graph.
"""

# ruff: noqa: PLC0415 - converter setup keeps optional imports lazy

from __future__ import annotations

import argparse
import importlib
import importlib.machinery
import importlib.metadata
import os
import platform
import sys
import types
from pathlib import Path

MODELS = (
    "intellifold2",
    "openfold3",
    "openbind0",
    "boltz2",
    "rosettafold3",
    "chai1",
    "protenix1",
    "protenix2",
    "opendde",
    "esmfold2",
    "esmfold2_fast",
)


def _seed_reference_params(reference: Path) -> None:
    """Expose only the local record codec to the external parameter key maps."""
    from foldjet.models.checkpoints.legacy import haiku

    source = reference / "src" / "alphafold3"
    for name, path in {
        "alphafold3": [str(source)],
        "alphafold3.model": [str(source / "model")],
        "alphafold3.model.params": [],
    }.items():
        module = types.ModuleType(name)
        module.__spec__ = importlib.machinery.ModuleSpec(name, None)
        module.__path__ = path  # type: ignore[attr-defined]
        sys.modules[name] = module
    params = sys.modules["alphafold3.model.params"]
    params.encode_record = haiku.encode_record  # type: ignore[attr-defined]
    params.read_records = haiku.read_records  # type: ignore[attr-defined]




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


def _convert_with_reference(
    model: str, checkpoint: Path, reference: Path, output: Path
) -> Path:
    """Run a model not yet ported to ``converters`` through the external key maps."""
    # Full precision everywhere; the runtime's precision policy decides the rest.
    os.environ["IF2_FP32_BLOB"] = "1"
    _seed_reference_params(reference)
    sys.path.insert(0, str(reference))
    converters = importlib.import_module("converters")
    return converters.CONVERTERS[model](checkpoint, output)


def main(argv: list[str] | None = None) -> int:
    """Convert one release in this dedicated interpreter."""
    from foldjet.models.checkpoints.converters import REGISTRY

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--reference",
        type=Path,
        help="external key-map checkout; only models without an in-repo converter",
    )
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    args = parser.parse_args(argv)
    _conversion_profile()
    if args.model in REGISTRY:
        from foldjet.models.checkpoints.converters import convert

        result = convert(args.model, args.checkpoint, args.out)
    elif args.reference is None:
        parser.error(f"--reference is required for {args.model}")
    else:
        result = _convert_with_reference(
            args.model, args.checkpoint, args.reference, args.out
        )
    print(f"{args.model}: {result}")  # noqa: T201 - CLI output contract
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
