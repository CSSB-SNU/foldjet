"""Pin every converted checkpoint the code was validated with.

``checkpoints.lock`` (beside this file, tracked in git) lists each converted
blob's SHA-256, size and path under ``model_checkpoints/``. The code and the
blobs move together: when a converter changes a blob's layout -- Chai-1's
relative encoding grew nine columns on 2026-09-25 -- a machine that still
holds the old blob must fail at load with a message that says so, not deep in
a strict load with a shape error, or silently if the shapes happen to agree.

Original releases retain their size gate. Separately qualified releases in
``conversions.lock`` additionally require a full hash at load. ``foldjet
checkpoints verify`` checks the full hash of either explicitly approved release.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

LOCK = Path(__file__).with_name("checkpoints.lock")
CONVERSIONS_LOCK = Path(__file__).with_name("conversions.lock")


@dataclass(frozen=True)
class Pin:
    """One locked blob."""

    sha256: str
    size: int
    path: str  # relative to model_checkpoints/


def _read_pins(path: Path) -> dict[str, Pin]:
    out = {}
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        sha, size, relative = line.split()
        out[Path(relative).name] = Pin(sha, int(size), relative)
    return out


def pins() -> dict[str, Pin]:
    """Every original, validated checkpoint; retained for existing installations."""
    return _read_pins(LOCK)


def conversion_pins() -> dict[str, Pin]:
    """Separately qualified CPU conversion releases, never inferred from a file."""
    return _read_pins(CONVERSIONS_LOCK) if CONVERSIONS_LOCK.is_file() else {}


def accepted_pins(filename: str) -> tuple[Pin, ...]:
    """Explicitly qualified versions of one logical checkpoint path."""
    original = pins().get(filename)
    converted = conversion_pins().get(filename)
    if original is None:
        return ()
    if converted is not None and converted.path == original.path:
        return (original, converted)
    return (original,)


class CheckpointMismatchError(RuntimeError):
    """A blob that is not the one this code was validated with."""


def check_size(path: Path) -> None:
    """Refuse a locked blob whose size is not the locked one."""
    path = path.resolve()  # a release alias is a symlink to its blob
    pin = pins().get(path.name)
    if pin is None or not path.is_file():
        return
    stat = path.stat()
    size = stat.st_size
    if size == pin.size:
        return
    for qualified in accepted_pins(path.name)[1:]:
        if size == qualified.size and sha256(path) == qualified.sha256:
            return
    if size != pin.size:
        message = (
            f"{path} is {size} bytes; this code was validated with the "
            f"{pin.size}-byte blob (sha256 {pin.sha256[:16]}...). The blob is "
            "from another version of the converter: regenerate it with "
            "foldjet weights download or copy the matching one."
        )
        raise CheckpointMismatchError(message)


def sha256(path: Path, chunk: int = 1 << 24) -> str:
    """Stream a file's SHA-256."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def _native_problem(path: Path, *, quick: bool) -> str | None:
    """Check a miniworld-format file against the SHA-256 recorded when it was written.

    ``""`` if it matches (or predates the record), a problem word if not, ``None`` if
    there is no such file.
    """
    if not path.is_file():
        return None
    record = path.with_name(path.name + ".sha256")
    if not record.is_file():
        return ""
    digest, size = record.read_text().split()
    if path.stat().st_size != int(size):
        return "size"
    if not quick and sha256(path) != digest:
        return "sha256"
    return ""


def verify(root: Path, *, quick: bool = False) -> list[str]:
    """Problems with the weights under ``root``: missing, resized or rehashed.

    A model whose blob was converted and deleted is checked through its
    miniworld-format file.
    """
    from foldjet.models.checkpoints import (  # noqa: PLC0415 - keep lock importable alone
        DEFAULT_FILES,
        NATIVE_FILES,
    )

    natives = {DEFAULT_FILES[model]: name for model, name in NATIVE_FILES.items()}
    problems = []
    for pin in pins().values():
        path = root / pin.path
        if not path.is_file():
            native = path.parent / natives.get(path.name, path.name)
            state = _native_problem(native, quick=quick) if native != path else None
            if state is None:
                problems.append(f"missing  {pin.path}")
            elif state:
                problems.append(f"{state:<8} {native.relative_to(root)}")
        else:
            matching = [
                version
                for version in accepted_pins(path.name)
                if path.stat().st_size == version.size
            ]
            if not matching:
                problems.append(f"size     {pin.path}")
            elif not quick and sha256(path) not in {v.sha256 for v in matching}:
                problems.append(f"sha256   {pin.path}")
    return problems


def main(argv: list[str]) -> int:
    """``foldjet checkpoints verify [--quick] [--root DIR]``."""
    import argparse  # noqa: PLC0415

    from foldjet.models.checkpoints import DEFAULT_DIR  # noqa: PLC0415

    parser = argparse.ArgumentParser(prog="foldjet checkpoints")
    parser.add_argument("action", choices=["verify"])
    parser.add_argument("--quick", action="store_true", help="sizes only")
    parser.add_argument("--root", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args(argv)
    from foldjet.models.checkpoints.download import (  # noqa: PLC0415 - imports this module
        manual_models,
        model_pin,
    )

    # A model the user registers themselves is allowed to be absent.
    optional = {f"missing  {model_pin(m).path}": m for m in manual_models()}
    found = verify(args.root, quick=args.quick)
    unregistered = [optional[p] for p in found if p in optional]
    problems = [p for p in found if p not in optional]
    for problem in problems:
        print(problem)  # noqa: T201 - CLI output contract
    for model in unregistered:
        print(f"not registered  {model}  (foldjet weights register {model})")  # noqa: T201
    if not problems:
        count = len(pins()) - len(unregistered)
        print(f"{count} checkpoints match checkpoints.lock")  # noqa: T201
    return 1 if problems else 0
