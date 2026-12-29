"""Make protein-length-L inputs for the Caliby table-1 fill: the first L residues (ATOM records only) of real PDB 5YH2.

L <= 428: chain A (first L residues). L > 428: chain A (428) + the first L-428 residues of chain B (two chains, as in the PDB entry).
Stdlib only. usage: t1fill_crops.py SRC.pdb OUT_DIR [L ...]   (default 256 384 512) -> OUT_DIR/5YH2_L<L>.pdb
"""

from __future__ import annotations

import sys
from pathlib import Path


def residues(lines: list[str], chain: str) -> list[list[str]]:
    out: list[list[str]] = []
    key = None
    for ln in lines:
        if not ln.startswith("ATOM") or ln[21] != chain:
            continue
        k = ln[22:27]
        if k != key:
            out.append([])
            key = k
        out[-1].append(ln)
    return [r for r in out if any(a[12:16] == " CA " for a in r)]


def main() -> int:
    src, outdir = Path(sys.argv[1]), Path(sys.argv[2])
    lengths = [int(x) for x in sys.argv[3:]] or [256, 384, 512]
    lines = src.read_text().splitlines()
    a, b = residues(lines, "A"), residues(lines, "B")
    outdir.mkdir(parents=True, exist_ok=True)
    for length in lengths:
        keep = a[:length] + ([] if length <= len(a) else b[: length - len(a)])
        body = [ln for r in keep for ln in r]
        (outdir / f"5YH2_L{length}.pdb").write_text("\n".join([*body, "END"]) + "\n")
        print(
            f"L={length}: chain A {min(length, len(a))} + chain B {max(0, length - len(a))} residues, {len(body)} atoms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
