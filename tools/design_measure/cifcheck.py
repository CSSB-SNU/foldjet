# ruff: noqa: T201, D103
"""Validate mmCIF outputs: parse, count atoms, no NaN/inf coordinates (stdlib only).

usage: cifcheck.py DIR   -> one line per file and a summary ``cif_ok=N bad=M``
"""

from __future__ import annotations

import math
import pathlib
import sys


def check(path: pathlib.Path) -> tuple[int, bool]:
    cols: list[str] = []
    natoms, ok, in_loop = 0, True, False
    for line in path.read_text().splitlines():
        if line.startswith("loop_"):
            cols, in_loop = [], True
        elif in_loop and line.startswith("_atom_site."):
            cols.append(line.strip())
        elif in_loop and cols and line.startswith(("ATOM", "HETATM")):
            f = line.split()
            try:
                xyz = [float(f[cols.index(f"_atom_site.Cartn_{a}")]) for a in "xyz"]
            except (ValueError, IndexError):
                ok = False
                continue
            natoms += 1
            ok &= all(math.isfinite(v) for v in xyz)
        elif line.startswith("#"):
            in_loop = False
    return natoms, ok and natoms > 0


if __name__ == "__main__":
    root = pathlib.Path(sys.argv[1])
    good = bad = 0
    for p in sorted(root.rglob("*.cif")):
        n, ok = check(p)
        good, bad = good + ok, bad + (not ok)
        print(f"{p.relative_to(root)} atoms={n} finite={ok}")
    print(f"cif_ok={good} bad={bad}")
