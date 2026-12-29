"""px_cif_diff.py DIR_A DIR_B: largest / rms coordinate difference (Angstrom) between the *_sample_*.cif files of two PXDesign outputs."""

import math
import pathlib
import sys


def coords(path: pathlib.Path) -> list[tuple[float, float, float]]:
    out = []
    for line in path.read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")):
            t = line.split()
            out.append((float(t[15]), float(t[16]), float(t[17])))
    return out


a, b = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
rows = []
for fa in sorted(a.rglob("*_sample_*.cif")):
    ca, cb = coords(fa), coords(b / fa.relative_to(a))
    d = [math.dist(p, q) for p, q in zip(ca, cb, strict=True)]
    rows.append((max(d), math.sqrt(sum(x * x for x in d) / len(d))))
print(
    "CIFDIFF samples=%d rms per sample: %s ; max per sample: %s"
    % (
        len(rows),
        " ".join("%.3f" % r for _, r in rows),
        " ".join("%.2f" % m for m, _ in rows),
    )
)
