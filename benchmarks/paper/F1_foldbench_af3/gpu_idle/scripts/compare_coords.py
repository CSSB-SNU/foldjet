"""Coordinates of two runs' sample CIFs: per target max / rms |dx| (A), same atom order assumed (same model, same inputs).
    python compare.py RUN_A/pred RUN_B/pred"""
import sys
from pathlib import Path

import numpy as np
from biotite.structure.io import pdbx

a, b = Path(sys.argv[1]), Path(sys.argv[2])
allmax = 0.0
for d in sorted(p for p in a.iterdir() if p.is_dir() and (p / "done").exists()):
    diffs = []
    for f in sorted(d.glob("*_pred.cif")):
        g = b / d.name / f.name
        x = pdbx.CIFFile.read(str(f)).block["atom_site"]
        y = pdbx.CIFFile.read(str(g)).block["atom_site"]
        ca = np.stack([x[c].as_array(float) for c in ("Cartn_x", "Cartn_y", "Cartn_z")], 1)
        cb = np.stack([y[c].as_array(float) for c in ("Cartn_x", "Cartn_y", "Cartn_z")], 1)
        diffs.append(np.linalg.norm(ca - cb, axis=1))
    dd = np.concatenate(diffs)
    allmax = max(allmax, dd.max())
    print(f"{d.name}: samples {len(diffs)}  max {dd.max():.3f} A  rms {np.sqrt((dd ** 2).mean()):.3f} A  identical files {sum((f.read_bytes() == (b / d.name / f.name).read_bytes()) for f in d.glob('*_pred.cif'))}")
print(f"ALL max {allmax:.3f} A")
