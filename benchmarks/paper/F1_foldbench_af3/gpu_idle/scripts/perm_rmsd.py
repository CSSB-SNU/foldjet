"""Sample k of run A vs sample k of run B for one homo-oligomer target: superposed all-atom RMSD with the chains in file order and with the best
chain permutation (chains of equal length only); also different samples of run A against each other.   python perm_rmsd.py TARGET DIR_A DIR_B"""
import itertools
import sys
from pathlib import Path

import numpy as np
from biotite.structure.io import pdbx


def load(f):
    s = pdbx.CIFFile.read(str(f)).block["atom_site"]
    xyz = np.stack([s[c].as_array(float) for c in ("Cartn_x", "Cartn_y", "Cartn_z")], 1)
    ch = s["label_asym_id"].as_array()
    names = list(dict.fromkeys(ch))
    return [xyz[ch == c] for c in names]


def kabsch(P, Q):
    P = P - P.mean(0)
    Q = Q - Q.mean(0)
    U, _, Vt = np.linalg.svd(P.T @ Q)
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt
    return float(np.sqrt(((P @ R - Q) ** 2).sum(1).mean()))


def both(a, b):
    fixed = kabsch(np.concatenate(a), np.concatenate(b))
    best = min(kabsch(np.concatenate(a), np.concatenate([b[i] for i in p]))
               for p in itertools.permutations(range(len(b))) if all(len(a[j]) == len(b[i]) for j, i in enumerate(p)))
    return fixed, best


t, A, B = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
fa = sorted((A / t).glob("*_pred.cif"))
rows = [both(load(f), load(B / t / f.name)) for f in fa]
fx = np.array([r[0] for r in rows]); bp = np.array([r[1] for r in rows])
print(f"{A.parent.name}/{A.name} vs {B.parent.name}/{B.name}: n={len(rows)}  file-order RMSD median {np.median(fx):.2f} (max {fx.max():.2f})  "
      f"best-permutation median {np.median(bp):.2f} (max {bp.max():.2f})  samples where permutation changed it: {int((bp < fx - 0.05).sum())}")
xs = [load(f) for f in fa[:10]]
w = [both(xs[i], xs[j]) for i in range(len(xs)) for j in range(i + 1, len(xs))]
print(f"   within {A.parent.name}/{A.name}, different samples: file-order median {np.median([q[0] for q in w]):.2f}  best-permutation median {np.median([q[1] for q in w]):.2f}")
