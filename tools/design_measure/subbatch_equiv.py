"""Two BoltzGen Infer output directories of the same command (same seed), one sampled
unsplit and one in sub-batches: how far apart are they?

usage: subbatch_equiv.py OUT_A OUT_B

Per stage directory (design samples, inverse-folded designs, refolds): all-atom
coordinates of design i in A against design i in B (raw rms / max
distance and after a rigid-body fit), against the spread between *different* designs of
A (what a changed trajectory would look like), the
inverse-folded sequences' identity, and the mean / sd of every numeric column of
``aggregate_metrics_analyze.csv`` in both.
"""

import csv
import shlex
import statistics as st
import sys
from pathlib import Path

import numpy as np


def coords(path):
    names, rows, loop = [], [], False
    for line in Path(path).read_text().splitlines():
        if line.startswith("_atom_site."):
            names.append(line.strip())
            loop = True
        elif (
            loop and names and line.strip() and not line.startswith(("_", "#", "loop_"))
        ):
            rows.append(shlex.split(line))
        elif loop and rows:
            break
    ix = [names.index(f"_atom_site.Cartn_{a}") for a in "xyz"]
    comp = names.index("_atom_site.label_comp_id")
    atom = names.index("_atom_site.label_atom_id")
    xyz = np.array([[float(r[i]) for i in ix] for r in rows], dtype=np.float64)
    seq = [r[comp] for r in rows if r[atom] == "CA"]
    return xyz, seq


def fit(a, b):
    a0, b0 = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(b0.T @ a0)
    d = np.sign(np.linalg.det(u @ vt))
    u[:, -1] *= d
    return b0 @ (u @ vt) + a.mean(0)


def rms(a, b):
    return float(np.sqrt(((a - b) ** 2).sum(1).mean())), float(
        np.sqrt(((a - b) ** 2).sum(1)).max()
    )


def stage(a_dir, b_dir, label):
    files = sorted(p.name for p in Path(a_dir).glob("*.cif") if "_native" not in p.name)
    raw, mx, fitted, cross, ident = [], [], [], [], []
    A = {f: coords(Path(a_dir) / f) for f in files}
    for f in files:
        if not (Path(b_dir) / f).exists():
            print(f"{label}: {f} missing in B")
            continue
        xa, sa = A[f]
        xb, sb = coords(Path(b_dir) / f)
        if xa.shape != xb.shape:
            print(f"{label}: {f} shapes {xa.shape} vs {xb.shape}")
            continue
        r, m = rms(xa, xb)
        raw.append(r)
        mx.append(m)
        fitted.append(rms(xa, fit(xa, xb))[0])
        ident.append(float(np.mean([p == q for p, q in zip(sa, sb)])))
    keys = list(A)
    for i, f in enumerate(
        keys
    ):  # other designs of A: what a different trajectory looks like
        g = keys[(i + 1) % len(keys)]
        if len(keys) > 1 and A[f][0].shape == A[g][0].shape:
            cross.append(rms(A[f][0], fit(A[f][0], A[g][0]))[0])

    def f3(v):
        return f"{st.median(v):.3f} (max {max(v):.3f})" if v else "n/a"

    print(
        f"{label}: n={len(raw)} raw-rms median {f3(raw)} A; "
        f"max-dist median {f3(mx)} A; fitted-rms {f3(fitted)} A; "
        f"different-design fitted-rms {f3(cross)} A; "
        f"residue-name identity median {f3(ident)}"
    )


def metrics(a_dir, b_dir):
    def table(d):
        with open(Path(d) / "aggregate_metrics_analyze.csv") as h:
            return list(csv.DictReader(h))

    ta, tb = table(a_dir), table(b_dir)
    print(f"metrics: rows {len(ta)} / {len(tb)}")
    for k in ta[0]:
        va, vb = [], []
        for t, v in ((ta, va), (tb, vb)):
            for row in t:
                try:
                    v.append(float(row[k]))
                except (ValueError, TypeError):
                    pass
        if (
            len(va) == len(ta)
            and len(vb) == len(tb)
            and len(va) > 1
            and (np.std(va) > 0 or np.std(vb) > 0)
        ):
            d = [x - y for x, y in zip(va, vb)] if len(va) == len(vb) else [0]
            print(
                f"  {k}: A mean {np.mean(va):.4g} sd {np.std(va):.3g} | B mean "
                f"{np.mean(vb):.4g} sd {np.std(vb):.3g} | per-design |A-B| median "
                f"{np.median(np.abs(d)):.3g}"
            )


a, b = Path(sys.argv[1]), Path(sys.argv[2])
stage(a / "intermediate_designs", b / "intermediate_designs", "design sample")
inv = "intermediate_designs_inverse_folded"
stage(a / inv, b / inv, "inverse-folded design")
stage(a / inv / "refold_cif", b / inv / "refold_cif", "refold of complex")
stage(
    a / inv / "refold_design_cif",
    b / inv / "refold_design_cif",
    "refold of design chain",
)
metrics(a / inv, b / inv)
