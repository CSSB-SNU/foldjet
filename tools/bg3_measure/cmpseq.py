"""usage: cmpseq.py DIR ... -- per-design sequence (CA label_comp_id) of intermediate_designs_inverse_folded/*.cif; identity between runs, composition."""

import collections
import glob
import itertools
import os
import sys

import gemmi


def load(d):
    out = {}
    for p in sorted(glob.glob(d + "/intermediate_designs_inverse_folded/*.cif")):
        st = gemmi.read_structure(p)
        out[os.path.basename(p)] = [
            r.name for ch in st[0] for r in ch if r.name != "HOH"
        ]
    return out


runs = [(d, load(d)) for d in sys.argv[1:]]
for d, r in runs:
    print(os.path.basename(d.rstrip("/")), len(r), "designs")
for (da, a), (db, b) in itertools.combinations(runs, 2):
    ks = sorted(set(a) & set(b))
    idn = []
    for k in ks:
        x, y = a[k], b[k]
        idn.append(
            sum(p == q for p, q in zip(x, y, strict=False)) / max(len(x), 1)
            if len(x) == len(y)
            else float("nan")
        )
    print(
        "%s vs %s: n=%d identical=%d mean-identity=%.4f min=%.3f"
        % (
            os.path.basename(da),
            os.path.basename(db),
            len(idn),
            sum(i == 1 for i in idn),
            sum(idn) / max(len(idn), 1),
            min(idn) if idn else -1,
        )
    )
for d, r in runs:
    c = collections.Counter(n for v in r.values() for n in v)
    t = sum(c.values())
    print(os.path.basename(d), " ".join(f"{k}:{c[k] / t:.3f}" for k in sorted(c)))
