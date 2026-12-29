"""python cmp_split.py A.pt B.pt ...: compare every arm of the later files with the
eager arm of the first (same seeds, same batch)."""

import sys

import torch

files = [torch.load(f) for f in sys.argv[1:]]
ref = files[0]


def cmp(tag, x, r):
    (l1, g1), (l0, r0) = x, r
    num = den = worst = mx = 0.0
    wn = ""
    for n, g in g1.items():
        q = r0.get(n)
        if q is None or q.abs().max() == 0:
            continue
        e = g - q
        rms = float(e.pow(2).sum().sqrt() / q.pow(2).sum().sqrt())
        mx = max(mx, float(e.abs().max() / q.abs().max()))
        num += float(e.pow(2).sum())
        den += float(q.pow(2).sum())
        if rms > worst:
            worst, wn = rms, n
    print(
        f"EQ {tag}: loss {sum(l1) / len(l1):.7f} ref {sum(l0) / len(l0):.7f} "
        f"|dloss|/ref {abs(sum(l1) - sum(l0)) / max(abs(sum(l0)), 1e-30):.2e} global "
        f"rel_rms {num**0.5 / max(den**0.5, 1e-30):.3e} worst per-param rel_rms "
        f"{worst:.3e} ({wn}) worst rel_max {mx:.3e} grads {len(g1)}/{len(r0)}",
        flush=True,
    )


for f in files:
    for (arm, r), v in sorted(f.items()):
        if arm == "eager" and f is ref:
            continue
        if ("eager", r) in ref:
            cmp(f"r={r} {arm} vs eager", v, ref["eager", r])
