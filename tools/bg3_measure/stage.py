"""usage: stage.py REPORT.sqlite  -- per pipeline stage: wall, GPU busy, idle, gap groups.
Stages = NVTX ranges phase:predict_run (design, folding, design_folding in order), phase:mpnn_run,
phase:analyze_run, phase:filter_run; 'outside' = everything between them (start, hand-over, tail).
Busy = union of kernel/memcpy/memset/graph-trace intervals.  Idle gap classes inside a stage:
by size (>1ms, 100us-1ms, 10-100us, <10us) and, for the big ones, the neighbouring kernel names."""

import collections
import sqlite3
import sys

import numpy as np

con = sqlite3.connect(sys.argv[1])
S = dict(con.execute("select id,value from StringIds"))
rows = []
for t in ("KERNEL", "MEMCPY", "MEMSET"):
    nm = "shortName" if t == "KERNEL" else "copyKind" if t == "MEMCPY" else "value"
    rows += [
        (s, e, t, n)
        for s, e, n in con.execute(
            f"select start,end,{nm} from CUPTI_ACTIVITY_KIND_{t}"
        )
    ]
rows += [
    (s, e, "GRAPH", g)
    for s, e, g in con.execute(
        "select start,end,graphId from CUPTI_ACTIVITY_KIND_GRAPH_TRACE"
    )
]
rows.sort(key=lambda r: r[0])
st = np.array([r[0] for r in rows])
en = np.array([r[1] for r in rows])
cm = np.maximum.accumulate(en)
brk = np.nonzero(st[1:] > cm[:-1])[0]
gs = cm[brk]
ge = st[brk + 1]
gd = ge - gs
isl_s = np.concatenate([[st[0]], st[brk + 1]])
isl_e = np.concatenate([cm[brk], [cm[-1]]])
nv = con.execute(
    "select start,end,text,textId from NVTX_EVENTS where end is not null"
).fetchall()
ph = sorted(
    (s, e, (t or S.get(i, ""))[6:])
    for s, e, t, i in nv
    if (t or S.get(i, "")).startswith("phase:")
)
align = [
    (s, int(t.split(":")[1]))
    for s, e, t, i in nv
    if (t or S.get(i, "")).startswith("ALIGN:")
    for t in [(t or S.get(i, ""))]
]
W0 = align[0][0] - align[0][1] if align else st[0]
exits = [e for s, e, t, i in nv if (t or S.get(i, "")) == "EXIT"]
W1 = max(exits) if exits else int(en.max())


def busy_in(lo, hi):
    a = np.clip(isl_s, lo, hi)
    b = np.clip(isl_e, lo, hi)
    return float((b - a).clip(min=0).sum())


stages = []
npred = 0
names = ["design", "folding", "design_folding"]
for s, e, l in ph:
    if l == "predict_run":
        stages.append((names[npred] if npred < 3 else f"predict{npred}", s, e))
        npred += 1
    elif l in ("mpnn_run", "analyze_run", "filter_run"):
        stages.append((l[:-4], s, e))
stages.sort(key=lambda x: x[1])
print(
    f"whole command (start of python -> EXIT): {(W1 - W0) / 1e9:.2f}s   GPU busy {busy_in(W0, W1) / 1e9:.2f}s = {100 * busy_in(W0, W1) / (W1 - W0):.1f}%  idle {100 * (1 - busy_in(W0, W1) / (W1 - W0)):.1f}%"
)
print(
    f"{'stage':16s} {'wall_s':>8s} {'busy_s':>8s} {'busy%':>6s}  idle>1ms  100us-1ms  10-100us  <10us   (idle seconds)"
)
cursor = W0
covered = 0.0
out = []
for n, s, e in [*stages, ("(end)", W1, W1)]:
    if s > cursor:
        out.append(("between/outside", cursor, s))
    if n != "(end)":
        out.append((n, s, e))
    cursor = max(cursor, e)
for n, s, e in out:
    sel = np.nonzero((gs >= s) & (gs < e))[0]
    g = gd[sel]
    b = busy_in(s, e)
    c = lambda lo, hi: g[(g > lo) & (g <= hi)].sum() / 1e9
    print(
        f"{n:16s} {(e - s) / 1e9:8.2f} {b / 1e9:8.2f} {100 * b / max(e - s, 1):6.1f}  {c(1e6, 1e18):8.2f}  {c(1e5, 1e6):9.2f}  {c(1e4, 1e5):8.2f}  {c(0, 1e4):6.2f}"
    )
# top gaps per stage with neighbours
for n, s, e in out:
    if n == "between/outside":
        continue
    sel = [i for i in np.nonzero((gs >= s) & (gs < e))[0] if gd[i] > 100e3]
    cnt = collections.Counter()
    sm = collections.Counter()
    for i in sel:
        j = brk[i]

        def nm(r):
            return (S.get(r[3], str(r[3])) if r[2] == "KERNEL" else r[2])[:34]

        k = (nm(rows[j]), nm(rows[j + 1]))
        cnt[k] += 1
        sm[k] += gd[i]
    print(
        f"-- {n}: gaps >100us: {len(sel)} sum {sum(gd[i] for i in sel) / 1e9:.2f}s; top neighbours"
    )
    for k, v in sm.most_common(5):
        print(f"     {v / 1e6:9.1f} ms n={cnt[k]:5d}  {k[0]} -> {k[1]}")
