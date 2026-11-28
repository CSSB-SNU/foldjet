"""Per NVTX range: wall, GPU busy (union of kernels + memcpy/memset), idle, and the largest gaps (with the CUDA API call running on the CPU
right before each gap ends).   python analyze.py trace.sqlite"""
import sqlite3
import sys

con = sqlite3.connect(sys.argv[1])
iv = []
for tab in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET", "CUPTI_ACTIVITY_KIND_GRAPH_TRACE"):
    try:
        iv += con.execute(f"SELECT start, end FROM {tab}").fetchall()
    except sqlite3.OperationalError:
        pass
iv.sort()
merged = []
for s, e in iv:
    if merged and s <= merged[-1][1]:
        merged[-1][1] = max(merged[-1][1], e)
    else:
        merged.append([s, e])
strings = dict(con.execute("SELECT id, value FROM StringIds").fetchall())
rngs = con.execute("SELECT start, end, text, textId FROM NVTX_EVENTS WHERE end IS NOT NULL ORDER BY start").fetchall()
api = con.execute("SELECT start, end, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME ORDER BY start").fetchall()


def busy_in(a, b):
    tot, gaps, prev = 0, [], a
    for s, e in merged:
        if e <= a or s >= b:
            continue
        s, e = max(s, a), min(e, b)
        if s > prev:
            gaps.append((s - prev, prev, s))
        tot += e - s
        prev = max(prev, e)
    if b > prev:
        gaps.append((b - prev, prev, b))
    return tot, gaps


for s, e, text, tid in rngs:
    name = text or strings.get(tid, "?")
    busy, gaps = busy_in(s, e)
    w = e - s
    first = next((ms for ms, me in merged if me > s and ms < e), e)
    lead = max(0, first - s)  # CPU-only time before the first GPU work of the range (featurisation in run_trunk)
    gw = e - max(s, first)
    print(f"{name:18s} lead (CPU before first GPU op) {lead / 1e6:8.1f} ms | from first GPU op: wall {gw / 1e6:8.1f} ms busy {busy / 1e6:8.1f} ms ({100 * busy / max(gw, 1):5.1f} %)")
    big = sorted(gaps, reverse=True)[:6]
    print(f"{name:18s} wall {w / 1e6:9.1f} ms  busy {busy / 1e6:9.1f} ms ({100 * busy / w:5.1f} %)  idle {(w - busy) / 1e6:8.1f} ms  gaps>1ms: "
          f"{sum(1 for g in gaps if g[0] > 1e6)} totalling {sum(g[0] for g in gaps if g[0] > 1e6) / 1e6:.1f} ms")
    if name in ("sample_diffusion", "run_trunk"):
        for g, a, b in big:
            calls = [strings.get(n, "?") for cs, ce, n in api if cs <= b and ce >= a][:4]
            print(f"      gap {g / 1e6:7.1f} ms at +{(a - s) / 1e6:8.1f} ms  CPU API during gap: {calls}")
