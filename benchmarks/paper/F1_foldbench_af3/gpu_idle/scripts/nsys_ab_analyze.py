"""A vs C (FP8, nsys of the FoldBench worker): GPU busy union (kernel + memcpy + memset + graph executions), idle-gap histogram,
largest gaps with what the CPU threads were doing, CUDA runtime API time per thread.   python nsys_ab_analyze.py A/prof.sqlite C/prof.sqlite"""
import sqlite3
import sys


def union(con):
    iv = []
    for tab in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET", "CUPTI_ACTIVITY_KIND_GRAPH_TRACE"):
        try:
            iv += con.execute(f"SELECT start, end FROM {tab}").fetchall()
        except sqlite3.OperationalError:
            pass
    iv.sort()
    out, (cs, ce) = [], iv[0]
    for s, e in iv[1:]:
        if s > ce:
            out.append((cs, ce)); cs, ce = s, e
        else:
            ce = max(ce, e)
    out.append((cs, ce))
    return out


for path in sys.argv[1:]:
    con = sqlite3.connect(path)
    u = union(con)
    t0, t1 = u[0][0], u[-1][1]
    busy = sum(e - s for s, e in u)
    gaps = [(u[i + 1][0] - u[i][1], u[i][1]) for i in range(len(u) - 1)]
    print(f"\n##### {path}\nGPU span {(t1 - t0) / 1e9:.1f} s busy {busy / 1e9:.1f} s ({100 * busy / (t1 - t0):.1f} %) idle {(t1 - t0 - busy) / 1e9:.2f} s")
    for lo, hi, name in [(0, 1e4, "<10us"), (1e4, 1e5, "10-100us"), (1e5, 1e6, "0.1-1ms"), (1e6, 1e7, "1-10ms"), (1e7, 1e8, "10-100ms"), (1e8, 1e9, "0.1-1s"), (1e9, 1e13, ">1s")]:
        g = [x for x, _ in gaps if lo <= x < hi]
        print(f"  gaps {name:>9}: n={len(g):7d} total {sum(g) / 1e9:8.3f} s")
    # per 10 s window busy %
    w = 10e9; nb = int((t1 - t0) // w) + 1; bb = [0.0] * nb
    for s, e in u:
        while s < e:
            k = int((s - t0) // w); edge = t0 + (k + 1) * w; m = min(e, edge); bb[k] += m - s; s = m
    print("  busy % per 10 s: " + " ".join(f"{100 * b / w:.0f}" for b in bb))
    api = con.execute("SELECT r.start, r.end, r.globalTid, s.value FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId = s.id").fetchall()
    per = {}
    for s, e, tid, name in api:
        d = per.setdefault(tid, {"n": 0, "t": 0, "sync": 0, "graph": 0, "kern": 0})
        d["n"] += 1; d["t"] += e - s
        if "ynchronize" in name: d["sync"] += e - s
        if "GraphLaunch" in name: d["graph"] += 1
        if "LaunchKernel" in name or "cuLaunch" in name: d["kern"] += 1
    print("  runtime API per thread (tid: calls, API s, sync s, graph launches, kernel launches)")
    for tid, d in sorted(per.items(), key=lambda x: -x[1]["n"])[:8]:
        print(f"    {tid & 0xFFFFFF:>8}: {d['n']:8d} {d['t'] / 1e9:7.2f} {d['sync'] / 1e9:7.2f} {d['graph']:6d} {d['kern']:8d}")
    print("  largest 12 gaps (start s from first GPU work, length ms, API calls of each thread inside the gap)")
    api.sort()
    import bisect
    starts = [a[0] for a in api]
    for g, s in sorted(gaps, reverse=True)[:12]:
        i, j = bisect.bisect_left(starts, s), bisect.bisect_left(starts, s + g)
        names = {}
        for a in api[i:j]:
            k = (a[2] & 0xFFFFFF, a[3].split("_v")[0]); names[k] = names.get(k, 0) + 1
        top = sorted(names.items(), key=lambda x: -x[1])[:3]
        print(f"    {(s - t0) / 1e9:8.2f} {g / 1e6:8.1f}  " + "; ".join(f"{t}:{n}x{c}" for (t, n), c in top))
