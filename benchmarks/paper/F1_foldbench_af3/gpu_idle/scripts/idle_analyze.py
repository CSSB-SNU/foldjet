"""GPU busy/idle from an nsys sqlite: union of kernel + memcpy/memset intervals; idle gaps between the first and last GPU activity.
    python idle_analyze.py trace.sqlite"""
import sqlite3
import sys

con = sqlite3.connect(sys.argv[1])
iv = []
for tab in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
    try:
        iv += con.execute(f"SELECT start, end FROM {tab}").fetchall()
    except sqlite3.OperationalError:
        pass
iv.sort()
busy, gaps, cur_s, cur_e = 0, [], iv[0][0], iv[0][1]
for s, e in iv[1:]:
    if s > cur_e:
        busy += cur_e - cur_s
        gaps.append(s - cur_e)
        cur_s, cur_e = s, e
    else:
        cur_e = max(cur_e, e)
busy += cur_e - cur_s
span = iv[-1][1] - iv[0][0]
print(f"span {span / 1e9:.1f} s  busy {busy / 1e9:.1f} s  ({100 * busy / span:.1f} %)  idle {(span - busy) / 1e9:.1f} s")
edges = [(0, 1e4, "<10us"), (1e4, 1e5, "10-100us"), (1e5, 1e6, "0.1-1ms"), (1e6, 1e7, "1-10ms"), (1e7, 1e8, "10-100ms"), (1e8, 1e9, "0.1-1s"), (1e9, 1e12, ">1s")]
for lo, hi, name in edges:
    g = [x for x in gaps if lo <= x < hi]
    print(f"  gaps {name:>9}: n={len(g):7d}  total {sum(g) / 1e9:8.2f} s")
