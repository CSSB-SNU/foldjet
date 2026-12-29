"""slice.py ae.sqlite [OFFSET_S [LENGTH_MS]]: the GPU events (graph launches, kernels,
copies) of a slice of an ``nsys`` run.

OFFSET_S counts from the start of the steady window (window.py); prints start offset
(ms), duration (us), idle before it (us), kind and name.
Graph trace rows (``--cuda-graph-trace=graph``) are one line per graph launch.
"""

import sqlite3
import sys

db = sqlite3.connect(sys.argv[1])
ids = dict(db.execute("select id, value from StringIds"))
off = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
length = float(sys.argv[3]) if len(sys.argv) > 3 else 60.0
ev = []
for table, cols, kind in (
    ("CUPTI_ACTIVITY_KIND_KERNEL", "start, end, shortName", "K"),
    ("CUPTI_ACTIVITY_KIND_MEMCPY", "start, end, copyKind", "C"),
    ("CUPTI_ACTIVITY_KIND_MEMSET", "start, end, 0", "S"),
    ("CUPTI_ACTIVITY_KIND_GRAPH_TRACE", "start, end, graphId", "G"),
):
    if not db.execute("select 1 from sqlite_master where name=?", (table,)).fetchone():
        continue
    for s, e, n in db.execute(f"select {cols} from {table}"):
        ev.append((s, e, kind, ids.get(n, str(n)) if kind == "K" else str(n)))
ev.sort()
import window as W

merged = W.merged_intervals(sys.argv[1])
series, base = W.nsys_series(merged)
win = W.window(series)
t0 = base + int(
    win[0] * W.BIN * 1e9
)  # offsets count from the start of the steady window
minidle = (
    float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
)  # us: only events after an idle gap this long, with the two events before
end = None
prev: list[str] = []
for s, e, kind, name in ev:
    if off * 1e9 <= s - t0 <= off * 1e9 + length * 1e6:
        idle = 0 if end is None else max(0, s - end)
        line = (
            f"{(s - t0) / 1e6:9.3f} ms  dur={(e - s) / 1e3:9.1f} us  "
            f"idle_before={idle / 1e3:8.1f} us  {kind} {name[:70]}"
        )
        if minidle == 0:
            print(line)
        elif idle / 1e3 >= minidle:
            print(*prev[-2:], line, "", sep="\n")
        prev = [*prev[-1:], line]
    end = e if end is None else max(end, e)
