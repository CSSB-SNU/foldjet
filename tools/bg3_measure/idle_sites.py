"""Where is the host while the GPU is idle?  usage: idle_sites.py RUN.jsonl RUN.samp RUN.smi LABEL [TOPN]
Stack samples (stamp.py sampler, 50 ms) joined to nvidia-smi samples (100 ms): per stage window, the main thread's
innermost frames counted over samples whose nearest smi sample reads util <= 5 %."""

import collections
import datetime
import json
import os
import re
import sys

GROUP = re.compile(os.environ["GROUP"]) if os.environ.get("GROUP") else None

jl, samp, smi, label = sys.argv[1:5]
top = int(sys.argv[5]) if len(sys.argv) > 5 else 15
depth = int(sys.argv[6]) if len(sys.argv) > 6 else 4
ev = [json.loads(x) for x in open(jl)]
boot = next(e["a"] - e["t"] for e in ev if e["ev"] != "e" or True)
windows = []
open_ = {}
for e in ev:
    if e["l"] in ("predict_run", "mpnn_run", "analyze_run"):
        if e["ev"] == "b":
            open_[e["l"]] = e["t"]
        else:
            windows.append((e["l"], open_.pop(e["l"]), e["t"]))
names = {
    0: "design",
    1: "inverse_folding",
    2: "folding",
    3: "design_folding",
    4: "analysis",
}
if len(windows) == 5:
    windows = [(names[i], a, b) for i, (_, a, b) in enumerate(windows)]
util = []
for line in open(smi):
    p = line.strip().split(",")
    try:
        ts = datetime.datetime.strptime(p[0].strip(), "%Y/%m/%d %H:%M:%S.%f").replace(
            tzinfo=datetime.UTC
        )
    except ValueError:
        continue
    util.append((ts.timestamp(), float(p[1])))
# smi timestamps are local time; shift by the offset that puts the first sample at the run start
import bisect

off = round((util[0][0] - boot) / 1800) * 1800  # whole half hours
util = [(t - off - boot, u) for t, u in util]
ts_ = [t for t, _ in util]
for name, a, b in windows:
    if name != label:
        continue
    inwin = [u for t, u in util if a <= t < b]
    print(
        f"{name}: smi samples in window {len(inwin)}, mean idle (100 - util) {sum(100 - u for u in inwin) / max(1, len(inwin)):.1f} %"
    )
    cnt = collections.Counter()
    n = tot = 0
    for line in open(samp):
        r = json.loads(line)
        if not (a <= r["t"] < b) or "M" not in r["th"]:
            continue
        i = min(bisect.bisect_left(ts_, r["t"]), len(util) - 1)
        tot += 1
        w = (100 - util[i][1]) / 100
        if w > 0:
            n += w
            stack = r["th"]["M"]
            if GROUP:
                hit = [m.group(0) for fr in stack for m in [GROUP.search(fr)] if m]
                cnt[hit[0] if hit else "other"] += w  # the innermost frame that matches
            else:
                cnt[" < ".join(stack[:depth])] += w
    print(f"{name}: window {b - a:.1f}s, main samples {tot}, with GPU idle {n}")
    for k, v in cnt.most_common(top):
        print(f"  {v * 0.05:6.1f}s  {k}")
