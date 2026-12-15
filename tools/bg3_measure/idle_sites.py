"""Where is the host while the GPU is idle?  usage: idle_sites.py RUN.jsonl RUN.samp RUN.smi LABEL [TOPN]
Stack samples (stamp.py sampler, 50 ms) joined to nvidia-smi samples (100 ms): per stage window, the main thread's
innermost frames counted over samples whose nearest smi sample reads util <= 5 %."""
import collections, datetime, json, sys

jl, samp, smi, label = sys.argv[1:5]
top = int(sys.argv[5]) if len(sys.argv) > 5 else 15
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
names = {0: "design", 1: "inverse_folding", 2: "folding", 3: "design_folding", 4: "analysis"}
if len(windows) == 5:
    windows = [(names[i], a, b) for i, (_, a, b) in enumerate(windows)]
util = []
for line in open(smi):
    p = line.strip().split(",")
    try:
        ts = datetime.datetime.strptime(p[0].strip(), "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=datetime.timezone.utc)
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
    cnt = collections.Counter(); n = tot = 0
    for line in open(samp):
        r = json.loads(line)
        if not (a <= r["t"] < b) or "M" not in r["th"]:
            continue
        i = min(bisect.bisect_left(ts_, r["t"]), len(util) - 1)
        tot += 1
        if util[i][1] <= 5:
            n += 1
            cnt[" < ".join(r["th"]["M"][:4])] += 1
    print(f"{name}: window {b-a:.1f}s, main samples {tot}, with GPU idle {n}")
    for k, v in cnt.most_common(top):
        print(f"  {v:5d}  {k}")
