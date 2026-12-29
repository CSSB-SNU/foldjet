"""Whole-command and per-stage GPU idle from nvidia-smi samples (100 ms) and the stage stamps.
usage: report.py RUN.jsonl RUN.smi
idle = mean(100 - util) over the samples of a window.  'whole' = the command's wall (first to last smi sample);
'steady' = the same window with the first 15 % and last 5 % of the GPU-active span removed (active = util > 5 %);
per stage: the stage's own window, and its own steady window."""

import bisect
import datetime
import json
import sys

jl, smi = sys.argv[1:3]
ev = [json.loads(x) for x in open(jl)]
boot = ev[0]["a"] - ev[0]["t"]
util = []
for line in open(smi):
    p = line.strip().split(",")
    try:
        ts = datetime.datetime.strptime(p[0].strip(), "%Y/%m/%d %H:%M:%S.%f").replace(
            tzinfo=datetime.UTC
        )
        util.append((ts.timestamp(), float(p[1])))
    except ValueError:
        pass
off = round((util[0][0] - boot) / 1800) * 1800
util = [(t - off - boot, u) for t, u in util]
ts_ = [t for t, _ in util]


def idle(a, b):
    i, j = bisect.bisect_left(ts_, a), bisect.bisect_left(ts_, b)
    w = util[i:j]
    return (sum(100 - u for _, u in w) / len(w), len(w)) if w else (float("nan"), 0)


def steady(a, b):
    i, j = bisect.bisect_left(ts_, a), bisect.bisect_left(ts_, b)
    act = [t for t, u in util[i:j] if u > 5]
    if not act:
        return float("nan")
    s, e = act[0], act[-1]
    span = e - s
    return idle(s + 0.15 * span, e - 0.05 * span)[0]


wins, open_ = [], {}
for e in ev:
    if e["l"] in ("predict_run", "mpnn_run", "analyze_run"):
        if e["ev"] == "b":
            open_[e["l"]] = e["t"]
        else:
            wins.append((e["l"], open_.pop(e["l"]), e["t"]))
names = ["design", "inverse_folding", "folding", "design_folding", "analysis"]
if len(wins) == 5:
    wins = [(n, a, b) for n, (_, a, b) in zip(names, wins, strict=False)]
g0 = next(e["t"] for e in ev if e["l"] == "generate")
g1 = [e["t"] for e in ev if e["l"] == "generate" and e["ev"] == "e"][-1]
print(f"{'stage':16s} {'wall_s':>8s} {'idle_whole_%':>13s} {'idle_steady_%':>14s}")
w, _ = idle(g0, g1)
print(f"{'command':16s} {g1 - g0:8.1f} {w:13.1f} {steady(g0, g1):14.1f}")
for n, a, b in wins:
    print(f"{n:16s} {b - a:8.1f} {idle(a, b)[0]:13.1f} {steady(a, b):14.1f}")
