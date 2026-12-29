"""gaps.py SMI.csv SAMPLES.jsonl STAMPED.log : main-thread stack (innermost 3 frames)
per stretch where the GPU is below 50 %."""

import datetime as dt
import json
import sys

smi = {}
for line in open(sys.argv[1]):
    p = [x.strip() for x in line.split(",")]
    try:
        smi[dt.datetime.strptime(p[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()] = float(
            p[1]
        )
    except ValueError:
        pass
keys = sorted(smi)
import bisect


def util(t, w=0.5):
    i, j = bisect.bisect_left(keys, t - w / 2), bisect.bisect_right(keys, t + w / 2)
    v = [smi[k] for k in keys[i:j]]
    return sum(v) / len(v) if v else -1


marks = []
for line in open(sys.argv[3], errors="replace"):
    h, _, x = line.partition(" ")
    if "Pipeline step" in x or "completed successfully" in x:
        marks.append((float(h), x.strip()[:60])) if h.replace(
            ".", ""
        ).isdigit() else None
t0 = marks[0][0]
prev, run = None, None
for line in open(sys.argv[2]):
    r = json.loads(line)
    t = r["t"]
    if t < t0 - 8:
        continue
    u = util(t)
    main = r["s"].get("MainThread", [])
    tag = " < ".join(
        f.split(":", 1)[0].split("/")[-1] + ":" + f.split(":", 2)[2]
        for f in reversed(main[-4:])
    )
    key = (u < 50, tag)
    if u >= 50:
        key = (False, "")
    if key != prev:
        if run and run[0][0]:
            print(f"{run[1] - t0:7.2f}-{run[2] - t0:7.2f} u={run[3]:3.0f} {run[0][1]}")
        run = [key, t, t, u]
        prev = key
    elif run:
        run[2] = t
for m in marks:
    print(f"{m[0] - t0:7.2f} MARK {m[1]}")
