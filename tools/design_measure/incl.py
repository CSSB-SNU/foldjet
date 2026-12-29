"""incl.py SAMPLES.jsonl STAMPED.log : main-thread inclusive seconds per function, per
pipeline step (sampler_run.py output)."""

import collections
import json
import sys

samp, log = sys.argv[1], sys.argv[2]
marks = []
for l in open(log, errors="replace"):
    h, _, x = l.partition(" ")
    if "Pipeline step" in x:
        marks.append((float(h), x.split(":")[-1].strip()))
    elif "completed successfully" in x:
        marks.append((float(h), "END"))
# step windows
wins = []
for i, (t, n) in enumerate(marks):
    if n != "END":
        e = next(tt for tt, nn in marks[i + 1 :] if nn == "END")
        wins.append((n, t, e))
rows = [json.loads(l) for l in open(samp)]
dt = (rows[-1]["t"] - rows[0]["t"]) / (len(rows) - 1)
for n, a, b in wins:
    c = collections.Counter()
    tot = 0
    for r in rows:
        if a <= r["t"] < b:
            tot += 1
            seen = set()
            for f in r["s"].get("MainThread", []):
                p, ln, fn = f.rsplit(":", 2)
                k = p.split("/")[-1] + ":" + fn
                if k not in seen:
                    seen.add(k)
                    c[k] += 1
    print(f"== {n}  {tot * dt:.1f}s")
    for k, v in c.most_common(70):
        if v * dt >= 0.25 and not k.startswith(
            ("<frozen", "module.py", "_call_impl", "contextlib", "threading.py:run")
        ):
            print(f"  {v * dt:5.2f}  {k}")
