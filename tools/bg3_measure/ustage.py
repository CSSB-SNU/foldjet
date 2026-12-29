"""usage: ustage.py STAMPS.jsonl SMI.csv -- per stage mean nvidia-smi util (100 ms samples) between stamp boundaries."""

import datetime as dt
import json
import sys

ev = [json.loads(l) for l in open(sys.argv[1])]
smi = []
for l in open(sys.argv[2]):
    if "," not in l:
        continue
    a, b = l.split(",")
    t = dt.datetime.strptime(a.strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
    smi.append((t, int(b)))
boot = ev[0]["a"] - ev[0]["t"]
main_pid = ev[0]["pid"]


def ab(e):
    return e["a"]


marks = []
npred = 0
names = ["design", "folding", "design_folding"]
for e in ev:
    if e["pid"] != main_pid:
        continue
    if e["l"] in ("predict_run", "mpnn_run", "analyze_run") and e["ev"] in "be":
        if e["l"] == "predict_run" and e["ev"] == "b":
            nm = names[npred]
            npred += 1
        elif e["l"] == "predict_run":
            nm = names[npred - 1]
        else:
            nm = e["l"][:-4]
        marks.append((nm, e["ev"], ab(e)))
end = (
    [e for e in ev if e["l"] == "main_returned"][-1]["a"]
    if any(e["l"] == "main_returned" for e in ev)
    else smi[-1][0]
)


def util(a, b):
    v = [u for t, u in smi if a <= t < b]
    return (sum(v) / len(v) if v else float("nan")), len(v)


t0 = boot
print(f"{'stage':16s} {'wall_s':>8s} {'util%':>6s} {'idle%':>6s} {'idle_s':>7s}")
cur = t0
for nm, e, t in marks:
    if e == "b":
        u, n = util(cur, t)
        print(
            f"{'(between)':16s} {t - cur:8.2f} {u:6.1f} {100 - u:6.1f} {(100 - u) / 100 * (t - cur):7.2f}"
        )
        start = t
    else:
        u, n = util(start, t)
        print(
            f"{nm:16s} {t - start:8.2f} {u:6.1f} {100 - u:6.1f} {(100 - u) / 100 * (t - start):7.2f}"
        )
        cur = t
u, n = util(cur, end)
print(
    f"{'(tail)':16s} {end - cur:8.2f} {u:6.1f} {100 - u:6.1f} {(100 - u) / 100 * (end - cur):7.2f}"
)
u, n = util(t0, end)
print(
    f"{'WHOLE':16s} {end - t0:8.2f} {u:6.1f} {100 - u:6.1f} {(100 - u) / 100 * (end - t0):7.2f}"
)
