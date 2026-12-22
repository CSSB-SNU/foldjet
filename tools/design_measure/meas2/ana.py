import os
import re
import statistics as st
import sys


def parse(path):
    runs = {}
    for ln in open(path):
        m = re.match(r"MEAS ([\w-]+?)(?:_r(\d+))? rc=(\d+) (.*)", ln)
        if not m:
            continue
        kv = {k: float(v) for k, v in re.findall(r"(\w+)=([-\d.]+)", m.group(4))}
        kv["rc"] = int(m.group(3))
        runs.setdefault(m.group(1), []).append(kv)
    return runs


def f(v):
    return f"{st.median(v):.2f} ({min(v):.2f}-{max(v):.2f})" if v else "n/a"


for p in sys.argv[1:]:
    print("##", os.path.basename(p))
    for arm, rs in parse(p).items():
        ok = [r for r in rs if r["rc"] == 0]
        warm = ok[2:] if len(ok) > 3 else ok[1:] if len(ok) > 1 else ok
        print(
            f" {arm}: runs={len(rs)} ok={len(ok)} kept={len(warm)} wall "
            f"{f([r['wall'] for r in warm])} | wsteady "
            f"{f([r['wsteady'] for r in warm if 'wsteady' in r])} win_s "
            f"{f([r['window_s'] for r in warm])} | whole "
            f"{f([r['wwhole'] for r in warm if 'wwhole' in r])} min1s "
            f"{f([r['min1s'] for r in warm if 'min1s' in r])}"
        )
