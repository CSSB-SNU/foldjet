"""Main-thread stack summary inside one window. usage: stacks.py SAMP FROM_S TO_S [DEPTH] [TOPN]  (t = seconds since boot)"""

import collections
import json
import sys

samp, a, b = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
depth = int(sys.argv[4]) if len(sys.argv) > 4 else 5
top = int(sys.argv[5]) if len(sys.argv) > 5 else 25
c = collections.Counter()
n = 0
for line in open(samp):
    r = json.loads(line)
    if a <= r["t"] < b and "M" in r["th"]:
        n += 1
        c[" < ".join(r["th"]["M"][:depth])] += 1
print(f"{n} main samples ({n * 0.05:.1f} s)")
for k, v in c.most_common(top):
    print(f"{v:5d} {v * 0.05:6.1f}s  {k}")
