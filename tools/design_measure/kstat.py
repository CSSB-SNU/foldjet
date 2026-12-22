"""Kernel census of an nsys sqlite: usage kstat.py X.sqlite [TOPN]. Prints busy window
share, top kernels by GPU time, grouped by name family."""

import collections
import sqlite3
import sys

db = sqlite3.connect(sys.argv[1])
top = int(sys.argv[2]) if len(sys.argv) > 2 else 45
q = (
    "select s.value, k.start, k.end from CUPTI_ACTIVITY_KIND_KERNEL k join "
    "StringIds s on s.id=k.demangledName"
)
rows = db.execute(q).fetchall()
tot = sum(e - s for _, s, e in rows) / 1e6
t0 = min(r[1] for r in rows)
t1 = max(r[2] for r in rows)
print(f"KSTAT kernels={len(rows)} gpu_sum={tot:.1f} ms span={(t1 - t0) / 1e6:.1f} ms")
agg = collections.defaultdict(lambda: [0.0, 0])
for n, s, e in rows:
    a = agg[n[:110]]
    a[0] += (e - s) / 1e6
    a[1] += 1
fam = collections.defaultdict(float)


def family(n):
    l = n.lower()
    for key, f in (
        ("foldjet", "foldjet/engine"),
        ("fje", "foldjet/engine"),
        ("triton", "TRITON"),
        ("cutlass", "cutlass-gemm"),
        ("sm90", "gemm sm90"),
        ("gemm", "gemm"),
        ("nvjet", "gemm nvjet"),
        ("elementwise", "ATEN elementwise"),
        ("reduce", "ATEN reduce"),
        ("vectorized", "ATEN elementwise"),
        ("conv", "conv"),
        ("cudnn", "cudnn"),
        ("layer_norm", "layernorm"),
        ("softmax", "softmax"),
        ("index", "ATEN index"),
        ("cat", "ATEN cat"),
        ("memcpy", "memcpy"),
        ("flash", "flash-attn"),
        ("fmha", "fmha"),
    ):
        if key in l:
            return f
    return "other"


for n, (t, c) in agg.items():
    fam[family(n)] += t
for f, t in sorted(fam.items(), key=lambda x: -x[1]):
    print(f"KSTAT family {f:20s} {t:9.1f} ms {100 * t / tot:5.1f} %")
for n, (t, c) in sorted(agg.items(), key=lambda x: -x[1][0])[:top]:
    print(
        f"KSTAT {t:9.2f} ms {100 * t / tot:5.1f} % n={c:7d} avg={1e3 * t / c:8.1f} "
        f"us {n}"
    )
