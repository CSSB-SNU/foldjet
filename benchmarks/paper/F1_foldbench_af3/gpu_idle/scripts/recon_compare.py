"""Per target: trunk single/pair error and per-sample superposed RMSD of E (engine bf16) and P (PyTorch bf16) against R (PyTorch fp32), and E vs P.
    python compare.py DIR"""
import sys

import numpy as np

D = sys.argv[1]


def kabsch(P, Q):
    P = P - P.mean(0)
    Q = Q - Q.mean(0)
    U, S, Vt = np.linalg.svd(P.T @ Q)
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt
    return float(np.sqrt(((P @ R - Q) ** 2).sum(1).mean()))


for t in ("7ur2-assembly1", "8fny-assembly1", "7qrj-assembly1"):
    try:
        x = {k: np.load(f"{D}/{k}_{t}.npz") for k in ("R", "E", "P")}
    except FileNotFoundError as e:
        print(t, "missing", e)
        continue
    print(f"== {t}")
    for k in ("single", "pair"):
        r = x["R"][k]
        for name in ("E", "P"):
            d = x[name][k] - r
            print(f"  {k:6s} {name} vs R(fp32): rms(d)/rms(ref) {np.sqrt((d ** 2).mean()) / np.sqrt((r ** 2).mean()):.3e}")
    rc = x["R"]["coords"].reshape(x["R"]["coords"].shape[0], -1, 3)
    mask = np.abs(rc).sum((0, 2)) > 0
    for a, b in (("E", "R"), ("P", "R"), ("E", "P")):
        ca = x[a]["coords"].reshape(rc.shape)
        cb = x[b]["coords"].reshape(rc.shape)
        v = [kabsch(ca[s][mask], cb[s][mask]) for s in range(rc.shape[0])]
        print(f"  coords {a} vs {b} per-sample RMSD (superposed): " + " ".join(f"{q:.2f}" for q in v))
    s = [kabsch(rc[i][mask], rc[j][mask]) for i in range(rc.shape[0]) for j in range(i + 1, rc.shape[0])]
    print(f"  R sample-vs-sample (different samples, same run): median {np.median(s):.2f}")
