"""Compare two graddump directories: python gradcmp.py A B [STEP]; relative rms and max
error of every parameter gradient (A is the reference)."""

import sys

import torch

a, b, step = sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "1"
ga, gb = torch.load(f"{a}/grads_step{step}.pt"), torch.load(f"{b}/grads_step{step}.pt")
keys = sorted(set(ga) & set(gb))
print(
    f"step {step}: {len(ga)} vs {len(gb)} gradients, common {len(keys)}, only-A "
    f"{sorted(set(ga) - set(gb))[:5]}, only-B {sorted(set(gb) - set(ga))[:5]}"
)
worst, num, den, mx = [], 0.0, 0.0, 0.0
for k in keys:
    x, y = ga[k].double(), gb[k].double()
    e = y - x
    r = float(e.norm() / x.norm().clamp_min(1e-30))
    m = float(e.abs().max() / x.abs().max().clamp_min(1e-30))
    worst.append((r, m, k))
    num += float(e.square().sum())
    den += float(x.square().sum())
    mx = max(mx, m)
worst.sort(reverse=True)
print(
    f"global rel_rms {num**0.5 / den**0.5:.3e}  worst per-param rel_rms "
    f"{worst[0][0]:.3e} ({worst[0][2]})  worst max-rel {max(w[1] for w in worst):.3e}"
)
for r, m, k in worst[:5]:
    print(f"   {r:.3e} {m:.3e} {k}")
print("per-param rel_rms median %.3e" % sorted(w[0] for w in worst)[len(worst) // 2])
