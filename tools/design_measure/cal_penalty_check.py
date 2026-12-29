"""cal_penalty_check.py DUMP.npz UP.npz: FoldJet's closed-form penalty gradient against upstream's autograd (``cal_penalty_upstream.py``) at the same test sequences."""

import sys

import numpy as np
import torch

from foldjet.design.models.caliby import sampler

d, u = np.load(sys.argv[1]), np.load(sys.argv[2])
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
chain = torch.as_tensor(d["chain"], device=dev)
windows = sampler.Windows.build(chain, torch.float32)
tokens = torch.as_tensor(u["tokens"], device=dev)
ours = sampler.complexity_gradient(tokens, windows).cpu().numpy().astype(np.float64)
want = u["grad"].astype(np.float64)
for i in range(len(ours)):
    scale = max(np.abs(want[i]).max(), 1e-30)
    print(
        f"seq {i:2d} penalty {u['value'][i]:9.3f}  max|grad| {np.abs(want[i]).max():9.4f}  max abs diff {np.abs(ours[i] - want[i]).max():.2e}  rel {np.abs(ours[i] - want[i]).max() / scale:.2e}",
        flush=True,
    )
rel = np.sqrt(((ours - want) ** 2).sum() / max((want**2).sum(), 1e-30))
print(f"ALL rms-relative {rel:.3e}, max abs diff {np.abs(ours - want).max():.3e}")
