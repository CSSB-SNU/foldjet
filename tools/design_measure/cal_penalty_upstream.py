# ruff: noqa: E501, T201
"""cal_penalty_upstream.py DUMP.npz OUT.npz: upstream's own autograd gradient of complexity_lcp (caliby-venv) at test sequences of every complexity, on the chain layout
of a FoldJet dump (``cal_sampler_dump.py``): uniform random, 2 / 4 / 8-letter alphabets, repeats, a low-complexity stretch inside a random sequence."""
import sys

import numpy as np
import torch
import torch.nn.functional as F

from chroma.layers import complexity

d = np.load(sys.argv[1])
chain = torch.as_tensor(d["chain"])[None]
n = int(d["length"])
L = chain.shape[1]
g = np.random.default_rng(0)
seqs = []
for alphabet in (20, 20, 8, 8, 4, 4, 2, 1):
    for _ in range(4):
        s = g.integers(0, alphabet, L) if alphabet > 1 else np.zeros(L, int)
        seqs.append(s)
for _ in range(4):  # a low-complexity stretch inside a random sequence
    s = g.integers(0, 20, L)
    a = int(g.integers(5, n - 60))
    s[a : a + 40] = g.integers(0, 3, 40)
    seqs.append(s)
for _ in range(4):  # the sampler's own states: random at the start of a run (all 20 states, UNK / gap never), and at a late stage (the first sample's sequence)
    seqs.append(d["S_lcp"][0] if len(seqs) % 2 else d["S_none"][0])
tokens = torch.as_tensor(np.stack([np.pad(s, (0, L - len(s))) if len(s) < L else s for s in seqs]), dtype=torch.long)
out_g, out_u = [], []
for t in tokens:
    o = F.one_hot(t[None], 22).float().requires_grad_(True)
    u = complexity.complexity_lcp(o, chain)
    (grad,) = torch.autograd.grad(u.sum(), [o])
    out_g.append(grad[0].numpy())
    out_u.append(float(u))
np.savez(sys.argv[2], tokens=tokens.numpy(), grad=np.stack(out_g), value=np.array(out_u))
print("upstream penalty values", np.array(out_u).round(3).tolist(), flush=True)
