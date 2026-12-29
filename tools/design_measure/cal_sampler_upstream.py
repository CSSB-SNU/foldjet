"""cal_sampler_upstream.py DUMP.npz [--num 64] [--device cuda]: upstream's sample_potts (Caliby tree, caliby-venv) on FoldJet's Potts model.
Prints U mean/std (and standard error) of upstream's samples with and without the low-complexity penalty, next to FoldJet's, both scored by upstream's energy."""

import argparse
import time

import numpy as np
import torch
from caliby.model.seq_denoiser.denoisers.seq_design import potts
from chroma.layers import complexity

p = argparse.ArgumentParser()
p.add_argument("dump")
p.add_argument("--num", type=int, default=64)
p.add_argument("--device", default="cuda")
p.add_argument("--sweeps", type=int, default=500)
p.add_argument("--regs", default="lcp,none")
p.add_argument("--offset", type=int, default=0)
a = p.parse_args()
dev = torch.device(a.device)
d = np.load(a.dump)
L = d["field"].shape[0]
h = torch.as_tensor(d["field"], device=dev)[None]
J = (
    torch.as_tensor(d["coupling_t"], device=dev).transpose(-1, -2)[None].contiguous()
)  # [i,k,s_j,s_i] -> [i,k,a_i,a_j]
edge = torch.as_tensor(d["neighbors"], device=dev)[None]
C = torch.as_tensor(d["chain"], device=dev)[None]
mask_i = (C > 0).float()
mask_ij = torch.ones(edge.shape, device=dev)
allowed = torch.as_tensor(d["allowed"], device=dev)[None].float()
S0 = torch.as_tensor(d["start"], device=dev)[None]


def energy(tokens):
    return potts._compute_potts_energy_reduced(
        S=tokens, h=h, J=J, edge_idx=edge, mask_i=mask_i, mask_ij=mask_ij
    )[0]


def stats(name, u):
    u = np.asarray(u, float)
    print(
        f"[{name}] n={len(u)} U mean {u.mean():.3f} std {u.std(ddof=1):.3f} sem {u.std(ddof=1) / np.sqrt(len(u)):.3f}",
        flush=True,
    )


for reg in a.regs.split(","):
    penalty = (lambda s: complexity.complexity_lcp(s, C)) if reg == "lcp" else None
    us = []
    t0 = time.perf_counter()
    for i in range(a.num):
        torch.manual_seed(1000 + a.offset + i)
        s, u = potts.sample_potts(
            h,
            J,
            edge,
            mask_i,
            mask_ij,
            S=S0,
            mask_sample=allowed,
            num_sweeps=a.sweeps,
            temperature=0.01,
            penalty_func=penalty,
            proposal="dlmc",
            verbose=False,
        )
        us.append(float(u))
    print(f"upstream {reg}: {time.perf_counter() - t0:.1f} s", flush=True)
    stats(f"upstream sampler, {reg}", us)
    mine = torch.as_tensor(d[f"S_{reg}"], device=dev)
    pad = L - mine.shape[1]
    mine = (
        torch.cat([mine, S0.expand(len(mine), -1)[:, mine.shape[1] :]], 1)
        if pad
        else mine
    )
    stats(
        f"foldjet sampler, {reg}, scored by upstream energy",
        [float(energy(m[None])) for m in mine],
    )
    stats(f"foldjet sampler, {reg}, own energy", d[f"U_{reg}"])
