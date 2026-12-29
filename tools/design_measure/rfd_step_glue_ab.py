"""rfd_step_glue_ab.py [REPS] [BUCKETS]: same-process alternating A/B of the native RFD4 sampler's per-step statements outside the trunk
graph (time embedding, feature packing, pair distance features before the trunk; Euler update after it): PyTorch's statements vs the
engine's step_pre / step_post, CUDA-graph timing (each arm = one graph of 40 steps' statements, replayed), 6 passes per rep."""

import statistics
import sys

import torch
from foldjet_engine.kernels.rfd4_step_glue.cuda import ops as SG

from foldjet.design.generation import rfd4_native as R

reps = int(sys.argv[1]) if len(sys.argv) > 1 else 9
buckets = [int(b) for b in (sys.argv[2] if len(sys.argv) > 2 else "192,256").split(",")]
dev = torch.device("cuda")
N = 40


def arm_old(ts, step, x_ca, x_ll, seq, cond, pair, emit, binder, v_ca, v_ll, L):
    t_vec = ts[step].expand(1, L)
    t_emb = R._sinusoidal_time_emb(t_vec, 256).to(torch.bfloat16)
    seq.zero_()
    seq[:, :, :3] = x_ca.to(torch.bfloat16)
    seq[:, :, 3:35] = x_ll.to(torch.bfloat16)
    cond.zero_()
    cond[:, :, :256] = t_emb
    cond[:, :, 256:512] = t_emb
    pair.zero_()
    pair[:, :, :, :30] = R._pair_dist_rbf(x_ca).to(torch.bfloat16)
    t_cat = torch.cat([t_emb, t_emb], dim=-1)
    dt = ts[step + 1] - ts[step]
    xc = x_ca + emit * (v_ca.float() * dt)
    b_mean = (xc * emit).sum(dim=1, keepdim=True) / max(binder, 1)
    xc = torch.where(emit > 0.5, xc - b_mean, xc)
    xl = x_ll + emit * (v_ll.float() * dt)
    return t_cat, xc, xl


def arm_new(ts, step, x_ca, x_ll, seq, cond, pair, emit, binder, v_ca, v_ll, L):
    t_cat = SG.step_pre(ts, step, x_ca, x_ll, seq, cond, pair)
    SG.step_post(ts, step, x_ca, x_ll, v_ca, v_ll, emit, binder)
    return t_cat, x_ca, x_ll


res = {}
for L in buckets:
    g = torch.Generator(device=dev).manual_seed(L)
    ts = torch.linspace(0.0, 1.0, 61, device=dev)
    emit = torch.zeros(1, L, 1, device=dev)
    emit[0, L // 3 : L - 8, 0] = 1.0
    binder = int(emit.sum())
    v_ca, v_ll = (
        torch.randn(1, L, 3, device=dev, generator=g).bfloat16(),
        torch.randn(1, L, 32, device=dev, generator=g).bfloat16(),
    )
    graphs, bufs = {}, {}
    for name, fn in (("old", arm_old), ("new", arm_new)):
        x_ca, x_ll = (
            torch.randn(1, L, 3, device=dev, generator=g),
            torch.randn(1, L, 32, device=dev, generator=g),
        )
        seq, cond = (
            torch.zeros(1, L, 897, device=dev, dtype=torch.bfloat16),
            torch.zeros(1, L, 609, device=dev, dtype=torch.bfloat16),
        )
        pair = torch.zeros(1, L, L, 107, device=dev, dtype=torch.bfloat16)
        args = (x_ca, x_ll, seq, cond, pair, emit, binder, v_ca, v_ll, L)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            for s in range(3):
                fn(ts, s, *args)
            torch.cuda.synchronize()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                for s in range(N):
                    fn(ts, s % 59, *args)
        graphs[name] = gr
        bufs[name] = args
    times = {"old": [], "new": []}
    for rep in range(reps + 2):
        for name in ("old", "new"):
            e0, e1 = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            torch.cuda.synchronize()
            e0.record()
            for _ in range(6):
                graphs[name].replay()
            e1.record()
            torch.cuda.synchronize()
            times[name].append(e0.elapsed_time(e1) * 1e3 / (6 * N))
    for name in ("old", "new"):
        t = times[name][2:]
        print(
            f"SGAB L={L} {name}: {statistics.median(t):.2f} us per step (min {min(t):.2f} max {max(t):.2f}, n={len(t)})"
        )
    print(
        f"SGAB L={L} speedup old/new = {statistics.median(times['old'][2:]) / statistics.median(times['new'][2:]):.2f}x",
        flush=True,
    )
