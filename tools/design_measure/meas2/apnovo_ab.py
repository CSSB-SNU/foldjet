"""Same-process alternating A/B of the AlphaProtein-Novo sampler (one captured
CUDA-graph step, 1000 steps): arms run in turn, rep after rep; the cold and the
2nd rep are dropped. usage: apnovo_ab.py PARAMS.npz L [--reps 7] [--arms
tc0,tc2,tc1,compile]. Arms: ``tcN`` the cuda backend with the self-attention launch N (0
the CUDA-core kernel,
1 the tensor-core default, 2 / 3 / 4 its alternative launch shapes), ``compile`` the
pytorch backend + torch.compile (Inductor-Triton, experiment only)."""

import argparse
import json
import os
import statistics as st
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from apnovo_b2 import synthetic
from foldjet_engine.modules.apnovo import APNovoConfig, APNovoDenoiser, load_flax_params
from foldjet_engine.modules.apnovo import model as M

from foldjet.design.models.apnovo.runner import Run
from foldjet.design.models.apnovo.sampler import SamplingConfig

p = argparse.ArgumentParser()
p.add_argument("params")
p.add_argument("length", type=int)
p.add_argument("--reps", type=int, default=7)
p.add_argument("--arms", default="old,new")
p.add_argument("--batch", type=int, default=1)
p.add_argument("--keys", type=int, default=8)
args = p.parse_args()
dev = torch.device("cuda")
flat = dict(np.load(args.params))
four = np.load(args.params.replace("params.npz", "fourier.npz"))
cfg = APNovoConfig(
    fourier_weight=tuple(four["w"].tolist()), fourier_bias=tuple(four["b"].tolist())
)


def build(**prep):
    m = APNovoDenoiser(cfg).to(dev).eval()
    load_flax_params(m, flat)
    for q in m.parameters():
        q.requires_grad_(False)
    m.prepare(**prep)
    return m


static, init = synthetic(args.batch, args.length, args.keys, args.length - 20, dev)
eng = build(backend="cuda")
arms = {}
for name in args.arms.split(","):
    if name == "compile":
        model, setup = build(compile=True, backend="pytorch"), (lambda: None)
    # tcN-ovM : attention configuration N (0 = CUDA-core kernel, 1 default ...), side
    # streams M
    else:
        a, _, o = name.partition("-")
        v = int(a[2:] or 1) if a.startswith("tc") else 1
        ov = not o.startswith("ov0")
        model, setup = eng, (lambda v=v: M._TC_ATTN.__setitem__(0, v))
    setup()
    arms[name] = (
        Run(model, SamplingConfig(num_timesteps=1000), static, graph=True),
        setup,
    )
times = {n: [] for n in arms}
for rep in range(args.reps + 2):
    for n, (run, setup) in arms.items():
        setup()
        t0 = time.time()
        res = run.sample(
            seed=rep,
            indices=list(range(args.batch)),
            initial_positions=init,
            initial_aatype=torch.zeros_like(static.crop_cond_aatype),
        )
        torch.cuda.synchronize()
        times[n].append(time.time() - t0)
        assert bool(torch.isfinite(res.coords).all())
base = None
for n, t in times.items():
    kept = t[2:]
    med = st.median(kept)
    print(
        "AB",
        json.dumps(
            {
                "L": args.length,
                "arm": n,
                "median_s": round(med, 4),
                "min": round(min(kept), 4),
                "max": round(max(kept), 4),
                "kept": [round(x, 4) for x in kept],
                "cold": round(t[0], 2),
                "second": round(t[1], 3),
            }
        ),
        flush=True,
    )
names = list(times)
for n in names[1:]:
    r = [a / b for a, b in zip(times[names[0]][2:], times[n][2:])]
    print(
        f"AB ratio {names[0]}/{n} (per-rep): median {st.median(r):.4f} min "
        f"{min(r):.4f} max {max(r):.4f}",
        flush=True,
    )
