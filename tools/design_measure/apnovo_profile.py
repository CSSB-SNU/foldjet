"""Kernel profile of the AlphaProtein Novo sampler (random-init params): PARAMS B L K
[--compile]; prints ms/step and the top CUDA kernels per step."""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from apnovo_bench import synthetic
from foldjet_engine.modules.apnovo import APNovoConfig, APNovoDenoiser, load_flax_params
from torch.profiler import ProfilerActivity, profile

from foldjet.models.design.models.apnovo.runner import Run
from foldjet.models.design.models.apnovo.sampler import SamplingConfig


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("params")
    p.add_argument("batch", type=int)
    p.add_argument("length", type=int)
    p.add_argument("keys", type=int)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--compile", action="store_true")
    a = p.parse_args()
    dev = torch.device("cuda")
    flat = dict(np.load(a.params))
    four = np.load(a.params.replace("params.npz", "fourier.npz"))
    cfg = APNovoConfig(
        fourier_weight=tuple(four["w"].tolist()), fourier_bias=tuple(four["b"].tolist())
    )
    model = APNovoDenoiser(cfg).to(dev).eval()
    load_flax_params(model, flat)
    for prm in model.parameters():
        prm.requires_grad_(False)
    if a.compile:
        model.prepare(backend="cuda")
    static, init = synthetic(a.batch, a.length, a.keys, a.length - 20, dev)
    run = Run(model, SamplingConfig(num_timesteps=a.steps), static, graph=True)
    kw = dict(
        seed=0,
        indices=list(range(a.batch)),
        initial_positions=init,
        initial_aatype=torch.zeros_like(static.crop_cond_aatype),
    )
    run.sample(**kw)
    torch.cuda.synchronize()
    ts = []
    for _ in range(3):
        t = time.time()
        run.sample(**kw)
        torch.cuda.synchronize()
        ts.append((time.time() - t) / a.steps * 1e3)
    print(
        "MS_PER_STEP",
        [round(x, 3) for x in ts],
        "B",
        a.batch,
        "L",
        a.length,
        flush=True,
    )
    run.t.fill_(run.t0)
    with torch.no_grad(), profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(a.steps):
            run._body()
            run.t.fill_(run.t0)
        torch.cuda.synchronize()
    rows = [
        e
        for e in prof.key_averages()
        if e.device_time_total > 0 and e.device_type.name == "CUDA"
    ]
    rows.sort(key=lambda e: -e.device_time_total)
    tot = sum(e.device_time_total for e in rows)
    print(f"total kernel ms/step {tot / 1e3 / a.steps:.3f}")
    for e in rows[:30]:
        print(
            f"{e.device_time_total / a.steps:9.1f} us/step  "
            f"n/step={e.count / a.steps:7.1f}  {e.key[:110]}"
        )


if __name__ == "__main__":
    main()
