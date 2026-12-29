"""The motif-rows side built once (``bind_static``) against built every step: same
sampler run, coordinates and logits compared.

usage: apnovo_static_equiv.py PARAMS.npz L [--steps N]   (random-initialised or
converted parameters, B=1, K=8)
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from apnovo_bench import synthetic
from foldjet_engine.modules.apnovo import APNovoConfig, APNovoDenoiser, load_flax_params

from foldjet.design.models.apnovo.runner import Run
from foldjet.design.models.apnovo.sampler import SamplingConfig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("params")
    parser.add_argument("length", type=int)
    parser.add_argument("--steps", type=int, default=40)
    args = parser.parse_args()
    dev = torch.device("cuda")
    flat = dict(np.load(args.params))
    four = np.load(args.params.replace("params.npz", "fourier.npz"))
    cfg = APNovoConfig(
        fourier_weight=tuple(four["w"].tolist()), fourier_bias=tuple(four["b"].tolist())
    )
    model = APNovoDenoiser(cfg).to(dev).eval()
    load_flax_params(model, flat)
    for prm in model.parameters():
        prm.requires_grad_(False)
    model.prepare(backend="cuda")
    static, init = synthetic(2, args.length, 8, args.length - 20, dev)
    kw = {
        "seed": 0,
        "indices": [0, 1],
        "initial_positions": init,
        "initial_aatype": torch.zeros_like(static.crop_cond_aatype),
    }
    out, runs = {}, {}
    for name, bound in (("static", True), ("per step", False)):
        run = Run(model, SamplingConfig(num_timesteps=args.steps), static, graph=True)
        if not bound:
            model.bind_static(None)
        res = run.sample(**kw)
        out[name], runs[name] = res, run
        print(f"STATIC {name}: bound={bound}", flush=True)
    import time

    times: dict[str, list[float]] = {n: [] for n in runs}
    for _ in range(7):  # alternating, the graphs are captured: warm replays only
        for name, run in runs.items():
            torch.cuda.synchronize()
            t = time.time()
            run.sample(**kw)
            torch.cuda.synchronize()
            times[name].append((time.time() - t) / args.steps * 1e3)
    for name, ts in times.items():
        ts.sort()
        print(
            f"STATIC {name}: median {ts[len(ts) // 2]:.4f} ms/step (min {ts[0]:.4f}, "
            f"max {ts[-1]:.4f}), B=2 L={args.length}",
            flush=True,
        )
    a, b = out["static"], out["per step"]
    print(
        "STATIC coords "
        f"max|diff|={float((a.coords - b.coords).abs().max()):.3e} "
        f"of max|x|={float(b.coords.abs().max()):.3e}; logits max|diff|="
        f"{float((a.aatype_logits - b.aatype_logits).abs().max()):.3e}; "
        f"aatype equal={bool((a.aatype == b.aatype).all())}"
    )


if __name__ == "__main__":
    main()
