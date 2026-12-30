"""AlphaProtein Novo sampler benchmark with RANDOM-INITIALISED parameters (no real
weights): B designs, padded length L (design bucket 64), K motif rows.

usage: apnovo_bench.py PARAMS.npz B L K [--steps N] [--repeats R]   -- prints ``BENCH``
lines (build, first sample incl. graph capture, warm samples).
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from foldjet_engine.modules.apnovo import APNovoConfig, APNovoDenoiser, load_flax_params

from foldjet.models.design.models.apnovo.runner import Run
from foldjet.models.design.models.apnovo.sampler import SamplingConfig, Static


def synthetic(
    b: int, length: int, k: int, real: int, device
) -> tuple[Static, torch.Tensor]:
    r = np.random.RandomState(0)
    a = 37
    mask = np.zeros((length, a), np.float32)
    mask[:real, :5] = 1
    mask[:real, 5:] = r.rand(real, a - 5) < 0.3
    mask[real - 3 : real, :] = 0
    mask[real - 3 : real, 0] = 1
    pos = (r.randn(length, a, 3) * 8).astype(np.float32) * mask[..., None]
    fixed = np.zeros((length, a), np.float32)
    fixed[10:18] = mask[10:18]
    fixed[real - 3 : real] = mask[real - 3 : real]
    fixed_seq = (fixed.sum(-1) > 0).astype(np.float32)
    seq_mask = np.zeros(length, np.float32)
    seq_mask[:real] = 1
    aatype = np.where(fixed_seq > 0, r.randint(0, 20, length), 0)
    resi = np.arange(length)
    resi[40:] += 3
    upos = (r.randn(k, a, 3) * 6).astype(np.float32)
    umask = np.zeros((k, a), np.float32)
    umask[: max(k - 2, 0), :4] = 1
    upos *= umask[..., None]
    t = lambda x, dt=torch.float32: (
        torch.as_tensor(x)
        .to(device=device, dtype=dt)[None]
        .expand(b, *np.shape(x))
        .contiguous()
    )
    s = Static(
        atom_mask=t(mask),
        sequence_mask=t(seq_mask),
        chain_index=t(np.zeros(length), torch.long),
        residue_index=t(resi, torch.long),
        fixed_atom_mask=t(fixed),
        fixed_seq_mask=t(fixed_seq),
        crop_cond_positions=t(pos * fixed[..., None]),
        crop_cond_aatype=t(aatype, torch.long),
        ligand_charge=t(np.zeros(length)),
        ligand_hybridization=t(np.full(length, -1), torch.long),
        unindexed_positions=t(upos),
        unindexed_atom_mask=t(umask),
        unindexed_aatype=t(r.randint(0, 20, k), torch.long),
        unindexed_aatype_mask=t((np.arange(k) < k - 2).astype(np.float32)),
        unindexed_res_id=t(np.arange(k) * 2, torch.long),
        unindexed_chain=t(np.zeros(k), torch.long),
    )
    return s, s.crop_cond_positions.clone()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("params")
    p.add_argument("batch", type=int)
    p.add_argument("length", type=int)
    p.add_argument("keys", type=int)
    p.add_argument(
        "--real",
        type=int,
        default=0,
        help="real residues (default: L - 20); L is the padded extent the sampler runs at",
    )
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--no-graph", action="store_true")
    p.add_argument("--no-tf32", action="store_true")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument(
        "--compile",
        action="store_true",
        help="the old path: pytorch backend + torch.compile (Inductor-Triton)",
    )
    p.add_argument(
        "--backend",
        default="cuda",
        choices=("cuda", "pytorch", "generic"),
        help="prepared denoiser backend; generic: the unprepared network",
    )
    args = p.parse_args()
    dev = torch.device("cuda")
    t0 = time.time()
    flat = dict(np.load(args.params))
    four = np.load(args.params.replace("params.npz", "fourier.npz"))
    cfg = APNovoConfig(
        use_bf16=not args.no_bf16,
        tf32=not args.no_tf32,
        fourier_weight=tuple(four["w"].tolist()),
        fourier_bias=tuple(four["b"].tolist()),
    )
    model = APNovoDenoiser(cfg).to(dev).eval()
    load_flax_params(model, flat)
    for prm in model.parameters():
        prm.requires_grad_(False)
    if args.compile:
        model.prepare(compile=True, backend="pytorch")
    elif args.backend != "generic":
        model.prepare(backend=args.backend)
    static, init = synthetic(
        args.batch, args.length, args.keys, args.real or args.length - 20, dev
    )
    torch.cuda.synchronize()
    build = time.time() - t0
    run = Run(
        model, SamplingConfig(num_timesteps=args.steps), static, graph=not args.no_graph
    )
    times = []
    for i in range(args.repeats + 1):
        t1 = time.time()
        res = run.sample(
            seed=i,
            indices=list(range(args.batch)),
            initial_positions=init,
            initial_aatype=torch.zeros_like(static.crop_cond_aatype),
        )
        torch.cuda.synchronize()
        times.append(time.time() - t1)
    print(
        "BENCH",
        json.dumps(
            {
                "B": args.batch,
                "L": args.length,
                "K": args.keys,
                "steps": args.steps,
                "build_s": round(build, 2),
                "first_s": round(times[0], 3),
                "warm_s": [round(x, 3) for x in times[1:]],
                "finite": bool(torch.isfinite(res.coords).all()),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
