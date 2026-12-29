"""Accuracy of the prepared AP-novo denoiser (``cuda`` backend) against OUR float64
network, with the CUDA-core and the tensor-core self-attention kernel.

usage: apnovo_attn_acc.py REF_DIR [L]   (REF_DIR: what ``apnovo_reference`` wrote:
params.npz, inputs.npz, fourier.npz). Prints rms / max of the difference per output;
with L the input is a synthetic sampler step of padded length L
(``apnovo_b2.synthetic``, K = 8, step 100) instead of the reference input.
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from apnovo_parity import build, make_input, stats
from foldjet_engine.modules.apnovo import model as M


def synthetic_input(length: int, dev, dtype):
    from apnovo_b2 import synthetic
    from foldjet_engine.modules.apnovo import DenoiserInput

    from foldjet.design.models.apnovo.sampler import (
        SamplingConfig,
        State,
        _model_input,
        make_tables,
    )

    static, init = synthetic(1, length, 8, length - 20, dev)
    tab = make_tables(SamplingConfig(num_timesteps=1000), dev)
    g = torch.Generator(device=dev).manual_seed(5)
    xt = (
        init + tab.gamma_sigma[100] * torch.randn(init.shape, device=dev, generator=g)
    ) * static.atom_mask[..., None]
    x = _model_input(
        static,
        State(
            xt,
            torch.randint(
                0, 20, static.crop_cond_aatype.shape, device=dev, generator=g
            ),
            init * 0.5,
        ),
        tab.gamma_sigma[100],
        tab.seq_t[100],
    )
    return DenoiserInput(
        **{
            k: (v.to(dtype) if v is not None and v.is_floating_point() else v)
            for k, v in vars(x).items()
        }
    )


def main(ref_dir: str, length: int = 0) -> None:
    flat = dict(np.load(f"{ref_dir}/params.npz"))
    raw = dict(np.load(f"{ref_dir}/inputs.npz"))
    four = dict(np.load(f"{ref_dir}/fourier.npz"))
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    names = (
        ("coords", "coords"),
        ("aatype logits", "aatype_logits"),
        ("motif logits", "motif_logits"),
        ("coords unc", "coords_uncertainty"),
        ("seq unc", "seq_uncertainty"),
    )
    with torch.no_grad():
        truth = build(flat, four, dev, torch.float64, False)(
            synthetic_input(length, dev, torch.float64)
            if length
            else make_input(raw, dev, torch.float64)
        )
        fast = build(flat, four, dev, torch.float32, True).prepare(backend="cuda")
        x = (
            synthetic_input(length, dev, torch.float32)
            if length
            else make_input(raw, dev, torch.float32)
        )
        outs = {}
        for tag, tc in (("CUDA-core attention", 0), ("tensor-core attention", 1)):
            M._TC_ATTN[0] = tc
            outs[tag] = fast(x)
        M._TC_ATTN[0] = 1
        pt = build(flat, four, dev, torch.float32, True).prepare(backend="pytorch")
        outs["pytorch backend"] = pt(x)
    print(
        f"L = {x.aatype.shape[1]}; rms / max of the difference to our float64 "
        "network (scale = max|x|)"
    )
    for tag, out in outs.items():
        print(f"ACC {tag}")
        for label, attr in names:
            r, mx = stats(getattr(out, attr)[0], getattr(truth, attr)[0])
            print(
                f"ACC   {label:14s} rms {r:9.2e}  max {mx:9.2e}  scale "
                f"{float(getattr(truth, attr)[0].abs().max()):.3g}"
            )
    print(
        "ACC tensor-core vs CUDA-core attention (same backend, rms / max of the "
        "difference)"
    )
    for label, attr in names[:3]:
        r, mx = stats(
            getattr(outs["tensor-core attention"], attr)[0],
            getattr(outs["CUDA-core attention"], attr)[0],
        )
        print(f"ACC   {label:14s} rms {r:9.2e}  max {mx:9.2e}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)
