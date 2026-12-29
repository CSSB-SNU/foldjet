"""AlphaProtein Novo denoiser: the same design at the tight extent (a multiple of 8 rows) and at the 64 bucket, one forward each (CUDA backend, params of PARAMS.npz).
Prints the difference of the real rows (coords on the atoms of the mask, the 20 designable logits) between the two extents, next to the same difference between the 64 bucket and the
next bucket up (what a padding change does at all).  usage: apnovo_tight_check.py PARAMS.npz REAL [B] [K]"""

from __future__ import annotations

import dataclasses
import json
import sys

import numpy as np
import torch
from apnovo_bench import synthetic
from foldjet_engine.modules.apnovo import APNovoConfig, APNovoDenoiser, load_flax_params

from foldjet.design.models.apnovo.sampler import State, Static, _model_input


def crop(s: Static, n: int) -> Static:
    keep = {
        "unindexed_positions",
        "unindexed_atom_mask",
        "unindexed_aatype",
        "unindexed_aatype_mask",
        "unindexed_res_id",
        "unindexed_chain",
    }
    return Static(
        **{
            f.name: (
                getattr(s, f.name)
                if f.name in keep
                else getattr(s, f.name)[:, :n].contiguous()
            )
            for f in dataclasses.fields(Static)
        }
    )


def main() -> None:
    params, real = sys.argv[1], int(sys.argv[2])
    b = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    k = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    dev = torch.device("cuda")
    four = np.load(params.replace("params.npz", "fourier.npz"))
    cfg = APNovoConfig(
        use_bf16=True,
        tf32=True,
        fourier_weight=tuple(four["w"].tolist()),
        fourier_bias=tuple(four["b"].tolist()),
    )
    model = APNovoDenoiser(cfg).to(dev).eval()
    load_flax_params(model, dict(np.load(params)))
    for p in model.parameters():
        p.requires_grad_(False)
    model.prepare(backend="cuda")
    big = -(-real // 64) * 64 + 64
    static, init = synthetic(b, big, k, real, dev)
    g = torch.Generator(device=dev).manual_seed(0)
    noise = torch.randn(init.shape, device=dev, generator=g)
    xt = (init + 5.0 * noise) * static.atom_mask[..., None]

    def run(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        s = crop(static, n)
        st = State(
            xt[:, :n].contiguous(),
            torch.zeros_like(s.crop_cond_aatype),
            torch.zeros_like(xt[:, :n]),
        )
        with torch.no_grad():
            out = model(
                _model_input(
                    s, st, torch.tensor(1.0, device=dev), torch.tensor(0.5, device=dev)
                )
            )
        return (
            out.coords[:, :real] * s.atom_mask[:, :real, :, None]
        ).float(), out.aatype_logits[:, :real, :20].float()

    res = {n: run(n) for n in (-(-real // 8) * 8, -(-real // 64) * 64, big)}
    ns = list(res)
    ref = res[ns[1]]
    for n in ns:
        for name, i in (("coords", 0), ("logits", 1)):
            d = (res[n][i] - ref[i]).abs()
            print(
                "CHECK",
                json.dumps(
                    {
                        "extent": n,
                        "vs_bucket": ns[1],
                        "what": name,
                        "max": float(d.max()),
                        "rms": float(d.pow(2).mean().sqrt()),
                        "scale_rms": float(ref[i].pow(2).mean().sqrt()),
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
