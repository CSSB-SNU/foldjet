"""Region timing of the cuda-backend step: each region captured in its own CUDA graph
and replayed (GPU time incl. launch gaps inside the graph)."""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from apnovo_b2 import synthetic
from foldjet_engine.modules.apnovo import APNovoConfig, APNovoDenoiser, load_flax_params
from foldjet_engine.modules.apnovo import model as M

from foldjet.design.models.apnovo.sampler import (
    SamplingConfig,
    State,
    _model_input,
    make_tables,
)

params, L = sys.argv[1], int(sys.argv[2])
dev = torch.device("cuda")
flat = dict(np.load(params))
four = np.load(params.replace("params.npz", "fourier.npz"))
cfg = APNovoConfig(
    fourier_weight=tuple(four["w"].tolist()), fourier_bias=tuple(four["b"].tolist())
)
model = APNovoDenoiser(cfg).to(dev).eval()
load_flax_params(model, flat)
for p in model.parameters():
    p.requires_grad_(False)
model.prepare(backend="cuda")
static, init = synthetic(1, L, 8, L - 20, dev)
tab = make_tables(SamplingConfig(num_timesteps=1000), dev)
x = _model_input(
    static,
    State(
        init.clone(), torch.zeros_like(static.crop_cond_aatype), torch.zeros_like(init)
    ),
    tab.gamma_sigma[100],
    tab.seq_t[100],
)


def timeit(fn, name, n=200):
    with torch.no_grad():
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        g.replay()
        torch.cuda.synchronize()
        s, e = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        s.record()
        for _ in range(n):
            g.replay()
        e.record()
        torch.cuda.synchronize()
    print(f"REGION {name:14s} {s.elapsed_time(e) / n * 1000:8.1f} us", flush=True)


F = M
st = {}
with torch.no_grad():
    M._ENGINE_LN[0] = True
    with M._blas(cfg.cublaslt):

        def embed():
            with M._tf32(False):
                st["emb"] = model._embed_engine(x)

        timeit(embed, "embed_engine")
        act, keys, qhat, khat, pl, kl, cb, coords, mask, noise = st["emb"]
        _, pre, _, head, shared, blocks = model._fast
        scale = cfg.attn_dim**-0.5

        def prep():
            with M._tf32(cfg.tf32):
                st["pre"] = pre(qhat, khat, keys, kl, shared, scale, pl.dtype)

        timeit(prep, "pre(mq,keys)")
        mq, kv = st["pre"]
        B, Ln, C = act.shape
        act2d = act.reshape(B * Ln, C).contiguous()

        def blk():
            delta = None
            with M._tf32(cfg.tf32):
                for b, w in enumerate(blocks):
                    delta = M._cuda_block(
                        act2d,
                        delta,
                        mq[b],
                        kv[b],
                        pl,
                        cb,
                        w,
                        scale,
                        (B, Ln, cfg.heads, cfg.attn_dim),
                    )
            if delta is not None:
                act2d.add_(delta)

        timeit(blk, "32 blocks", 50)

        def one():
            with M._tf32(cfg.tf32):
                M._cuda_block(
                    act2d,
                    None,
                    mq[0],
                    kv[0],
                    pl,
                    cb,
                    blocks[0],
                    scale,
                    (B, Ln, cfg.heads, cfg.attn_dim),
                )

        timeit(one, "1 block")

        def hd():
            with M._tf32(False):
                model._head(act2d.view(B, Ln, C), coords, mask, noise)

        timeit(hd, "head")

        def full():
            model._forward_cuda(x)

        timeit(full, "forward_cuda", 50)
    # the sampler glue around the model (the rest of Run._body)
    from foldjet.design.models.apnovo.sampler import step

    def stp():
        step(
            model,
            static,
            tab,
            State(
                init.clone(),
                torch.zeros_like(static.crop_cond_aatype),
                torch.zeros_like(init),
            ),
            torch.tensor(100, device=dev),
            torch.randn_like(init),
            torch.randn_like(init),
            torch.randn(1, L, 21, device=dev),
        )

    timeit(stp, "sampler step", 50)
