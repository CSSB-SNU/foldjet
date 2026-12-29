"""The training attention of the AlphaProtein Novo denoiser, forward + backward, per
case (B=16, 8 heads, d=32): the torch path against the engine kernel.

usage: apnovo_attn_train_ab.py [--rounds N]. ``ATTN <case> <variant>: ms`` (32 blocks'
worth, one CUDA graph of forward + backward) and the error against fp64.
"""

from __future__ import annotations

import argparse

import torch
from foldjet_engine.modules.apnovo import model as M

CASES = {
    "self128": (128, 128, True),
    "keys32": (32, 32, True),
    "cross128x32": (128, 32, False),
}


def inputs(lq: int, lk: int, has_bias: bool, dtype=torch.float32, perm: bool = True):
    g = torch.Generator(device="cuda").manual_seed(0)
    r = lambda *s: torch.randn(
        *s, device="cuda", dtype=dtype, generator=g, requires_grad=True
    )
    q, k, v = r(16, lq, 8, 32), r(16, lk, 8, 32), r(16, lk, 8, 32)
    bias = None
    if has_bias:
        # the pair logits of the model: [B, Lq, Lk, H] permuted to [B, H, Lq, Lk]
        # (perm), or contiguous
        bias = r(16, lq, lk, 8).permute(0, 3, 1, 2) if perm else r(16, 8, lq, lk)
        bias.retain_grad()
    mask = (torch.rand(16, lk, device="cuda", generator=g) > 0.2).to(dtype)
    mask[:, 0] = 1
    return q, k, v, bias, mask


def fwd_bwd(fn, args, dy):
    q, k, v, bias, mask = args
    for t in (q, k, v, bias):
        if t is not None:
            t.grad = None
    out = fn(q, k, v, bias, mask, 32**-0.5, True)
    out.backward(dy)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--reps", type=int, default=32)
    args = parser.parse_args()
    torch.autograd.graph.set_override_stale_capture_stream(True)
    from foldjet_engine.kernels.apnovo_step import train_ops

    def torch_path(*a):
        M._TRAIN_FUSE["attn"] = False
        try:
            return M.attention(*a)
        finally:
            M._TRAIN_FUSE["attn"] = True

    variants = {"torch": torch_path}
    if hasattr(train_ops, "attention"):
        variants["engine kernel"] = lambda q, k, v, b, m, s, t: train_ops.attention(
            q, k, v, b, m, s
        )
    for case, (lq, lk, hb), perm in [
        (c, v, p)
        for c, v in CASES.items()
        for p in ((True, False) if v[2] else (True,))
    ]:
        case = f"{case}{'/perm' if perm else '/contig'}"
        a = inputs(lq, lk, hb, perm=perm)
        dy = torch.randn(16, lq, 8, 32, device="cuda")
        ref = inputs(lq, lk, hb, torch.float64, perm=perm)
        for t, t64 in zip(a, ref, strict=True):
            if t is not None:
                t64.data.copy_(t.data)
        o64 = fwd_bwd(torch_path, ref, dy.double())
        graphs = {}
        for name, fn in variants.items():
            fwd_bwd(fn, a, dy)
            out = fwd_bwd(fn, a, dy)
            errs = [float((out.double() - o64).norm() / o64.norm())] + [
                float((t.grad.double() - t64.grad).norm() / t64.grad.norm())
                for t, t64 in zip(a[:4], ref[:4], strict=True)
                if t is not None
            ]
            print(
                f"ATTN {case} {name}: rel err out/dq/dk/dv/dbias = "
                + " ".join(f"{e:.2e}" for e in errs),
                flush=True,
            )
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(args.reps):
                    fwd_bwd(fn, a, dy)
            graphs[name] = g
        best: dict[str, list[float]] = {n: [] for n in graphs}
        for _ in range(args.rounds):
            for name, g in graphs.items():
                for _ in range(2):
                    g.replay()
                torch.cuda.synchronize()
                e0, e1 = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                e0.record()
                for _ in range(10):
                    g.replay()
                e1.record()
                torch.cuda.synchronize()
                best[name].append(e0.elapsed_time(e1) / 10)
        for name, ts in best.items():
            ts.sort()
            print(
                f"ATTN {case} {name}: median {ts[len(ts) // 2]:.3f} ms per "
                f"{args.reps} blocks (min {ts[0]:.3f})",
                flush=True,
            )


if __name__ == "__main__":
    main()
