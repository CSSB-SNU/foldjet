"""AlphaFold-2 outer product mean as the design step runs it: accuracy against fp64
(output, gradient w.r.t. the MSA and the
parameters) and same-process alternating CUDA-graph timing of the backends of
``connect._engine_opm``.
usage: af2_opm_ab.py --lengths 256 384 512 --rows 2 1 --dm 256 64 --backends pytorch
cuda [--reps 7]"""

import argparse
import importlib
import statistics

import torch

connect = importlib.import_module("foldjet.design.models.af2.connect")
from foldjet.design.models.af2._openfold.model.outer_product_mean import (
    OuterProductMean as OFOPM,
)

p = argparse.ArgumentParser()
p.add_argument("--lengths", type=int, nargs="+", default=[256, 384, 512])
p.add_argument("--rows", type=int, nargs="+", default=[2, 1])
p.add_argument("--dm", type=int, nargs="+", default=[256, 64])
p.add_argument("--backends", nargs="+", default=["pytorch", "cuda"])
p.add_argument("--reps", type=int, default=7)
a = p.parse_args()
dev = "cuda"
torch.autograd.graph.set_override_stale_capture_stream(True)


def graph_ms(fn, n=30):
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(n):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / n


def stats(x, ref):
    x, ref = x.double().flatten(), ref.double().flatten()
    rms = ((x - ref) ** 2).mean().sqrt() / ref.pow(2).mean().sqrt()
    cos = torch.dot(x, ref) / (x.norm() * ref.norm())
    return (
        f"relrms {rms.item():.3e} max {(x - ref).abs().max().item():.2e} (|ref| "
        f"max {ref.abs().max().item():.2e}) cos {cos.item():.6f}"
    )


for dm in a.dm:
    for L in a.lengths:
        for S in a.rows:
            torch.manual_seed(0)
            opm = OFOPM(dm, 128, 32, eps=1e-3).to(dev)
            with (
                torch.no_grad()
            ):  # the out-projection is zero-initialised ("final"): make it a real one
                for q in opm.parameters():
                    q.copy_(
                        torch.randn_like(q)
                        * (0.5 / q.shape[-1] ** 0.5 if q.dim() == 2 else 0.1)
                    )
            m = (torch.randn(1, S, L, dm, device=dev) * 2).requires_grad_(True)
            mask = torch.ones(1, S, L, device=dev)
            mask[:, :, L - 7 :] = 0
            mask[:, 1:, : L // 3] = 0 if S > 1 else 1
            ct = torch.randn(1, L, L, 128, device=dev)
            # fp64 reference
            ref = OFOPM(dm, 128, 32, eps=1e-3).to(dev).double()
            ref.load_state_dict({k: v.double() for k, v in opm.state_dict().items()})
            m64 = m.detach().double().requires_grad_(True)
            o64 = ref(m64, mask.double())
            g64 = torch.autograd.grad(o64, [m64, *ref.parameters()], ct.double())
            names = [n for n, _ in ref.named_parameters()]
            print(f"== d_msa {dm} S {S} L {L}", flush=True)
            runs = {}
            for be in a.backends:
                orig = connect.opm_backend_for
                connect.opm_backend_for = lambda d, b, rows=1, be=be: be.split(":")[0]
                try:
                    mod = OFOPM(dm, 128, 32, eps=1e-3).to(dev)
                    mod.load_state_dict(opm.state_dict())
                    engine, taken = connect._engine_opm(mod, "cuda")
                    fwd = connect._opm_forward(engine, torch.bfloat16)
                finally:
                    connect.opm_backend_for = orig
                mm = m.detach().clone().requires_grad_(True)
                try:
                    out = fwd(mm, mask)
                    gr = torch.autograd.grad(out, [mm, *mod.parameters()], ct)
                except Exception as exc:
                    print(
                        f"  {be:8s} FAILED {type(exc).__name__}: {str(exc)[:200]}",
                        flush=True,
                    )
                    continue
                mod.requires_grad_(
                    False
                    # a design run descends the sequence only: timing without weight
                    # gradients
                )
                print(f"  {be:8s} (took {taken}) out {out.dtype} {stats(out, o64)}")
                print(f"           dm   {stats(gr[0], g64[0])}")
                for n, g, r in zip(names, gr[1:], g64[1:]):
                    print(f"           d{n:22s} {stats(g, r)}")

                def f_fwd(fwd=fwd, mm=mm):
                    with torch.no_grad():
                        fwd(mm, mask)

                ns = int(be.split(":")[1]) if ":" in be else None

                def f_fb(fwd=fwd, mm=mm, mod=mod, ns=ns):
                    if ns is not None:
                        from foldjet_engine.kernels.outer_product_mean import small_s

                        small_s.NSPLIT = ns
                    torch.autograd.grad(fwd(mm, mask), [mm], ct)

                runs[be] = (f_fwd, f_fb)
            res = {be: ([], []) for be in runs}
            for r in range(a.reps + 1):
                for be, (ff, fb) in runs.items():  # alternating, per repetition
                    res[be][0].append(graph_ms(ff))
                    res[be][1].append(graph_ms(fb))
            for be, (x, y) in res.items():
                x, y = x[1:], y[1:]  # cold dropped
                print(
                    f"  {be:8s} fwd {statistics.median(x):.4f} ms "
                    f"({min(x):.4f}-{max(x):.4f})   fwd+bwd(dm only) "
                    f"{statistics.median(y):.4f} ms ({min(y):.4f}-{max(y):.4f})",
                    flush=True,
                )
            del runs, res
