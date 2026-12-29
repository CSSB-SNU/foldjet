"""AlphaFold-2 MSA row attention (pair bias) as the design step runs it (fp32 stream,
1-2 MSA rows): upstream (OpenFold port, fp32) against
the engine's ``cuda`` module with its own pair bias and with the fused pair-bias pass;
accuracy of the update, ``dm`` and ``dz`` against fp64
and same-process alternating CUDA-graph timing (fwd, fwd+bwd w.r.t. m and z).
usage: af2_msa_ab.py --lengths 256 512 --rows 2 --dm 256 [--reps 5]"""

import argparse
import importlib
import statistics

import torch

connect = importlib.import_module("foldjet.design.models.af2.connect")
from foldjet.design.models.af2._openfold.model.msa import (
    MSARowAttentionWithPairBias as OFRow,
)

p = argparse.ArgumentParser()
p.add_argument("--lengths", type=int, nargs="+", default=[256, 512])
p.add_argument("--rows", type=int, nargs="+", default=[2])
p.add_argument("--dm", type=int, nargs="+", default=[256])
p.add_argument(
    "--variants", nargs="+", default=["upstream", "engine_ref", "engine_fused"]
)
p.add_argument("--reps", type=int, default=5)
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
    heads, chid = 8, dm // 8
    for L in a.lengths:
        for S in a.rows:
            torch.manual_seed(0)
            up = OFRow(dm, 128, chid, heads).to(dev)
            with torch.no_grad():
                for q in up.parameters():
                    q.copy_(
                        torch.randn_like(q)
                        * (0.7 / q.shape[-1] ** 0.5 if q.dim() == 2 else 0.1)
                    )
            m = (torch.randn(1, S, L, dm, device=dev) * 1.5).requires_grad_(True)
            z = (torch.randn(1, L, L, 128, device=dev) * 2 + 0.5).requires_grad_(True)
            mask = torch.ones(1, S, L, device=dev)
            mask[:, :, L - 7 :] = 0
            ct = torch.randn(1, S, L, dm, device=dev)
            for q in up.parameters():
                q.requires_grad_(False)  # a design run descends the sequence only
            ref = OFRow(dm, 128, chid, heads).to(dev).double()
            ref.load_state_dict({k: v.double() for k, v in up.state_dict().items()})
            m64, z64 = (
                m.detach().double().requires_grad_(True),
                z.detach().double().requires_grad_(True),
            )
            o64 = ref(m64, z64, mask.double())
            g64 = torch.autograd.grad(o64, [m64, z64], ct.double())
            print(f"== d_msa {dm} S {S} L {L}", flush=True)
            runs = {}
            for var in a.variants:
                mm, zz = (
                    m.detach().clone().requires_grad_(True),
                    z.detach().clone().requires_grad_(True),
                )
                try:
                    if var == "upstream":
                        fwd = lambda mm, zz: up(mm, zz, mask)
                    else:
                        blk = type("B", (), {"msa_att_row": up})()
                        engine, taken = connect._engine_msa_op(
                            blk, "msa_att_row", "cuda"
                        )
                        engine.update_only = True
                        if var == "engine_ref":
                            engine._fused_bias_refusal = lambda pair: "off"
                        key = mask.bool()

                        def fwd(mm, zz, engine=engine, key=key):
                            return engine(mm.to(torch.bfloat16), zz, key).to(mm.dtype)

                    out = fwd(mm, zz)
                    gr = torch.autograd.grad(out, [mm, zz], ct)
                except Exception as exc:
                    print(
                        f"  {var:13s} FAILED {type(exc).__name__}: {str(exc)[:300]}",
                        flush=True,
                    )
                    continue
                print(f"  {var:13s} out {stats(out, o64)}")
                print(f"                dm {stats(gr[0], g64[0])}")
                print(f"                dz {stats(gr[1], g64[1])}")

                def f_fwd(fwd=fwd, mm=mm, zz=zz):
                    with torch.no_grad():
                        fwd(mm, zz)

                def f_fb(fwd=fwd, mm=mm, zz=zz):
                    torch.autograd.grad(fwd(mm, zz), [mm, zz], ct)

                runs[var] = (f_fwd, f_fb)
            res = {v: ([], []) for v in runs}
            for r in range(a.reps + 1):
                for v, (ff, fb) in runs.items():
                    res[v][0].append(graph_ms(ff))
                    res[v][1].append(graph_ms(fb))
            for v, (x, y) in res.items():
                x, y = x[1:], y[1:]
                print(
                    f"  {v:13s} fwd {statistics.median(x):.4f} ms "
                    f"({min(x):.4f}-{max(x):.4f})   fwd+bwd "
                    f"{statistics.median(y):.4f} ms ({min(y):.4f}-{max(y):.4f})",
                    flush=True,
                )
            del runs, res
