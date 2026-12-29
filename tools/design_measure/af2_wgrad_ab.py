"""af2_wgrad_ab.py: engine AF2 pair modules, forward+backward as the design step runs
them (update only, bf16 activation, fp32 masters), with
the weights requiring grad (the old connected step) and not (a design run descends the
sequence only): same-process alternating CUDA-graph
A/B per module, kernel list of the weights-grad variant (aten ops with shapes), and the
pair gradient of both against each other.
usage: af2_wgrad_ab.py [L=256] [mods=triattn,trimul,transition]"""

import os
import sys

import torch
from foldjet_engine.modules.transition import TransitionAF2
from foldjet_engine.modules.triangle import (
    TriangleAttentionAF2,
    TriangleMultiplicationAF2,
)
from torch.profiler import ProfilerActivity, profile

L = int(sys.argv[1]) if len(sys.argv) > 1 else 256
MODS = (
    sys.argv[2]
    if len(sys.argv) > 2
    else "triattn_s,triattn_e,trimul_o,trimul_i,transition"
).split(",")
dev = "cuda"


def make(name):
    g = torch.Generator().manual_seed(1)
    if name.startswith("triattn"):
        m = TriangleAttentionAF2(
            128,
            4,
            d_hidden=128,
            starting=name.endswith("_s"),
            p_drop=0.0,
            backend="cuda",
        )
    elif name.startswith("trimul"):
        m = TriangleMultiplicationAF2(
            128, d_hidden=128, outgoing=name.endswith("_o"), p_drop=0.0, backend="cuda"
        )
    else:
        m = TransitionAF2(128, 4, backend="cuda")
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * (0.3 if p.dim() > 1 else 0.2))
    return m.to(dev)


def graph_ms(fn, reps=30):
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
    return g


def time_graph(g, reps=30):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(reps):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / reps


for name in MODS:
    m = make(name)
    x = (torch.randn(1, L, L, 128, device=dev) * 0.6).to(
        torch.bfloat16
    )  # bf16 activation, fp32 master weights (the connector)
    res = {}
    DY = torch.randn(1, L, L, 128, device=dev) * 0.1
    for wg in (True, False):
        for p in m.parameters():
            p.requires_grad_(wg)
        xi = x.clone().requires_grad_(True)
        dyc = DY

        def step():
            xi.grad = None
            args = (xi, None) if not name.startswith("transition") else (xi,)
            y = m(*args, residual=False)
            y.backward(dyc.to(y.dtype))

        try:
            res[wg] = (graph_ms(step), xi)
            res[wg][1].grad.zero_()
            res[wg][0].replay()
            torch.cuda.synchronize()
            res[(wg, "dx")] = res[wg][1].grad.clone()
        except Exception as e:
            print(f"AB {name}: wg={wg} failed {type(e).__name__}: {str(e)[:200]}")
            res[wg] = None
        if wg:
            xi2 = x.clone().requires_grad_(True)
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                record_shapes=True,
            ) as p:
                step()
                torch.cuda.synchronize()
            ev = [
                e
                for e in p.key_averages(group_by_input_shape=True)
                if e.device_time_total > 0 or e.self_device_time_total > 0
            ]
            ev.sort(key=lambda e: -e.self_device_time_total)
            for e in ev[: int(os.environ.get("TOPN", "30"))]:
                print(
                    f"AB   {name} kernel/op {e.self_device_time_total:8.1f} us "
                    f"n={e.count:3d} {e.key[:60]} {str(e.input_shapes)[:90]}"
                )
    if res.get(True) and res.get(False):
        ta, tb = [], []
        for _ in range(7):
            ta.append(time_graph(res[True][0]))
            tb.append(time_graph(res[False][0]))
        ta, tb = sorted(ta[2:]), sorted(tb[2:])
        dx = (res[(True, "dx")] - res[(False, "dx")]).abs().max().item()
        print(
            f"AB {name} L={L}: weights-grad {ta[len(ta) // 2] * 1e3:8.1f} us  frozen "
            f"{tb[len(tb) // 2] * 1e3:8.1f} us  "
            f"x{ta[len(ta) // 2] / tb[len(tb) // 2]:.3f}  (spread "
            f"{ta[0] * 1e3:.0f}-{ta[-1] * 1e3:.0f} / "
            f"{tb[0] * 1e3:.0f}-{tb[-1] * 1e3:.0f}) max|dx diff| {dx:.3e}",
            flush=True,
        )
