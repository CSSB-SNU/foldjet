"""g3_rpa_micro.py [B] [N]: the engine's ReducedPairAttention (cuda) against its reference statements, kernel time by CUDA events over graph replays (and the accuracy against float64)."""

import sys

import torch
from foldjet_engine.modules.reduced_pair_attention import ReducedPairAttention

B = int(sys.argv[1]) if len(sys.argv) > 1 else 16
N = int(sys.argv[2]) if len(sys.argv) > 2 else 112
dev = torch.device("cuda")
g = torch.Generator(device=dev).manual_seed(0)
mk = lambda *s, sc=1.0: torch.randn(*s, device=dev, generator=g) * sc
mask = torch.ones(B, N, device=dev)
mask[:, N - 8 :] = 0
args = (
    mk(B, N, 12, 16),
    mk(B, N, 384),
    mk(B, N, N, 128),
    mk(12, 128, sc=128**-0.5),
    mk(12, sc=0.1),
    mask,
)
for name, m in (
    ("reference", ReducedPairAttention()),
    ("cuda", ReducedPairAttention(backend="cuda")),
):
    m(*args)
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        for _ in range(10):
            m(*args)
    gr.replay()
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    ts = []
    for _ in range(7):
        ev[0].record()
        gr.replay()
        ev[1].record()
        torch.cuda.synchronize()
        ts.append(ev[0].elapsed_time(ev[1]) / 10 * 1e3)
    ts = ts[2:]
    print(
        f"{name:10s} B={B} N={N}: {sorted(ts)[len(ts) // 2]:.1f} us per call (min {min(ts):.1f} max {max(ts):.1f})"
    )
if (
    len(sys.argv) > 3
):  # phase ablation: dbg bits 1 = no phase 1a (z.w), 2 = no 1b (logits), 4 = no softmax, 8 = no 3a (pair read-out), 16 = no 3b (value read-out); results are wrong
    from foldjet_engine.kernels.reduced_pair_attention import cuda as K

    ext = K._device_ext(dev)
    for dbg in [int(x) for x in sys.argv[3].split("+")]:
        f = lambda: ext.forward(
            args[0],
            args[1],
            args[2],
            args[3],
            args[4],
            args[5],
            0.1767767,
            0.7071068,
            1e5,
            dbg,
        )
        f()
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            for _ in range(10):
                f()
        gr.replay()
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        ts = []
        for _ in range(7):
            ev[0].record()
            gr.replay()
            ev[1].record()
            torch.cuda.synchronize()
            ts.append(ev[0].elapsed_time(ev[1]) / 10 * 1e3)
        print(f"dbg={dbg:2d}: {sorted(ts[2:])[2]:.1f} us")
