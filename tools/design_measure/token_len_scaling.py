"""CUDA-graph time of one TokenDiTProtenix (H100 inference block) call at L = 128..512
(multiples of 128) for A samples: the upper bound of what a 64-row tail tile
could save (ideal time at L%128==64 = the mean of its neighbours)."""

import sys

import torch
from foldjet_engine.modules.token_dit import TokenDiTProtenix

A = int(sys.argv[1]) if len(sys.argv) > 1 else 8
dev = "cuda"
g = torch.Generator(device=dev).manual_seed(0)
m = (
    TokenDiTProtenix(d_single=768, d_cond=384, d_pair=128, n_head=16, backend="cuda")
    .to(dev)
    .to(torch.bfloat16)
    .eval()
)
res = {}
for L in (128, 192, 256, 384, 512):
    try:
        inp = m.make_inputs(
            length=L,
            samples=A,
            depth=None,
            dtype=torch.bfloat16,
            device=dev,
            generator=g,
        )
        with torch.no_grad():
            for _ in range(3):
                m(**inp)
            torch.cuda.synchronize()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                m(**inp)
            gr.replay()
            torch.cuda.synchronize()
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            for _ in range(100):
                gr.replay()
            b.record()
            torch.cuda.synchronize()
        res[L] = a.elapsed_time(b) / 100
        print(f"TLS A={A} L={L} {res[L] * 1e3:.1f} us backend={m.backend}", flush=True)
    except Exception as e:
        print(f"TLS A={A} L={L} refused/failed: {repr(e)[:160]}", flush=True)
for lo, mid, hi in ((128, 192, 256), (256, 320, 384), (384, 448, 512)):
    if lo in res and hi in res:
        print(
            f"TLS ideal L={mid}: {0.5 * (res[lo] + res[hi]) * 1e3:.1f} us vs "
            f"padded-to-{hi} {res[hi] * 1e3:.1f} us -> "
            f"{res[hi] / (0.5 * (res[lo] + res[hi])):.2f}x"
        )
