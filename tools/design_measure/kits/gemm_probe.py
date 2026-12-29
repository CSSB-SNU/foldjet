"""CUDA-graph timing of the ESM-C 6B pair-feed GEMM shapes (bf16, weights cycled over 40 distinct layers so each read comes from HBM) at several row counts."""

from __future__ import annotations

import torch
import torch.nn.functional as F

D, H = 2560, 6912
LAYERS = 40  # 40 x 157 MB > the 50 MB L2


def graph_time(fn, reps: int = 5, inner: int = 5) -> float:
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    res = []
    for _ in range(reps):
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        torch.cuda.synchronize()
        a.record()
        for _ in range(inner):
            g.replay()
        b.record()
        torch.cuda.synchronize()
        res.append(a.elapsed_time(b) / inner * 1e3 / LAYERS)  # us per layer
    res = res[1:]
    return sorted(res)[len(res) // 2]


def main() -> None:
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(0)
    shapes = {"qkv": (3 * D, D), "out": (D, D), "fc1": (2 * H, D), "fc2": (D, H)}
    w = {
        k: [
            torch.randn(n, kk, device=dev, dtype=torch.bfloat16, generator=g) * 0.02
            for _ in range(LAYERS)
        ]
        for k, (n, kk) in shapes.items()
    }
    for m in (84, 96, 128, 168, 199, 256):
        row = []
        for k, (n, kk) in shapes.items():
            x = torch.randn(m, kk, device=dev, dtype=torch.bfloat16, generator=g)

            def run(k=k, x=x):
                for wi in w[k]:
                    F.linear(x, wi)

            row.append(f"{k} {graph_time(run):6.1f}")
        # qkv as 3 GEMMs / one bmm
        x = torch.randn(m, D, device=dev, dtype=torch.bfloat16, generator=g)

        def three():
            for wi in w["qkv"]:
                for i in range(3):
                    F.linear(x, wi[i * D : (i + 1) * D])

        def bmm():
            for wi in w["qkv"]:
                torch.bmm(x.expand(3, m, D), wi.view(3, D, D).transpose(1, 2))

        row.append(f"qkv3x {graph_time(three):6.1f}")
        row.append(f"qkvbmm {graph_time(bmm):6.1f}")
        print(f"GEMM M={m:4d} us/layer: " + "  ".join(row), flush=True)


if __name__ == "__main__":
    main()
