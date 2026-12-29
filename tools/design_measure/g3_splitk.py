# ruff: noqa: E501, T201
"""g3_splitk.py: fp32 Linear of the Genie 3 step shapes (M tokens x K -> N) as ONE cuBLAS GEMM against a split-K batched GEMM (S halves of K, summed): CUDA-graph replay time per call."""
import torch
import torch.nn.functional as F

dev = torch.device("cuda")
g = torch.Generator(device=dev).manual_seed(0)
SHAPES = [(1792, 1728, 384), (1792, 384, 384), (1792, 384, 192), (1792, 384, 384 + 192), (1632, 384, 384), (1632, 384, 1152), (1632, 1536, 384), (1792, 384, 128)]


def time_graph(fn, n=20):  # noqa: ANN001, ANN201
    fn()
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        for _ in range(n):
            fn()
    gr.replay()
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    ts = []
    for _ in range(7):
        ev[0].record()
        gr.replay()
        ev[1].record()
        torch.cuda.synchronize()
        ts.append(ev[0].elapsed_time(ev[1]) / n * 1e3)
    return sorted(ts[2:])[2]


def split(x, w, b, s):  # noqa: ANN001, ANN201
    m, k = x.shape
    n = w.shape[0]
    xs = x.view(m, s, k // s).transpose(0, 1)  # [S, M, K/S]
    ws = w.view(n, s, k // s).permute(1, 2, 0)  # [S, K/S, N]
    return torch.bmm(xs, ws).sum(0) + b


for m, k, n in SHAPES:
    x = torch.randn(m, k, device=dev, generator=g)
    w = torch.randn(n, k, device=dev, generator=g) * k**-0.5
    b = torch.randn(n, device=dev, generator=g)
    ref = F.linear(x, w, b)
    out = [f"M={m} K={k} N={n}: linear {time_graph(lambda: F.linear(x, w, b)):6.1f} us"]
    for s in (2, 3, 4, 6):
        if k % s:
            continue
        err = (split(x, w, b, s) - ref).abs().max().item()
        out.append(f"split{s} {time_graph(lambda s=s: split(x, w, b, s)):6.1f} (err {err:.1e})")
    print(" | ".join(out), flush=True)
