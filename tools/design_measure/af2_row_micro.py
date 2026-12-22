# ruff: noqa
"""Micro A/B of the shallow-row attention core: the module's own statements (``_attend``) against the fused kernel
(``kernels.msa_attention.row_small``), forward and forward+backward, CUDA-graph timing, same process, alternating, per call (us).
usage: af2_row_micro.py [L ...]   (S = 2 rows, 8 heads of 32, bf16)"""
import sys, torch
from foldjet_engine.modules import MSARowAttentionWithPairBias as R
from foldjet_engine.kernels.msa_attention import row_small

def graph_time(fn, reps=9, inner=50):
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(inner): fn()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) * 1000 / inner)
    ts = sorted(ts[2:]); return ts[len(ts) // 2], ts[0], ts[-1]

torch.manual_seed(0)
mod = R(256, 128, 8, p_drop=0.0, master_weights=True, backend="cuda").cuda()
for S in (2,):
    for L in [int(a) for a in sys.argv[1:]] or [256, 384, 512]:
        q, k, v = ((torch.randn(1, S, L, 8, 32, device="cuda")).bfloat16().requires_grad_(True) for _ in range(3))
        bias = (torch.randn(1, 1, 8, L, L, device="cuda") * 2).bfloat16().requires_grad_(True)
        mask = torch.ones(1, S, L, dtype=torch.bool, device="cuda"); mask[:, :, L - 5:] = False
        x = torch.randn(1, S, L, 256, device="cuda").bfloat16()
        kb = torch.where(mask, 0.0, -1e9)
        go = torch.randn(1, S, L, 8, 32, device="cuda").bfloat16()
        def ref_core(q, k, v, bias):   # the module's statements for the core, as _attend does them (fp32 acc)
            logits = torch.einsum("brqhd,brkhd->brhqk", q.float(), k.float()) + kb[:, :, None, None, :] + bias.float()
            return torch.einsum("brhqk,brkhd->brqhd", logits.softmax(-1), v.float()).to(torch.bfloat16)
        for name, core in (("module statements", ref_core), ("row_small", lambda q, k, v, b: row_small.attention(q, k, v, kb, b))):
            fwd = lambda: core(q, k, v, bias)
            def fb():
                o = core(q, k, v, bias)
                torch.autograd.grad(o, [q, k, v, bias], go)
            print(f"S={S} L={L} {name:18s} fwd {graph_time(fwd)[0]:8.1f} us   fwd+bwd {graph_time(fb)[0]:8.1f} us   (fwd min/max {graph_time(fwd)[1]:.1f}/{graph_time(fwd)[2]:.1f})", flush=True)
