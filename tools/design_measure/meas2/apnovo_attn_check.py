"""Self-attention kernel check and timing of the engine ``apnovo_step`` (CUDA-core
kernel vs the tensor-core launch shapes): error against a float64 reference and
graph-replayed time per call."""

import torch
from foldjet_engine.kernels import apnovo_step as K
from foldjet_engine.modules.apnovo.model import attention


def rms(a, ref):
    return float(
        (a.double() - ref.double()).pow(2).mean().sqrt()
        / ref.double().pow(2).mean().sqrt().clamp_min(1e-12)
    )


def mx(a, ref):
    return float((a.double() - ref.double()).abs().max())


B, H, D = 1, 8, 32
scale = D**-0.5
low = torch.finfo(torch.bfloat16).min
for length in (64, 128, 256, 384, 512):
    g = torch.Generator(device="cuda").manual_seed(2)
    mask = torch.ones(B, length, device="cuda")
    mask[:, length - 20 :] = 0
    kbias = torch.where(mask > 0, 0.0, low).to(torch.bfloat16)[:, None, None, :]
    pair = (torch.randn(B, H, length, length, device="cuda", generator=g) * 2).to(
        torch.bfloat16
    )
    bias = (pair + kbias).contiguous()
    p = torch.randn(B, length, 4, H, D, device="cuda", generator=g)
    q, k, v, gate = (p[:, :, i] for i in range(4))
    avg = attention(
        q.double().to(torch.bfloat16).double(),
        k.to(torch.bfloat16).double(),
        v.to(torch.bfloat16).double(),
        pair.double() + kbias.double(),
        mask.double(),
        scale,
    )
    ref = avg.double().to(torch.bfloat16).double() * torch.sigmoid(gate.double())
    old = K.attn_self(p, bias, scale, 0).view(B, length, H, D)
    new = K.attn_self(p, bias, scale, 1).view(B, length, H, D)
    for c in (2, 3, 4):
        alt = K.attn_self(p, bias, scale, c).view(B, length, H, D)
        print(
            f"   cfg{c - 1} rms {rms(alt, ref):.3e} max {mx(alt, ref):.3e}", flush=True
        )
    print(
        f"L={length} rms old {rms(old, ref):.3e} new {rms(new, ref):.3e} | max old "
        f"{mx(old, ref):.3e} new {mx(new, ref):.3e} | new-vs-old max "
        f"{mx(new, old):.3e} finite {bool(torch.isfinite(new).all())}",
        flush=True,
    )
    for name, flag in (("old", 0), ("c0", 1), ("c1", 2), ("c2", 3), ("c3", 4)):
        for _ in range(5):
            K.attn_self(p, bias, scale, flag)
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            for _ in range(50):
                K.attn_self(p, bias, scale, flag)
        s, e = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        gr.replay()
        torch.cuda.synchronize()
        s.record()
        for _ in range(20):
            gr.replay()
        e.record()
        torch.cuda.synchronize()
        print(f"   {name}: {s.elapsed_time(e) / 1000 * 1000:.2f} us/call", flush=True)
