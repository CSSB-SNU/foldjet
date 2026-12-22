"""Time of the PXDesign smooth-LDDT term (Protenix _chunk_forward path) fwd+bwd vs the
engine SmoothLddtLoss, in one process, CUDA-graph-free event timing.
usage: px_loss_share.py N_ATOMS [SAMPLES]"""

import sys

import torch
from protenix.model.loss import SmoothLDDTLoss

N = int(sys.argv[1])
S = int(sys.argv[2]) if len(sys.argv) > 2 else 8
dev = "cuda"
torch.manual_seed(0)
gt = torch.cumsum(torch.randn(N, 3, device=dev) * 1.5, 0)
pred = (gt[None] + torch.randn(S, N, 3, device=dev) * 2).requires_grad_()
mask = torch.ones(N, device=dev)
lddt = SmoothLDDTLoss()


def px():
    pd = torch.cdist(pred, pred)
    td = torch.cdist(gt, gt)
    pm = mask[:, None] * mask[None, :]
    eye = torch.eye(N, device=dev)
    lm = (td < 15.0).float() * pm * (1 - eye)
    per = lddt._chunk_forward(pd, td, lm.bool().unsqueeze(-3))
    l = 1 - per.mean()
    l.backward()
    return l


from foldjet_engine.modules.smooth_lddt import SmoothLddtLoss

eng = SmoothLddtLoss(backend="cuda")


def en():
    l = eng(
        pred[:, None],
        gt[None],
        torch.zeros(1, N, dtype=torch.bool, device=dev),
        mask[None].bool(),
    )
    l.backward()
    return l


def t(f, n=20):
    for _ in range(3):
        pred.grad = None
        f()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    a.record()
    for _ in range(n):
        pred.grad = None
        f()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / n


# graph timing too
def g(f):
    pred.grad = None
    f()
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for _ in range(3):
            pred.grad = None
            f()
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    pred.grad = None
    with torch.cuda.graph(gr):
        f()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    gr.replay()
    torch.cuda.synchronize()
    a.record()
    for _ in range(50):
        gr.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / 50


print(
    f"LOSS N={N} S={S} eager px {t(px):.3f} ms engine {t(en):.3f} ms; values px "
    f"{px().item():.5f} engine {en().item():.5f}"
)
try:
    print(f"LOSS graph px {g(px):.3f} ms engine {g(en):.3f} ms")
except Exception as e:
    print("graph fail", repr(e)[:200])
