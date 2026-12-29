"""af2_col_micro.py [L=256] [S=2]: what a fused shallow column-attention core can save.
The engine MSAColumnAttention (pytorch backend: the
module's own statements, the same ones the connector would run around a kernel core)
fwd+bwd in a CUDA graph, bf16 activation, fp32 masters, frozen
weights: (a) as it is, (b) with the attention core replaced by 'o = v' (no logits /
softmax / mask / einsums: the floor a fused core
could reach, which is the module minus its core).  Alternating same-process A/B."""

import sys

import torch
from foldjet_engine.modules.msa import MSAColumnAttention

L = int(sys.argv[1]) if len(sys.argv) > 1 else 256
S = int(sys.argv[2]) if len(sys.argv) > 2 else 2
dev = "cuda"


def graph(fn):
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


def t(g, reps=50):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(reps):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / reps * 1e3


torch.manual_seed(0)
m = MSAColumnAttention(
    256, 8, 32, p_drop=0.0, master_weights=True, backend="pytorch"
).to(dev)
with torch.no_grad():
    for p in m.parameters():
        p.copy_(torch.randn_like(p) * 0.1)
for p in m.parameters():
    p.requires_grad_(False)
m.update_only = True
msa0 = torch.randn(1, S, L, 256, device=dev).to(torch.bfloat16)
mask = torch.ones(1, S, L, dtype=torch.bool, device=dev)
cot = torch.randn_like(msa0)


def make(floor):
    x = msa0.clone().requires_grad_(True)
    orig = m._attend

    def attend_floor(xx, mk, bias):
        B, R, K, _ = xx.shape
        value = m.to_value(xx)
        query, key = m.to_query(xx), m.to_key(xx)
        o = value + 0 * (
            query + key
        )  # keeps the three projections' launches, drops logits / softmax / einsums
        from foldjet_engine.modules.msa import sigmoid_gate

        return m.to_out(sigmoid_gate(m.to_gate(xx), o))

    def step():
        x.grad = None
        m._attend = attend_floor if floor else orig
        y = m(x, mask)
        y.backward(cot)

    return graph(step)


ga, gb = make(False), make(True)
ra, rb = [], []
for _ in range(7):
    ra.append(t(ga))
    rb.append(t(gb))
ra, rb = sorted(ra[2:]), sorted(rb[2:])
print(
    f"COL L={L} S={S}: module fwd+bwd {ra[len(ra) // 2]:.1f} us "
    f"({ra[0]:.0f}-{ra[-1]:.0f}); minus its core {rb[len(rb) // 2]:.1f} us "
    f"({rb[0]:.0f}-{rb[-1]:.0f}): the core's statements cost "
    f"{ra[len(ra) // 2] - rb[len(rb) // 2]:.1f} us per call",
    flush=True,
)
