"""rfd_graph_ab.py: same-process alternating A/B of the RFD4 native sampler, CUDA-graph
timing (the trunk replays one captured graph).

arm "old" = the tree before the glue work (static_weights() off at the capture, the pair
update's write and the pair transition's
weight forms as before), arm "new" = the tree as is.  Each rep: ``sample_one`` of one
design (60 steps, 180 trunk passes) per
bucket length, timed with CUDA events + host wall; arms alternate (old, new, old, new,
...) with fresh graphs per arm.
usage: rfd_graph_ab.py WEIGHTS SPEC [REPS] [BUCKETS] [ARMS]; ARMS (default old,new; also nostep, x:NAME=value)
"""

import dataclasses
import statistics
import sys
import time
from pathlib import Path

import torch

from foldjet.design.generation import rfd4_native as R
from foldjet.design.generation.native import parse_design_spec
from foldjet.utils.seed import seed_all

weights, spec = Path(sys.argv[1]), Path(sys.argv[2])
reps = int(sys.argv[3]) if len(sys.argv) > 3 else 7
buckets = [int(b) for b in (sys.argv[4] if len(sys.argv) > 4 else "192,256").split(",")]

import importlib

M = importlib.import_module("foldjet_engine.modules.rfd4")
from foldjet_engine.kernels.rfd4_pair_transition.cuda import ops as PT

# ----------------------------------------------------------------------------
# the "old" implementations
_new_forward_cuda = M.RFD4PairUpdate._forward_cuda
_new_pair_projection = M.RFD4PairUpdate._pair_projection
_new_pair_transition = PT.pair_transition
_new_fwd_eval = (
    PT._fwd_eval.__wrapped__ if hasattr(PT._fwd_eval, "__wrapped__") else None
)


def _old_pair_projection(self, s, mask):
    ln, lin = self.layer_norm_in, self.linear_x
    params = (ln.weight, ln.bias, lin.weight)
    if (
        torch.is_grad_enabled()
        and s.dtype == torch.bfloat16
        and mask.dtype == torch.bool
        and lin.bias is None
        and all(p is not None and p.dtype == torch.float32 for p in params)
        and s.shape[-1] % 8 == 0
        and s.shape[-1] <= 2048
    ):
        from foldjet_engine.kernels.rfd4_seqfeat.cuda.ops import ln_linear

        return ln_linear(s, mask, ln.weight, ln.bias, lin.weight, ln.eps)
    return lin(ln(s * mask[..., None]))


def _old_forward_cuda(self, s, z, mask):
    from foldjet_engine.kernels.rfd4_pair_transition.cuda.ops import pair_transition

    z = z.to(torch.bfloat16)
    out = None
    assert not self.config.bidir_trimul
    z, pair_mask = self._write(s, z, mask)
    out = self.tri_mult_out(z.to(torch.bfloat16), mask)
    z = self.tri_mult_in(out, mask)
    t = self.transition_out
    return pair_transition(
        z,
        pair_mask,
        t.layer_norm.weight,
        t.layer_norm.bias,
        t.linear_1.weight,
        t.linear_1.bias,
        t.linear_2.weight,
        t.linear_2.bias,
        t.layer_norm.eps,
    )


def _old_pair_transition(z, m, gamma, beta, w1, b1, w2, b2, eps=1e-5):
    assert not torch.is_grad_enabled()
    shape = z.shape
    z2 = z.reshape(-1, shape[-1]).contiguous()
    m1 = m.reshape(-1).to(torch.float32).contiguous()
    g, bt, bb1, bb2 = (
        gamma.float().contiguous(),
        beta.float().contiguous(),
        b1.float().contiguous(),
        b2.float().contiguous(),
    )
    w2b = w2.to(torch.bfloat16).contiguous()
    wp, uv, *_ = PT._ext().lnf_prep(
        w1.contiguous(), g, bt, bb1, False, w1.new_empty((0,))
    )
    live, dead = PT._live(m1)
    r = PT._ext().lnf(
        z2, wp, uv, m1, float(eps), False, g, bt, PT.LNF_VAR, live, PT._NOLIVE(z2)
    )[0]
    out = PT._ext().res_mask_swp(r, w2b, bb2, z2, m1, live, PT._fold(dead))
    if PT.SKIP and not PT.FOLD_DEAD:
        PT._ext().zero_dead(dead, out, PT._NOLIVE(z2))
    return out.view(shape)


TOK = importlib.import_module("foldjet_engine.kernels.rfd4_token.cuda.ops")
MSK = importlib.import_module(
    "foldjet_engine.kernels.trimul_inproj.cuda.h100_b200style_mskip"
)
_new_bf16_flat = TOK.bf16_flat
import types

from foldjet.config import get_config

_cfg = get_config()
_new_glue = R.step_glue
_no_glue = types.SimpleNamespace(
    serves=lambda *a, **k: False, serves_step=lambda *a, **k: False
)


def arm(name):
    """letters: w = pair write (row kernel + GEMM + one pass over z), p = one skip plan
    + one live-block list per trunk pass, &
    weight forms, c = the token block's bf16 weights a cached form under capture; "old"
    = none, "new" = all

    Arms "nostep" = "new" with design.rfd4.step_fuse False (the PyTorch statements for the
    sampler step); "x:<NAME>=<value>[,...]" = "new" with those engine switches set
    (foldjet_engine._switches, not the process environment) while that arm runs; every
    other arm clears the switches named by any x: arm."""
    from foldjet import config as C
    from foldjet_engine import _switches

    for kv in XENV:
        _switches.set(kv, None)
    if name.startswith("x:"):
        for kv in name[2:].split(","):
            if kv:
                k, _, v = kv.partition("=")
                _switches.set(k, v)
        name = "new"
    C.set_config(
        dataclasses.replace(
            _cfg,
            design=dataclasses.replace(
                _cfg.design,
                rfd4=dataclasses.replace(
                    _cfg.design.rfd4, step_fuse=name != "nostep"
                ),
            ),
        )
    )
    if name == "nostep":
        name = "new"
    on = set("wcptn") if name == "new" else (set() if name == "old" else set(name))
    if "w" in on:
        M.RFD4PairUpdate._forward_cuda = _new_forward_cuda
        M.RFD4PairUpdate._pair_projection = _new_pair_projection
    else:
        M.RFD4PairUpdate._forward_cuda = _old_forward_cuda
        M.RFD4PairUpdate._pair_projection = _old_pair_projection
    PT.pair_transition = _new_pair_transition if "t" in on else _old_pair_transition
    MSK.SHARE = PT.SHARE_LIVE = "p" in on
    R.step_glue = _new_glue if "n" in on else _no_glue
    TOK.bf16_flat = (
        _new_bf16_flat
        if "c" in on
        else (lambda segs, split=None, static=False: _new_bf16_flat(segs, split, False))
    )


dev = torch.device("cuda")
backend = R.NativeRFD4Backend()
task = parse_design_spec(
    spec,
    model="rfd4",
    weights=weights,
    out_dir=Path("/tmp/rfd_ab_unused"),
    num_designs=1,
    seed=0,
)
backend.load(weights, dev)
tlen = backend.target_length(task)
print(f"AB target_len={tlen} buckets={buckets} reps={reps}", flush=True)

arms = (sys.argv[5] if len(sys.argv) > 5 else "old,new").split(",")
XENV = {
    kv.partition("=")[0]
    for a in arms
    if a.startswith("x:")
    for kv in a[2:].split(",")
    if kv
}
XENV = {kv.partition("=")[0] for a in arms if a.startswith("x:") for kv in a[2:].split(",") if kv}
graphs = {a: {} for a in arms}
times = {(a, b): [] for a in arms for b in buckets}
outs = {}
for rep in range(reps + 2):
    for a in arms:
        arm(a)
        backend._trunk_graphs = graphs[a]
        for b in buckets:
            binder_len = b - tlen - 8
            seed_all(1234 + b)
            torch.cuda.synchronize()
            e0, e1 = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            t0 = time.perf_counter()
            e0.record()
            d = backend.sample_one(
                task, design_idx=0, binder_len=binder_len, bucket_len=b, device=dev
            )
            e1.record()
            torch.cuda.synchronize()
            wall = (time.perf_counter() - t0) * 1e3
            times[(a, b)].append((e0.elapsed_time(e1), wall))
            outs[(a, b)] = d.coords_ca
    print(
        f"AB rep {rep} "
        + " ".join(
            f"{a}/{b}={times[(a, b)][-1][0]:.1f}ms" for a in arms for b in buckets
        ),
        flush=True,
    )

print(
    "AB summary (cold + 2nd rep dropped; gpu = cuda-event ms per design of 60 steps "
    "/ 180 trunk passes, wall = host ms)"
)
for b in buckets:
    row = {}
    for a in arms:
        g = [t[0] for t in times[(a, b)][2:]]
        w = [t[1] for t in times[(a, b)][2:]]
        row[a] = statistics.median(g)
        print(
            f"AB bucket {b} arm {a}: gpu median {statistics.median(g):.2f} ms (min "
            f"{min(g):.2f} max {max(g):.2f}, n={len(g)}), wall median "
            f"{statistics.median(w):.2f} ms"
        )
    if len(arms) > 1:
        import numpy as np

        for a in arms:
            if a != arms[0]:
                diff = np.abs(outs[(arms[0], b)] - outs[(a, b)])
                print(
                    f"AB bucket {b} speedup {arms[0]}/{a} = {row[arms[0]] / row[a]:.3f}x; "
                    f"coords vs {arms[0]}: max {diff.max():.3f} A, mean {diff.mean():.4f} "
                    f"A, finite={bool(np.isfinite(outs[(a, b)]).all())}"
                )
