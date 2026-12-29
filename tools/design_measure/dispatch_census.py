"""dispatch_census.py ARGS...: foldjet CLI with a TorchDispatchMode recording every ATen
op (name, shapes, bytes, innermost module classes) with cuda-event timing.
Window: skip DC_SKIP ops, record DC_N ops (defaults 400000 / 150000), then print
rankings at exit. Run the eager path (config runtime.off = ["sampler", "hostfree", "aegraph"], FOLDJET_CONFIG=<toml>)."""

import atexit
import collections
import os
import sys

import torch
from torch.utils._python_dispatch import TorchDispatchMode

SKIP = int(os.environ.get("DC_SKIP", "400000"))
N = int(os.environ.get("DC_N", "150000"))
import threading

rec = []
cnt = [0]
_tl = threading.local()


class _S:
    def __getattr__(self, k):
        if not hasattr(_tl, "s"):
            _tl.s = []
        return getattr(_tl.s, k)

    def __getitem__(self, i):
        if not hasattr(_tl, "s"):
            _tl.s = []
        return _tl.s[i]

    def __bool__(self):
        return bool(getattr(_tl, "s", []))


stack = _S()
torch.nn.modules.module.register_module_forward_pre_hook(
    lambda m, a: stack.append(type(m).__name__)
)
torch.nn.modules.module.register_module_forward_hook(
    lambda m, a, o: (stack.pop() if stack else None, None)[1]
)


def nbytes(x):
    return sum(
        t.numel() * t.element_size()
        for t in torch.utils._pytree.tree_leaves(x)
        if isinstance(t, torch.Tensor)
    )


class M(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        cnt[0] += 1
        if (
            cnt[0] <= SKIP
            or cnt[0] > SKIP + N
            or torch.cuda.is_current_stream_capturing()
        ):
            return func(*args, **kwargs)
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        out = func(*args, **kwargs)
        b.record()
        shapes = tuple(
            tuple(t.shape)
            for t in torch.utils._pytree.tree_leaves(args)
            if isinstance(t, torch.Tensor)
        )[:3]
        rec.append(
            (
                str(func),
                shapes,
                nbytes(args) + nbytes(out),
                tuple(stack[-3:]),
                a,
                b,
                cnt[0],
            )
        )
        return out


mode = M()
mode.__enter__()
_orig_run = threading.Thread.run


def _run(self):
    with M():
        return _orig_run(self)


threading.Thread.run = _run


def done():
    mode.__exit__(None, None, None)
    torch.cuda.synchronize()
    rows = [
        (f, sh, by, st, a.elapsed_time(b) * 1e3, i) for f, sh, by, st, a, b, i in rec
    ]
    tot = sum(r[4] for r in rows)
    print(f"DC total dispatched {cnt[0]}")
    print(
        f"DC ops={len(rows)} summed op time {tot / 1e3:.1f} ms (event spans incl. "
        "launch gaps)"
    )
    by_op = collections.defaultdict(lambda: [0.0, 0, 0])
    by_mod = collections.defaultdict(lambda: [0.0, 0])
    by_site = collections.defaultdict(lambda: [0.0, 0, 0])
    for f, sh, by, st, us, i in rows:
        a = by_op[f]
        a[0] += us
        a[1] += 1
        a[2] += by
        m = by_mod[st[-1] if st else "-"]
        m[0] += us
        m[1] += 1
        s = by_site[(st[-1] if st else "-", f, sh[:2])]
        s[0] += us
        s[1] += 1
        s[2] += by
    for f, (us, n, by) in sorted(by_op.items(), key=lambda x: -x[1][0])[:25]:
        print(
            f"DC op {us / 1e3:9.2f} ms {100 * us / tot:5.1f}% n={n:7d} "
            f"avgGB/s={by / max(us, 1e-9) / 1e3:7.1f} {f}"
        )
    for m, (us, n) in sorted(by_mod.items(), key=lambda x: -x[1][0])[:25]:
        print(f"DC mod {us / 1e3:9.2f} ms {100 * us / tot:5.1f}% n={n:7d} {m}")
    for (m, f, sh), (us, n, by) in sorted(by_site.items(), key=lambda x: -x[1][0])[:45]:
        print(
            f"DC site {us / 1e3:8.2f} ms {100 * us / tot:5.1f}% n={n:6d} {m} {f} {sh}"
        )
    # op chain of the busiest module: consecutive op names inside its first recorded
    # call
    top = sorted(by_mod.items(), key=lambda x: -x[1][0])[:6]
    for m, _ in top:
        seq = [
            (r[0].replace("aten.", ""), r[4])
            for r in rows
            if (r[3][-1] if r[3] else "-") == m
        ][:60]
        print(f"DC chain {m}: " + " ".join(f"{n}[{u:.0f}us]" for n, u in seq))


atexit.register(done)
sys.argv = ["foldjet"] + sys.argv[1:]
from foldjet.cli import console

sys.exit(console())
