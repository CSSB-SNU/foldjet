"""Audit profile of the AF2 design step (BindCraft / BindCraft2): run the real CLI, then
at the first
``Hallucination.capture``:
 (a) run 3 eager steps, a 4th with forward hooks that record the first (args, kwargs) of
every call of the block ops per
     (op, input shapes) and how often it is called per step, with and without autograd;
 (b) time each recorded op alone inside a CUDA graph (forward only under no_grad,
forward+backward under autograd) -> per-op
     device ms per call, times calls per step = share of the step;
 (c) capture the step, replay the CUDA graph, profile 3 replays: kernel-name table,
device busy time, share per name class.
usage: af2_profile.py <foldjet design hallucinate ... args>   (exits after the
report)"""

import collections
import importlib
import os
import re
import sys

import torch
from torch.profiler import ProfilerActivity, profile

from foldjet.models.design.hallucination import loop as L

_conn = importlib.import_module("foldjet.models.design.models.af2.connect")
if os.environ.get(
    "AF2_RESIDUAL"
    # run the production step with this residual mode ("fp32": update-only
    # modules into an fp32 stream)
):
    import foldjet.models.design.models.af2 as _A2

    _orig_connect = _A2.connect
    _A2.connect = lambda model, **kw: _orig_connect(
        model, **{**kw, "residual": os.environ["AF2_RESIDUAL"]}
    )
_ab = os.environ.get(
    "AF2_BASE",
    "",
    # "1": the connector as it was before the shallow-MSA routes; "opm_only" /
    # "row_only": only that route is new
)
if _ab in ("1", "row_only"):
    _conn.opm_backend_for = lambda d, b, rows=1: "pytorch"
if _ab in ("1", "opm_only"):
    _conn.msa_backend_for = lambda rows, column=False: "pytorch"
if os.environ.get(
    "AF2_COLON"
    # the shallow column route ON (engine branch e-kaf3-column, col_small):
    # a column attention over <= 4 rows on "cuda"
):
    _mc = _conn.msa_backend_for
    _conn.msa_backend_for = lambda rows, column=False: (
        "cuda" if (column and rows <= 4) else _mc(rows, column=column)
    )
if os.environ.get(
    "AF2_COLOFF"
    # BASE for the column route: the column attention stays upstream, every
    # other route as in NEW
):
    _mb = _conn.msa_backend_for
    _conn.msa_backend_for = lambda rows, column=False: (
        "pytorch" if column else _mb(rows, column=column)
    )


def dev(e):
    return getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0.0))


CLS = [
    ("trimul", r"trimul|tri_mul|triangle_mul"),
    ("triattn", r"triattn|tri_att|triangle_att|flash|fmha|attn"),
    ("transition", r"transition"),
    ("opm", r"opm|outer"),
    ("ipa", r"ipa"),
    ("gemm", r"gemm|cutlass|xmma|cublas|nvjet|sgemm|wgmma"),
    ("softmax", r"softmax"),
    ("layernorm", r"layer_norm|layernorm|ln_"),
    (
        "elementwise",
        r"elementwise|vectorized|CatArray|copy|fill|Memcpy|Memset|reduce|index|gather|scatter|where|sigmoid|mul|add|clamp|cast|pow|sum|tanh|exp|log|sqrt|rsqrt|div|sub|neg|abs",
    ),
]


def cls(n):
    for c, p in CLS:
        if re.search(p, n, re.IGNORECASE):
            return c
    return "other"


LEAVES = {
    "msa_att_row",
    "msa_att_col",
    "msa_transition",
    "outer_product_mean",
    "pair_stack",
    "tri_mul_out",
    "tri_mul_in",
    "tri_att_start",
    "tri_att_end",
    "pair_transition",
    "ipa",
    "structure_module",
    "template_embedder",
    "input_embedder",
    "recycling_embedder",
    "extra_msa_embedder",
    "extra_msa_stack",
    "evoformer",
    "aux_heads",
    "template_pair_stack",
    "template_pointwise_att",
    "template_single_embedder",
    "template_pair_embedder",
}


def sig(x):
    if isinstance(x, torch.Tensor):
        return (tuple(x.shape), str(x.dtype))
    if isinstance(x, (list, tuple)):
        return tuple(sig(i) for i in x)
    if isinstance(x, dict):
        return tuple((k, sig(v)) for k, v in sorted(x.items()))
    return repr(x)[:30]


REC = {}  # key -> dict(args, kwargs, nograd, grad)


def hook_ops(model):
    hs = []
    for name, m in model.named_modules():
        last = name.split(".")[-1]
        if last not in LEAVES:
            continue
        parent = name.rsplit(".", 1)[0] if "." in name else ""
        stack = (
            "extra"
            if "extra_msa" in parent
            else ("evoformer" if "evoformer" in parent else "")
        )

        def hook(mod, args, kwargs, out, last=last, stack=stack, name=name):
            if torch.cuda.is_current_stream_capturing():
                return
            key = (stack, last, type(mod).__name__, sig(args), sig(kwargs))
            r = REC.get(key)
            if r is None:

                def snap(x):
                    if isinstance(x, torch.Tensor):
                        return x.detach().clone()
                    if isinstance(x, (list, tuple)):
                        return type(x)(snap(i) for i in x)
                    if isinstance(x, dict):
                        return {k: snap(v) for k, v in x.items()}
                    return x

                r = REC[key] = dict(
                    args=snap(args), kwargs=snap(kwargs), mod=mod, nograd=0, grad=0
                )
            r["grad" if torch.is_grad_enabled() else "nograd"] += 1

        hs.append(m.register_forward_hook(hook, with_kwargs=True))
    return hs


def flat_tensors(x):
    if isinstance(x, torch.Tensor):
        yield x
    elif isinstance(x, (list, tuple)):
        for i in x:
            yield from flat_tensors(i)
    elif isinstance(x, dict):
        for i in x.values():
            yield from flat_tensors(i)


def prep(x):
    if isinstance(x, torch.Tensor):
        y = x.detach().clone()
        return y.requires_grad_(True) if y.is_floating_point() else y
    if isinstance(x, (list, tuple)):
        return type(x)(prep(i) for i in x)
    if isinstance(x, dict):
        return {k: prep(v) for k, v in x.items()}
    return x


def graph_ms(fn, reps=20):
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
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(reps):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / reps


def bench_ops():
    rows = []
    for key, r in REC.items():
        mod = r["mod"]
        stack, last, cn = key[:3]
        res = {"fwd": float("nan"), "fb": float("nan")}
        try:
            a, kw = prep(r["args"]), prep(r["kwargs"])

            def fwd():
                with torch.no_grad():
                    mod(*a, **kw)

            res["fwd"] = graph_ms(fwd)
            ins = [t for t in flat_tensors((a, kw)) if t.requires_grad]

            def fb():
                out = mod(*a, **kw)
                outs = [o for o in flat_tensors(out) if o.requires_grad]
                if outs:
                    torch.autograd.grad(
                        sum(o.float().sum() for o in outs), ins, allow_unused=True
                    )

            res["fb"] = graph_ms(fb)
        except Exception as exc:
            res["err"] = f"{type(exc).__name__}: {str(exc)[:120]}"
        shapes = [tuple(t.shape) for t in flat_tensors(r["args"])][:3]
        rows.append((stack, last, cn, shapes, r["nograd"], r["grad"], res))
    tot = 0.0
    print(
        "PROF ops: stack op class first-shapes | calls no_grad / grad | ms "
        "fwd(no_grad) ms fwd+bwd | ms per step"
    )
    for stack, last, cn, shapes, ng, g, res in sorted(
        rows,
        key=lambda r: (
            -(
                r[4] * (r[6]["fwd"] if r[6]["fwd"] == r[6]["fwd"] else 0)
                + r[5] * (r[6]["fb"] if r[6]["fb"] == r[6]["fb"] else 0)
            )
        ),
    ):
        t = ng * (res["fwd"] if res["fwd"] == res["fwd"] else 0) + g * (
            res["fb"] if res["fb"] == res["fb"] else 0
        )
        tot += t
        print(
            f"PROF op {stack:9s} {last:22s} {cn:30s} {str(shapes)[:70]:70s} "
            f"n={ng:3d}/{g:3d}  fwd {res['fwd']:.3f}  fb {res['fb']:.3f}  step "
            f"{t:8.2f} ms {res.get('err', '')}"
        )
    print(
        f"PROF ops summed {tot:.1f} ms (nested ops double count: pair_stack contains "
        "its five)",
        flush=True,
    )


def grad_vec(self, stage, values, models):
    """d total loss / d sequence parameters of one eager step (the model as currently
    connected or not)."""
    params = self.params.detach().requires_grad_(True)
    seq = self.sequence(params, values)
    with self.grad_scope():
        output = self.forward(seq["pseudo"], models=models, hard=seq["hard"])
        losses = self.losses(output, seq, values.temp)
        total = L.weighted_total(losses, self.spec.weights)
        (g,) = torch.autograd.grad(total, params)
    return g.detach().double().flatten(), float(total)


def grad64(self, stage, values, models):
    """The unconnected port's gradient with the model, the features and the loop's
    tensors in float64 (restored afterwards)."""
    saved = {
        k: v
        for k, v in self.__dict__.items()
        if isinstance(v, torch.Tensor) and v.is_floating_point()
    }
    feats, dt0, _params0 = self.feats, self.dtype, self.params
    try:
        for k, v in saved.items():
            setattr(self, k, v.double())
        self.feats = {
            k: (
                v.double()
                if isinstance(v, torch.Tensor) and v.is_floating_point()
                else v
            )
            for k, v in feats.items()
        }
        self.dtype = torch.float64
        self.model.double()
        self.model.set_activation_checkpointing(1)
        g, tot = grad_vec(self, stage, values, models)
        print(f"GRAD fp64 port total loss {tot:.5f}", flush=True)
        return g
    finally:
        for k, v in saved.items():
            setattr(self, k, v)
        self.feats, self.dtype = feats, dt0
        self.model.float()


def cmp(name, g, ref):
    cos = torch.dot(g, ref) / (g.norm() * ref.norm())
    rms = ((g - ref) ** 2).mean().sqrt() / ref.pow(2).mean().sqrt()
    print(
        f"GRAD {name}: cosine {cos.item():.6f}  rel rms {rms.item():.4e}  |g| "
        f"{g.norm().item():.4e} (ref {ref.norm().item():.4e})",
        flush=True,
    )


orig_capture = L.Hallucination.capture


def capture(self, stage, values, **kw):
    if os.environ.get("AF2_WGRAD"):
        self.model.requires_grad_(True)  # BASE: weights require grad as before
    sync = torch.cuda.synchronize
    if os.environ.get("GRADBIS"):
        # bisect the descent cosine: every config is the eager step with a different set
        # of connected parts, against the fp64 port
        models = [0]
        self.dropout = False
        ref, tot = grad_vec(self, stage, values, models)
        path64 = os.path.expanduser(
            f"~/kw-af3/logs/ref64_{os.environ.get('BL', '0')}.pt"
        )
        if os.path.exists(path64):
            ref64 = torch.load(path64)["p64"].to(ref.device)
        else:
            ref64 = grad64(self, stage, values, models)
            torch.save({"p32": ref.cpu(), "p64": ref64.cpu()}, path64)
        cmp("port fp32 vs fp64 port", ref, ref64)

        def fwd_loss(grad):
            seq = self.sequence(self.params.detach(), values)
            with torch.set_grad_enabled(grad):
                out = self.forward(
                    seq["pseudo"].detach().requires_grad_(grad),
                    models=models,
                    hard=seq["hard"],
                )
                return float(
                    L.weighted_total(
                        self.losses(out, seq, values.temp), self.spec.weights
                    )
                )

        def report(name):
            g, t = grad_vec(self, stage, values, models)
            g2, _ = grad_vec(self, stage, values, models)
            la, lb = fwd_loss(True), fwd_loss(False)
            print(
                f"GRAD [{name}] loss {t:.5f} (fp32 port {tot:.5f}) fwd grad-mode "
                f"{la:.5f} no_grad {lb:.5f}",
                flush=True,
            )
            cmp(f"[{name}] vs fp64 port", g, ref64)
            cmp(f"[{name}] repeat", g2, g)

        # bf16 rounding of the activations at every Evoformer block output, on the fp32
        # port (is the loss chaotic?)

        def rounding(which, dt=torch.bfloat16):
            hs = []
            for n, m in self.model.named_modules():
                if type(m).__name__ in ("EvoformerBlock", "ExtraMSABlock"):

                    def hk(mod, a, kw_, out, which=which):
                        mm, zz = out
                        if "m" in which:
                            mm = mm.to(dt).to(mm.dtype)
                        if "z" in which:
                            zz = zz.to(dt).to(zz.dtype)
                        return mm, zz

                    hs.append(m.register_forward_hook(hk, with_kwargs=True))
            return hs

        def _seeded(device, seed):
            g = torch.Generator(device=device)
            g.manual_seed(seed)
            return g

        def noise_hooks(k):
            hs = []
            gen = torch.Generator(device=self.params.device)
            gen.manual_seed(5)
            for n, m in self.model.named_modules():
                if type(m).__name__ in ("EvoformerBlock", "ExtraMSABlock"):
                    # bound as a default below: the index this hook reports
                    idx0 = len(hs)

                    def hk(mod, a, kw_, out, k=k, idx=idx0):
                        return tuple(
                            o
                            * (
                                1
                                + 2.0**-k
                                * torch.randn(
                                    o.shape,
                                    generator=_seeded(o.device, 100 * idx + j),
                                    device=o.device,
                                    dtype=o.dtype,
                                )
                            )
                            for j, o in enumerate(out)
                        )

                    hs.append(m.register_forward_hook(hk, with_kwargs=True))
            return hs

        for k in [int(x) for x in os.environ.get("GRADNOISE", "").split(",") if x]:
            hs = noise_hooks(k)
            report(f"port + relative noise 2^-{k} (std) on m and z per block")
            for h in hs:
                h.remove()
        for which in os.environ.get("GRADROUND", "z,m,mz").split(","):
            hs = rounding(which)
            report(f"port + bf16 rounding of {which} per block")
            for h in hs:
                h.remove()
        for cfg in os.environ.get(
            "GRADPARTS", "evoformer;extra_msa;template;outer_product_mean;msa;ipa"
        ).split(";"):
            parts = [p for p in cfg.split("+") if p]
            with _conn.connect(self.model, backend="auto", parts=parts):
                report("connect " + "+".join(parts))
        with _conn.connect(self.model, backend="auto"):
            report("connect ALL")
        with _conn.connect(self.model, backend="pytorch"):
            report("connect ALL on the engine pytorch reference (the seam alone)")
        with _conn.connect(self.model, backend="auto", residual="fp32"):
            report("connect ALL, residual=fp32 (update-only modules, fp32 stream)")
        sys.stdout.flush()
        os._exit(0)
    if os.environ.get("GRADCHK"):
        models = [0]
        self.dropout = False
        if os.environ.get("CKPT"):
            self.model.set_activation_checkpointing(
                1 if os.environ["CKPT"] == "on" else None
            )
        ref, tot = grad_vec(self, stage, values, models)
        ref2, _ = grad_vec(self, stage, values, models)
        print(
            f"GRAD port (unconnected fp32) total loss {tot:.5f}; repeat-vs-repeat:",
            flush=True,
        )
        cmp("port repeat", ref2, ref)
        self.dropout = False
        ref64 = None
        path64 = os.path.expanduser(
            f"~/kw-af3/logs/ref64_{os.environ.get('BL', '0')}.pt"
        )
        if (
            os.environ.get("GRAD64") == "save"
            # the fp64 reference, kept for the connected jobs (same seed: same sequence,
            # same loss)
        ):
            ref64 = grad64(self, stage, values, models)
            cmp("port fp32 vs fp64 port", ref, ref64)
            torch.save({"p32": ref.cpu(), "p64": ref64.cpu()}, path64)
            sys.stdout.flush()
            os._exit(0)
        if os.environ.get("GRAD64") == "load" and os.path.exists(path64):
            ref64 = torch.load(path64)["p64"].to(ref.device)
        N = int(os.environ.get("GRADN", "0"))
        p0 = self.params.clone()
        refs = []
        for k in range(
            N
            # more sequences: the unconnected fp32 port (0.99999 of fp64) as the
            # reference
        ):
            gk = torch.Generator(device=p0.device)
            gk.manual_seed(100 + k)
            self.params = p0 + 0.7 * torch.randn(
                p0.shape, generator=gk, device=p0.device, dtype=p0.dtype
            )
            refs.append((self.params.clone(), grad_vec(self, stage, values, models)[0]))
        self.params = p0
        orig_capture(
            self, stage, values, **kw
        )  # opens the connector and keeps it while the capture is held
        g1, tot1 = grad_vec(self, stage, values, models)
        g2, _ = grad_vec(self, stage, values, models)
        print(f"GRAD connected total loss {tot1:.5f}", flush=True)
        cmp("connected vs port", g1, ref)
        cmp("connected repeat", g2, g1)
        if ref64 is not None:
            cmp("connected vs fp64 port", g1, ref64)
        if os.environ.get(
            "GRADFWD"
            # the connected forward under no_grad (what a checkpointed block's
            # first pass runs) against the grad-enabled one
        ):

            def collect(grad):
                outs = []
                hs2 = []
                for name, m in self.model.named_modules():
                    if name.split(".")[-1] in LEAVES and name.split(".")[-1] not in (
                        "evoformer",
                        "extra_msa_stack",
                        "pair_stack",
                        "template_pair_stack",
                        "structure_module",
                    ):

                        def hk(mod, a, kw_, out, name=name):
                            t = [o for o in flat_tensors(out) if o.is_floating_point()]
                            if t:
                                outs.append((name, t[0].detach().double().cpu()))

                        hs2.append(m.register_forward_hook(hk, with_kwargs=True))
                params = self.params.detach()
                seq = self.sequence(params, values)
                with torch.set_grad_enabled(grad):
                    output = self.forward(
                        seq["pseudo"].detach().requires_grad_(grad),
                        models=models,
                        hard=seq["hard"],
                    )
                    loss = float(
                        L.weighted_total(
                            self.losses(output, seq, values.temp), self.spec.weights
                        )
                    )
                for h in hs2:
                    h.remove()
                return outs, loss

            a_, la = collect(True)
            b_, lb = collect(False)
            print(
                f"GRAD forward loss with grad {la:.5f}  under no_grad {lb:.5f}",
                flush=True,
            )
            worst = collections.defaultdict(float)
            for (n1, t1), (n2, t2) in zip(a_, b_):
                if t1.shape == t2.shape:
                    r = ((t1 - t2).abs().max() / (t1.abs().max() + 1e-12)).item()
                    key = n1.split(".")[-1] + (".extra" if "extra" in n1 else "")
                    worst[key] = max(worst[key], r)
            for k, v in sorted(worst.items(), key=lambda x: -x[1]):
                print(f"GRAD fwd grad-vs-nograd {k}: max rel diff {v:.3e}", flush=True)
        cs = []
        for k, (pk, rk) in enumerate(refs):
            self.params = pk
            gk_, _ = grad_vec(self, stage, values, models)
            cmp(f"seq {k} connected vs port", gk_, rk)
            cs.append((torch.dot(gk_, rk) / (gk_.norm() * rk.norm())).item())
        if cs:
            print(
                f"GRAD mean cosine over {len(cs)} sequences {sum(cs) / len(cs):.4f}",
                flush=True,
            )
        sys.stdout.flush()
        os._exit(0)
    if os.environ.get("AF2_COPY"):
        # attribution of aten::copy_ in one eager gradient step: shape, dtypes, 4 python frames
        orig_capture(self, stage, values, **kw)
        models = [0]
        for _ in range(2):
            grad_vec(self, stage, values, models)
        sync()
        import traceback

        from torch.utils._python_dispatch import TorchDispatchMode

        tally = collections.Counter()
        cnt = collections.Counter()

        class Mode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                out = func(*args, **kwargs)
                n = str(func)
                if os.environ.get("AF2_COPY") == "gemm":
                    if n.startswith(
                        ("aten.mm.", "aten.addmm.", "aten.bmm.", "aten.baddbmm.")
                    ):
                        ts = [a for a in args if isinstance(a, torch.Tensor)]
                        if ts and all(t.dtype == torch.float32 for t in ts):
                            a, b = (ts[-2], ts[-1]) if len(ts) >= 2 else (ts[0], ts[0])
                            fl = (
                                2
                                * a.numel()
                                * (b.shape[-1] if b.dim() > 1 else 1)
                                * (a.shape[0] if a.dim() == 3 else 1)
                                // (a.shape[0] if a.dim() == 3 else 1)
                            )
                            fr = [
                                f"{f.filename.split('/src/')[-1].split('site-packages/')[-1]}:{f.lineno}"
                                for f in traceback.extract_stack(limit=12)
                                if "foldjet" in f.filename
                                and "af2_profile" not in f.filename
                            ][-2:]
                            key = (
                                n.split(".")[1],
                                tuple(a.shape),
                                tuple(b.shape),
                                " < ".join(reversed(fr)) or "autograd/backward",
                            )
                            tally[key] += fl / 1e9
                            cnt[key] += 1
                    return out
                if n.startswith(
                    ("aten.copy_", "aten._to_copy", "aten.clone", "aten.contiguous")
                ):
                    src = (
                        args[1]
                        if n.startswith("aten.copy_") and len(args) > 1
                        else args[0]
                    )
                    dst = out
                    if isinstance(src, torch.Tensor) and isinstance(dst, torch.Tensor):
                        fr = [
                            f"{f.filename.split('/src/')[-1].split('site-packages/')[-1]}:{f.lineno}"
                            for f in traceback.extract_stack(limit=12)
                            if "foldjet" in f.filename
                            and "af2_profile" not in f.filename
                        ][-3:]
                        key = (
                            n.split(".")[1],
                            tuple(dst.shape),
                            str(src.dtype).replace("torch.", ""),
                            str(dst.dtype).replace("torch.", ""),
                            " < ".join(reversed(fr)) or "autograd/backward",
                        )
                        tally[key] += (
                            max(
                                2.5e-6,
                                dst.numel()
                                * (src.element_size() + dst.element_size())
                                / 2.5e12,
                            )
                            * 1e6
                        )
                        cnt[key] += 1
                return out

        with Mode():
            grad_vec(self, stage, values, models)
        sync()
        tot = sum(tally.values())
        print(
            f"COPY(gemm: GFLOP) est total {tot / 1e3:.2f} ms (max(2.5us, bytes/2.5TB/s)), {sum(cnt.values())} calls"
        )
        for key, b in tally.most_common(45):
            print(f"COPY {100 * b / tot:5.1f}% {b / 1e3:7.3f} ms n={cnt[key]:4d} {key}")
        sys.stdout.flush()
        os._exit(0)
    hs = hook_ops(
        self.model
    )  # fires in the connected warm-up step the capture runs (not while capturing)
    orig_capture(self, stage, values, **kw)
    for h in hs:
        h.remove()
    # the connector stays open while the capture is held: these are the engine's modules
    try:
        bench_ops()
    except Exception as exc:
        print("PROF bench failed", repr(exc), flush=True)
    for _ in range(3):
        self.gradient_step(stage, values)
    sync()
    N = 3
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(N):
            self.gradient_step(stage, values)
        sync()
    ka = p.key_averages()
    rows = [(e.key, dev(e) / N, e.count / N) for e in ka if dev(e) > 0]
    tot = sum(r[1] for r in rows)
    print(f"PROF replay kernel time per step {tot / 1e3:.2f} ms")
    agg = collections.defaultdict(float)
    for k, t, c in rows:
        agg[cls(k)] += t
    for k, t in sorted(agg.items(), key=lambda x: -x[1]):
        print(f"PROF replay class {t / 1e3:8.2f} ms {100 * t / tot:5.1f} %  {k}")
    for k, t, c in sorted(rows, key=lambda r: -r[1])[:40]:
        print(
            f"PROF replay kern {t / 1e3:8.3f} ms {100 * t / tot:5.1f} % n={c:6.1f} "
            f"{k[:110]}"
        )
    sys.stdout.flush()
    os._exit(0)


if not os.environ.get("AF2_NOPROF"):
    L.Hallucination.capture = capture
elif (
    os.environ.get("AF2_WGRAD")
    or os.environ.get("AF2_STEPTIME")
    or os.environ.get("AF2_INPROC")
):

    def _inproc_msa(self, stage, values, kw):
        """Same-process alternating A/B of captures with the shallow-MSA routes of ``connect.SHALLOW_MSA`` set per arm (AF2_INPROC=msa).

        Arms OFF (upstream's column attention and MSA transition), COL, TR, BOTH; one graph each, replayed in a rotating order,
        AF2_REPS reps (default 9), the first two dropped.
        """
        conn = importlib.import_module("foldjet.models.design.models.af2.connect")
        every = {
            "OFF": (False, False),
            "COL": (True, False),
            "TR": (False, True),
            "BOTH": (True, True),
        }
        arms = {a: every[a] for a in os.environ.get("AF2_ARMS", "OFF:BOTH").split(":")}
        key = (tuple(self.params.shape), bool(self.dropout))
        graphs = {}
        for name, (c, t) in arms.items():
            conn.SHALLOW_MSA["col"], conn.SHALLOW_MSA["transition"] = c, t
            orig_capture(self, stage, values, **kw)
            graphs[name] = self.graphs[key]
        res = {n: [] for n in arms}
        names = list(arms)
        for rep in range(int(os.environ.get("AF2_REPS", "9"))):
            order = names[rep % len(names) :] + names[: rep % len(names)]
            for name in order:
                self.graphs[key] = graphs[name]
                for _ in range(5):
                    self.gradient_step(stage, values)
                torch.cuda.synchronize()
                a, b = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                a.record()
                for _ in range(20):
                    self.gradient_step(stage, values)
                b.record()
                torch.cuda.synchronize()
                res[name].append(a.elapsed_time(b) / 20)
        med = {}
        for name, runs in res.items():
            t = sorted(runs[2:])
            med[name] = t[len(t) // 2]
            print(
                f"INPROC {name} median {med[name]:.2f} ms/step spread {t[0]:.2f}-{t[-1]:.2f} all {[round(x, 2) for x in runs]}",
                flush=True,
            )
        for name in names[1:]:
            print(f"INPROC ratio OFF/{name} {med['OFF'] / med[name]:.4f}", flush=True)
        os._exit(0)

    def _inproc_ab(self, stage, values, kw):
        """Same-process alternating A/B of two captures of the step (AF2_INPROC=col).

        ON is the engine's shallow column core (needs AF2_COLON=1 and the
        e-kaf3-column engine); OFF is the module's own statements for the same
        call. Both graphs are replayed alternately (the order flips every rep);
        the first two reps are dropped.
        """
        import foldjet_engine.modules.msa as msa_module

        col = msa_module.MSAColumnAttention

        col.COL_ON = True
        shipped = col._forward_cuda
        col._forward_cuda = lambda s, msa, mask=None: (
            shipped(s, msa, mask) if col.COL_ON else s._forward_pytorch(msa, mask)
        )
        key = (tuple(self.params.shape), bool(self.dropout))
        graphs = {}
        for name, on in (("ON", True), ("OFF", False)):
            col.COL_ON = on
            orig_capture(self, stage, values, **kw)
            graphs[name] = self.graphs[key]
        res = {"ON": [], "OFF": []}
        for rep in range(int(os.environ.get("AF2_REPS", "9"))):
            for name in ("ON", "OFF") if rep % 2 == 0 else ("OFF", "ON"):
                self.graphs[key] = graphs[name]
                for _ in range(5):
                    self.gradient_step(stage, values)
                torch.cuda.synchronize()
                a = torch.cuda.Event(enable_timing=True)
                b = torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(20):
                    self.gradient_step(stage, values)
                b.record()
                torch.cuda.synchronize()
                res[name].append(a.elapsed_time(b) / 20)
        med = {}
        for name, runs in res.items():
            t = sorted(runs[2:])
            med[name] = t[len(t) // 2]
            print(
                f"INPROC {name} median {t[len(t) // 2]:.2f} ms/step spread "
                f"{t[0]:.2f}-{t[-1]:.2f} all {[round(x, 2) for x in runs]}",
                flush=True,
            )
        print(f"INPROC ratio OFF/ON {med['OFF'] / med['ON']:.4f}", flush=True)
        os._exit(0)

    def _wg_capture(self, stage, values, **kw):
        if os.environ.get("AF2_WGRAD"):
            self.model.requires_grad_(True)  # BASE: weights require grad as before
        if os.environ.get("AF2_INPROC") == "msa":
            _inproc_msa(self, stage, values, kw)
        if os.environ.get("AF2_INPROC"):
            _inproc_ab(self, stage, values, kw)
        cap = orig_capture(self, stage, values, **kw)
        if os.environ.get(
            "AF2_STEPTIME"
            # the captured step alone: median of 5 blocks of 20 replays, ms per
            # step, then exit
        ):
            for _ in range(10):
                self.gradient_step(stage, values)
            torch.cuda.synchronize()
            ts = []
            for _ in range(7):
                a, b = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                a.record()
                for _ in range(20):
                    self.gradient_step(stage, values)
                b.record()
                torch.cuda.synchronize()
                ts.append(a.elapsed_time(b) / 20)
            ts = sorted(ts[2:])
            print(
                f"STEP wgrad={bool(os.environ.get('AF2_WGRAD'))} median "
                f"{ts[len(ts) // 2]:.2f} ms/step (spread {ts[0]:.2f}-{ts[-1]:.2f})",
                flush=True,
            )
            os._exit(0)
        return cap

    L.Hallucination.capture = _wg_capture
from foldjet.cli import console

sys.argv = ["foldjet"] + sys.argv[1:]
sys.exit(console())
