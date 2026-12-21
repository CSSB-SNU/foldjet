# ruff: noqa
"""Audit profile of the AF2 design step (BindCraft / BindCraft2): run the real CLI, then at the first
``Hallucination.capture``:
 (a) run 3 eager steps, a 4th with forward hooks that record the first (args, kwargs) of every call of the block ops per
     (op, input shapes) and how often it is called per step, with and without autograd;
 (b) time each recorded op alone inside a CUDA graph (forward only under no_grad, forward+backward under autograd) -> per-op
     device ms per call, times calls per step = share of the step;
 (c) capture the step, replay the CUDA graph, profile 3 replays: kernel-name table, device busy time, share per name class.
usage: af2_profile.py <foldjet design hallucinate ... args>   (exits after the report)"""
import collections, os, re, sys, torch
from torch.profiler import profile, ProfilerActivity
from foldjet.design.hallucination import loop as L

def dev(e): return getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0.0))

CLS = [("trimul", r"trimul|tri_mul|triangle_mul"), ("triattn", r"triattn|tri_att|triangle_att|flash|fmha|attn"),
       ("transition", r"transition"), ("opm", r"opm|outer"), ("ipa", r"ipa"),
       ("gemm", r"gemm|cutlass|xmma|cublas|nvjet|sgemm|wgmma"), ("softmax", r"softmax"), ("layernorm", r"layer_norm|layernorm|ln_"),
       ("elementwise", r"elementwise|vectorized|CatArray|copy|fill|Memcpy|Memset|reduce|index|gather|scatter|where|sigmoid|mul|add|clamp|cast|pow|sum|tanh|exp|log|sqrt|rsqrt|div|sub|neg|abs")]
def cls(n):
    for c, p in CLS:
        if re.search(p, n, re.I): return c
    return "other"

LEAVES = {"msa_att_row", "msa_att_col", "msa_transition", "outer_product_mean", "pair_stack", "tri_mul_out", "tri_mul_in",
          "tri_att_start", "tri_att_end", "pair_transition", "ipa", "structure_module", "template_embedder", "input_embedder",
          "recycling_embedder", "extra_msa_embedder", "extra_msa_stack", "evoformer", "aux_heads", "template_pair_stack",
          "template_pointwise_att", "template_single_embedder", "template_pair_embedder"}

def sig(x):
    if isinstance(x, torch.Tensor): return (tuple(x.shape), str(x.dtype))
    if isinstance(x, (list, tuple)): return tuple(sig(i) for i in x)
    if isinstance(x, dict): return tuple((k, sig(v)) for k, v in sorted(x.items()))
    return repr(x)[:30]

REC = {}      # key -> dict(args, kwargs, nograd, grad)
def hook_ops(model):
    hs = []
    for name, m in model.named_modules():
        last = name.split(".")[-1]
        if last not in LEAVES: continue
        parent = name.rsplit(".", 1)[0] if "." in name else ""
        stack = "extra" if "extra_msa" in parent else ("evoformer" if "evoformer" in parent else "")
        def hook(mod, args, kwargs, out, last=last, stack=stack, name=name):
            if torch.cuda.is_current_stream_capturing(): return
            key = (stack, last, type(mod).__name__, sig(args), sig(kwargs))
            r = REC.get(key)
            if r is None:
                def snap(x):
                    if isinstance(x, torch.Tensor): return x.detach().clone()
                    if isinstance(x, (list, tuple)): return type(x)(snap(i) for i in x)
                    if isinstance(x, dict): return {k: snap(v) for k, v in x.items()}
                    return x
                r = REC[key] = dict(args=snap(args), kwargs=snap(kwargs), mod=mod, nograd=0, grad=0)
            r["grad" if torch.is_grad_enabled() else "nograd"] += 1
        hs.append(m.register_forward_hook(hook, with_kwargs=True))
    return hs

def flat_tensors(x):
    if isinstance(x, torch.Tensor): yield x
    elif isinstance(x, (list, tuple)):
        for i in x: yield from flat_tensors(i)
    elif isinstance(x, dict):
        for i in x.values(): yield from flat_tensors(i)

def prep(x):
    if isinstance(x, torch.Tensor):
        y = x.detach().clone()
        return y.requires_grad_(True) if y.is_floating_point() else y
    if isinstance(x, (list, tuple)): return type(x)(prep(i) for i in x)
    if isinstance(x, dict): return {k: prep(v) for k, v in x.items()}
    return x

def graph_ms(fn, reps=20):
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for _ in range(3): fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s): fn()
    for _ in range(3): g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(reps): g.replay()
    b.record(); torch.cuda.synchronize()
    return a.elapsed_time(b) / reps

def bench_ops():
    rows = []
    for key, r in REC.items():
        mod = r["mod"]; stack, last, cn = key[:3]
        res = {"fwd": float("nan"), "fb": float("nan")}
        try:
            a, kw = prep(r["args"]), prep(r["kwargs"])
            def fwd():
                with torch.no_grad(): mod(*a, **kw)
            res["fwd"] = graph_ms(fwd)
            ins = [t for t in flat_tensors((a, kw)) if t.requires_grad]
            def fb():
                out = mod(*a, **kw)
                outs = [o for o in flat_tensors(out) if o.requires_grad]
                if outs:
                    torch.autograd.grad(sum(o.float().sum() for o in outs), ins, allow_unused=True)
            res["fb"] = graph_ms(fb)
        except Exception as exc:
            res["err"] = f"{type(exc).__name__}: {str(exc)[:120]}"
        shapes = [tuple(t.shape) for t in flat_tensors(r["args"])][:3]
        rows.append((stack, last, cn, shapes, r["nograd"], r["grad"], res))
    tot = 0.0
    print("PROF ops: stack op class first-shapes | calls no_grad / grad | ms fwd(no_grad) ms fwd+bwd | ms per step")
    for stack, last, cn, shapes, ng, g, res in sorted(rows, key=lambda r: -(r[4] * (r[6]["fwd"] if r[6]["fwd"] == r[6]["fwd"] else 0) + r[5] * (r[6]["fb"] if r[6]["fb"] == r[6]["fb"] else 0))):
        t = ng * (res["fwd"] if res["fwd"] == res["fwd"] else 0) + g * (res["fb"] if res["fb"] == res["fb"] else 0)
        tot += t
        print(f"PROF op {stack:9s} {last:22s} {cn:30s} {str(shapes)[:70]:70s} n={ng:3d}/{g:3d}  fwd {res['fwd']:.3f}  fb {res['fb']:.3f}  step {t:8.2f} ms {res.get('err','')}")
    print(f"PROF ops summed {tot:.1f} ms (nested ops double count: pair_stack contains its five)", flush=True)

orig_capture = L.Hallucination.capture
def capture(self, stage, values, **kw):
    sync = torch.cuda.synchronize
    hs = hook_ops(self.model)       # fires in the connected warm-up step the capture runs (not while capturing)
    cap = orig_capture(self, stage, values, **kw)
    for h in hs: h.remove()
    try:                            # the connector stays open while the capture is held: these are the engine's modules
        bench_ops()
    except Exception as exc:
        print("PROF bench failed", repr(exc), flush=True)
    for _ in range(3): self.gradient_step(stage, values)
    sync()
    N = 3
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(N): self.gradient_step(stage, values)
        sync()
    ka = p.key_averages()
    rows = [(e.key, dev(e) / N, e.count / N) for e in ka if dev(e) > 0]
    tot = sum(r[1] for r in rows)
    print(f"PROF replay kernel time per step {tot/1e3:.2f} ms")
    agg = collections.defaultdict(float)
    for k, t, c in rows: agg[cls(k)] += t
    for k, t in sorted(agg.items(), key=lambda x: -x[1]): print(f"PROF replay class {t/1e3:8.2f} ms {100*t/tot:5.1f} %  {k}")
    for k, t, c in sorted(rows, key=lambda r: -r[1])[:40]:
        print(f"PROF replay kern {t/1e3:8.3f} ms {100*t/tot:5.1f} % n={c:6.1f} {k[:110]}")
    sys.stdout.flush(); os._exit(0)
L.Hallucination.capture = capture
from foldjet.cli import console
sys.argv = ["foldjet"] + sys.argv[1:]
sys.exit(console())
