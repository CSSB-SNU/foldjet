"""px_cond_ab.py ARGS...: the real ``design generate pxdesign -- infer`` command; at the first CUDA-graph capture of the sampler step it
captures the SAME step under several variants and times them alternating in this process, then exits.

variants (the graph of the step, same statics, same weights):
  ten        one noise row OFF (upstream: the conditioning's single runs on every sample row), torch fp32 matmuls exact (the shipped path)
  one        one noise row ON (the conditioning runs on ONE sample row, the consumers broadcast)
  ten_tf32   as ten, torch matmul precision "high" while capturing (every torch.mm / F.linear of the step on TF32)
  one_tf32   as one, with "high"
Timing: env AB_REPS (default 9) alternations x AB_REPLAYS (default 20) replays of each graph, L2 flushed before each block, cold + 2nd rep dropped,
median and min-max. Accuracy: the conditioning single of this very step against an fp64 evaluation of upstream's modules (rms / max, relative to the
fp64 rms) for exact fp32 / one row / TF32, and the step's output coordinates of each variant against ``ten``."""

import copy
import os
import statistics
import sys

import torch

from foldjet.config import get_config, set_config
from foldjet.models.design.models.pxdesign import core


def pxset(**fields):
    """Set PXDesign config fields (``design.pxdesign.*``) for the rest of the process: the A/B arms flip them between captures."""
    import dataclasses

    cfg = get_config()
    px = dataclasses.replace(cfg.design.pxdesign, **fields)
    set_config(
        dataclasses.replace(cfg, design=dataclasses.replace(cfg.design, pxdesign=px))
    )


REPS = int(os.environ.get("AB_REPS", "9"))
REPLAYS = int(os.environ.get("AB_REPLAYS", "20"))
VARIANTS = {
    "ten": (False, "highest"),
    "one": (True, "highest"),
    "ten_tf32": (False, "high"),
    "one_tf32": (True, "high"),
}
state: dict = {"fixed": None, "done": False}

orig_call, orig_capture = core._GraphedStep.__call__, core._GraphedStep._capture


def call(self, varying, fixed, run):
    state["fixed"] = fixed
    return orig_call(self, varying, fixed, run)


def err(x, ref):
    d = (x.double() - ref).abs()
    return (d.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item(), (
        d.max() / ref.abs().max()
    ).item()


def cond_single(module, t_hat, fixed, one, prec):
    torch.set_float32_matmul_precision(prec)
    pxset(one_noise=one)
    try:
        with core._same_noise_level():
            single, _ = module.diffusion_conditioning(
                t_hat_noise_level=t_hat,
                input_feature_dict=fixed[0],
                s_inputs=fixed[1],
                s_trunk=fixed[2],
                z_trunk=fixed[3],
                inplace_safe=False,
                use_conditioning=True,
            )
    finally:
        torch.set_float32_matmul_precision("highest")
        pxset(one_noise=True)
    return single


def reference64(module, t_hat, fixed):
    c = module.diffusion_conditioning
    names = [
        "layernorm_s",
        "linear_no_bias_s",
        "fourier_embedding",
        "layernorm_n",
        "linear_no_bias_n",
        "transition_s1",
        "transition_s2",
    ]
    sub = {n: copy.deepcopy(getattr(c, n)).double() for n in names}
    with torch.no_grad():
        s = sub["linear_no_bias_s"](
            sub["layernorm_s"](torch.cat([fixed[2], fixed[1]], dim=-1).double())
        )
        noise = sub["fourier_embedding"](
            t_hat_noise_level=torch.log(t_hat.double() / c.sigma_data) / 4
        )
        s = s.unsqueeze(-3) + sub["linear_no_bias_n"](
            sub["layernorm_n"](noise)
        ).unsqueeze(-2)
        s = s + sub["transition_s1"](s)
        return s + sub["transition_s2"](s)


def capture(self, run, one, prec):
    from foldjet.models.execution import capture_graph

    pxset(one_noise=one)
    torch.set_float32_matmul_precision(prec)
    try:
        with torch.cuda.stream(self.stream):
            run(self.statics)
        torch.cuda.synchronize()
        with core._same_noise_level(), capture_graph(stream=self.stream) as g:
            out = run(self.statics)
    finally:
        torch.set_float32_matmul_precision("highest")
        pxset(one_noise=True)
    return g, out


def cap(self, varying, run):
    ok = orig_capture(self, varying, run)
    if not ok or state["done"]:
        return ok
    state["done"] = True
    torch.cuda.synchronize()
    fixed, module = state["fixed"], self.module
    tag = f"L={fixed[1].shape[-2]} rows={varying[0].shape[-3] if varying[0].dim() > 2 else 1}"
    # accuracy of the conditioning single, this step's inputs
    t_hat = self.statics[1]
    ref = reference64(module, t_hat, fixed)
    for name, (one, prec) in VARIANTS.items():
        s = cond_single(module, t_hat, fixed, one, prec)
        rms, mx = err(s.expand_as(ref), ref)
        print(
            f"ABRES cond_single {tag} {name:9s} rel_rms={rms:.3e} rel_max={mx:.3e} shape={tuple(s.shape)}",
            flush=True,
        )
    graphs, live = {}, {}
    for name, (one, prec) in VARIANTS.items():
        g, out = capture(self, run, one, prec)
        live[name] = out
        g.replay()
        torch.cuda.synchronize()
        graphs[name] = (g, out.clone())
    base = graphs["ten"][1]
    for name, (_, out) in graphs.items():
        d = (out.double() - base.double()).abs()
        print(
            f"ABRES step_out {tag} {name:9s} vs ten: rms={d.pow(2).mean().sqrt().item():.3e} max={d.max().item():.3e} (out rms {out.double().pow(2).mean().sqrt().item():.3e})",
            flush=True,
        )
    # noise floor of the step: ``ten`` replayed on x_noisy moved by ~1 ulp (6e-8 relative), everything else equal
    keep = self.statics[0].clone()
    self.statics[0].mul_(1 + 6e-8 * torch.randn_like(keep))
    graphs["ten"][0].replay()
    torch.cuda.synchronize()
    d = (live["ten"].double() - base.double()).abs()
    self.statics[0].copy_(keep)
    print(
        f"ABRES step_out {tag} ten(x+1ulp) vs ten: rms={d.pow(2).mean().sqrt().item():.3e} max={d.max().item():.3e}",
        flush=True,
    )
    flush = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    times = {n: [] for n in graphs}
    names = list(graphs)
    for rep in range(REPS):
        for name in names[rep % len(names) :] + names[: rep % len(names)]:
            flush.zero_()
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            for _ in range(REPLAYS):
                graphs[name][0].replay()
            b.record()
            torch.cuda.synchronize()
            times[name].append(a.elapsed_time(b) / REPLAYS * 1e3)
    kept = {n: v[2:] for n, v in times.items()}
    med = {n: statistics.median(v) for n, v in kept.items()}
    for n, v in kept.items():
        print(
            f"ABRES time {tag} {n:9s} median {med[n]:8.1f} us  min {min(v):8.1f} max {max(v):8.1f}  ({len(v)} kept reps)",
            flush=True,
        )
    print(
        f"ABRES speedup {tag} one/ten {med['ten'] / med['one']:.4f}  ten_tf32/ten {med['ten'] / med['ten_tf32']:.4f}  one_tf32/ten {med['ten'] / med['one_tf32']:.4f}  one_tf32/one {med['one'] / med['one_tf32']:.4f}",
        flush=True,
    )
    os._exit(0)


core._GraphedStep.__call__ = call
core._GraphedStep._capture = cap
sys.argv = ["foldjet", *sys.argv[1:]]
from foldjet.cli import console

sys.exit(console())
