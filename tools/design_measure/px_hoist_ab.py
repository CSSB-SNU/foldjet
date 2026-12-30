"""px_hoist_ab.py ARGS...: the real ``design generate pxdesign -- infer`` command; at the first CUDA-graph capture of the sampler step it captures the
SAME step with the step graph's hoists OFF (config ``design.pxdesign.hoist_static`` False: a replay re-makes the weight packs and the pair bias) and ON (served from the eager
steps), then
  * replays both on several (x_noisy, noise level) inputs, new ones every time (a hoist that went stale would show), and compares them with each other
    and with the eager step (rms / max, relative to the eager rms);
  * times them alternating in this process: AB_REPS alternations (default 9) x AB_REPLAYS replays (default 20), L2 flushed before each block, cold +
    2nd dropped, median and min-max.
variants (env HOIST_VARIANTS, default off,hoist,enc; first = baseline): off = hoists off, atom encoder at every step; hoist = config ``design.pxdesign.hoist_static``; enc = hoist + ``design.pxdesign.encoder_once``."""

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
orig_capture = core._GraphedStep._capture
state = {"done": False}
keep = []


def err(x, ref):
    d = (x.double() - ref.double()).abs()
    return (d.pow(2).mean().sqrt() / ref.double().pow(2).mean().sqrt()).item(), (
        d.max() / ref.abs().max().double()
    ).item()


def cap(self, varying, run):
    if state["done"]:
        return orig_capture(self, varying, run)
    state["done"] = True
    torch.cuda.synchronize()
    variants = os.environ.get("HOIST_VARIANTS", "off,hoist,enc").split(",")
    graphs = {}
    for name in variants:
        pxset(hoist_static=name != "off", encoder_once=name == "enc")
        ok = orig_capture(self, varying, run)
        assert ok, self.off
        graphs[name] = (self.graph, self.statics, self.out)
        keep.append(self.tables)
    pxset(hoist_static=True, encoder_once=True)
    tag = f"x{tuple(varying[0].shape)}"
    base_x, base_t = varying[0].clone(), varying[1].clone()
    g = torch.Generator(device="cuda").manual_seed(7)
    for trial, scale in enumerate((1.0, 0.7, 1.9, 0.31)):
        x = base_x * (1 + 0.05 * torch.randn(base_x.shape, device="cuda", generator=g))
        t = base_t * scale
        with torch.no_grad(), core._same_noise_level():
            eager = run((x.clone(), t.clone())).clone()
            # the same eager step with the encoder at every step (upstream's), and again with it kept: they must agree to the floor
            pxset(encoder_once=False)
            eager_each = run((x.clone(), t.clone())).clone()
            pxset(encoder_once=True)
            eager_kept = run((x.clone(), t.clone())).clone()
        print(
            f"ABRES enc_eager {tag} trial={trial} kept vs each-step: max abs diff {(eager_kept - eager_each).abs().max().item():.3e}; kept vs kept {(eager_kept - eager).abs().max().item():.3e}",
            flush=True,
        )
        outs = {}
        for name, (gr, st, out) in graphs.items():
            st[0].copy_(x)
            st[1].copy_(t)
            gr.replay()
            torch.cuda.synchronize()
            outs[name] = out.clone()
            gr.replay()  # the same graph on the same inputs again: the run-to-run noise floor (atomics, split-K) of this very graph
            torch.cuda.synchronize()
            print(
                f"ABRES floor {tag} trial={trial} {name:5s} replay vs replay: max abs diff {(out - outs[name]).abs().max().item():.3e}",
                flush=True,
            )
        for name, o in outs.items():
            r, m = err(o, eager)
            print(
                f"ABRES acc {tag} trial={trial} t_scale={scale} {name:5s} vs eager: rel_rms={r:.3e} rel_max={m:.3e}",
                flush=True,
            )
        names = list(outs)
        for other in names[1:]:
            d = (outs[names[0]] - outs[other]).abs().max().item()
            print(
                f"ABRES same {tag} trial={trial} {names[0]} vs {other}: max abs diff {d:.3e}",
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
            f"ABRES time {tag} {n:5s} median {med[n]:8.1f} us  min {min(v):8.1f} max {max(v):8.1f}  ({len(v)} kept reps)",
            flush=True,
        )
    first = names[0]
    for n in names[1:]:
        print(f"ABRES speedup {tag} {n}/{first} {med[first] / med[n]:.4f}", flush=True)
    os._exit(0)


core._GraphedStep._capture = cap
sys.argv = ["foldjet", *sys.argv[1:]]
from foldjet.cli import console

sys.exit(console())
