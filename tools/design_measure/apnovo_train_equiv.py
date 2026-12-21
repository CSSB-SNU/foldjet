# ruff: noqa: T201 - the printed lines are the record
"""AlphaProtein Novo training: loss and gradients against an fp64 reference.

usage: apnovo_train_equiv.py [--blocks N] [--batch B] [--self-cond]

The reference is the generic network in fp64 (explicit LayerNorm, materialised
attention, no TF32). Compared (rms / max, not bit-identity): the training default
(TF32 GEMMs forward and backward, F.layer_norm), the explicit-LN formula, fp32
backward GEMMs, no TF32 at all, and bf16 attention (upstream's precision).
Random-initialised, with the zero-initialised heads re-drawn so that every
parameter carries a gradient. One ``EQUIV`` line per variant: ``loss_rel``
(|dloss| / loss), ``grad_rms`` (||g - g64|| / ||g64||, all parameters as one
vector), ``grad_max`` (max |g - g64| / max |g64|) and ``worst_param`` (the largest
per-tensor ||g - g64|| / ||g64||, and its name).
"""

from __future__ import annotations

import argparse
import dataclasses

import torch
from foldjet_engine.modules.apnovo import model as engine_model

from foldjet.design.apnovo import train as T
from foldjet.design.apnovo import train_data as D

HEADS = ("f_theta", "skip", "aatype_head", "motif_head", "coords_unc", "seq_unc")
RESIDUALS = ("output_projection", "transition2")
VARIANTS = {
    "training default (fp32 attention, TF32 fwd+bwd, fused training ops)": (
        "fp32",
        True,
        True,
        True,
    ),
    "training default without the fused ops (F.layer_norm, autograd)": (
        "fp32",
        True,
        True,
        True,
    ),
    "explicit LayerNorm formula": ("fp32", True, True, False),
    "fp32 backward GEMMs (TF32 forward)": ("fp32", True, False, True),
    "no TF32 anywhere": ("fp32", False, False, True),
    "bf16 attention (upstream numerics), TF32 fwd+bwd, F.layer_norm": (
        "bf16",
        True,
        True,
        True,
    ),
}


def grads(
    model: torch.nn.Module, batch: dict, cfg: T.TrainConfig, *, self_cond: bool
) -> tuple[float, dict[str, torch.Tensor]]:
    """``(loss, {name: gradient})`` of one forward and backward."""
    model.zero_grad(set_to_none=True)
    loss, _ = T.forward_loss(model, batch, cfg, self_cond=self_cond)
    loss.backward()
    found = {
        n: p.grad.detach().double().clone()
        for n, p in model.named_parameters()
        if p.grad is not None
    }
    return float(loss.detach()), found


def reference(
    base: T.TrainConfig, batch: dict, *, self_cond: bool
) -> tuple[dict, float, dict[str, torch.Tensor]]:
    """The fp32 model with live heads, and the fp64 copy's loss and gradients."""
    model = T.build_model(base, device="cuda")
    gen = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for name in HEADS:
            layer = getattr(model, name)
            layer.weights.copy_(torch.randn(layer.weights.shape, generator=gen) * 0.05)
        for module in model.modules():
            for name in RESIDUALS:
                if hasattr(module, name):  # the quiet outputs back to LeCun scale
                    getattr(module, name).weights.mul_(3.0)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    ref64 = T.build_model(base, device="cuda").double()
    ref64.load_state_dict({k: v.double() for k, v in state.items()})
    for m in ref64.modules():
        if hasattr(m, "tf32"):
            m.tf32 = False
    b64 = {k: (v.double() if v.is_floating_point() else v) for k, v in batch.items()}
    loss, found = grads(ref64, b64, base, self_cond=self_cond)
    return state, loss, found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocks", type=int, default=32)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--self-cond", action="store_true")
    parser.add_argument(
        "--off",
        default="",
        help="_TRAIN_FUSE switch(es), comma separated, off in the fused variant",
    )
    args = parser.parse_args()
    base = T.TrainConfig(out="", blocks=args.blocks, attn_dtype="fp32")
    source = D.SyntheticSource(8, 128, 0)
    made = D.Batches(source, D.DataConfig(), args.batch, 0).make(3)
    batch = {k: v.cuda() for k, v in made.items() if k != "self_cond"}
    state, ref_loss, ref_grads = reference(base, batch, self_cond=args.self_cond)
    norm = torch.sqrt(sum((v**2).sum() for v in ref_grads.values()))
    gmax = max(v.abs().max() for v in ref_grads.values())
    print(
        f"reference fp64: loss {ref_loss:.6f}, ||g|| {float(norm):.4e}, "
        f"{len(ref_grads)} tensors",
        flush=True,
    )
    for name, (attn, tf32, backward, torch_ln) in VARIANTS.items():
        cfg = dataclasses.replace(base, attn_dtype=attn)
        model = T.build_model(cfg, device="cuda")
        model.load_state_dict(state)
        for m in model.modules():
            if hasattr(m, "tf32"):
                m.tf32 = tf32
        torch.backends.cuda.matmul.allow_tf32 = backward
        engine_model._TORCH_LN_GRAD[0] = torch_ln  # noqa: SLF001
        fused = name.startswith(
            "training default ("
        )  # the fused training ops: the default only
        switches = engine_model._TRAIN_FUSE  # noqa: SLF001
        switches.update(dict.fromkeys(switches, fused))
        switches.update(dict.fromkeys(args.off.split(",") if args.off else [], False))
        loss, gr = grads(model, batch, cfg, self_cond=args.self_cond)
        diff = torch.sqrt(sum(((gr[n] - ref_grads[n]) ** 2).sum() for n in ref_grads))
        worst = max(((gr[n] - ref_grads[n]).norm() / norm, n) for n in ref_grads)
        peak = max((gr[n] - ref_grads[n]).abs().max() for n in ref_grads)
        print(
            f"EQUIV {name}: loss_rel={abs(loss - ref_loss) / abs(ref_loss):.3e} "
            f"grad_rms={float(diff / norm):.3e} grad_max={float(peak / gmax):.3e} "
            f"worst_param={float(worst[0]):.3e} ({worst[1]})",
            flush=True,
        )


if __name__ == "__main__":
    main()
