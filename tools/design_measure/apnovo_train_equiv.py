# ruff: noqa: E501, D102, D103, C408, PT018, CPY001, T201, PLC0415, FBT001, SLF001, PLR2004, PLR0913, ANN001, ANN202, ANN204, D101, D107, ERA001
"""AlphaProtein Novo training: loss and parameter gradients of the training paths against an fp64 reference (rms / max, not bit-identity).

usage: apnovo_train_equiv.py [--blocks N] [--batch B] [--self-cond]

The reference is the generic network in fp64 (explicit LayerNorm, materialised attention, no TF32). Compared: the training default (TF32 GEMMs forward and backward, F.layer_norm),
the explicit-LN formula, fp32 backward GEMMs, and the bf16-attention variants (upstream's precision). Random-initialised, with the zero-initialised heads re-drawn so that every
parameter carries a gradient. Prints one ``EQUIV`` line per variant: ``loss_rel`` (|dloss| / loss), ``grad_rms`` (||g - g64|| / ||g64||, all parameters as one vector), ``grad_max``
(max |g - g64| / max |g64|) and ``worst_param`` (the largest per-tensor ||g - g64|| / ||g64||, and its name).
"""

from __future__ import annotations

import argparse
import dataclasses

import torch
from foldjet_engine.modules.apnovo import model as engine_model

from foldjet.design.apnovo import train as T
from foldjet.design.apnovo import train_data as D


def grads(
    model: torch.nn.Module, batch: dict, cfg: T.TrainConfig, self_cond: bool
) -> tuple[float, dict[str, torch.Tensor]]:
    model.zero_grad(set_to_none=True)
    loss, _ = T.forward_loss(model, batch, cfg, self_cond=self_cond)
    loss.backward()
    return float(loss.detach()), {
        n: p.grad.detach().double().clone()
        for n, p in model.named_parameters()
        if p.grad is not None
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocks", type=int, default=32)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--self-cond", action="store_true")
    args = parser.parse_args()
    dev = "cuda"
    base = T.TrainConfig(out="", blocks=args.blocks, attn_dtype="fp32")
    batch = {
        k: v.to(dev)
        for k, v in D.Batches(
            D.SyntheticSource(8, 128, 0), D.DataConfig(), args.batch, 0
        )
        .make(3)
        .items()
        if k != "self_cond"
    }
    # the reference
    ref = T.build_model(dataclasses.replace(base), device=dev)
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for name in (
            "f_theta",
            "skip",
            "aatype_head",
            "motif_head",
            "coords_unc",
            "seq_unc",
        ):
            layer = getattr(ref, name)
            layer.weights.copy_(torch.randn(layer.weights.shape, generator=g) * 0.05)
        for module in ref.modules():
            if hasattr(module, "output_projection"):
                module.output_projection.weights.mul_(
                    3.0
                )  # the 0.1-quiet residual outputs back to LeCun scale
            if hasattr(module, "transition2"):
                module.transition2.weights.mul_(3.0)
    state = {k: v.clone() for k, v in ref.state_dict().items()}
    ref64 = T.build_model(
        dataclasses.replace(base, attn_dtype="fp32"), device=dev
    ).double()
    ref64.load_state_dict({k: v.double() for k, v in state.items()})
    for m in ref64.modules():
        if hasattr(m, "tf32"):
            m.tf32 = False
    b64 = {k: (v.double() if v.is_floating_point() else v) for k, v in batch.items()}
    ref_loss, ref_grads = grads(ref64, b64, base, args.self_cond)
    norm = torch.sqrt(sum((v**2).sum() for v in ref_grads.values()))
    gmax = max(v.abs().max() for v in ref_grads.values())
    print(
        f"reference fp64: loss {ref_loss:.6f}, ||g|| {float(norm):.4e}, {len(ref_grads)} tensors",
        flush=True,
    )

    variants = {
        "training default (fp32 attention, TF32 fwd+bwd, F.layer_norm)": dict(
            attn="fp32", tf32=True, bwd=True, ln=True
        ),
        "explicit LayerNorm formula": dict(attn="fp32", tf32=True, bwd=True, ln=False),
        "fp32 backward GEMMs (TF32 forward)": dict(
            attn="fp32", tf32=True, bwd=False, ln=True
        ),
        "no TF32 anywhere": dict(attn="fp32", tf32=False, bwd=False, ln=True),
        "bf16 attention (upstream numerics), TF32 fwd+bwd, F.layer_norm": dict(
            attn="bf16", tf32=True, bwd=True, ln=True
        ),
    }
    for name, kw in variants.items():
        cfg = dataclasses.replace(base, attn_dtype=kw["attn"])
        model = T.build_model(cfg, device=dev)
        model.load_state_dict(state)
        for m in model.modules():
            if hasattr(m, "tf32"):
                m.tf32 = kw["tf32"]
        torch.backends.cuda.matmul.allow_tf32 = kw["bwd"]
        engine_model._TORCH_LN_GRAD[0] = kw["ln"]
        loss, gr = grads(model, batch, cfg, args.self_cond)
        diff = torch.sqrt(sum(((gr[n] - ref_grads[n]) ** 2).sum() for n in ref_grads))
        mx = max((gr[n] - ref_grads[n]).abs().max() for n in ref_grads)
        worst = max(((gr[n] - ref_grads[n]).norm() / norm, n) for n in ref_grads)
        print(
            f"EQUIV {name}: loss_rel={abs(loss - ref_loss) / abs(ref_loss):.3e} grad_rms={float(diff / norm):.3e} grad_max={float(mx / gmax):.3e} "
            f"worst_param={float(worst[0]):.3e} ({worst[1]})",
            flush=True,
        )


if __name__ == "__main__":
    main()
