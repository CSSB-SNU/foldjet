"""Loss / gradient equivalence of the MPNN training step: bucket 64 + on-demand capture
vs bucket 128 + precapture.

usage: mpnn_train_equiv.py CACHE MODEL(protein|ligand)   (cluster only)
Backbone noise and dropout are 0 so the batches are the same function of the weights.
Reports rms (||d|| / ||ref||) and max (max|d| / max|ref|) of the summed loss and of the
gradient against an fp64 pytorch reference.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import torch

from foldjet.models.design.models.mpnn import train as T
from foldjet.models.design.models.mpnn.data import Batches, Split


def repad(batch: dict, length: int) -> dict:
    rows, now = batch["sequence"].shape
    out = {}
    for name, value in batch.items():
        if name == "epoch" or value.dim() < 2:
            out[name] = value
            continue
        pad = torch.zeros((rows, length, *value.shape[2:]), dtype=value.dtype)
        pad[:, :now] = value
        out[name] = pad
    out["decoding_order"][:, now:] = torch.arange(now, length)
    out["patch_index"] = torch.arange(length)[None].expand(rows, length).clone()
    return out


def flat(model: torch.nn.Module) -> torch.Tensor:
    return torch.cat([p.grad.detach().double().flatten() for p in model.parameters()])


def errors(x: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    d = x.double() - ref
    return (d.norm() / ref.norm()).item(), (d.abs().max() / ref.abs().max()).item()


def main() -> None:
    cache, kind = sys.argv[1], sys.argv[2]
    base = T.TrainConfig(
        cache=cache,
        compile=False,
        output="/dev/null",
        model=kind,
        noise=0.0,
        dropout=0.0,
        neighbors=32 if kind == "ligand" else 48,
        seed=0,
        tokens=1024 if kind == "ligand" else 2500,
    )
    atoms = base.atoms if kind == "ligand" else 0
    split = Split(Path(cache) / "train")
    it = iter(
        Batches(
            split,
            tokens=base.tokens,
            step=64,
            max_length=base.max_length,
            seed=1,
            atoms=atoms,
        )
    )
    batches, shapes = [], set()
    while len(batches) < 4:
        b = next(it)
        if b["sequence"].shape not in shapes:
            shapes.add(b["sequence"].shape)
            batches.append(b)
    # fp64 reference (pytorch backend, no autocast)
    ref_model = T.build_model(replace(base, backend="pytorch")).cuda().double().train()
    new_cfg = replace(base, length_step=128)
    new = T.Stepper(T.build_model(new_cfg).cuda().train(), new_cfg)
    old_c = T.Stepper(
        T.build_model(replace(base, length_step=64, compile=True)).cuda().train(),
        replace(base, length_step=64, compile=True),
    )
    print("precapturing 128 buckets:", new.precapture(), "graphs", flush=True)
    for batch in batches:
        batch = dict(batch)
        batch.pop("epoch")
        padded = repad(batch, -(-batch["sequence"].shape[1] // 128) * 128)
        padded128 = padded["sequence"].shape
        outs = {}
        for tag, stepper, b in (
            ("old(64,compile,on-demand)", old_c, batch),
            ("new(128,eager,precaptured)", new, padded),
        ):
            sums = stepper(b).double().cpu()
            outs[tag] = (sums, flat(stepper.model))
        # fp64 reference at the unpadded-to-64 shape
        inputs = {k: v.cuda() for k, v in batch.items()}
        for p in ref_model.parameters():
            p.grad = None
        args, lig = T.model_inputs(inputs)
        args = [a.double() if a.is_floating_point() else a for a in args]
        lig = {k: (v.double() if v.is_floating_point() else v) for k, v in lig.items()}
        lp = ref_model(*args, **lig, return_log_prob=True)
        ref_sums = T.losses(lp, inputs, base.smoothing)
        (ref_sums[0] / 2000.0).backward()
        ref_g = flat(ref_model)
        ref_s = ref_sums.double().cpu()
        print(f"shape {tuple(batch['sequence'].shape)} -> {tuple(padded128)}")
        for tag, (sums, g) in outs.items():
            ls = (sums - ref_s)[0].abs().item() / ref_s[0].abs().item()
            r, m = errors(g, ref_g)
            print(
                f"  {tag:22s} loss-sum rel err {ls:.3e}  grad rms {r:.3e}  max {m:.3e}"
            )
        a, b = outs["old(64,compile,on-demand)"], outs["new(128,eager,precaptured)"]
        r, m = errors(b[1], a[1])
        print(
            "  new vs old             loss-sum rel diff "
            f"{abs((a[0] - b[0])[0].item()) / abs(a[0][0].item()):.3e}  grad rms "
            f"{r:.3e}  max {m:.3e}"
        )
    print("EQUIV_DONE")


if __name__ == "__main__":
    main()
