"""AlphaProtein Novo denoiser parity: our torch denoiser vs the upstream JAX one on the
same (random-initialised) parameters and inputs.

``ref_dir`` holds what ``tools/design_measure/apnovo_reference.py`` wrote in a private
JAX environment (params.npz, inputs.npz, fourier.npz,
den_bf16.npz, den_fp32.npz). Reports rms / max of the differences to the fp64 run of OUR
network (use_bf16 off, fp64 tensors): the accuracy
standard, rather than bit-identity.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from foldjet_engine.modules.apnovo import (
    APNovoConfig,
    APNovoDenoiser,
    DenoiserInput,
    load_flax_params,
)

FIELDS = {
    "protein.atom_positions": "atom_positions",
    "protein.atom_mask": "atom_mask",
    "protein.aatype": "aatype",
    "protein.residue_index": "residue_index",
    "protein.chain_index": "chain_index",
    "protein.sequence_mask": "sequence_mask",
    "fixed_atom_mask": "fixed_atom_mask",
    "fixed_seq_mask": "fixed_seq_mask",
    "crop_cond_aatype": "crop_cond_aatype",
    "crop_cond_atom_positions": "crop_cond_positions",
    "self_cond_atom_positions": "self_cond_positions",
    "ligand_charge": "ligand_charge",
    "ligand_hybridization": "ligand_hybridization",
    "t_struct": "t_struct",
    "t_seq": "t_seq",
    "unindexed_motif_atom_positions": "unindexed_positions",
    "unindexed_motif_atom_mask": "unindexed_atom_mask",
    "unindexed_motif_aatype": "unindexed_aatype",
    "unindexed_motif_aatype_mask": "unindexed_aatype_mask",
    "unindexed_motif_orig_res_id": "unindexed_res_id",
    "unindexed_motif_orig_chain_index": "unindexed_chain",
}
LONG = {
    "aatype",
    "residue_index",
    "chain_index",
    "crop_cond_aatype",
    "ligand_hybridization",
    "unindexed_aatype",
    "unindexed_res_id",
    "unindexed_chain",
}


def make_input(
    raw: dict[str, np.ndarray], device, dtype, batch: int = 1
) -> DenoiserInput:
    kw = {}
    for src, dst in FIELDS.items():
        a = torch.as_tensor(raw[src]).to(device)
        a = a.long() if dst in LONG else a.to(dtype)
        a = a.reshape(()) if dst.startswith("t_") else a
        kw[dst] = a.unsqueeze(0).expand(batch, *a.shape).contiguous()
    return DenoiserInput(**kw)


def build(flat, fourier, device, dtype, bf16):
    cfg = APNovoConfig(
        use_bf16=bf16,
        fourier_weight=tuple(fourier["w"].tolist()),
        fourier_bias=tuple(fourier["b"].tolist()),
    )
    m = APNovoDenoiser(cfg).to(device).to(dtype)
    load_flax_params(m, flat)
    return m.eval()


def stats(a: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    d = a.double().cpu() - ref.double().cpu()
    return float(d.pow(2).mean().sqrt()), float(d.abs().max())


def main(ref_dir: str) -> None:
    ref = Path(ref_dir)
    flat = dict(np.load(ref / "params.npz"))
    raw = dict(np.load(ref / "inputs.npz"))
    four = dict(np.load(ref / "fourier.npz"))
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    out = {}
    with torch.no_grad():
        m64 = build(flat, four, dev, torch.float64, False)
        truth = m64(make_input(raw, dev, torch.float64))
        out["fp64"] = truth
        m32 = build(flat, four, dev, torch.float32, False)
        out["fp32"] = m32(make_input(raw, dev, torch.float32))
        mb = build(flat, four, dev, torch.float32, True)
        out["bf16"] = mb(make_input(raw, dev, torch.float32))
        # batch independence: design 1 of a batch of 3 equals the single run
        three = mb(make_input(raw, dev, torch.float32, batch=3))
        mf = build(flat, four, dev, torch.float32, True).prepare(backend="cuda")
        out["fast"] = mf(make_input(raw, dev, torch.float32))
        fast3 = mf(make_input(raw, dev, torch.float32, batch=3))
    jax = {t: np.load(ref / f"den_{t}.npz") for t in ("bf16", "fp32")}
    names = (
        ("coords", "coords", "coords"),
        ("aatype logits", "aatype_logits", "logits"),
        ("motif logits", "motif_logits", "motif"),
        ("coords unc", "coords_uncertainty", "cu"),
        ("seq unc", "seq_uncertainty", "su"),
    )
    print(
        "rms / max of the difference to OUR fp64 network (same parameters, same inputs)"
    )
    print(
        f"{'output':14s} {'ours fp32':>22s} {'ours bf16-attn':>22s} "
        f"{'JAX fp32':>22s} {'JAX bf16-attn':>22s}   scale(max|x|)"
    )
    for label, attr, key in names:
        t = getattr(truth, attr)[0]
        row = []
        for arm in (out["fp32"], out["bf16"]):
            row.append(stats(getattr(arm, attr)[0], t))
        for tag in ("fp32", "bf16"):
            j = torch.as_tensor(jax[tag][key]).reshape(t.shape)
            row.append(stats(j, t))
        print(
            f"{label:14s} "
            + " ".join(f"{r:9.2e}/{mx:9.2e}" for r, mx in row)
            + f"   {float(t.abs().max()):.3g}"
        )
    print(
        "PREPARED path (fused weights, the engine cuda backend), rms / max to OUR fp64:"
    )
    for label, attr, key in names:
        r, mx = stats(getattr(out["fast"], attr)[0], getattr(truth, attr)[0])
        print(f"  {label:14s} {r:9.2e}/{mx:9.2e}")
    print(
        "prepared batch independence (max |design i of 3 - single|):",
        max(
            float((getattr(fast3, a)[i] - getattr(out["fast"], a)[0]).abs().max())
            for a in ("coords", "aatype_logits")
            for i in range(3)
        ),
    )
    print("direct JAX-vs-ours, same mode (rms/max):")
    for tag, arm in (("fp32", out["fp32"]), ("bf16", out["bf16"])):
        print(
            " ",
            tag,
            {
                lab: tuple(
                    f"{v:.2e}"
                    for v in stats(
                        getattr(arm, attr)[0],
                        torch.as_tensor(jax[tag][key]).reshape(
                            getattr(arm, attr)[0].shape
                        ),
                    )
                )
                for lab, attr, key in names[:3]
            },
        )
    print(
        "batch independence (max |design i of 3 - single|):",
        max(
            float((getattr(three, a)[i] - getattr(out["bf16"], a)[0]).abs().max())
            for a in ("coords", "aatype_logits")
            for i in range(3)
        ),
    )


if __name__ == "__main__":
    main(sys.argv[1])
