"""AlphaProtein Novo sampler parity: schedule tables and single steps (same state, same
noise) against upstream's, rms / max to OUR fp64 step."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from apnovo_parity import build

from foldjet.models.design.models.apnovo.sampler import (
    SamplingConfig,
    State,
    Static,
    lognormal_timesteps,
    make_tables,
    sequence_alpha,
    step,
)


def static_from(raw: dict, dev, dt, prefix="") -> Static:
    g = lambda k: torch.as_tensor(raw[prefix + k]).to(dev)
    f = lambda k: g(k).to(dt)[None]
    l = lambda k: g(k).long()[None]
    return Static(
        atom_mask=f("protein.atom_mask"),
        sequence_mask=f("protein.sequence_mask"),
        chain_index=l("protein.chain_index"),
        residue_index=l("protein.residue_index"),
        fixed_atom_mask=f("fixed_atom_mask"),
        fixed_seq_mask=f("fixed_seq_mask"),
        crop_cond_positions=f("crop_cond_atom_positions"),
        crop_cond_aatype=l("crop_cond_aatype"),
        ligand_charge=f("ligand_charge"),
        ligand_hybridization=l("ligand_hybridization"),
        unindexed_positions=f("unindexed_motif_atom_positions"),
        unindexed_atom_mask=f("unindexed_motif_atom_mask"),
        unindexed_aatype=l("unindexed_motif_aatype"),
        unindexed_aatype_mask=f("unindexed_motif_aatype_mask"),
        unindexed_res_id=l("unindexed_motif_orig_res_id"),
        unindexed_chain=l("unindexed_motif_orig_chain_index"),
    )


def st(a, b):
    d = a.double().cpu() - b.double().cpu()
    return f"{float(d.pow(2).mean().sqrt()):9.2e}/{float(d.abs().max()):9.2e}"


def main(ref_dir: str) -> None:
    ref = Path(ref_dir)
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    flat = dict(np.load(ref / "params.npz"))
    four = dict(np.load(ref / "fourier.npz"))
    _init = dict(np.load(ref / "s_init.npz"))
    sched = dict(np.load(ref / "sched.npz"))
    cfg = SamplingConfig()
    ts = lognormal_timesteps(cfg)
    print(
        "timesteps  rms/max vs upstream:",
        st(ts, torch.as_tensor(sched["struct"])),
        " relative max:",
        float(((ts - torch.as_tensor(sched["struct"])).abs() / ts).max()),
    )
    print(
        "alpha(t)   rms/max vs upstream:",
        st(sequence_alpha(ts, cfg), torch.as_tensor(sched["alpha"])),
    )
    models = {
        "fp64": build(flat, four, dev, torch.float64, False),
        "fp32": build(flat, four, dev, torch.float32, False),
        "bf16": build(flat, four, dev, torch.float32, True),
        "fast": build(flat, four, dev, torch.float32, True).prepare(backend="cuda"),
    }
    print(
        f"{'step':>5s} {'quantity':10s} {'ours fp32':>20s} {'ours bf16':>20s} "
        f"{'upstream(bf16)':>20s}   (to OUR fp64)"
    )
    with torch.no_grad():
        for t in (0, 1, 2, 300, 700, 998, 999):
            raw = dict(np.load(ref / f"step_{t}.npz"))
            before = {k[2:]: v for k, v in raw.items() if k.startswith("b.")}
            results = {}
            for name, m in models.items():
                dt = torch.float64 if name == "fp64" else torch.float32
                s = static_from(before, dev, dt)
                tab = make_tables(cfg, dev)
                tab = type(tab)(
                    **{
                        **tab.__dict__,
                        **{
                            k: (
                                v.to(dt)
                                if isinstance(v, torch.Tensor) and v.is_floating_point()
                                else v
                            )
                            for k, v in tab.__dict__.items()
                            if isinstance(v, torch.Tensor)
                        },
                    }
                )
                state = State(
                    torch.as_tensor(before["protein.atom_positions"])
                    .to(dev)
                    .to(dt)[None],
                    torch.as_tensor(before["protein.aatype"]).to(dev).long()[None],
                    torch.as_tensor(before["self_cond_atom_positions"])
                    .to(dev)
                    .to(dt)[None],
                )
                nx, nc, gu = (
                    torch.as_tensor(raw[k]).to(dev).to(dt)[None]
                    for k in ("noise_x", "noise_c", "gumbel")
                )
                results[name] = step(
                    m, s, tab, state, torch.tensor(t, device=dev), nx, nc, gu
                )
            truth = results["fp64"]
            jx = (
                torch.as_tensor(raw["xt_after"]).to(dev)[None],
                torch.as_tensor(raw["aa_after"]).to(dev).long()[None],
                torch.as_tensor(raw["sc_after"]).to(dev)[None],
            )
            for label, idx in (("xt", 0), ("self_cond", 2)):
                tt = getattr(truth, "xt" if idx == 0 else "self_cond")
                attr = "xt" if idx == 0 else "self_cond"
                cells = (
                    st(getattr(results["fp32"], attr), tt),
                    st(getattr(results["bf16"], attr), tt),
                    st(jx[idx], tt),
                )
                print(f"{t:5d} {label:10s} " + " ".join(f"{c:>20s}" for c in cells))
            print(
                f"{t:5d} {'xt fast':10s} prepared path vs fp64: "
                f"{st(results['fast'].xt, truth.xt)}; self_cond "
                f"{st(results['fast'].self_cond, truth.self_cond)}; aatype differing "
                f"{int((results['fast'].aatype != truth.aatype).sum())}"
            )
            print(
                f"{t:5d} {'aatype':10s} differing residues vs fp64: fp32 "
                f"{int((results['fp32'].aatype != truth.aatype).sum())}, bf16 "
                f"{int((results['bf16'].aatype != truth.aatype).sum())}, upstream "
                f"{int((jx[1] != truth.aatype).sum())}; vs upstream bf16: ours bf16 "
                f"{int((results['bf16'].aatype != jx[1]).sum())}"
            )


if __name__ == "__main__":
    main(sys.argv[1])
