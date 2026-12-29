"""The upstream arm of the Caliby check: Caliby's own code and released weights, run once, its Potts model and samples written to an .npz.

Runs under the upstream environment (the one that imports atomworks / biotite / chroma: they are the REFERENCE's, never FoldJet's).
It cleans the input to a protein-only mmCIF, lets ``CalibyModel.sample`` run on it with ``GraphPotts.sample`` wrapped (the wrapper records the
model the network wrote -- ``h``, ``J``, the edge list and masks -- and the sampled sequences and energies), and writes also the original's own
autograd gradient of its low-complexity penalty at each sampled sequence.

    python caliby_ref_dump.py INPUT.cif OUT.npz [--num 8] [--sweeps 500] [--device cpu]
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("PDB_MIRROR_PATH", "")
os.environ.setdefault("CCD_MIRROR_PATH", "")
os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("WANDB_MODE", "disabled")

import numpy as np
import torch


def protein_only(source: str, target: Path) -> None:
    import biotite.structure as struc
    import biotite.structure.io as strucio

    atoms = strucio.load_structure(source, model=1)
    atoms = atoms[struc.filter_amino_acids(atoms) & ~(atoms.element == "H")]
    strucio.save_structure(str(target), atoms)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("out")
    parser.add_argument("--num", type=int, default=8)
    parser.add_argument("--sweeps", type=int, default=500)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    scratch = Path(os.environ.get("CALIBY_SCRATCH", "/tmp")) / "caliby_dump"
    scratch.mkdir(parents=True, exist_ok=True)
    protein_only(args.input, scratch / "protein.pdb")

    import caliby
    from caliby.model.seq_denoiser.denoisers.seq_design import potts

    cleaned = caliby.clean_pdbs(
        [str(scratch / "protein.pdb")], out_dir=str(scratch / "clean")
    )
    model = caliby.load_model("caliby", device=args.device)
    captured: dict[str, list] = {
        "h": [],
        "J": [],
        "edge_idx": [],
        "mask_i": [],
        "mask_ij": [],
        "S_init": [],
        "mask_sample": [],
        "S": [],
        "U": [],
        "C": [],
    }
    original = potts.sample_potts

    def wrapped(
        h,
        J,
        edge_idx,
        mask_i,
        mask_ij,
        S=None,
        mask_sample=None,
        penalty_func=None,
        **kw,
    ):
        started = time.perf_counter()
        out = original(
            h,
            J,
            edge_idx,
            mask_i,
            mask_ij,
            S=S,
            mask_sample=mask_sample,
            penalty_func=penalty_func,
            **kw,
        )
        captured["sweep_seconds"] = captured.get("sweep_seconds", []) + [
            time.perf_counter() - started
        ]
        if len(captured["h"]) == 0:
            for key, value in (
                ("h", h),
                ("J", J),
                ("edge_idx", edge_idx),
                ("mask_i", mask_i),
                ("mask_ij", mask_ij),
                ("S_init", S),
                ("mask_sample", mask_sample),
            ):
                captured[key].append(value.detach().cpu().numpy())
        captured["S"].append(out[0].cpu().numpy())
        captured["U"].append(out[1].cpu().numpy())
        if (
            penalty_func is not None
        ):  # the original's own gradient of its penalty at the sampled sequence
            onehot = (
                torch.nn.functional.one_hot(out[0], h.shape[-1])
                .float()
                .requires_grad_(True)
            )
            with torch.enable_grad():
                penalty = penalty_func(onehot)
                (grad,) = torch.autograd.grad(penalty.sum(), [onehot])
            captured.setdefault("penalty_grad", []).append(grad.cpu().numpy())
            captured.setdefault("penalty_value", []).append(
                penalty.detach().cpu().numpy()
            )
        return out

    potts.sample_potts = wrapped
    overrides = {"potts_sampling_cfg": {"potts_sweeps": args.sweeps}}
    started = time.perf_counter()
    results = model.sample(
        cleaned,
        out_dir=str(scratch / "out"),
        num_seqs_per_pdb=args.num,
        batch_size=1,
        num_workers=0,
        verbose=False,
        sampling_overrides=overrides,
    )
    wall = time.perf_counter() - started
    arrays = {
        k: np.concatenate(v)
        if k in {"S", "U", "penalty_grad", "penalty_value"}
        else v[0]
        for k, v in captured.items()
        if v and k != "sweep_seconds"
    }
    np.savez(
        args.out,
        cleaned=np.array(cleaned[0]),
        wall=wall,
        sweep_seconds=np.array(captured["sweep_seconds"]),
        seq=np.array(results["seq"]),
        **arrays,
    )
    print(
        "tokens",
        arrays["h"].shape,
        "J",
        arrays["J"].shape,
        "wall",
        round(wall, 2),
        "U",
        arrays["U"].tolist(),
        flush=True,
    )


if __name__ == "__main__":
    main()
