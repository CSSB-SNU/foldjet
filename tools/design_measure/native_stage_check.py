"""The native generation loop
(``foldjet.models.design.generation.native.run_native_generation``) with the sequence stage and
the MPNN settings table, on a card.

No native backend returns all-atom coordinates yet (RFD4's native path is a C-alpha
trace), so this runs the loop with a stand-in backend whose "samples" are the backbones
of
real design files (any PDB / CIF directory): the loop, the design writer and the stage
are the real ones. usage:

    native_stage_check.py STRUCTURES_DIR OUT_DIR SETTINGS.yaml [--designs N]

Writes ``OUT_DIR/cif/*.cif`` (the loop's files) and ``OUT_DIR/sequences`` (the stage's);
the caller runs ``design sample`` on the CIFs with the same settings and compares.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from foldjet.models.design.generation import native
from foldjet.models.design.shared.fused import SequenceStage
from foldjet.models.design.shared.structure import read_structure


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("structures", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("settings", type=Path)
    parser.add_argument("--designs", type=int, default=8)
    args = parser.parse_args()
    files = sorted([*args.structures.glob("*.pdb"), *args.structures.glob("*.cif")])[
        : args.designs
    ]

    class Replay:
        name = "replay"

        def load(self, weights: Path, device: torch.device) -> None:
            self.structures = [read_structure(f) for f in files]

        def target_length(self, task: native.DesignTask) -> int:
            return 0

        def sample_one(
            self,
            task: native.DesignTask,
            *,
            design_idx: int,
            binder_len: int,
            bucket_len: int,
            device: torch.device,
        ) -> native.GeneratedDesign:
            s = self.structures[design_idx % len(self.structures)]
            n = len(s.sequence)
            atoms = np.zeros((n, 37, 3), np.float32)
            atoms[:, [0, 1, 2, 4]] = s.backbone
            mask = np.zeros((n, 37), bool)
            mask[:, [0, 1, 2, 4]] = s.residue_mask[:, None]
            return native.GeneratedDesign(
                design_id=f"replay_{design_idx:03d}",
                coords_ca=atoms[:, 1],
                coords_atom37=atoms,
                atom37_mask=mask,
                sequence=s.sequence,
                chain_ids=[str(c) for c in s.chain_id],
                residue_indices=np.asarray(s.residue_index, np.int32),
            )

    native.register_backend("replay", Replay)
    task = native.DesignTask(
        model="replay",
        weights=args.out,
        out_dir=args.out / "cif",
        num_designs=len(files),
        seed=3,
        binder_min_len=30,
        binder_max_len=60,
    )
    stage = SequenceStage.from_settings(
        args.settings, generator="rfd4", out_dir=args.out / "sequences", seed=task.seed
    )
    paths = native.run_native_generation(task, device="cuda", stage=stage)
    print(f"NATIVE wrote {len(paths)} CIFs; stage report {stage.report()}", flush=True)


if __name__ == "__main__":
    main()
