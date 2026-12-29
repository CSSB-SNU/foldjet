"""cal_sampler_dump.py STRUCTURE CKPT OUT.npz [--num 64] [--device cuda]: FoldJet's Potts model of a structure (real weights) and FoldJet's sampled sequences
(lcp and none), written for ``cal_sampler_upstream.py`` (upstream's own ``sample_potts`` on the SAME model)."""

import argparse

import numpy as np
import torch

from foldjet.design.models.caliby import generate, sampler
from foldjet.design.shared.structure import read_structure

p = argparse.ArgumentParser()
p.add_argument("structure")
p.add_argument("checkpoint")
p.add_argument("out")
p.add_argument("--num", type=int, default=64)
p.add_argument("--device", default="cuda")
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
dev = torch.device(a.device)
structure = read_structure(a.structure)
model = generate.load_model(a.checkpoint, device=dev, precision="fp32")
captured: dict = {}
orig = sampler.PottsSampler.sample


def wrapped(self, tokens, allowed, **kw):
    if "field" not in captured:
        captured.update(
            field=self.field.cpu().numpy(),
            coupling_t=self.coupling_rows.view(self.length, -1, 22, 22).cpu().numpy(),
            neighbors=self.neighbor_indices.cpu().numpy(),
            chain=self.chain.cpu().numpy(),
            allowed=allowed.cpu().numpy(),
            start=tokens.cpu().numpy(),
        )
    return orig(self, tokens, allowed, **kw)


sampler.PottsSampler.sample = wrapped
out = {}
for reg in ("lcp", "none"):
    designs = generate.generate(
        model, structure, sequences=a.num, seed=a.seed, regularize=reg, graph=False
    )
    out[f"U_{reg}"] = np.array([d.energy for d in designs])
    out[f"S_{reg}"] = np.array(
        [[generate.STATE_LETTERS.index(c) for c in d.sequence] for d in designs]
    )
    print(
        f"[foldjet {reg}] n={a.num} U mean {out[f'U_{reg}'].mean():.3f} std {out[f'U_{reg}'].std(ddof=1):.3f}",
        flush=True,
    )
np.savez(a.out, length=len(structure.sequence), **captured, **out)
