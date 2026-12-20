# ruff: noqa: E501
"""``foldjet design generate apnovo``: the manifest, the checkpoint, the batched sampler, the designs on disk."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from foldjet.design.apnovo import features, postprocess
from foldjet.design.apnovo.checkpoint import read_checkpoint
from foldjet.design.apnovo.runner import Run
from foldjet.design.apnovo.sampler import SamplingConfig
from foldjet.design.apnovo.terms import check_acknowledged
from foldjet.design.apnovo.fourier import FOURIER_BIAS, FOURIER_WEIGHT
from foldjet_engine.modules.apnovo import APNovoConfig, APNovoDenoiser, compile_blocks, load_flax_params


def load_model(weights: str | Path, *, device: torch.device, compile_: bool = True) -> APNovoDenoiser:
    """The user's own ``generator.bin.zst`` (a directory holding it, or the file's directory) read without JAX/Flax."""
    root = Path(weights)
    flat = read_checkpoint(root if root.is_dir() else root.parent)
    model = APNovoDenoiser(APNovoConfig(fourier_weight=FOURIER_WEIGHT, fourier_bias=FOURIER_BIAS)).to(device).eval()
    unused = load_flax_params(model, flat)
    if unused:
        print(f"apnovo: {len(unused)} checkpoint tensors are not used by the denoiser (e.g. {unused[:3]})", file=sys.stderr)
    for p in model.parameters():
        p.requires_grad_(False)
    return compile_blocks(model) if compile_ else model


def run(*, manifest: Path, weights: Path, out: Path, accepted: bool, seed: int = 0, batch: int = 8, steps: int | None = None, compile_: bool = True) -> int:
    """Design every job of the manifest, ``batch`` designs at a time (each batch is one padded shape, one captured graph)."""
    check_acknowledged(accepted)
    jobs, _ = features.read_manifest(manifest)
    device = torch.device("cuda")
    model = load_model(weights, device=device, compile_=compile_)
    out.mkdir(parents=True, exist_ok=True)
    for job in jobs:
        structure = features.source_residues(job.input_file)
        cfg = SamplingConfig(num_timesteps=steps or job.num_sampling_steps)
        done = 0
        while done < job.num_designs:
            idx = list(range(done, min(done + batch, job.num_designs)))
            prepared = [features.prepare(job, job.seed_start + i, structure, seed) for i in idx]
            static, init, _ = features.batch(prepared, device)
            t0 = time.time()
            res = Run(model, cfg, static).sample(seed, [job.seed_start + i for i in idx], init, torch.zeros_like(static.crop_cond_aatype))
            coords, logits, aatype = (x.float().cpu().numpy() if x.is_floating_point() else x.cpu().numpy() for x in (res.coords, res.aatype_logits, res.aatype))
            for j, i in enumerate(idx):
                d = prepared[j]
                n = d.length
                p = postprocess.parse(coords[j, :n], d.atom_mask, aatype[j, :n], np.ones(n), d.fixed_seq_mask, d.aatype)
                # back to the input frame: undo the rotation and the centring
                world = (p["positions"] @ d.rotation.T + d.center) * p["atom_mask"][..., None]
                name = f"{job.name}_{job.seed_start + i:04d}"
                postprocess.write_pdb(out / f"{name}.pdb", world, p["atom_mask"], p["aatype"], d.residue_index, np.ones(n))
                (out / f"{name}.json").write_text(json.dumps({"job": job.name, "design": job.seed_start + i, "seed": seed, "sequence": postprocess.sequence(p["aatype"], np.ones(n)), "length": n,
                                                              "unsupported_atoms": int(p["unsupported"].sum())}))
            print(f"apnovo: {job.name} designs {idx[0]}-{idx[-1]} in {time.time() - t0:.1f} s", file=sys.stderr)
            done += len(idx)
    return 0
