"""REFERENCE ORACLE (private environment only): run upstream's own featuriser
(``MotifSpec`` -> ``DiffusionInput`` -> ``preprocess_diffusion_input``) and dump every
tensor.

Needs ``alphafold3`` (CODE only, built from source:
github.com/google-deepmind/alphafold3, CC-BY-NC-SA 4.0 -- reference use by the user,
never imported by FoldJet) and
the upstream AP Novo checkout (``APN_UPSTREAM``). No model weights of either project are
used. FoldJet's native featuriser is compared against these dumps by
``tools/design_measure/apnovo_features_parity.py``.

usage: oracle_features.py MANIFEST.json OUT_DIR [--rot-seed N]
"""

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(
    0, os.environ["APN_UPSTREAM"]
)  # run_generator.py lives at the repo root
sys.path.insert(0, os.path.join(os.environ["APN_UPSTREAM"], "src"))
import jax.numpy as jnp
import numpy as np
import run_generator
from alphaprotein_novo.data import design_manifest
from alphaprotein_novo.model import denoiser as denoiser_lib
from alphaprotein_novo.model import sampling


def fixed_rotation(seed: int) -> np.ndarray:
    q, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q.astype(np.float32)


def dump(prefix, obj, out):
    for f in dataclasses.fields(obj):
        v = getattr(obj, f.name)
        if v is None:
            continue
        if dataclasses.is_dataclass(v):
            dump(prefix + f.name + ".", v, out)
        else:
            out[prefix + f.name] = np.asarray(v)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("manifest")
    p.add_argument("out")
    p.add_argument("--rot-seed", type=int, default=123)
    a = p.parse_args()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = design_manifest.Manifest.from_file(a.manifest)
    rot = fixed_rotation(a.rot_seed)
    denoiser_lib.random_rotation_matrix = lambda key: jnp.asarray(
        rot
    )  # the same rotation as the native featuriser is given
    for job in manifest.designs:
        spec = run_generator.build_spec(job)
        for i in range(job.design_count):
            seed = job.seed_for(i)
            parsed = spec.parsed(seed=seed)
            dinput = parsed.to_diffusion_input(
                max_num_res=512, max_num_res_unindexed=128
            )
            raw, pre = {}, {}
            dump("", dinput, raw)
            partial = parsed.is_partial_diffusion
            import jax

            initial = sampling.preprocess_diffusion_input(
                dinput, jax.random.PRNGKey(0), zero_all_nonfixed=not partial
            )
            dump("", initial, pre)
            name = f"{job.name}_{i}"
            np.savez(out_dir / f"{name}_raw.npz", **raw)
            np.savez(out_dir / f"{name}_pre.npz", **pre)
            (out_dir / f"{name}_meta.json").write_text(
                json.dumps(
                    {
                        "sampled_motif_str": parsed.sampled_motif_str,
                        "motif_atoms": parsed.motif_atoms,
                        "internal_motif_atoms": parsed.motif_atoms,
                        "seed": seed,
                        "num_partial_diffusion_steps": job.partial_diffusion_num_steps,
                        "residue_map": {
                            k: [
                                None
                                if x is None
                                else (
                                    x
                                    if isinstance(x, str)
                                    else int(x)
                                    if str(x).lstrip("-").isdigit()
                                    else str(x)
                                )
                                for x in getattr(parsed.residue_map, k)
                            ]
                            for k in (
                                "source_chain_ids",
                                "source_residue_ids",
                                "source_ligand_atom_names",
                                "target_chain_ids",
                                "target_residue_ids",
                                "is_reseq_residue",
                            )
                        },
                    },
                    default=str,
                )
            )
            print("oracle", name, parsed.sampled_motif_str, flush=True)


if __name__ == "__main__":
    main()
