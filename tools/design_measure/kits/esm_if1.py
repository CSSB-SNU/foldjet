"""ESM-IF1: Anthropic kit (``off`` = stock sample_sequences.py, ``fast``) against ``foldjet design sample esmif1`` (H100) on one backbone chain.

Input: one structure + chain (default upstream's example 5YH2 chain C), ``--n`` sampled sequences at ``--temperature`` (default 1.0), one process per repeat.
Kit:     ``run.sh design --mode M PDB --chain C --num-samples N --outpath OUT.fasta [--seed S --batch_size B]`` (``off``: seed / batch NOT APPLIED, N processes' worth in one)
FoldJet: ``foldjet design sample esmif1 PDB --checkpoint esm_if1_gvp4_t16_142M_UR50.pt --chain C --num N --temperature T --seed S --precision fp32``
Both fp32 with TF32 off (the kit's stated precision; FoldJet ``--precision fp32``). Same checkpoint file (the kit's downloader's, sha256-checked by ``run.sh install``).
usage: esm_if1.py [--modes off,fast,foldjet] [--reps 3] [--n 64] [--structure PDB --chain C] [--results FILE] [--dry-run]
"""

from __future__ import annotations

import os
from pathlib import Path

from _arms import Arm, kit_main

KITENV = Path(os.environ.get("KITENV", Path.home() / "kitenv"))
KIT = Path(os.environ.get("KIT_DIR", KITENV / "anthropic" / "esm_if1"))
VENV = Path(os.environ.get("KIT_VENV", KITENV / "esm_if1-venv"))
WEIGHTS = Path(
    os.environ.get(
        "ESM_IF1_WEIGHTS",
        KITENV / "weights" / "esm_if1" / "esm_if1_gvp4_t16_142M_UR50.pt",
    )
)
FJ_PYTHON = os.environ.get(
    "FJ_PYTHON", str(Path.home() / "foldjet/.pixi/envs/default/bin/python")
)
FJ_SRC = os.environ.get("FJ_SRC", str(Path.home() / "kw-kitB/foldjet/src"))
ENGINE_SRC = os.environ.get("ENGINE_SRC", str(Path.home() / "foldjet-engine/src"))
FJ_CLI = "from foldjet.cli import console; raise SystemExit(console())"


def extend(p) -> None:
    p.set_defaults(seed=37)  # upstream treats --seed 0 as "random"
    p.set_defaults(n=64)
    p.add_argument("--structure", type=Path, default=KITENV / "inputs" / "5YH2.pdb")
    p.add_argument("--chain", default="C")
    p.add_argument("--temperature", default="1.0")
    p.add_argument("--batch-size", type=int, default=64, help="kit fast --batch_size")


def build(a):
    path = f"{VENV}/bin:" + os.environ.get("PATH", "")
    env = {
        "PATH": path,
        "ESM_IF1_WEIGHTS": str(WEIGHTS),
        "PYTHONHASHSEED": "0",
        "MODEL_OPT_STATE": str(KITENV / "state_esm_if1"),
    }  # config default would write ~/.cache
    arms = []
    for mode in ("off", "fast"):
        cmd = [
            "bash",
            str(KIT / "run.sh"),
            "design",
            "--config",
            "h100",
            "--mode",
            mode,
            str(a.structure),
            "--chain",
            a.chain,
            "--temperature",
            a.temperature,
            "--num-samples",
            str(a.n),
            "--outpath",
            "{OUT}/kit.fasta",
        ]
        if mode == "fast":
            cmd += ["--seed", str(a.seed), "--batch_size", str(a.batch_size)]
        arms.append(
            Arm(
                "esm_if1",
                mode,
                "ESM-IF1",
                cmd,
                env,
                backend_pattern="ACTIVE",
                notes=f"kit {mode}: fp32, TF32 off; off = stock one sequence per forward (unseeded), fast = batched seeded",
            )
        )
    fjb = str(Path(FJ_PYTHON).parent.parent)
    fj_env = {
        "PATH": f"{fjb}/bin:" + os.environ.get("PATH", ""),
        "LD_LIBRARY_PATH": f"{fjb}/lib",
        "CUDA_HOME": fjb,
        "CUTLASS_PATH": str(Path.home() / "cutlass"),
        "PYTHONPATH": f"{FJ_SRC}:{ENGINE_SRC}",
        "PYTHONUNBUFFERED": "1",
        "XDG_CACHE_HOME": str(KITENV / "jit_fj"),
        "TRITON_CACHE_DIR": str(KITENV / "jit_fj" / "triton"),
    }
    fj = [
        FJ_PYTHON,
        "-c",
        FJ_CLI,
        "design",
        "sample",
        "esmif1",
        str(a.structure),
        "--checkpoint",
        str(WEIGHTS),
        "--chain",
        a.chain,
        "--num",
        str(a.n),
        "--temperature",
        a.temperature,
        "--seed",
        str(a.seed),
        "--precision",
        "fp32",
    ]  # prints the sequences on stdout (no --out)
    arms.append(
        Arm(
            "esm_if1",
            "foldjet",
            "ESM-IF1",
            fj,
            fj_env,
            backend_pattern="backend",
            notes="foldjet design sample esmif1, fp32; encoder once, batched queries, CUDA-graph decode step; RNG stream differs from upstream",
        )
    )
    return f"{a.structure.name}:{a.chain} T={a.temperature}", arms, a.n


if __name__ == "__main__":
    raise SystemExit(kit_main("esm_if1", ("off", "fast", "foldjet"), build, extend))
