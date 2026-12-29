"""ProteinMPNN: Anthropic kit (``off`` = stock, ``exact``) against ``foldjet design sample`` (Triton) on one directory of backbones.

Cards: RTX 5090 (cssb-rtx, through ``~/mwe/gpu.sh``) and A5000 (cssb, sbatch ``-p gpu --gres=gpu:A5000:1``), never H100 (MPNN family rule).
Input: a directory of PDB files (``--input-dir``), ``--n`` sequences per backbone at ``--temperature``, one process per repeat.
Kit line:  ``run.sh design --mode M --input DIR --out OUT --seed S --num_seq_per_target N --batch_size N --sampling_temp T``
FoldJet:   ``foldjet design sample --input DIR --out-dir OUT --checkpoint v_48_020.pt --num N --temperature T --seed S --backend triton``
Both read the same ``v_48_020.pt`` (the kit's clone of dauparas/ProteinMPNN @ 8907e667, pinned); ``--variant soluble`` selects the soluble set on both.
usage: proteinmpnn.py [--task sample|score] [--modes off,exact,exact_nohybrid,foldjet] [--reps 3] [--n 8] [--input-dir D] [--results FILE] [--dry-run]
"""

from __future__ import annotations

import os
from pathlib import Path

from _arms import Arm, kit_main

KITENV = Path(os.environ.get("KITENV", Path.home() / "kitenv"))
KIT = Path(os.environ.get("KIT_DIR", KITENV / "anthropic" / "proteinmpnn"))
MPNN_DIR = Path(os.environ.get("MPNN_DIR", KITENV / "ProteinMPNN"))
VENV = Path(os.environ.get("KIT_VENV", KITENV / "proteinmpnn-venv"))
FJ_PYTHON = os.environ.get(
    "FJ_PYTHON", str(VENV / "bin" / "python")
)  # the interpreter FoldJet runs in on this host
FJ_PYTHONPATH = os.environ.get(
    "FJ_PYTHONPATH",
    f"{KITENV}/fj/src:{KITENV}/engine/src:{Path.home()}/mwe/design/fj_deps",
)
CARD_CONFIG = os.environ.get(
    "KIT_CONFIG", "a100"
)  # the kit ships h100/a100/h200; any other card is reported (match=no), never refused
FJ_CLI = "from foldjet.cli import console; raise SystemExit(console())"


def extend(p) -> None:
    p.set_defaults(seed=37)  # upstream treats --seed 0 as "random"
    p.add_argument(
        "--input-dir",
        type=Path,
        default=Path(os.environ.get("MPNN_INPUT_DIR", KITENV / "inputs" / "mpnn_set")),
    )
    p.add_argument("--temperature", default="0.1")
    p.add_argument("--variant", default="vanilla", choices=["vanilla", "soluble"])
    p.add_argument(
        "--bb-batch",
        type=int,
        default=0,
        help="kit --bb_batch (0 = the kit default, 16)",
    )
    p.add_argument(
        "--task",
        default="sample",
        choices=["sample", "score"],
        help="score = teacher-forced scoring of the native sequences at --n random decoding orders (kit: stock --score_only, which exact refuses)",
    )


def build(a):
    n_bb = len(list(a.input_dir.glob("*.pdb")))
    weights = MPNN_DIR / f"{a.variant}_model_weights" / "v_48_020.pt"
    path = f"{VENV}/bin:" + os.environ.get("PATH", "")
    jit = KITENV / "jit_proteinmpnn"
    env = {
        "PATH": path,
        "MPNN_DIR": str(MPNN_DIR),
        "PYTHONHASHSEED": "0",
        "MODEL_OPT_JIT_ROOT": str(jit),
        "TRITON_CACHE_DIR": str(jit / "triton"),
    }
    arms = []
    for mode in ("off", "exact", "exact_nohybrid"):
        cmd = [
            "bash",
            str(KIT / "run.sh"),
            "design",
            "--config",
            CARD_CONFIG,
            "--mode",
            mode.split("_")[0],
            "--variant",
            a.variant,
            "--input",
            str(a.input_dir),
            "--out",
            "{OUT}/kit",
            "--seed",
            str(a.seed),
            "--num_seq_per_target",
            str(a.n),
            "--batch_size",
            str(a.n),
            "--sampling_temp",
            a.temperature,
        ]
        if a.task == "score":
            cmd += ["--score_only", "1"]
        if mode == "exact_nohybrid":
            cmd += [
                "--hybrid_gemm",
                "0",
            ]  # the kit's documented opt-out when the hybrid_gemm start-up probe fails on a card (5090: max|d| 1.4e-6)
        if a.bb_batch and mode != "off":
            cmd += ["--bb_batch", str(a.bb_batch)]
        arms.append(
            Arm(
                "proteinmpnn",
                mode,
                "ProteinMPNN",
                cmd,
                env,
                backend_pattern="ACTIVE",
                notes=f"kit {mode}; --config {CARD_CONFIG} (no 5090/A5000 config exists); stock numerics (fp32)",
            )
        )
    fj_env = {
        "PYTHONPATH": FJ_PYTHONPATH,
        "PATH": path,
        "PYTHONUNBUFFERED": "1",
        "XDG_CACHE_HOME": str(KITENV / "jit_fj"),
        "TRITON_CACHE_DIR": str(KITENV / "jit_fj" / "triton"),
    }
    fj = [
        FJ_PYTHON,
        "-c",
        FJ_CLI,
        "design",
        a.task,
        "--input",
        str(a.input_dir),
        "--out-dir",
        "{OUT}/fj",
        "--checkpoint",
        str(weights),
        "--seed",
        str(a.seed),
        "--backend",
        "triton",
    ]
    fj += (
        ["--orders", str(a.n)]
        if a.task == "score"
        else ["--num", str(a.n), "--temperature", a.temperature]
    )
    arms.append(
        Arm(
            "proteinmpnn",
            "foldjet",
            "ProteinMPNN",
            fj,
            fj_env,
            backend_pattern="backends:",
            notes="foldjet design sample --backend triton (bf16 autocast decoder); decoding orders / draws are FoldJet's own RNG, not upstream's",
        )
    )
    return (
        f"{a.input_dir.name}:{n_bb}bb x{a.n} {a.task} T={a.temperature} {a.variant}",
        arms,
        n_bb * a.n,
    )


if __name__ == "__main__":
    raise SystemExit(
        kit_main(
            "proteinmpnn", ("off", "exact", "exact_nohybrid", "foldjet"), build, extend
        )
    )
