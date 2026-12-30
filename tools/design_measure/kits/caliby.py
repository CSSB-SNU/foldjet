"""Caliby: Anthropic kit (``off`` = stock, ``fast``; ``ensemble32``: ``off`` / ``exact``) against FoldJet's Caliby (``design sample --model caliby``).

FoldJet: ``design sample STRUCTURE --model caliby --checkpoint caliby.ckpt --num N --seed S --out-dir OUT`` (500 sweeps, T 0.01, lcp: the defaults of both).
`ensemble32` has no FoldJet counterpart (Protpardelle-1c conformers): a PENDING row says so.
Kit:   ``run.sh design --config h100 --mode M --variant V --input X --out_dir OUT --num_seqs_per_pdb N --batch_size B --seed S``
Input: ``--input`` (default the PDB entry the kit ships, 7xhz.cif). A single small input is mostly upstream's cleaning (~15 s) and model load, so the
row reports the kit's own ``timing.json`` (design part) in the notes next to the whole-command wall.
Cards: RTX 5090 / A5000 (MPNN-family rule). usage: caliby.py [--modes off,fast,foldjet] [--variant single|ensemble32] [--n 8] [--reps 3] [--dry-run]
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from _arms import Arm, kit_main

KITENV = Path(os.environ.get("KITENV", Path.home() / "kitenv"))
KIT = Path(os.environ.get("KIT_DIR", KITENV / "anthropic" / "caliby"))
VENV = Path(os.environ.get("KIT_VENV", KITENV / "caliby-venv"))
WEIGHTS = Path(os.environ.get("MODEL_PARAMS_DIR", KITENV / "weights" / "caliby"))
FJ_SRC = Path(os.environ.get("FJ_SRC", KITENV / "fj" / "src"))
CARD_CONFIG = os.environ.get("KIT_CONFIG", "a100")


FJ_PYTHON = os.environ.get(
    "FJ_PYTHON", str(VENV / "bin" / "python")
)  # the interpreter FoldJet runs in on this host
FJ_PYTHONPATH = os.environ.get(
    "FJ_PYTHONPATH",
    f"{KITENV}/fj/src:{KITENV}/engine/src:{Path.home()}/mwe/design/fj_deps",
)
FJ_CLI = "from foldjet.cli import console; raise SystemExit(console())"


def foldjet_cmd(a, weights: Path) -> tuple[list[str] | None, str]:
    """FoldJet's Caliby (``design sample --model caliby``) on the same input, or (None, reason)."""
    if not (FJ_SRC / "foldjet" / "design" / "caliby").exists():
        return (
            None,
            f"no foldjet.models.design.models.caliby in {FJ_SRC}: sync the worktree (the port is merged in `design`)",
        )
    if a.variant != "single":
        return (
            None,
            "variant ensemble32 conditions on 32 Protpardelle-1c conformers (a kit-side generator FoldJet does not have): compare `single` only",
        )
    ck = weights / "caliby" / "caliby.ckpt"
    return [
        FJ_PYTHON,
        "-c",
        FJ_CLI,
        "design",
        "sample",
        str(a.input),
        "--model",
        "caliby",
        "--checkpoint",
        str(ck),
        "--num",
        str(a.n),
        "--seed",
        str(a.seed),
        "--out-dir",
        "{OUT}/fj",
    ], ""


def extend(p) -> None:
    p.set_defaults(seed=37)  # upstream treats --seed 0 as "random"
    p.add_argument(
        "--input",
        type=Path,
        default=KIT / "opt/forward/xattempt_addon/tests/public_inputs/7xhz.cif",
    )
    p.add_argument("--variant", default="single", choices=["single", "ensemble32"])
    p.add_argument("--batch-size", type=int, default=16)


def timing(out: Path, _text: str) -> str:
    for f in sorted(out.glob("kit/timing.json")):
        try:
            t = json.loads(f.read_text())
            return "kit timing.json: " + ", ".join(
                f"{k}={t[k]}"
                for k in (
                    "clean_s",
                    "model_load_s",
                    "design_call_s",
                    "ensemble_s",
                    "total_s",
                )
                if k in t
            )
        except ValueError:
            return ""
    return ""


def build(a):
    path = f"{VENV}/bin:" + os.environ.get("PATH", "")
    jit = KITENV / "jit_caliby"
    env = {
        "PATH": path,
        "MODEL_PARAMS_DIR": str(WEIGHTS),
        "PYTHONHASHSEED": "0",
        "MODEL_OPT_JIT_ROOT": str(jit),
        "TRITON_CACHE_DIR": str(jit / "triton"),
    }
    fast_mode = "fast" if a.variant == "single" else "exact"
    arms = []
    for mode in ("off", fast_mode):
        cmd = [
            "bash",
            str(KIT / "run.sh"),
            "design",
            "--config",
            CARD_CONFIG,
            "--mode",
            mode,
            "--variant",
            a.variant,
            "--input",
            str(a.input),
            "--out_dir",
            "{OUT}/kit",
            "--num_seqs_per_pdb",
            str(a.n),
            "--batch_size",
            str(a.batch_size),
            "--seed",
            str(a.seed),
        ]
        arms.append(
            Arm(
                "caliby",
                mode,
                "Caliby",
                cmd,
                env,
                backend_pattern="STOCK" if mode == "off" else "ACTIVE",
                notes=f"kit {mode} variant={a.variant}; --config {CARD_CONFIG}",
            )
        )
    cmd, why = foldjet_cmd(a, WEIGHTS)
    fj_env = {
        "PYTHONPATH": FJ_PYTHONPATH,
        "PATH": path,
        "PYTHONUNBUFFERED": "1",
        "XDG_CACHE_HOME": str(KITENV / "jit_fj"),
        "TRITON_CACHE_DIR": str(KITENV / "jit_fj" / "triton"),
    }
    arms.append(
        Arm(
            "caliby",
            "foldjet",
            "Caliby",
            cmd,
            fj_env,
            backend_pattern="backends:",
            pending=why,
            notes="foldjet design sample --model caliby (500 sweeps, T 0.01, lcp: both arms' defaults); Gumbel streams differ so sequences differ; the kit also cleans the entry and loads the model inside its wall",
        )
    )
    return f"{a.input.name} {a.variant} x{a.n}", arms, a.n


if __name__ == "__main__":
    raise SystemExit(
        kit_main(
            "caliby",
            ("off", "fast", "exact", "foldjet"),
            build,
            extend,
            note_from=timing,
        )
    )
