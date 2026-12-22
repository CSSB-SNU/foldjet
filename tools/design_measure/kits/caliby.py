# ruff: noqa: T201
"""Caliby: Anthropic kit (``off`` = stock, ``fast``; ``ensemble32``: ``off`` / ``exact``) against FoldJet's Caliby, FoldJet side PENDING.

FoldJet's Caliby is being ported in kw-cal; ``foldjet_cmd`` below returns None until ``foldjet.design.caliby`` exists in ``FJ_SRC`` and is
filled in then (same input, ``--n`` sequences per backbone, same seed). The kit side is complete and smoke-tested alone.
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


def foldjet_cmd(a) -> tuple[list[str] | None, str]:  # noqa: ARG001
    """FoldJet command line for the same input, or (None, reason) while the port is not in the tree."""
    if not (FJ_SRC / "foldjet" / "design" / "caliby").exists():
        return None, f"no foldjet.design.caliby in {FJ_SRC} (port in progress in kw-cal); fill foldjet_cmd() when its CLI exists"
    return None, "foldjet.design.caliby exists but its CLI is not wired into this runner yet: add the command here"


def extend(p) -> None:
    p.set_defaults(seed=37)  # upstream treats --seed 0 as "random"
    p.add_argument("--input", type=Path, default=KIT / "opt/forward/xattempt_addon/tests/public_inputs/7xhz.cif")
    p.add_argument("--variant", default="single", choices=["single", "ensemble32"])
    p.add_argument("--batch-size", type=int, default=16)


def timing(out: Path, _text: str) -> str:
    for f in sorted(out.glob("kit/timing.json")):
        try:
            t = json.loads(f.read_text())
            return "kit timing.json: " + ", ".join(f"{k}={t[k]}" for k in ("clean_s", "model_load_s", "design_call_s", "ensemble_s", "total_s") if k in t)
        except ValueError:
            return ""
    return ""


def build(a):
    path = f"{VENV}/bin:" + os.environ.get("PATH", "")
    jit = KITENV / "jit_caliby"
    env = {"PATH": path, "MODEL_PARAMS_DIR": str(WEIGHTS), "PYTHONHASHSEED": "0", "MODEL_OPT_JIT_ROOT": str(jit), "TRITON_CACHE_DIR": str(jit / "triton")}
    fast_mode = "fast" if a.variant == "single" else "exact"
    arms = []
    for mode in ("off", fast_mode):
        cmd = ["bash", str(KIT / "run.sh"), "design", "--config", CARD_CONFIG, "--mode", mode, "--variant", a.variant, "--input", str(a.input), "--out_dir", "{OUT}/kit",
               "--num_seqs_per_pdb", str(a.n), "--batch_size", str(a.batch_size), "--seed", str(a.seed)]
        arms.append(Arm("caliby", mode, "Caliby", cmd, env, backend_pattern="STOCK" if mode == "off" else "ACTIVE", notes=f"kit {mode} variant={a.variant}; --config {CARD_CONFIG}"))
    cmd, why = foldjet_cmd(a)
    arms.append(Arm("caliby", "foldjet", "Caliby", cmd, {}, pending=why))
    return f"{a.input.name} {a.variant} x{a.n}", arms, a.n


if __name__ == "__main__":
    raise SystemExit(kit_main("caliby", ("off", "fast", "exact", "foldjet"), build, extend, note_from=timing))
