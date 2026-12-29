"""ESM-C: Anthropic kit (``ESMC_OPT`` unset = ``off`` = stock, ``exact``) against FoldJet's ESM-C (the tower ef2inv drives), one forward op.

Comparable op: the masked-LM forward of ``--batch`` x (``--length`` + 2) tokens (same ids on both arms), bf16, warm, in one process (``esmc_driver.py``).
The row's ``per_design_s`` is the warm median forward / batch (one sequence); ``wall_s`` is the whole process (import + weights + the forward loop).
Kit arm runs under the CUDA-13 forward-compat container route (``cu130run.sh``-style, the cluster driver is 575); FoldJet arm in its pixi env. H100 only.
usage: esmc.py [--modes off,exact,foldjet] [--variant 6b|600m|300m] [--batch 8] [--length 256] [--fwd-reps 30] [--reps 1] [--dry-run]
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from _arms import Arm, kit_main

HERE = Path(__file__).resolve().parent
KITENV = Path(os.environ.get("KITENV", Path.home() / "kitenv"))
VENV = Path(os.environ.get("KIT_VENV", KITENV / "esmc-venv"))
HF_HOME = Path(os.environ.get("ESMC_HF_HOME", KITENV / "weights" / "esmc" / "hf"))
CU130 = os.environ.get("CU130_RUN", str(KITENV / "cu130run.sh"))
FJ_PYTHON = os.environ.get(
    "FJ_PYTHON", str(Path.home() / "foldjet/.pixi/envs/default/bin/python")
)
FJ_SRC = os.environ.get("FJ_SRC", str(Path.home() / "kw-kitB/foldjet/src"))
ENGINE_SRC = os.environ.get("ENGINE_SRC", str(Path.home() / "foldjet-engine/src"))
SIZE = {"300m": "300M", "600m": "600M", "6b": "6B"}


def snapshot(variant: str) -> str:
    """The kit's digest-checked HF snapshot of the variant (also what the FoldJet arm loads, so both arms read the very same files)."""
    hits = sorted(
        (HF_HOME / "hub" / f"models--biohub--ESMC-{SIZE[variant]}" / "snapshots").glob(
            "*"
        )
    )
    return str(hits[0]) if hits else ""


def extend(p) -> None:
    p.set_defaults(reps=1)
    p.add_argument("--variant", default="6b", choices=["300m", "600m", "6b"])
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--length", type=int, default=256)
    p.add_argument(
        "--fwd-reps",
        type=int,
        default=30,
        help="forward calls per process (cold + 2nd dropped inside the driver)",
    )
    p.add_argument(
        "--fj-weights",
        default="",
        help="FoldJet arm: checkpoint dir (default: the kit snapshot of the variant)",
    )
    p.add_argument("--hidden", action="store_true")


def build(a):
    drv = str(HERE / "esmc_driver.py")
    common = [
        "--variant",
        a.variant,
        "--batch",
        str(a.batch),
        "--length",
        str(a.length),
        "--reps",
        str(a.fwd_reps),
        "--seed",
        str(a.seed),
    ] + (["--hidden"] if a.hidden else [])
    cc = Path.home() / "foldforge-scratch/cuda13tk/.pixi/envs/default/bin"
    base = {
        "PATH": f"{VENV}/bin:{cc}:" + os.environ.get("PATH", ""),
        "HF_HOME": str(HF_HOME),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONHASHSEED": "0",
        "XDG_CACHE_HOME": str(KITENV / "cache"),
        "MODEL_OPT_JIT_ROOT": str(KITENV / "jit_esmc"),
        "TRITON_CACHE_DIR": str(KITENV / "jit_esmc" / "triton"),
        "CC": str(cc / "gcc"),
        "CXX": str(cc / "g++"),
        "CUDA_HOME": str(cc.parent),
        "KIT_RUNNER": "1",
        "KIT_HOME": str(KITENV / "home"),
        "CU130_EXTRA_LD": str(
            Path.home() / "foldforge-scratch/anthropic-kits/libstdcxx"
        )
        + f":{VENV}/lib/python3.12/site-packages/nvidia/cu13/lib",
    }
    arms = []
    for mode in ("off", "exact"):
        env = dict(base)
        if mode != "off":
            env["ESMC_OPT"] = mode
        arms.append(
            Arm(
                "esmc",
                mode,
                f"ESMC-{a.variant}",
                [
                    "bash",
                    "-c",
                    'export HOME=$KIT_HOME; exec "$@"',
                    "_",
                    str(VENV / "bin" / "python"),
                    drv,
                    "--arm",
                    "kit",
                    *common,
                ],
                env,
                wrapper=[CU130],
                backend_pattern="[esmc-opt] APPLIED",
                notes=f"kit {mode}: cu130 stack on the 575 driver through forward-compat libcuda; bf16 autocast; ESMC.from_pretrained(esmc_{a.variant})",
            )
        )
    fw = a.fj_weights or snapshot(a.variant)
    fj = [FJ_PYTHON, drv, "--arm", "foldjet", "--weights", fw, *common]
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
    arms.append(
        Arm(
            "esmc",
            "foldjet",
            f"ESMC-{a.variant}",
            fj if fw else None,
            fj_env,
            backend_pattern="DRV_SUMMARY",
            pending=""
            if fw
            else f"no FoldJet checkpoint dir for variant {a.variant}: give --fj-weights ",
            notes="foldjet: load_esmc_masked_lm, bf16 weights (vendored Biohub ESMC, tower of ef2inv)",
        )
    )
    return f"ESMC-{a.variant} B={a.batch} L={a.length}", arms, a.batch


def _summary(text: str) -> dict:
    for line in text.splitlines():
        if line.startswith("DRV_SUMMARY "):
            return json.loads(line.split(" ", 1)[1])
    return {}


def per_design(_out: Path, text: str) -> float | None:
    s = _summary(text)
    return round(s["warm_median_ms"] / 1e3 / s["B"], 5) if s else None


def note(_out: Path, text: str) -> str:
    s = _summary(text)
    if not s:
        return "no DRV_SUMMARY in the log"
    return (
        f"per_design_s = warm forward / batch: median {s['warm_median_ms']:.2f} ms (min {s['warm_min_ms']:.2f}, max {s['warm_max_ms']:.2f}), cold {s['cold_ms']:.1f} ms, "
        f"{s['tokens_per_s']:.0f} tok/s, peak {s['peak_gib']:.1f} GiB; wall_s includes import + weights load"
    )


if __name__ == "__main__":
    raise SystemExit(
        kit_main(
            "esmc",
            ("off", "exact", "foldjet"),
            build,
            extend,
            note_from=note,
            per_design_from=per_design,
        )
    )
