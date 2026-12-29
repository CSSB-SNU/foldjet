"""Fair ESM-IF1 re-measurement (5YH2 chain C, fp32 / TF32 off on both arms): WARM sampling time per ``--batch`` samples, start-up and model load excluded.

  off     : ``if1_off_timed.py`` in the kit venv = the stock script's statements (``model.sample`` per sample), per-sample CUDA-synced times, sample 1 cold; per-batch figure = median warm sample x batch
  fast    : the kit's own ``CALL``/``ITEM`` lines (``model_s`` = CUDA-synced encoder + decode loop per forward of ``--batch`` rows), ``--num-samples 3*batch``, forwards 2.. are warm
  foldjet : ``if1_fj_timed.py`` = ``Sampler.sample`` (encoder + CUDA-graph decode + read-back + sequences) per call of ``--batch`` samples, call 1 cold, calls 2.. warm
One process per rep. Rows -> ``~/kit-results/fair_k6/esm_if1.jsonl``; util = ``window.py`` over the whole command (3-6 calls in one process).
usage: fair_esm_if1.py --arm off|fast|foldjet --batch 16 --reps 5
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import run_foldjet_command, run_kit_command, write_row

HOME = Path(os.environ["HOME"])
KITENV = HOME / "kitenv"
KIT = KITENV / "anthropic/esm_if1"
VENV = KITENV / "esm_if1-venv"
WEIGHTS = KITENV / "weights/esm_if1/esm_if1_gvp4_t16_142M_UR50.pt"
PDB = KITENV / "inputs/5YH2.pdb"
FJ_WT = Path(os.environ.get("FJ_WT", HOME / "kw-k6fair/foldjet"))
ENGINE = HOME / "foldjet-engine"
PIXI = HOME / "foldjet/.pixi/envs/default"
OUT = HOME / "kit-results/fair_k6/esm_if1.jsonl"
HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--off-samples", type=int, default=12)
    ap.add_argument("--tag", default="final")
    ap.add_argument("--work", type=Path, default=HOME / "kitcmp/work_fair_if1")
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    kenv = {
        "PATH": f"{VENV}/bin:" + os.environ["PATH"],
        "ESM_IF1_WEIGHTS": str(WEIGHTS),
        "PYTHONHASHSEED": "0",
        "MODEL_OPT_STATE": str(KITENV / "state_esm_if1"),
        "PYTHONUNBUFFERED": "1",
    }
    for rep in range(a.reps):
        base = a.work / f"{a.arm}_b{a.batch}_r{rep}"
        log = Path(str(base) + ".log")
        info: dict = {}
        if a.arm == "off":
            cmd = [
                str(VENV / "bin/python"),
                str(HERE / "if1_off_timed.py"),
                str(PDB),
                "C",
                str(a.off_samples),
            ]
            res = run_kit_command(cmd, env=kenv, log=log, cwd=str(a.work))
            m = re.findall(r"IF1OFF (\{.*\})", res.text())
            if m:
                d = json.loads(m[-1])
                info = {
                    "first": d["sample_s"][0],
                    "warm_per_sample": d["sample_s"][1:],
                    "tf32_matmul": d["tf32_matmul"],
                    "matmul_precision": d["matmul_precision"],
                    "torch": d["torch"],
                    "length": d["length"],
                }
                s = sorted(d["sample_s"][1:])
                info["warm"] = [
                    s[len(s) // 2] * a.batch
                ]  # per batch of `batch` samples
        elif a.arm == "fast":
            cmd = [
                "bash",
                str(KIT / "run.sh"),
                "design",
                "--config",
                "h100",
                "--mode",
                "fast",
                str(PDB),
                "--chain",
                "C",
                "--temperature",
                "1.0",
                "--num-samples",
                str(3 * a.batch),
                "--outpath",
                str(base) + ".fasta",
                "--seed",
                "37",
                "--batch_size",
                str(a.batch),
            ]
            res = run_kit_command(cmd, env=kenv, log=log, cwd=str(KIT))
            model_s = [
                float(x) for x in re.findall(r"ITEM .*?model_s=([0-9.]+)", res.text())
            ]
            info = {
                "first": model_s[0] if model_s else None,
                "warm": model_s[1:],
                "n_forwards": len(model_s),
            }
        else:
            fjenv = {
                "PATH": f"{PIXI}/bin:" + os.environ["PATH"],
                "LD_LIBRARY_PATH": f"{PIXI}/lib",
                "CUDA_HOME": str(PIXI),
                "CUTLASS_PATH": str(HOME / "cutlass"),
                "PYTHONPATH": f"{FJ_WT}/src:{ENGINE}/src",
                "PYTHONUNBUFFERED": "1",
                "XDG_CACHE_HOME": str(KITENV / "jit_fj"),
                "TRITON_CACHE_DIR": str(KITENV / "jit_fj/triton"),
            }
            cmd = [
                str(PIXI / "bin/python"),
                str(HERE / "if1_fj_timed.py"),
                str(PDB),
                "--checkpoint",
                str(WEIGHTS),
                "--chain",
                "C",
                "--num",
                str(a.batch),
                "--calls",
                "6",
                "--precision",
                "fp32",
            ]
            res = run_foldjet_command(cmd, env=fjenv, log=log, cwd=str(FJ_WT))
            m = re.findall(r"IF1FJ (\{.*\})", res.text())
            if m:
                d = json.loads(m[-1])
                info = {
                    "first": d["call_s"][0],
                    "warm": d["call_s"][1:],
                    "stream_call_s": d["stream_call_s"],
                    "load_s": d["load_s"],
                    "tf32_matmul": d["tf32_matmul"],
                    "matmul_precision": d["matmul_precision"],
                    "length": d["length"],
                }
        row = {
            "kit": "esm_if1",
            "arm": "foldjet" if a.arm == "foldjet" else "kit",
            "mode": a.arm,
            "model": "ESM-IF1",
            "input": f"5YH2:C T=1.0 fp32, {a.batch} samples per call",
            "n": a.batch,
            "wall_s": round(res.wall_s, 2),
            "per_design_s": None,
            "steady": res.stats["steady"],
            "whole": res.stats["whole"],
            "backend_line": res.grep("ACTIVE") or res.grep("backend"),
            "env": os.environ.get("SLURM_JOB_ID", "-"),
            "notes": json.dumps(
                {"tag": a.tag, "rep": rep, "rc": res.rc, "batch": a.batch, **info}
            ),
            "rep": rep,
        }
        write_row(OUT, **row)
        print(
            f"[{a.arm} b{a.batch} rep {rep}] rc={res.rc} wall={res.wall_s:.1f} warm={info.get('warm')} steady={res.stats['steady']} whole={res.stats['whole']}",
            flush=True,
        )
        if res.rc != 0:
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
