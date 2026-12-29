"""Fair Genie 3 re-measurement: WARM per-batch loop time, same work, matched precision, start-up / model load / graph capture excluded on both arms.

One arm per call, one process per rep, ``--n`` designs in batches of 16 of ONE length (so batch 1 of every process is cold and is dropped inside the process; reps 1-2 are
dropped again when >= 5 reps ran, as in the other tables). Per-batch seconds come from each side's own clocks:
  kit exact / fast : ``timings.json`` ``per_batch[].wall_s`` (CUDA-synchronised, capacity probe + capture inside batch 1 only; reuse batches later)
  kit off          : ``generation_stats/main_rank_0.json`` (first_batch_seconds, batch_seconds_total over sample_count / batch_size batches)
  FoldJet          : ``fj_genie3_timed.py`` (``Run.sample`` = captured DDIM loop, and ``sample_batch`` = + featurise + noise draws + read-back)
Rows go to ``~/kit-results/fair_k6/genie3.jsonl``. Util: ``window.py`` steady / whole of the whole command (3 batches in one process).
usage: fair_genie3.py --arm off|exact|fast|fj-bf16|fj-tf32|fj-fp32 --length 100 --n 48 --reps 5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import run_foldjet_command, run_kit_command, write_row

HOME = Path(os.environ["HOME"])
KROOT = HOME / "kitenv/genie3"
KDIR = KROOT / "genie3"
WEIGHTS = KROOT / "weights/pretrained/v1"
FJ_WT = Path(os.environ.get("FJ_WT", HOME / "kw-k6fair/foldjet"))
ENGINE = Path(os.environ.get("FJ_ENGINE", HOME / "foldjet-engine"))
PIXI = HOME / "foldjet/.pixi/envs/default"
OUT = (
    Path(os.environ["FAIR_OUT"])
    if "FAIR_OUT" in os.environ
    else HOME / "kit-results/fair_k6/genie3.jsonl"
)
BATCH = 16


def kit_env() -> dict[str, str]:
    env = dict(os.environ)
    venv = KROOT / "venv"
    env.update(
        PATH=f"{venv}/bin:{env['PATH']}", VIRTUAL_ENV=str(venv), GENIE3_ROOT=str(KROOT / "src/genie3"), GENIE3_WEIGHTS=str(WEIGHTS),
        MODEL_OPT_JIT_ROOT=str(KROOT / "jit"), XDG_CACHE_HOME=str(KROOT / "cache"), TMPDIR=str(KROOT / "tmp"),
        PYTHONHASHSEED="0", PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1", TRITON_CACHE_DIR=str(KROOT / "jit/triton"),
    )  # fmt: skip
    return env


def fj_env(times: Path) -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        PATH=f"{PIXI}/bin:{env['PATH']}", LD_LIBRARY_PATH=f"{PIXI}/lib", CUDA_HOME=str(PIXI), PYTHONPATH=f"{FJ_WT}/src:{ENGINE}/src",
        PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", FAIR_TIMES_JSON=str(times),
    )  # fmt: skip
    return env


def request(path: Path, length: int, n: int) -> None:
    path.write_text(
        "experiment:\n  name: k6fair_unconditional\n\npaths:\n  rootdir: examples/unconditional/output\n\ngeneration:\n  dataset:\n    source: unconditional\n"
        f"    min_length: {length}\n    max_length: {length}\n    length_step: 50\n    n_sample: {n}\n  sampler:\n    sampler:\n      direction_scale: 0.8\n\n"
        "evaluation:\n  version: unconditional\n  folding:\n    model_name: esmfold\n"
    )


def kit_batches(arm: str, out: Path, n: int) -> dict:
    if arm == "off":
        stats = json.loads((out / "generation_stats/main_rank_0.json").read_text())
        nb = -(-stats["sample_count"] // BATCH)
        warm = (
            (stats["batch_seconds_total"] - stats["first_batch_seconds"]) / (nb - 1)
            if nb > 1
            else None
        )
        return {
            "first": stats["first_batch_seconds"],
            "warm": [warm] * (nb - 1) if warm else [],
            "note": "off: only the mean of batches 2.. is exposed (total - first) / (nb - 1)",
        }
    t = json.loads((out / "timings.json").read_text())
    pb = t["per_batch"]
    return {
        "first": pb[0]["wall_s"],
        "warm": [p["wall_s"] for p in pb[1:]],
        "probe": [p.get("probe_s") for p in pb],
        "graph": [p.get("graph") for p in pb],
        "sampling_loop_s": t.get("sampling_loop_s"),
        "graph_capture_s": t.get("graph_capture_s"),
        "precision": t.get("precision_policy", {}).get("policy"),
        "n_designs": t.get("n_designs"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--length", type=int, default=100)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--tag", default="final")
    ap.add_argument("--work", type=Path, default=HOME / "kitcmp/work_fair_g3")
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    arm = a.arm
    for rep in range(a.reps):
        base = a.work / f"{arm}_L{a.length}_r{rep}"
        log = Path(str(base) + ".log")
        info: dict = {}
        if arm.startswith("fj-"):
            prec = arm[3:]
            spec = Path(str(base) + ".spec.yaml")
            spec.write_text(
                f"length: {a.length}\nbatch_size: {BATCH}\nprecision: {prec}\n"
            )
            times = Path(str(base) + ".times.json")
            times.unlink(missing_ok=True)
            cmd = [
                "python",
                str(Path(__file__).resolve().parent / "fj_genie3_timed.py"),
                "design",
                "generate",
                "genie3",
                "--spec",
                str(spec),
                "--weights",
                str(WEIGHTS / "checkpoints"),
                "--out",
                str(base) + "_out",
                "--num",
                str(a.n),
                "--seed",
                "0",
            ]
            res = run_foldjet_command(cmd, env=fj_env(times), log=log, cwd=FJ_WT)
            calls = json.loads(times.read_text()) if times.exists() else []
            loops = [c["s"] for c in calls if c["kind"] == "loop"]
            batches = [c["s"] for c in calls if c["kind"] == "batch"]
            info = {
                "first": loops[0] if loops else None,
                "warm": loops[1:],
                "warm_with_featurise": batches[1:],
                "first_with_featurise": batches[0] if batches else None,
                "precision": [c.get("precision") for c in calls if c["kind"] == "loop"][
                    :1
                ],
                "n_calls": len(loops),
            }
        else:
            req = a.work / f"request_L{a.length}_n{a.n}.yaml"
            request(req, a.length, a.n)
            out = Path(str(base) + "_out")
            cmd = [
                "bash",
                str(KDIR / "run.sh"),
                "design",
                "--config",
                "h100",
                "--mode",
                arm,
                "--input",
                str(req),
                "--out_dir",
                str(out),
                "--batch_size",
                str(BATCH),
                "--seed",
                "0",
            ]
            res = run_kit_command(cmd, env=kit_env(), log=log, cwd=KDIR)
            try:
                info = kit_batches(arm, out, a.n)
            except Exception as e:
                info = {"error": repr(e)}
        row = {
            "kit": "genie3",
            "arm": "foldjet" if arm.startswith("fj-") else "kit",
            "mode": arm,
            "model": "genie3 v1",
            "input": f"unconditional L={a.length}, n={a.n}, batch {BATCH}, seed 0",
            "n": a.n,
            "wall_s": round(res.wall_s, 2),
            "per_design_s": None,
            "steady": res.stats["steady"],
            "whole": res.stats["whole"],
            "backend_line": res.grep("ACTIVE") or res.grep("backends:"),
            "env": os.environ.get("SLURM_JOB_ID", "-"),
            "notes": json.dumps({"tag": a.tag, "rep": rep, "rc": res.rc, **info}),
            "rep": rep,
            "length": a.length,
        }
        write_row(OUT, **row)
        print(
            f"[{arm} L{a.length} rep {rep}] rc={res.rc} wall={res.wall_s:.1f} warm={info.get('warm')} steady={res.stats['steady']} whole={res.stats['whole']}",
            flush=True,
        )
        if res.rc != 0:
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
