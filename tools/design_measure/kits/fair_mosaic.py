"""k6fair Mosaic: like-for-like STEP time, kit (JAX) vs FoldJet, inside ONE sbatch H100 job (stdlib only; any python).

kit arm  : ``run.sh design --mode M`` with the kit driver COPIED to ``fair_mosaic_driver/`` (``MOSAIC_OPT_KIT``) whose recipe takes ``K6_LOSS=distogram``
           (4*BinderTargetContact + DistogramRadiusOfGyration(15) + WithinBinderContact + 0.3*HelixLoss: FoldJet's MOSAIC objective) or ``K6_LOSS=full``
           (the notebook loss: 2*BTC + WBC + 5*MPNN through the structure module). Reads ``t_iter_stage{1,2}_steady_s`` from results.json
           (the kit driver's own per-step time, first 2 steps of a stage dropped, so compile / first call excluded).
FoldJet  : ``fair_mosaic_fj.py`` (same CLI as mosaic.py, dtype switch, Hallucination.run between syncs; per design s/step).
Raw rows -> ~/kit-results/fair_k6/mosaic.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import fjconf

HOME = Path.home()
HERE = Path(__file__).resolve().parent
KROOT = HOME / "kitenv/mosaic"
KDIR = KROOT / "mosaic"
PIXI = HOME / "foldjet/.pixi/envs/default"
WT = HERE.parents[2]
OUT = HOME / "kit-results/fair_k6/mosaic.jsonl"
W2 = HOME / "mosaic-weights/boltz2/boltz2.miniworld.pt"
JIT = HOME / "kw-k6fair/jit_mosaic"


def kit_env(loss: str) -> dict:
    env = dict(os.environ)
    env.update(
        PATH=f"{KROOT}/venv/bin:{env['PATH']}",
        VIRTUAL_ENV=str(KROOT / "venv"),
        MOSAIC_CACHE_DIR=str(KROOT / "weights"),
        MODEL_OPT_JIT_ROOT=str(JIT),
        XDG_CACHE_HOME=str(KROOT / "cache"),
        TMPDIR=str(KROOT / "tmp"),
        PYTHONHASHSEED="0",
        PYTHONNOUSERSITE="1",
        PYTHONUNBUFFERED="1",
        MOSAIC_OPT_KIT=str(HERE / "fair_mosaic_driver"),
        K6_LOSS=loss,
        K6_NOREFOLD="1",
    )
    return env


def emit(row: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "a") as f:
        f.write(json.dumps(row) + "\n")
    print("ROW " + json.dumps(row), flush=True)


def kit(a) -> None:
    work = Path(a.work)
    if a.mode == "exact":
        r = C.run_kit_command(
            [
                "bash",
                str(KDIR / "run.sh"),
                "warm",
                "--config",
                "h100",
                "--mode",
                "exact",
                "--binder-length",
                "80",
            ],
            env=kit_env(a.loss),
            log=work / f"warm_exact_{a.loss}.log",
            cwd=KDIR,
        )
        print(f"[warm exact] rc={r.rc} wall={r.wall_s:.0f}", flush=True)
    for rep in range(a.reps):
        tag = f"{a.loss}_{a.mode}_r{rep}"
        out = work / "runs"
        shutil.rmtree(out / tag, ignore_errors=True)
        cmd = [
            "bash",
            str(KDIR / "run.sh"),
            "design",
            "--config",
            "h100",
            "--mode",
            a.mode,
            "--out",
            str(out),
            "--tag",
            tag,
            "--seed",
            str(rep),
            "--binder-length",
            "80",
            "--steps1",
            str(a.steps1),
            "--steps2",
            str(a.steps2),
        ]
        res = C.run_kit_command(
            cmd, env=kit_env(a.loss), log=work / f"{tag}.log", cwd=KDIR
        )
        p = out / tag / "results.json"
        run = json.loads(p.read_text()).get("run", {}) if p.exists() else {}
        active = next(
            (
                ln
                for ln in res.text().splitlines()
                if "[mosaic-opt]" in ln and ("ACTIVE" in ln or "NOT ACTIVE" in ln)
            ),
            "",
        )
        emit(
            {
                "arm": "kit",
                "mode": a.mode,
                "loss": a.loss,
                "rep": rep,
                "rc": res.rc,
                "steps1": a.steps1,
                "steps2": a.steps2,
                "s1": run.get("t_iter_stage1_steady_s"),
                "s2": run.get("t_iter_stage2_steady_s"),
                "first_iter_s": run.get("t_first_iter_s"),
                "wall_s": round(res.wall_s, 1),
                "steady_util": res.stats["steady"],
                "whole_util": res.stats["whole"],
                "job": os.environ.get("SLURM_JOB_ID"),
                "active": active[:200],
            }
        )


def foldjet(a) -> None:
    work = Path(a.work)
    env = dict(os.environ)
    env.update(
        PATH=f"{PIXI}/bin:{env['PATH']}",
        LD_LIBRARY_PATH=f"{PIXI}/lib",
        CUDA_HOME=str(PIXI),
        PYTHONPATH=f"{WT}/src:{HOME}/foldjet-engine/src",
        PYTHONNOUSERSITE="1",
        PYTHONUNBUFFERED="1",
        K6_ACT=a.act,
        **fjconf.env({"design.hallucination.timings": True}),
    )
    for rep in range(a.reps):
        out = work / f"fj_{a.act}_rc{a.recycles}_r{rep}"
        shutil.rmtree(out, ignore_errors=True)
        cmd = [
            "python",
            str(HERE / "fair_mosaic_fj.py"),
            "design",
            "hallucinate",
            "mosaic",
            "--target",
            str(KROOT / "inputs/1BRS.pdb"),
            "--chain",
            "D",
            "--binder-length",
            "80",
            "--weights",
            str(W2),
            "--out",
            str(out),
            "--num-designs",
            str(a.designs),
            "--seed",
            str(rep),
            "--recycles",
            str(a.recycles),
        ]
        res = C.run_foldjet_command(
            cmd, env=env, log=work / f"fj_{a.act}_rc{a.recycles}_r{rep}.log", cwd=WT
        )
        runs = [
            json.loads(m)
            for m in re.findall(r"^K6RUN (\{.*\})$", res.text(), flags=re.MULTILINE)
        ]
        emit(
            {
                "arm": "foldjet",
                "act": a.act,
                "recycles": a.recycles,
                "rep": rep,
                "rc": res.rc,
                "per_design_s_per_step": [r["s_per_step"] for r in runs],
                "steps": runs[0]["steps"] if runs else None,
                "peak_alloc_gib": max(
                    (r.get("peak_alloc_gib", 0) for r in runs), default=None
                ),
                "peak_reserved_gib": max(
                    (r.get("peak_reserved_gib", 0) for r in runs), default=None
                ),
                "ckpt": os.environ.get("FJ_DESIGN_CKPT", "auto"),
                "tag": os.environ.get("K6_TAG", ""),
                "wall_s": round(res.wall_s, 1),
                "steady_util": res.stats["steady"],
                "whole_util": res.stats["whole"],
                "job": os.environ.get("SLURM_JOB_ID"),
                "tail": "" if runs else res.text()[-600:],
            }
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["kit", "foldjet"])
    ap.add_argument("--mode", default="off")
    ap.add_argument("--loss", default="distogram")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--steps1", type=int, default=20)
    ap.add_argument("--steps2", type=int, default=10)
    ap.add_argument("--act", default="bf16")
    ap.add_argument("--recycles", type=int, default=0)
    ap.add_argument("--designs", type=int, default=4)
    ap.add_argument("--work", default=str(HOME / "kitcmp/work_k6_mosaic"))
    a = ap.parse_args()
    Path(a.work).mkdir(parents=True, exist_ok=True)
    (kit if a.arm == "kit" else foldjet)(a)


if __name__ == "__main__":
    main()
