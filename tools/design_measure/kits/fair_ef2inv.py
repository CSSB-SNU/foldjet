"""k6fair ef2inv: LOOP s/step, kit vs FoldJet, graph capture / load / compile excluded on both arms, inside ONE sbatch H100 job (stdlib only).

kit     : ef2inv.py's own command + env (cu130 container for fast/big); the per-step wall of ``steps.jsonl`` rows (kind=design, CUDA-synchronised) is copied to
          ~/kit-results/fair_k6/ef2inv_steps/ and the steady figure is the mean / median of steps[2:] (first two calls dropped).
FoldJet : fair_ef2inv_fj.py = ``design hallucinate ef2inv`` with Hallucination.run timed between syncs (design.capture is a separate phase); 3 designs per process,
          design 0 reported separately, steady = designs 1.. (s/step = run seconds / 150).
Checkpoints differ (kit: Biohub ESMFold2 inversion models, 48-block; FoldJet: converted esmfold2-fast, 24-block): NOT the same model.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import ef2inv as E
import fjconf

HOME = Path.home()
OUT = Path(os.environ.get("FAIR_OUT", HOME / "kit-results/fair_k6/ef2inv.jsonl"))
STEPS_DIR = HOME / "kit-results/fair_k6/ef2inv_steps"
HERE = Path(__file__).resolve().parent
WT = Path(
    os.environ.get("FJ_FOLDJET", str(HERE.parents[2]))
)  # FoldJet tree whose src is imported (A/B of two trees from one script)


def emit(row: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "a") as f:
        f.write(json.dumps(row) + "\n")
    print("ROW " + json.dumps(row), flush=True)


def kit(a) -> None:
    W, UPM = E.W, E.UPM
    for rep in range(1, a.reps + 1):
        out = Path(a.work) / f"kit_{a.mode}_{rep}"
        shutil.rmtree(out, ignore_errors=True)
        env = {
            "PATH": f"{W}/venv/bin:{E.CUDA}/bin:/opt/ohpc/pub/compiler/gcc/12.4.0/bin:/usr/bin:/bin",
            "CUDA_HOME": E.CUDA,
            "HF_HOME": W / "weights",
            "HF_HUB_OFFLINE": "1",
            "XDG_CACHE_HOME": W / "cache",
            "TRITON_CACHE_DIR": W / "cache/triton",
            "TORCH_EXTENSIONS_DIR": W / "cache/torch_ext",
            "TORCHINDUCTOR_CACHE_DIR": W / "cache/inductor",
            "MODEL_OPT_JIT_ROOT": W / "jit",
            "XFORMERS_IGNORE_FLASH_VERSION_CHECK": "1",
            "NVTE_FRAMEWORK": "pytorch",
            "PYTHONNOUSERSITE": "1",
            "TMPDIR": W / "tmp",
            "PYTHONHASHSEED": "0",
        }
        argv = [
            "bash",
            str(UPM / "run.sh"),
            "design",
            "--config",
            "h100",
            "--mode",
            a.mode,
            "--target-name",
            "pd-l1",
            "--binder-len",
            "80",
            "--seed",
            "0",
            "--out",
            str(out),
        ]
        compat = a.mode in ("fast", "big")
        if compat:
            tk = HOME / "foldforge-scratch/cuda13tk/.pixi/envs/default"
            env["CU130_EXTRA_LD"] = (
                f"{HOME}/foldforge-scratch/anthropic-kits/libstdcxx:{tk}/lib"
            )
            env.update(
                CC=tk / "bin/gcc",
                CXX=tk / "bin/g++",
                PATH=f"{W}/venv/bin:{E.CUDA}/bin:{tk}/bin:/usr/bin:/bin",
            )
        run = C.run_kit_command(
            argv,
            cwd=UPM,
            env=env,
            wrapper=[str(E.CU130)] if compat else (),
            log=Path(a.work) / f"kit_{a.mode}_r{rep}.log",
        )
        ts, kinds = [], {}
        f = out / "steps.jsonl"
        if f.exists():
            STEPS_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copy(
                f,
                STEPS_DIR
                / f"{a.mode}_r{rep}_job{os.environ.get('SLURM_JOB_ID', 'x')}.jsonl",
            )
            for line in f.read_text().splitlines():
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                kinds[d.get("kind", "design")] = (
                    kinds.get(d.get("kind", "design"), 0) + 1
                )
                if d.get("kind", "design") == "design" and isinstance(
                    d.get("wall_s"), (int, float)
                ):
                    ts.append(float(d["wall_s"]))
        w = ts[2:]
        emit(
            {
                "arm": "kit",
                "mode": a.mode,
                "rep": rep,
                "rc": run.rc,
                "n_design_steps": len(ts),
                "kinds": kinds,
                "first_two_s": ts[:2],
                "mean_s": statistics.mean(w) if w else None,
                "median_s": statistics.median(w) if w else None,
                "min_s": min(w) if w else None,
                "max_s": max(w) if w else None,
                "wall_s": round(run.wall_s, 1),
                "steady_util": run.stats["steady"],
                "whole_util": run.stats["whole"],
                "job": os.environ.get("SLURM_JOB_ID"),
                "active": run.grep("[ef2inv-opt] ACTIVE")[:160],
            }
        )
        shutil.rmtree(out, ignore_errors=True)


def foldjet(a) -> None:
    for rep in range(1, a.reps + 1):
        out = Path(a.work) / f"fj_{rep}"
        shutil.rmtree(out, ignore_errors=True)
        env = {
            "PATH": f"{E.FJ_BASE}/bin:/usr/bin:/bin",
            "LD_LIBRARY_PATH": E.FJ_BASE / "lib",
            "CUDA_HOME": E.FJ_BASE,
            "PYTHONPATH": f"{WT}/src:{os.environ.get('FJ_ENGINE', str(HOME / 'foldjet-engine'))}/src",
            "PYTHONNOUSERSITE": "1",
            "HF_HUB_OFFLINE": "1",
            "PYTHONHASHSEED": "0",
            **fjconf.env(
                {"paths.checkpoint_dir": E.CK, "design.hallucination.timings": True}
            ),
        }
        argv = [
            "python",
            "-u",
            str(HERE / "fair_ef2inv_fj.py"),
            "design",
            "hallucinate",
            "ef2inv",
            "--target",
            str(E.TARGET_PDB),
            "--chain",
            "A",
            "--binder-length",
            "80",
            "--weights",
            str(E.CK / "esmfold2-fast/esmfold2_fast.miniworld.pt"),
            "--esmc",
            str(HOME / "esmc-6b"),
            "--ccd",
            str(HOME / "ef2-release/ccd.pkl"),
            "--out",
            str(out),
            "--num-designs",
            str(a.designs),
            "--seed",
            "0",
        ]
        run = C.run_foldjet_command(
            argv, cwd=HOME, env=env, log=Path(a.work) / f"fj_r{rep}.log"
        )
        runs = [
            json.loads(m)
            for m in re.findall(r"^K6RUN (\{.*\})$", run.text(), flags=re.MULTILINE)
        ]
        emit(
            {
                "arm": "foldjet",
                "rep": rep,
                "rc": run.rc,
                "s_per_step": [r["s_per_step"] for r in runs],
                "steps": runs[0]["steps"] if runs else None,
                "wall_s": round(run.wall_s, 1),
                "steady_util": run.stats["steady"],
                "whole_util": run.stats["whole"],
                "job": os.environ.get("SLURM_JOB_ID"),
                "backend": run.grep("backends:")[:200],
                "tail": "" if runs else run.text()[-600:],
            }
        )
        shutil.rmtree(out, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["kit", "foldjet"])
    ap.add_argument("--mode", default="off")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--designs", type=int, default=3)
    ap.add_argument("--work", default=str(HOME / "kitcmp/work_k6_ef2inv"))
    a = ap.parse_args()
    Path(a.work).mkdir(parents=True, exist_ok=True)
    (kit if a.arm == "kit" else foldjet)(a)


if __name__ == "__main__":
    main()
