"""Genie 3 kit (``genie3 generate``, unconditional C-alpha backbones) vs FoldJet's native ``design generate genie3``.

Run inside an H100 sbatch job (never on the login node)::

    python3 genie3.py --modes off,exact,fast --n 16 --length 100 [--foldjet]

Input (both sides): unconditional generation, one length (default 100), ``--n`` designs in ONE batch (kit ``--batch_size n``; FoldJet
``--num n``), seed 0, release weights ``yeqinglin/genie3`` v1 (the kit's downloader fetched them into a private directory; FoldJet reads
the same files). Both arms run ``--reps`` fresh processes; the first pass is cold (the kit's ``fast`` compiles per new length and batch size; FoldJet captures
its graphs) and is dropped from the median. ``per_design_s`` = command wall / n on BOTH arms (start-up included: ``design generate`` prints no per-design
timing); the kit's own ``sampling_loop_s / n_designs`` (``timings.json``; ``off`` writes none: ``ready t / n``) is in ``notes`` as ``kit_internal_s_per_design``.
Conditional kit requests (binder design, motif scaffolding) have no FoldJet counterpart: FoldJet's Genie 3 is unconditional only (docs/guides/DESIGN.md).

FoldJet's ``design generate genie3`` is on ``design`` since the Genie 3 merge; if absent in ``FJ_WT`` the runner writes a ``pending`` row.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fjconf
from common import (
    results_path,
    run_foldjet_command,
    run_kit_command,
    write_row,
)

KIT = "genie3"
HOME = Path(os.environ["HOME"])
KITENV = HOME / "kitenv"
KROOT = KITENV / KIT


def emit(row: dict) -> None:
    """One JSON line to ~/kit-results/<kit>.jsonl (common.write_row; arm = foldjet or kit)."""
    write_row(
        results_path(KIT), arm="foldjet" if row["mode"] == "foldjet" else "kit", **row
    )


KDIR = KROOT / KIT
WEIGHTS = KROOT / "weights/pretrained/v1"
LICENCE = "Genie 3 code: Apache-2.0; weights yeqinglin/genie3: Apache-2.0; Anthropic kit: Apache-2.0"
FJ_WT = Path(os.environ.get("FJ_WT", HOME / "kw-kitC/foldjet"))
ENGINE = Path(os.environ.get("FJ_ENGINE", HOME / "foldjet-engine"))


def kit_env() -> dict[str, str]:
    env = dict(os.environ)
    venv = KROOT / "venv"
    env.update(
        PATH=f"{venv}/bin:{env['PATH']}", VIRTUAL_ENV=str(venv), GENIE3_ROOT=str(KROOT / "src/genie3"), GENIE3_WEIGHTS=str(WEIGHTS),
        MODEL_OPT_JIT_ROOT=str(KROOT / "jit"), XDG_CACHE_HOME=str(KROOT / "cache"), TMPDIR=str(KROOT / "tmp"),
        PYTHONHASHSEED="0", PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1", TRITON_CACHE_DIR=str(KROOT / "jit/triton"),
    )  # fmt: skip
    return env


def fj_env(pixi: Path) -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        PATH=f"{pixi}/bin:{env['PATH']}", LD_LIBRARY_PATH=f"{pixi}/lib", CUDA_HOME=str(pixi), PYTHONPATH=f"{FJ_WT}/src:{ENGINE}/src",
        PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", **fjconf.env({"design.hallucination.timings": True}),
    )  # fmt: skip
    return env


def write_request(path: Path, length: int, n: int) -> None:
    """upstream's examples/unconditional/experiment.yaml with one length and ``n`` samples (rootdir is replaced by --out_dir)."""
    path.write_text(
        "experiment:\n  name: kitcmp_unconditional\n\npaths:\n  rootdir: examples/unconditional/output\n\ngeneration:\n  dataset:\n    source: unconditional\n"
        f"    min_length: {length}\n    max_length: {length}\n    length_step: 50\n    n_sample: {n}\n  sampler:\n    sampler:\n      direction_scale: 0.8\n\n"
        "evaluation:\n  version: unconditional\n  folding:\n    model_name: esmfold\n"
    )


def median_warm(values: list[float | None]) -> float | None:
    warm = [v for v in values[1:] if v is not None]
    if len(warm) >= 3:
        warm = warm[1:]
    return statistics.median(warm) if warm else None


def run_kit(mode: str, n: int, reps: int, length: int, work: Path) -> None:
    request = work / f"request_L{length}_n{n}.yaml"
    write_request(request, length, n)
    rows = []
    for rep in range(reps):
        out = work / f"{mode}_r{rep}"
        cmd = [
            "bash",
            str(KDIR / "run.sh"),
            "design",
            "--config",
            "h100",
            "--mode",
            mode,
            "--input",
            str(request),
            "--out_dir",
            str(out),
            "--batch_size",
            str(n),
            "--seed",
            "0",
        ]
        res = run_kit_command(
            cmd, env=kit_env(), log=work / f"{mode}_r{rep}.log", cwd=KDIR
        )
        text = res.text()
        active = next((ln for ln in text.splitlines() if "ACTIVE" in ln), "")
        ready = re.search(r"ready mode=\S+ t=([0-9.]+)", text)
        tfile = out / "timings.json"
        timings = json.loads(tfile.read_text()) if tfile.exists() else {}
        if timings.get("sampling_loop_s") and timings.get("n_designs"):
            secs, basis = (
                timings["sampling_loop_s"] / timings["n_designs"],
                "sampling_loop_s/n_designs",
            )
        elif ready:
            secs, basis = (
                float(ready.group(1)) / n,
                "ready t / n (stock: no timings.json)",
            )
        else:
            secs, basis = None, "none"
        pdbs = len(list(out.rglob("*.pdb")))
        rows.append(
            {
                "res": res,
                "secs": secs,
                "basis": basis,
                "active": active.strip(),
                "pdbs": pdbs,
            }
        )
        print(
            f"[kit {mode} rep {rep}] rc={res.rc} wall={res.wall_s:.1f}s per_design={secs} ({basis}) pdbs={pdbs} steady={res.stats['steady']} whole={res.stats['whole']}",
            flush=True,
        )
        emit({
            "kit": KIT, "mode": mode, "model": "genie3 v1 (unconditional)", "input": f"unconditional L={length}, batch {n}, seed 0", "n": n,
            "wall_s": round(res.wall_s, 1), "per_design_s": round(res.wall_s / n, 3), "steady": res.stats["steady"], "whole": res.stats["whole"], "backend_line": active.strip(),
            "env": {"gpu": "H100", "cmd": "run.sh design --config h100 --mode " + mode},
            "notes": json.dumps({"tag": os.environ.get("KIT_TAG", "smoke"), "rep": rep, "rc": res.rc, "per_design_s_basis": "command wall / n (start-up included, same basis as the FoldJet arm)", "kit_internal_s_per_design": secs, "kit_internal_basis": basis, "pdbs": pdbs, "cold": rep == 0}), "rep": rep,
        })  # fmt: skip
    last = rows[-1]
    emit({  # summary row; the per-rep rows below were written as they finished
        "rep": "summary",
        "kit": KIT, "mode": mode, "model": "genie3 v1 (unconditional)", "input": f"unconditional L={length}, batch {n}, seed 0",
        "n": n, "wall_s": round(sum(r["res"].wall_s for r in rows), 1), "per_design_s": median_warm([r["res"].wall_s / n for r in rows]),
        "steady": last["res"].stats["steady"], "whole": last["res"].stats["whole"], "backend_line": last["active"],
        "env": {"gpu": "H100", "cmd": "run.sh design --config h100 --mode " + mode, "one_process_per_pass": True},
        "notes": json.dumps({"tag": os.environ.get("KIT_TAG", "smoke"), "rcs": [r["res"].rc for r in rows], "per_rep_s": [r["secs"] for r in rows], "basis": last["basis"], "pdbs": [r["pdbs"] for r in rows],
                             "wall_per_rep_s": [round(r["res"].wall_s, 1) for r in rows], "licence": LICENCE}),
    })  # fmt: skip


def foldjet_present() -> bool:
    cli = (FJ_WT / "src/foldjet/models/design/cli/__init__.py").read_text()
    return "genie3" in cli and (FJ_WT / "src/foldjet/models/design/genie3").is_dir()


def run_foldjet(n: int, length: int, reps: int, work: Path) -> None:
    base = {
        "kit": KIT,
        "mode": "foldjet",
        "model": "genie3 v1 (FoldJet native)",
        "input": f"unconditional L={length}, num {n}, seed 0",
        "n": n,
    }
    if not foldjet_present():
        emit({**base, "wall_s": None, "per_design_s": None, "steady": None, "whole": None, "backend_line": "", "env": {"gpu": "H100"},
                        "notes": json.dumps({"status": "pending: FoldJet `design generate genie3` not present in FJ_WT (agent kw-gen3)"})})  # fmt: skip
        return
    spec = work / "fj_spec.yaml"
    spec.write_text(f"length: {length}\n")
    out = work / "foldjet"
    pixi = HOME / "foldjet/.pixi/envs/default"
    cmd = [
        "python", "-c", "import sys; from foldjet.cli import console; sys.exit(console())", "design", "generate", "genie3", "--spec", str(spec),
        "--weights", str(WEIGHTS / "checkpoints"), "--out", str(out), "--num", str(n), "--seed", "0",
    ]  # fmt: skip
    rows = []
    backend = ""
    for rep in range(reps):
        res = run_foldjet_command(
            cmd, env=fj_env(pixi), log=work / f"foldjet_r{rep}.log", cwd=FJ_WT
        )
        text = res.text()
        backend = next(
            (ln for ln in text.splitlines() if "backend" in ln.lower()), backend
        )
        print(
            f"[foldjet genie3 rep {rep}] rc={res.rc} wall={res.wall_s:.1f}s steady={res.stats['steady']} whole={res.stats['whole']}",
            flush=True,
        )
        rows.append(res)
        emit({**base, "wall_s": round(res.wall_s, 1), "per_design_s": round(res.wall_s / n, 3), "steady": res.stats["steady"], "whole": res.stats["whole"], "backend_line": backend.strip(),
              "env": {"gpu": "H100", "foldjet_commit": os.environ.get("FJ_COMMIT", "")},
              "notes": json.dumps({"tag": os.environ.get("KIT_TAG", "smoke"), "rep": rep, "rc": res.rc, "per_design_s_basis": "command wall / n (start-up included; `design generate` prints no per-design timing)", "cold": rep == 0}), "rep": rep})  # fmt: skip
    emit({**base, "wall_s": round(sum(r.wall_s for r in rows), 1), "per_design_s": median_warm([r.wall_s / n for r in rows]), "steady": rows[-1].stats["steady"], "whole": rows[-1].stats["whole"],
          "backend_line": backend.strip(), "env": {"gpu": "H100", "foldjet_commit": os.environ.get("FJ_COMMIT", "")},
          "notes": json.dumps({"tag": os.environ.get("KIT_TAG", "smoke"), "rcs": [r.rc for r in rows], "wall_per_rep_s": [round(r.wall_s, 1) for r in rows]}), "rep": "summary"})  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modes", default="off,exact,fast")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--length", type=int, default=100)
    ap.add_argument("--foldjet", action="store_true")
    ap.add_argument("--foldjet-only", action="store_true")
    ap.add_argument("--work", type=Path, default=HOME / "kitcmp/work_genie3")
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    print("terms:", LICENCE, flush=True)
    if not a.foldjet_only:
        for mode in a.modes.split(","):
            run_kit(mode, a.n, a.reps, a.length, a.work)
    if a.foldjet or a.foldjet_only:
        run_foldjet(a.n, a.length, a.reps, a.work)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
