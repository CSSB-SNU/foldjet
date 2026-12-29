"""ColabDesign kit (BindCraft's design step) vs FoldJet's native BindCraft: one runner, same input, JSON rows.

Run inside an H100 sbatch job (never on the login node)::

    python3 colabdesign.py --modes off,exact,fast --n 3 [--foldjet] [--binder-len 65] [--smoke]

Input (both sides): BindCraft's bundled PD-L1 example (chain A, 65-residue binder, no hotspot, seed s, ``default_4stage_multimer.json``,
the five AlphaFold-Multimer v3 parameter sets). Kit side: ``run.sh design --mode M`` once per design in a fresh process (the kit's
documented call; ``off`` is its clean stock subprocess), ``--n`` designs with seeds 0..n-1; the first of each mode compiles and is dropped
from ``per_design_s`` (the median of the rest). FoldJet side: ``foldjet design hallucinate bindcraft --num-designs n`` in one process
(the first design of a process is dropped likewise). ``per_design_s`` is the trajectory seconds the tool itself reports (kit: the
``[run] ... total`` field; FoldJet: ``design seconds``), ``wall_s`` the whole command. Trajectories can end early at BindCraft's pLDDT gate:
``notes`` carries the steps and s/step so the work is comparable.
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

KIT = "colabdesign"
HOME = Path(os.environ["HOME"])
KITENV = HOME / "kitenv"
KROOT = KITENV / KIT


def emit(row: dict) -> None:
    """One JSON line to ~/kit-results/<kit>.jsonl (common.write_row; arm = foldjet or kit)."""
    write_row(
        results_path(KIT), arm="foldjet" if row["mode"] == "foldjet" else "kit", **row
    )


KDIR = KROOT / KIT
PARAMS = KROOT / "weights"
TARGET = KDIR / "stock/src/bindcraft/example/PDL1.pdb"
SETTINGS = KDIR / "stock/src/bindcraft/settings_advanced/default_4stage_multimer.json"
FJ_WT = Path(os.environ.get("FJ_WT", HOME / "kw-kitC/foldjet"))
ENGINE = Path(os.environ.get("FJ_ENGINE", HOME / "foldjet-engine"))
PIXI = ENGINE / ".pixi/envs/default"
BC_PROBE = (
    HOME / "bc-probe/venv/bin"
)  # python with ml_collections (system-site-packages venv over the engine env): the env bc2.sbatch (tools/design_measure/meas2) ran FoldJet BindCraft2 in
EXTRA = HOME / "util-audit/idle5/extra"
AF2_WEIGHTS = Path(
    os.environ.get("AF2_WEIGHTS", HOME / "ext/bc2/weights/alphafold")
)  # same released v3 files the kit's downloader fetches
LICENCE = "AlphaFold-Multimer v3 parameters: CC BY 4.0 (DeepMind); ColabDesign: Beerware; BindCraft: MIT; Anthropic kit: Apache-2.0"


def kit_env() -> dict[str, str]:
    env = dict(os.environ)
    envdir = KROOT / "env"
    env.update(
        PATH=f"{KROOT}/ffbin:{envdir}/bin:{env['PATH']}",  # ffbin: static ffmpeg (imageio-ffmpeg wheel): the conda ffmpeg needs glibc 2.34 for libsystemd, this cluster has 2.28 and BindCraft writes its trajectory animation at the end
        CONDA_PREFIX=str(envdir),
        LD_LIBRARY_PATH=f"{envdir}/lib:{env.get('LD_LIBRARY_PATH', '')}",
        COLABDESIGN_PARAMS_DIR=str(PARAMS),
        MODEL_OPT_JIT_ROOT=str(KROOT / "jit"),
        XDG_CACHE_HOME=str(KROOT / "cache"),
        TMPDIR=str(KROOT / "tmp"),
        PYTHONHASHSEED="0",
        PYTHONNOUSERSITE="1",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
    )
    return env


def fj_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        PATH=f"{BC_PROBE}:{PIXI}/bin:{env['PATH']}",
        LD_LIBRARY_PATH=f"{PIXI}/lib",
        CUDA_HOME=str(PIXI),
        PYTHONPATH=f"{FJ_WT}/src:{ENGINE}/src:{EXTRA}",
        PYTHONNOUSERSITE="1",
        PYTHONUNBUFFERED="1",
        **fjconf.env({"design.hallucination.timings": True}),
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
    )
    return env


def kit_cmd(mode: str, seed: int, out: Path, binder_len: int) -> list[str]:
    return [
        "bash", str(KDIR / "run.sh"), "design", "--config", "h100", "--mode", mode,
        "--starting-pdb", str(TARGET), "--chains", "A", "--binder-len", str(binder_len), "--seed", str(seed),
        "--params-dir", str(PARAMS), "--out", str(out),
    ]  # fmt: skip


def parse_kit_log(text: str) -> dict:
    active = next((ln for ln in text.splitlines() if "ACTIVE" in ln), "")
    run = next((ln for ln in text.splitlines() if "[run] " in ln), "")
    total = re.search(r"total ([0-9.]+) s", run)
    steady = re.search(r"steady ([0-9.]+) s/step", run)
    steps = re.search(r"steps (\d+)", run)
    term = re.search(r"terminate=(\S+)", run)
    return {
        "active": active.strip(),
        "run": run.strip(),
        "total_s": float(total.group(1)) if total else None,
        "s_per_step": float(steady.group(1)) if steady else None,
        "steps": int(steps.group(1)) if steps else None,
        "terminate": term.group(1) if term else None,
    }


def median_warm(values: list[float]) -> float | None:
    warm = [v for v in values[1:] if v is not None]  # drop the cold first
    if len(warm) >= 3:  # and the 2nd when there are enough reps for the final numbers
        warm = warm[1:]
    return statistics.median(warm) if warm else None


def run_kit(mode: str, n: int, binder_len: int, work: Path) -> None:
    rows = []
    for seed in range(
        int(os.environ.get("KIT_SEED0", "0")), int(os.environ.get("KIT_SEED0", "0")) + n
    ):
        out = work / f"{mode}_s{seed}"
        res = run_kit_command(
            kit_cmd(mode, seed, out, binder_len),
            env=kit_env(),
            log=work / f"{mode}_s{seed}.log",
            cwd=KDIR,
        )
        info = parse_kit_log(res.text())
        rows.append((res, info))
        print(
            f"[kit {mode} seed {seed}] rc={res.rc} wall={res.wall_s:.1f}s steady={res.stats['steady']} whole={res.stats['whole']} {info['run'][:200]}",
            flush=True,
        )
    last, info = rows[-1]
    per = median_warm([i["total_s"] for _, i in rows])
    emit({
        "kit": KIT, "mode": mode, "model": "bindcraft(AF2-multimer, ColabDesign 1.1.3 e31a56fe)", "input": f"PDL1 chain A, binder {binder_len}, no hotspot, 4stage_multimer",
        "n": n, "wall_s": round(sum(r.wall_s for r, _ in rows), 1), "per_design_s": per,
        "steady": last.stats["steady"], "whole": last.stats["whole"], "backend_line": info["active"],
        "env": {"gpu": "H100", "cmd": "run.sh design --config h100 --mode " + mode, "one_process_per_design": True},
        "notes": json.dumps({
            "tag": os.environ.get("KIT_TAG", "smoke"), "rcs": [r.rc for r, _ in rows], "per_rep_total_s": [i["total_s"] for _, i in rows], "steps": [i["steps"] for _, i in rows],
            "s_per_step": [i["s_per_step"] for _, i in rows], "terminate": [i["terminate"] for _, i in rows], "wall_per_rep_s": [round(r.wall_s, 1) for r, _ in rows],
            "steady_per_rep": [r.stats["steady"] for r, _ in rows], "licence": LICENCE,
        }),
    })  # fmt: skip


def fj_cmd(n: int, out: Path, binder_len: int) -> list[str]:
    cmd = [
        "python", "-c", "import sys; from foldjet.cli import console; sys.exit(console())", "design", "hallucinate", "bindcraft",
        "--target", str(TARGET), "--chain", "A", "--binder-length", str(binder_len), "--settings", str(SETTINGS),
        "--out", str(out), "--num-designs", str(n), "--seed", "0", "--lanes", "1",
    ]  # fmt: skip
    for m in range(1, 6):
        cmd += ["--weights", str(AF2_WEIGHTS / f"params_model_{m}_multimer_v3.npz")]
    return cmd


def fj_work(out: Path) -> dict:
    """Steps, termination and s/step per design from FoldJet's summary.json (trajectories can stop at BindCraft's first pLDDT gate: compare s/step)."""
    path = out / "summary.json"
    rows = json.loads(path.read_text()) if path.exists() else []
    return {
        "steps": [r.get("steps") for r in rows],
        "terminate": [r.get("terminate") for r in rows],
        "plddt": [r.get("plddt") for r in rows],
        "s_per_step": [
            round(r["seconds"] / r["steps"], 4) if r.get("steps") else None
            for r in rows
        ],
    }


def run_foldjet(n: int, binder_len: int, work: Path) -> None:
    out = work / "foldjet"
    res = run_foldjet_command(
        fj_cmd(n, out, binder_len), env=fj_env(), log=work / "foldjet.log", cwd=FJ_WT
    )
    text = res.text()
    secs = re.search(r"design seconds: (\[[^\]]*\])", text)
    per_rep = json.loads(secs.group(1)) if secs else []
    backend = next((ln for ln in text.splitlines() if "backend" in ln.lower()), "")
    print(
        f"[foldjet bindcraft] rc={res.rc} wall={res.wall_s:.1f}s steady={res.stats['steady']} whole={res.stats['whole']} design seconds={per_rep}",
        flush=True,
    )
    emit({
        "kit": KIT, "mode": "foldjet", "model": "bindcraft(FoldJet native AF2-multimer port)", "input": f"PDL1 chain A, binder {binder_len}, no hotspot, 4stage_multimer",
        "n": n, "wall_s": round(res.wall_s, 1), "per_design_s": median_warm(per_rep), "steady": res.stats["steady"], "whole": res.stats["whole"], "backend_line": backend.strip(),
        "env": {"gpu": "H100", "cmd": "foldjet design hallucinate bindcraft --num-designs n", "one_process_per_design": False, "foldjet_commit": os.environ.get("FJ_COMMIT", "")},
        "notes": json.dumps({"tag": os.environ.get("KIT_TAG", "smoke"), "rc": res.rc, "per_rep_design_s": per_rep, "window": res.stats, **fj_work(out)}),
    })  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modes", default="off,exact,fast")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--binder-len", type=int, default=65)
    ap.add_argument(
        "--foldjet", action="store_true", help="also run the FoldJet command"
    )
    ap.add_argument("--foldjet-only", action="store_true")
    ap.add_argument("--work", type=Path, default=HOME / "kitcmp/work_colabdesign")
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    print(
        "licences/terms (non-commercial research use where applicable):",
        LICENCE,
        flush=True,
    )
    if not a.foldjet_only:
        for mode in a.modes.split(","):
            run_kit(mode, a.n, a.binder_len, a.work)
    if a.foldjet or a.foldjet_only:
        run_foldjet(a.n, a.binder_len, a.work)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
