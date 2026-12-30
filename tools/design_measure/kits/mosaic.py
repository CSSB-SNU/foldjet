"""Mosaic kit (Boltz-2 binder hallucination through joltz) vs FoldJet's native Mosaic: runner skeleton + kit side.

Run inside an H100 sbatch job (never on the login node)::

    python3 mosaic.py --modes off,fast --n 3 [--foldjet]

Input: the kit's public example target barstar (1BRS chain D, 89-aa SEQRES; the PDB file has 87 resolved residues, which the FoldJet side
reads), an 80-residue binder, single sequence (no MSA), seed s, the notebook recipe (75 + 50 simplex-APGM steps, ProteinMPNN term,
Boltz-2 1 recycle / 25 sampling steps). Kit side: ``run.sh design --mode M`` once per design in a fresh process; the first of each mode compiles
and is dropped from ``per_design_s`` (median of the rest); a design's seconds = ``t_design_opt_s + t_refold_s`` from ``results.json``.
``exact`` needs ``run.sh warm`` once per shape (about 8 min on H100): ``--warm-exact`` does it, otherwise exact runs as stock and says so.

FoldJet side (``--foldjet``): ``foldjet design hallucinate mosaic`` is being ported by agent kw-mos. Until its ``SETUPS`` row exists in the
FoldJet tree the runner writes one ``mode=foldjet`` row with ``notes.status = "pending: FoldJet mosaic CLI not present"`` and runs nothing.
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

KIT = "mosaic"
HOME = Path(os.environ["HOME"])
KITENV = HOME / "kitenv"
KROOT = KITENV / KIT


def emit(row: dict) -> None:
    """One JSON line to ~/kit-results/<kit>.jsonl (common.write_row; arm = foldjet or kit)."""
    write_row(
        results_path(KIT), arm="foldjet" if row["mode"] == "foldjet" else "kit", **row
    )


KDIR = KROOT / KIT
WEIGHTS = KROOT / "weights"
TARGET_PDB = (
    KROOT / "inputs/1BRS.pdb"
)  # RCSB 1BRS, sha256 0076aae5... (the kit's pin); chain D = barstar
FJ_WT = Path(os.environ.get("FJ_WT", HOME / "kw-kitC/foldjet"))
ENGINE = Path(os.environ.get("FJ_ENGINE", HOME / "foldjet-engine"))
PIXI = (
    HOME / "foldjet/.pixi/envs/default"
)  # the FoldJet env of the kern rules (PYTHONPATH adds the worktree + engine sources)
BOLTZ2_FJ_WEIGHTS = Path(
    os.environ.get(
        "FJ_BOLTZ2_WEIGHTS", HOME / "kitenv/mosaic/fj_weights/boltz2.miniworld.pt"
    )
)  # converted privately: `foldjet weights download boltz2; convert boltz2`
LICENCE = "Boltz-2 weights: MIT; mosaic/joltz: MIT; ProteinMPNN: MIT; Anthropic kit: Apache-2.0"
BINDER = 80


def kit_env() -> dict[str, str]:
    env = dict(os.environ)
    venv = KROOT / "venv"
    env.update(
        PATH=f"{venv}/bin:{env['PATH']}",
        VIRTUAL_ENV=str(venv),
        MOSAIC_CACHE_DIR=str(WEIGHTS),
        MODEL_OPT_JIT_ROOT=str(KROOT / "jit"),
        XDG_CACHE_HOME=str(KROOT / "cache"),
        TMPDIR=str(KROOT / "tmp"),
        PYTHONHASHSEED="0",
        PYTHONNOUSERSITE="1",
        PYTHONUNBUFFERED="1",
    )
    return env


def fj_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        PATH=f"{PIXI}/bin:{env['PATH']}", LD_LIBRARY_PATH=f"{PIXI}/lib", CUDA_HOME=str(PIXI), PYTHONPATH=f"{FJ_WT}/src:{ENGINE}/src",
        PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1", **fjconf.env({"design.hallucination.timings": True}),
    )  # fmt: skip
    return env


def kit_cmd(mode: str, seed: int, out: Path, tag: str) -> list[str]:
    return [
        "bash",
        str(KDIR / "run.sh"),
        "design",
        "--config",
        "h100",
        "--mode",
        mode,
        "--out",
        str(out),
        "--tag",
        tag,
        "--seed",
        str(seed),
        "--binder-length",
        str(BINDER),
    ]


def read_results(out: Path, tag: str) -> dict:
    path = out / tag / "results.json"
    return json.loads(path.read_text()) if path.exists() else {}


def median_warm(values: list[float | None]) -> float | None:
    warm = [v for v in values[1:] if v is not None]
    if len(warm) >= 3:
        warm = warm[1:]
    return statistics.median(warm) if warm else None


def run_kit(mode: str, n: int, work: Path) -> None:
    reps = []
    for seed in range(
        int(os.environ.get("KIT_SEED0", "0")), int(os.environ.get("KIT_SEED0", "0")) + n
    ):
        tag = f"{mode}_s{seed}"
        res = run_kit_command(
            kit_cmd(mode, seed, work / "runs", tag),
            env=kit_env(),
            log=work / f"{tag}.log",
            cwd=KDIR,
        )
        text = res.text()
        run = read_results(work / "runs", tag).get("run", {})
        secs = (
            run.get("t_design_opt_s", float("nan")) + run.get("t_refold_s", 0.0)
            if run
            else None
        )
        active = next(
            (
                ln
                for ln in text.splitlines()
                if "[mosaic-opt]" in ln and ("ACTIVE" in ln or "NOT ACTIVE" in ln)
            ),
            "",
        )
        reps.append(
            {
                "res": res,
                "secs": secs,
                "active": active.strip(),
                "steady_step": run.get("t_iter_stage1_steady_s"),
                "iptm": run.get("refold_iptm"),
            }
        )
        print(
            f"[kit {mode} seed {seed}] rc={res.rc} wall={res.wall_s:.1f}s design+refold={secs} steady_util={res.stats['steady']} whole={res.stats['whole']}",
            flush=True,
        )
        emit({  # one row per kit command (a timeout later in the job keeps the finished reps)
            "kit": KIT, "mode": mode, "model": "mosaic(Boltz-2 via joltz, notebook recipe)", "input": f"1BRS chain D barstar, binder {BINDER}, single-seq, 75+50 steps",
            "n": 1, "wall_s": round(res.wall_s, 1), "per_design_s": secs, "steady": res.stats["steady"], "whole": res.stats["whole"], "backend_line": active.strip(),
            "env": {"gpu": "H100", "cmd": "run.sh design --config h100 --mode " + mode, "one_process_per_design": True},
            "notes": json.dumps({"tag": os.environ.get("KIT_TAG", "smoke"), "rep": seed, "rc": res.rc, "steady_s_per_step": run.get("t_iter_stage1_steady_s"), "refold_iptm": run.get("refold_iptm"), "cold": seed == 0}),
            "rep": seed,
        })  # fmt: skip
    last = reps[-1]
    emit({
        "kit": KIT, "mode": mode, "model": "mosaic(Boltz-2 via joltz, notebook recipe)", "input": f"1BRS chain D barstar, binder {BINDER}, single-seq, 75+50 steps",
        "n": n, "wall_s": round(sum(r["res"].wall_s for r in reps), 1), "per_design_s": median_warm([r["secs"] for r in reps]),
        "steady": last["res"].stats["steady"], "whole": last["res"].stats["whole"], "backend_line": last["active"],
        "env": {"gpu": "H100", "cmd": "run.sh design --config h100 --mode " + mode, "one_process_per_design": True},
        "notes": json.dumps({"tag": os.environ.get("KIT_TAG", "smoke"), "rcs": [r["res"].rc for r in reps], "per_rep_s": [r["secs"] for r in reps], "steady_s_per_step": [r["steady_step"] for r in reps],
                             "refold_iptm": [r["iptm"] for r in reps], "wall_per_rep_s": [round(r["res"].wall_s, 1) for r in reps], "licence": LICENCE}),
    })  # fmt: skip


def foldjet_present() -> bool:
    src = (FJ_WT / "src/foldjet/models/design/hallucination/runner.py").read_text()
    return bool(re.search(r'"mosaic":\s*ModelEntry', src))


def run_foldjet(n: int, work: Path) -> None:
    base = {
        "kit": KIT,
        "mode": "foldjet",
        "model": "mosaic(FoldJet native, Boltz-2 engine port)",
        "input": f"1BRS chain D barstar (87 resolved), binder {BINDER}, single-seq",
        "n": n,
    }
    if not foldjet_present():
        emit({**base, "wall_s": None, "per_design_s": None, "steady": None, "whole": None, "backend_line": "",
                        "env": {"gpu": "H100"}, "notes": json.dumps({"status": "pending: FoldJet `design hallucinate mosaic` not present in this tree (agent kw-mos)"})})  # fmt: skip
        return
    out = work / "foldjet"
    cmd = [
        "python", "-c", "import sys; from foldjet.cli import console; sys.exit(console())", "design", "hallucinate", "mosaic",
        "--target", str(TARGET_PDB), "--chain", "D", "--binder-length", str(BINDER), "--weights", str(BOLTZ2_FJ_WEIGHTS),
        "--out", str(out), "--num-designs", str(n), "--seed", "0", "--recycles", "1",
    ]  # fmt: skip
    res = run_foldjet_command(cmd, env=fj_env(), log=work / "foldjet.log", cwd=FJ_WT)
    text = res.text()
    secs = re.search(r"design seconds: (\[[^\]]*\])", text)
    per_rep = json.loads(secs.group(1)) if secs else []
    backend = next((ln for ln in text.splitlines() if "backend" in ln.lower()), "")
    emit({**base, "wall_s": round(res.wall_s, 1), "per_design_s": median_warm(per_rep), "steady": res.stats["steady"], "whole": res.stats["whole"], "backend_line": backend.strip(),
                    "env": {"gpu": "H100", "foldjet_commit": os.environ.get("FJ_COMMIT", "")}, "notes": json.dumps({"tag": os.environ.get("KIT_TAG", "smoke"), "rc": res.rc, "per_rep_design_s": per_rep})})  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modes", default="off,fast")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--warm-exact", action="store_true")
    ap.add_argument("--foldjet", action="store_true")
    ap.add_argument("--foldjet-only", action="store_true")
    ap.add_argument("--work", type=Path, default=HOME / "kitcmp/work_mosaic")
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    print("terms:", LICENCE, flush=True)
    if not a.foldjet_only:
        modes = a.modes.split(",")
        if a.warm_exact and "exact" in modes:
            res = run_kit_command(
                [
                    "bash",
                    str(KDIR / "run.sh"),
                    "warm",
                    "--config",
                    "h100",
                    "--mode",
                    "exact",
                ],
                env=kit_env(),
                log=a.work / "warm_exact.log",
                cwd=KDIR,
            )
            print(f"[kit exact warm] rc={res.rc} wall={res.wall_s:.0f}s", flush=True)
        for mode in modes:
            run_kit(mode, a.n, a.work)
    if a.foldjet or a.foldjet_only:
        run_foldjet(a.n, a.work)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
