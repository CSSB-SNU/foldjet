# ruff: noqa: T201, S603, PLR0913, BLE001
"""ef2inv (ESMFold2 gradient-guided binder design): Anthropic kit (off/exact/fast/big) vs ``foldjet design hallucinate ef2inv``.

Run inside ONE sbatch H100 job; stdlib only:
    python ef2inv.py --modes off,exact,fast --arms kit,foldjet --reps 2 --tag smoke

Same-input rule: target PD-L1 IgV (the kit's preset ``pd-l1`` sequence = chain A of ``PDL1_IgV_Q9NZQ7_18-132.pdb`` that FoldJet reads),
binder length 80, seed 0, 150 design steps (the cookbook's ``STEPS``; FoldJet's ef2inv schedule is the same 150), one design a run
(batch 1). Kit arm = ``run.sh design --mode M --target-name pd-l1 --binder-len 80 --seed S --out DIR`` (the whole cookbook recipe:
design loop + critic folds); FoldJet arm = ``foldjet design hallucinate ef2inv --target PDL1.pdb --chain A --binder-length 80``
(distogram-only loop, no critic folds). The comparable quantity is therefore the design LOOP time per step (kit: ``steps.jsonl``,
FoldJet: the command's ``summary.csv`` seconds); the wall rows include the kit's critics, weight check and compile.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

HOME = Path.home()
W = HOME / "kitenv/ef2inv"
UPM = HOME / "kitenv/upm/ef2inv"
TARGET_PDB = HOME / "kitenv/upm/boltzgen/opt/forward/fast_inference/tests/specs/PDL1_IgV_Q9NZQ7_18-132.pdb"
FJ_BASE = HOME / "foldjet/.pixi/envs/default"
CK = HOME / ".cache/foldforge/checkpoints"
CUDA = "/usr/local/cuda-12.9"


def kit_loop_seconds(out: Path) -> tuple[int, float | None]:
    f = out / "steps.jsonl"
    if not f.exists():
        return 0, None
    ts = []
    for line in f.read_text().splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        t = d.get("time", d.get("seconds"))
        if isinstance(t, (int, float)):
            ts.append(float(t))
    return len(ts), (round(sum(ts), 2) if ts else None)


def fj_loop_seconds(out: Path) -> float | None:
    for f in out.rglob("summary.csv"):
        rows = list(csv.DictReader(f.open()))
        for key in ("seconds", "time_s", "design_s", "wall_s"):
            if rows and key in rows[0]:
                return round(sum(float(r[key]) for r in rows) / len(rows), 2)
    return None


def main() -> None:
    ap = C.common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--binder-len", type=int, default=80)
    ap.add_argument("--fjsrc", default=str(Path(__file__).resolve().parents[3] / "src"))
    ap.add_argument("--engsrc", default=str(HOME / "foldjet-engine/src"))
    a = ap.parse_args()
    out_file = C.results_path("ef2inv")
    work = Path(a.work) / f"ef2inv_{a.tag}"
    logs = Path(a.work) / f"ef2inv_{a.tag}_logs"
    inp = f"PD-L1 IgV (115 aa) binder {a.binder_len}, 150 steps, 1 design, seed={a.seed}"
    note = "SMOKE" if a.tag == "smoke" else a.tag
    walls: dict[str, list[float]] = {}
    for arm in a.arms.split(","):
        for mode in a.modes.split(",") if arm == "kit" else ["foldjet"]:
            for rep in range(1, a.reps + 1):
                out = work / f"{arm}_{mode}_{rep}"
                shutil.rmtree(out, ignore_errors=True)
                log = logs / f"{arm}_{mode}_r{rep}.log"
                extra: dict = {}
                if arm == "kit":
                    env = {"PATH": f"{W}/venv/bin:{CUDA}/bin:/opt/ohpc/pub/compiler/gcc/12.4.0/bin:/usr/bin:/bin", "CUDA_HOME": CUDA,
                           "HF_HOME": W / "weights", "HF_HUB_OFFLINE": "1", "XDG_CACHE_HOME": W / "cache", "TRITON_CACHE_DIR": W / "cache/triton",
                           "TORCH_EXTENSIONS_DIR": W / "cache/torch_ext", "TORCHINDUCTOR_CACHE_DIR": W / "cache/inductor",
                           "MODEL_OPT_JIT_ROOT": W / "jit", "XFORMERS_IGNORE_FLASH_VERSION_CHECK": "1", "NVTE_FRAMEWORK": "pytorch",
                           "PYTHONNOUSERSITE": "1", "TMPDIR": W / "tmp", "PYTHONHASHSEED": "0"}  # fmt: skip
                    argv = ["bash", str(UPM / "run.sh"), "design", "--config", "h100", "--mode", mode, "--target-name", "pd-l1",
                            "--binder-len", str(a.binder_len), "--seed", str(a.seed), "--out", str(out)]  # fmt: skip
                    run = C.run_kit_command(argv, cwd=UPM, env=env, log=log)
                    backend = run.grep("[ef2inv-opt] ACTIVE") or run.grep("NOT ACTIVE") or run.grep("[ef2inv-opt]")
                    envs = "kit ef2inv (esm 3.4.0 + Biohub transformers fork), venv torch 2.11.0+cu128, flash-attn/TE built with nvcc 12.9 (pin 12.8)"
                    steps, loop = kit_loop_seconds(out)
                    extra = {"loop_s": loop, "loop_steps": steps, "loop_per_step_s": round(loop / steps, 4) if loop and steps else None}
                    n = 1 if (out / "design.pdb").exists() or (out / "design.cif").exists() else 0
                else:
                    env = {"PATH": f"{FJ_BASE}/bin:/usr/bin:/bin", "LD_LIBRARY_PATH": FJ_BASE / "lib", "CUDA_HOME": FJ_BASE,
                           "PYTHONPATH": f"{a.fjsrc}:{a.engsrc}", "PYTHONNOUSERSITE": "1", "HF_HUB_OFFLINE": "1",
                           "FOLDJET_CHECKPOINT_DIR": CK, "PYTHONHASHSEED": "0"}  # fmt: skip
                    cli = "import sys; from foldjet.cli import console; sys.exit(console())"
                    argv = ["python", "-u", "-c", cli, "design", "hallucinate", "ef2inv", "--target", str(TARGET_PDB), "--chain", "A",
                            "--binder-length", str(a.binder_len), "--weights", str(CK / "esmfold2-fast/esmfold2_fast.miniworld.pt"),
                            "--esmc", str(HOME / "esmc-6b"), "--ccd", str(HOME / "ef2-release/ccd.pkl"), "--out", str(out),
                            "--num-designs", "1", "--seed", str(a.seed)]  # fmt: skip
                    run = C.run_foldjet_command(argv, cwd=HOME, env=env, log=log)
                    backend = run.grep("backends:") or run.grep("ef2inv:")
                    envs = "FoldJet design branch + engine, native esmfold2-fast (converted), ESM-C 6B, whole step as one CUDA graph, H100"
                    extra = {"loop_s": fj_loop_seconds(out)}
                    n = C.count_files(str(out), "**/*.npz") or C.count_files(str(out), "**/*.pdb")
                row = C.row_from_run(run, kit="ef2inv", arm=arm, mode=mode, model="ef2inv", input=inp, n=n, backend_line=backend,
                                     env=envs, notes=note, rep=rep, tag=a.tag, **extra)  # fmt: skip
                C.write_row(out_file, **row)
                walls.setdefault(f"{arm}:{mode}", []).append(run.wall_s)
                shutil.rmtree(out, ignore_errors=True)
    for k, v in walls.items():
        print(f"SUMMARY {k} walls={[round(x, 1) for x in v]} warm_median={C.warm_median(v)}")


if __name__ == "__main__":
    main()
