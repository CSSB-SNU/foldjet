"""PXDesign: Anthropic kit (off/exact/fast/big) vs FoldJet, same `pxdesign infer` command.

Run inside ONE sbatch H100 job; stdlib only:
    python pxdesign.py --modes off,exact,fast --arms kit,foldjet --n 4 --reps 2 --tag smoke

Same-input rule: upstream's quick-start task ``examples/PDL1_quick_start.yaml`` (PD-L1 5o45 chain A crop 1-116, hotspots 40/99/107, MSA,
binder length 80), ``infer --dtype bf16 --N_sample N --N_step 200 --sample_diffusion_chunk_size N``, one seed (101), the kit's
private checkpoint + CCD cache read by both arms, cwd = the upstream checkout (relative paths in the yaml). Kit arm = ``run.sh design
--mode M`` (route C venv: torch 2.3.1+cu121, protenix v0.5.0+pxd); FoldJet arm = ``fj_generate.py pxdesign`` = ``foldjet design
generate pxdesign`` in upstream's own env (``~/pxdesign-env``).
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

HOME = Path.home()
W = HOME / "kitenv/pxdesign"
UPM = HOME / "kitenv/upm/pxdesign"
UPSTREAM = HOME / "pxdesign-upstream/upstream"
TASK = UPSTREAM / "examples/PDL1_quick_start.yaml"
FJ_BASE = HOME / "foldjet/.pixi/envs/default"
UP_ENV = HOME / "pxdesign-env"
CUDA = "/usr/local/cuda-12.9"


def infer_options(n: int, out: Path, ckpt: Path) -> list[str]:
    return ["-i", str(TASK), "-o", str(out), "--dtype", "bf16", "--N_sample", str(n), "--N_step", "200",
            "--sample_diffusion_chunk_size", str(n), "--load_checkpoint_dir", str(ckpt)]  # fmt: skip


def main() -> None:
    ap = C.common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--n", type=int, default=4, help="designs per run (--N_sample)")
    ap.add_argument("--fjsrc", default=str(Path(__file__).resolve().parents[3] / "src"))
    ap.add_argument("--engsrc", default=str(HOME / "foldjet-engine/src"))
    a = ap.parse_args()
    seed = 101 if a.seed == 0 else a.seed
    out_file = C.results_path("pxdesign")
    work = Path(a.work) / f"pxdesign_{a.tag}"
    logs = Path(a.work) / f"pxdesign_{a.tag}_logs"
    ckpt, ccd = W / "weights/checkpoint", W / "weights/ccd_cache"
    inp = (
        f"PDL1_quick_start.yaml binder 80, N_sample={a.n}, 200 steps, bf16, seed={seed}"
    )
    note = "SMOKE" if a.tag == "smoke" else a.tag
    walls: dict[str, list[float]] = {}
    for arm in a.arms.split(","):
        for mode in a.modes.split(",") if arm == "kit" else ["foldjet"]:
            for rep in range(1, a.reps + 1):
                out = work / f"{arm}_{mode}_{rep}"
                shutil.rmtree(out, ignore_errors=True)
                log = logs / f"{arm}_{mode}_r{rep}.log"
                if arm == "kit":
                    env = {"PATH": f"{W}/venv/bin:{CUDA}/bin:/opt/ohpc/pub/compiler/gcc/12.4.0/bin:/usr/bin:/bin", "CUDA_HOME": CUDA,
                           "XDG_CACHE_HOME": W / "cache", "TRITON_CACHE_DIR": W / "cache/triton", "TORCH_EXTENSIONS_DIR": W / "cache/torch_ext",
                           "MODEL_OPT_JIT_ROOT": W / "jit", "PXDESIGN_CKPT_DIR": ckpt, "PROTENIX_DATA_ROOT_DIR": ccd, "WANDB_MODE": "disabled",
                           "PYTHONNOUSERSITE": "1", "TMPDIR": W / "tmp", "PYTHONHASHSEED": "0"}  # fmt: skip
                    argv = ["bash", str(UPM / "run.sh"), "design", "--config", "h100", "--mode", mode, *infer_options(a.n, out, ckpt),
                            "--seeds", str(seed)]  # fmt: skip
                    run = C.run_kit_command(argv, cwd=UPSTREAM, env=env, log=log)
                    backend = (
                        run.grep("[pxdesign-opt] ACTIVE")
                        or run.grep("[pxdesign-opt] STOCK")
                        or run.grep("[pxdesign-opt]")
                    )
                    envs = "kit pxdesign f7884413 + protenix v0.5.0+pxd, route C venv (torch 2.3.1+cu121), nvcc 12.9 for the LayerNorm ext (pin: 12.1)"
                else:
                    env = {"PATH": f"{UP_ENV}/bin:{FJ_BASE}/bin:/usr/bin:/bin", "LD_LIBRARY_PATH": FJ_BASE / "lib", "CUDA_HOME": FJ_BASE,
                           "CUTLASS_PATH": HOME / "cutlass", "PYTHONPATH": f"{a.fjsrc}:{a.engsrc}", "PYTHONNOUSERSITE": "1",
                           "PROTENIX_DATA_ROOT_DIR": ccd, "WANDB_MODE": "disabled", "PYTHONHASHSEED": "0"}  # fmt: skip
                    argv = ["python", "-u", str(Path(__file__).resolve().parent / "shim" / "fj_generate.py"), "pxdesign", str(seed),
                            "--no-deterministic", "--", "infer", *infer_options(a.n, out, ckpt), "--seeds", str(seed)]  # fmt: skip
                    run = C.run_foldjet_command(argv, cwd=UPSTREAM, env=env, log=log)
                    backend = run.grep("backends:") or run.grep("engine:")
                    envs = "FoldJet design branch + engine, upstream pxdesign env (~/pxdesign-env), bf16, H100"
                n = C.count_files(str(out), "*/seed_*/predictions/*.cif")
                row = C.row_from_run(run, kit="pxdesign", arm=arm, mode=mode, model="pxdesign", input=inp, n=n, backend_line=backend,
                                     env=envs, notes=note, rep=rep, tag=a.tag)  # fmt: skip
                C.write_row(out_file, **row)
                walls.setdefault(f"{arm}:{mode}", []).append(run.wall_s)
                shutil.rmtree(out, ignore_errors=True)
    for k, v in walls.items():
        print(
            f"SUMMARY {k} walls={[round(x, 1) for x in v]} warm_median={C.warm_median(v)}"
        )


if __name__ == "__main__":
    main()
