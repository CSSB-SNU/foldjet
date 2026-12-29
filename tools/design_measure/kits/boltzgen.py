"""BoltzGen: Anthropic kit (off/exact/fast/big) vs FoldJet, same spec, same `boltzgen run` options.

Run inside ONE sbatch H100 job (see docs/guides/DESIGN-KITS.md); stdlib only, started with any python:
    python boltzgen.py --modes off,exact,fast --arms kit,foldjet --n 8 --reps 2 --tag smoke

Same-input rule: spec = a CIF-based spec made from upstream's ``example/vanilla_protein/1g13prot.yaml`` (target chain A of 1g13.cif, binder length FIXED at 100 so both arms do equal work; the kit's PDB-based pdl1_ref.yaml cannot be parsed by the newer upstream env: KeyError 'Axp'), ``--num_designs N --diffusion_batch_size B --budget N``
(B = N, at least 2: the kit's exact/fast need >= 2), the four GPU steps ``design inverse_folding folding design_folding``
(``analysis`` and ``filtering`` are CPU steps and not part of either arm; the pinned 0.3.2 has no ``esmfold2_metrics`` option), seed S on
both arms, the kit's private weights cache read by both arms. Kit arm = ``run.sh design --mode M`` (pinned cu130 stack under the
cu130 forward-compat container); FoldJet arm = ``fj_generate.py boltzgen`` = ``foldjet design generate boltzgen`` in upstream's own env, in upstream's own env (``~/boltzgen-env``); the kit's pinned 0.3.2 package on PYTHONPATH gives a circular import in boltzgen.data.write.mmcif, so it is NOT used.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

HOME = Path.home()
KITENV = HOME / "kitenv"
W = KITENV / "boltzgen"
UPM = KITENV / "upm" / "boltzgen"
SPEC_DIR = (
    HOME / "kit-runs/boltzgen_spec"
)  # CIF-based spec (upstream 1g13prot.yaml, fixed binder length) shared by BOTH arms
SPEC = SPEC_DIR / "1g13prot_fixed.yaml"
SPEC_SRC = HOME / "boltzgen-upstream/upstream/example/vanilla_protein"
TK = HOME / "foldforge-scratch/cuda13tk/.pixi/envs/default"
CU130 = HOME / "foldforge-scratch/anthropic-kits/cu130run.sh"
FJ_BASE = HOME / "foldjet/.pixi/envs/default"
UP_ENV = HOME / "boltzgen-env"
UPSTREAM = HOME / "boltzgen-upstream/upstream"
STEPS = ["design", "inverse_folding", "folding", "design_folding"]


def upstream_options(n: int, batch: int) -> list[str]:
    return [
        "--num_designs", str(n), "--diffusion_batch_size", str(batch), "--budget", str(n),
        "--steps", *STEPS,
    ]  # fmt: skip


def kit_env() -> dict:
    sp = W / "venv/lib/python3.11/site-packages"
    return {
        "PATH": f"{W}/venv/bin:{TK}/bin:/usr/bin:/bin", "XDG_CACHE_HOME": W / "cache", "TRITON_CACHE_DIR": W / "cache/triton",
        "TORCH_EXTENSIONS_DIR": W / "cache/torch_ext", "TORCHINDUCTOR_CACHE_DIR": W / "cache/inductor", "MODEL_OPT_JIT_ROOT": W / "jit",
        "BOLTZGEN_CACHE": W / "weights", "HF_HOME": W / "weights", "HF_HUB_OFFLINE": "1", "PYTHONHASHSEED": "0", "TMPDIR": W / "tmp",
        "CUDA_HOME": TK, "CC": TK / "bin/gcc", "CXX": TK / "bin/g++", "PYTHONNOUSERSITE": "1", "WANDB_MODE": "disabled",
        "CU130_EXTRA_LD": f"{TK}/lib:{sp}/nvidia/cu13/lib", "HOME": HOME,
    }  # fmt: skip


def fj_env(fjsrc: str, engsrc: str) -> dict:
    return {
        "PATH": f"{UP_ENV}/bin:{FJ_BASE}/bin:/usr/bin:/bin", "LD_LIBRARY_PATH": FJ_BASE / "lib", "CUDA_HOME": FJ_BASE,
        "CUTLASS_PATH": HOME / "cutlass", "PYTHONPATH": f"{fjsrc}:{engsrc}", "PYTHONNOUSERSITE": "1", "PYTHONHASHSEED": "0",
        "BOLTZGEN_CACHE": W / "weights", "HF_HOME": W / "weights", "HF_HUB_OFFLINE": "1", "WANDB_MODE": "disabled",
    }  # fmt: skip


def main() -> None:
    ap = C.common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument(
        "--n",
        type=int,
        default=8,
        help="designs per run (= --num_designs = --diffusion_batch_size)",
    )
    ap.add_argument("--fjsrc", default=str(Path(__file__).resolve().parents[3] / "src"))
    ap.add_argument("--engsrc", default=str(HOME / "foldjet-engine/src"))
    a = ap.parse_args()
    out_file = C.results_path("boltzgen")
    work = Path(a.work) / f"boltzgen_{a.tag}"
    SPEC_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(SPEC_SRC / "1g13.cif", SPEC_DIR / "1g13.cif")
    SPEC.write_text((SPEC_SRC / "1g13prot.yaml").read_text().replace("80..140", "100"))
    work.mkdir(parents=True, exist_ok=True)
    logs = Path(a.work) / f"boltzgen_{a.tag}_logs"
    inp = f"1g13prot (CIF spec) binder 100, N={a.n}, B={a.n}, steps=4 GPU steps (no analysis, no filtering), seed={a.seed}"
    note = "SMOKE" if a.tag == "smoke" else a.tag
    walls: dict[str, list[float]] = {}
    for arm in a.arms.split(","):
        for mode in a.modes.split(",") if arm == "kit" else ["foldjet"]:
            for rep in range(1, a.reps + 1):
                out = work / f"{arm}_{mode}_{rep}"
                shutil.rmtree(out, ignore_errors=True)
                log = logs / f"{arm}_{mode}_r{rep}.log"
                if arm == "kit":
                    # run.sh's own --config / --mode come before the spec
                    opts = upstream_options(a.n, a.n)
                    argv = ["bash", "run.sh", "design", "--config", "h100", "--mode", mode, str(SPEC), "--output", str(out),
                            "--seed", str(a.seed), *opts]  # fmt: skip
                    run = C.run_kit_command(
                        argv, cwd=UPM, env=kit_env(), wrapper=[str(CU130)], log=log
                    )
                    backend = (
                        run.grep("[boltzgen-opt] ACTIVE")
                        or run.grep("[boltzgen-opt] NOT ACTIVE")
                        or run.grep("[boltzgen-opt]")
                    )
                    envs = "kit boltzgen 0.3.2, pinned cu130 stack (torch 2.13.0+cu130, cuEq 0.11.1) under cu130 forward-compat container, driver 575"
                else:
                    argv = ["python", "-u", str(Path(__file__).resolve().parent / "shim" / "fj_generate.py"), "boltzgen", str(a.seed),
                            "--no-deterministic", "--", "run", str(SPEC), "--output", str(out), "--cache", str(W / "weights"),
                            "--devices", "1", *upstream_options(a.n, a.n)]  # fmt: skip
                    run = C.run_foldjet_command(
                        argv, cwd=W / "tmp", env=fj_env(a.fjsrc, a.engsrc), log=log
                    )
                    backend = run.grep("backends:") or run.grep("engine:")
                    envs = "FoldJet design branch + engine, upstream boltzgen env (~/boltzgen-env), H100"
                n = C.count_files(
                    str(out), "intermediate_designs/*.cif"
                ) or C.count_files(str(out), "intermediate_designs/*.npz")
                row = C.row_from_run(run, kit="boltzgen", arm=arm, mode=mode, model="boltzgen", input=inp, n=n, backend_line=backend,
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
