"""k6fair PXDesign: kit off/exact/fast/big vs FoldJet, PDL1 quick start, N=16, 200 steps, ONE process per rep that runs THREE seeds.

Unit = the diffusion-loop span of one seed: from upstream's ``[Rank 0 (1/1)] <task>: N_asym=...`` log line (features done, model loaded) to
``<task> succeeded. Saved to`` (the 16 designs written). Seed 1 is the cold call (graph capture / autotune / JIT); seeds 2 and 3 are the warm
steady loops and are what is reported (per rep: the median of seeds 2-3). Both arms pass ``--dtype DT`` (bf16 default, fp32 optional).
Time-stamped with fair_ts, so the spans have ~10 ms resolution; util = nvidia-smi 100 ms inside the warm spans only.

    python fair_pxdesign.py --arms kit,foldjet --modes off,exact --reps 5 --dtype bf16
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
import fair_ts as T
import pxdesign as P

OUT = Path.home() / "kit-results/fair_k6/pxdesign.jsonl"
START = re.compile(r"\[Rank 0 \(\d+/\d+\)\] \S+: N_asym=")
END = re.compile(r"\S+ succeeded\. Saved to")


def spans(log: str) -> list[tuple[float, float]]:
    st, en = [], []
    for ts, txt in T.lines(log):
        if START.search(txt):
            st.append(ts)
        elif END.search(txt):
            en.append(ts)
    return list(zip(st, en, strict=False))


def opts(n: int, out: Path, ckpt: Path, dtype: str, chunk: int) -> list[str]:
    o = P.infer_options(n, out, ckpt)
    o[o.index("--dtype") + 1] = dtype
    o[o.index("--sample_diffusion_chunk_size") + 1] = str(chunk)
    return o


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="kit,foldjet")
    ap.add_argument("--modes", default="off,exact,fast,big")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--seeds", default="101,102,103")
    ap.add_argument("--work", default=str(Path.home() / "kit-runs/pxdesign_fair"))
    ap.add_argument("--tag", default="final")
    ap.add_argument("--fjsrc", default=str(Path(__file__).resolve().parents[3] / "src"))
    ap.add_argument("--engsrc", default=str(Path.home() / "foldjet-engine/src"))
    a = ap.parse_args()
    W, UPM, UP, ckpt, ccd = (
        P.W,
        P.UPM,
        P.UPSTREAM,
        P.W / "weights/checkpoint",
        P.W / "weights/ccd_cache",
    )
    work = Path(a.work)
    for arm in a.arms.split(","):
        for mode in a.modes.split(",") if arm == "kit" else ["foldjet"]:
            for rep in range(1, a.reps + 1):
                out = work / f"{arm}_{mode}_{a.dtype}_{rep}"
                shutil.rmtree(out, ignore_errors=True)
                log = work / f"{arm}_{mode}_{a.dtype}_r{rep}.log"
                if arm == "kit":
                    env = {
                        "PATH": f"{W}/venv/bin:{P.CUDA}/bin:/opt/ohpc/pub/compiler/gcc/12.4.0/bin:/usr/bin:/bin",
                        "CUDA_HOME": P.CUDA,
                        "XDG_CACHE_HOME": W / "cache",
                        "TRITON_CACHE_DIR": W / "cache/triton",
                        "TORCH_EXTENSIONS_DIR": W / "cache/torch_ext",
                        "MODEL_OPT_JIT_ROOT": W / "jit",
                        "PXDESIGN_CKPT_DIR": ckpt,
                        "PROTENIX_DATA_ROOT_DIR": ccd,
                        "WANDB_MODE": "disabled",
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
                        mode,
                        *opts(a.n, out, ckpt, a.dtype, a.n),
                        "--seeds",
                        a.seeds,
                    ]
                    run = T.run_ts(argv, cwd=UP, env=env, log=log)
                    backend = run.grep("[pxdesign-opt] ACTIVE") or run.grep(
                        "[pxdesign-opt] STOCK"
                    )
                else:
                    fj = P.FJ_BASE
                    env = {
                        "PATH": f"{P.UP_ENV}/bin:{fj}/bin:/usr/bin:/bin",
                        "LD_LIBRARY_PATH": fj / "lib",
                        "CUDA_HOME": fj,
                        "CUTLASS_PATH": Path.home() / "cutlass",
                        "PYTHONPATH": f"{a.fjsrc}:{a.engsrc}",
                        "PYTHONNOUSERSITE": "1",
                        "PROTENIX_DATA_ROOT_DIR": ccd,
                        "WANDB_MODE": "disabled",
                        "PYTHONHASHSEED": "0",
                    }
                    argv = [
                        "python",
                        "-u",
                        str(
                            Path(P.__file__).resolve().parent
                            / "shim"
                            / "fj_generate.py"
                        ),
                        "pxdesign",
                        a.seeds.split(",")[0],
                        "--no-deterministic",
                        "--",
                        "infer",
                        *opts(a.n, out, ckpt, a.dtype, a.n),
                        "--seeds",
                        a.seeds,
                    ]
                    run = T.run_ts(argv, cwd=UP, env=env, log=log)
                    backend = run.grep("backends:")
                sp = spans(str(log))
                warm = sp[1:]
                util = (
                    C.measure_window(run.smi, warm[0][0], warm[-1][1]) if warm else {}
                )
                secs = [round(b - s, 3) for s, b in sp]
                ndes = C.count_files(str(out), "*/seed_*/predictions/*.cif")
                row = {
                    "model": "pxdesign",
                    "arm": arm,
                    "mode": mode,
                    "dtype": a.dtype,
                    "rep": rep,
                    "tag": a.tag,
                    "rc": run.rc,
                    "n": a.n,
                    "designs_written": ndes,
                    "seed_loop_s": secs,
                    "warm_loop_s": round(statistics.median(secs[1:]), 3)
                    if len(secs) > 1
                    else None,
                    "wall_s": round(run.wall_s, 2),
                    "loop_steady_util": util.get("steady"),
                    "whole_util": run.stats.get("whole"),
                    "backend": backend[-200:],
                    "slurm_job": os.environ.get("SLURM_JOB_ID", "-"),
                }
                OUT.parent.mkdir(parents=True, exist_ok=True)
                with open(OUT, "a") as f:
                    f.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)
                shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    main()
