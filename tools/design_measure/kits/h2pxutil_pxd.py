"""f2tok: PXDesign real command (FoldJet arm), tight token extent vs the 64-token bucket, alternating processes, one binder length per cell.

    python f2tok_pxd.py --binders 30,44,60,80 --reps 3 --seeds 101,102,103,104,105

Per run: the diffusion-loop span of every seed (fair_pxdesign's markers); seed 1 is cold, the median of the rest is the run's time. ``design.tight_extent = false``
is the 64-token bucket arm.  Target = PDL1 quick start (crop 1-116): tokens = 116 + binder.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import fair_pxdesign as F
import fair_ts as T
import fjconf
import pxdesign as P

OUT = Path.home() / "kw-x3pxd/work/pxd_real.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binders", default="30,44,60,80")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--seeds", default="101,102,103,104,105")
    ap.add_argument("--fjsrc", default=str(Path(__file__).resolve().parents[3] / "src"))
    ap.add_argument("--engsrc", default=str(Path.home() / "kw-x3pxd/engine/src"))
    ap.add_argument("--det", action="store_true")
    ap.add_argument("--off", default="")
    ap.add_argument(
        "--noreuse",
        action="store_true",
        help="design.pxdesign.graph_reuse = false (a tree that has the field)",
    )
    ap.add_argument(
        "--reuse", action="store_true", help="design.pxdesign.graph_reuse = true"
    )
    ap.add_argument(
        "--ahead",
        type=int,
        default=-1,
        help="design.pxdesign.ahead (replays the host may run in front of the card)",
    )
    ap.add_argument(
        "--nofuse",
        action="store_true",
        help="design.pxdesign.fused_step = false (the sampler's step arithmetic outside the graph)",
    )
    ap.add_argument(
        "--nsys-trace", default="graph", help="nsys --cuda-graph-trace (graph | node)"
    )
    ap.add_argument(
        "--nsys",
        default="",
        help="nsys report path prefix (wrapper: nsys profile, graph-level trace)",
    )
    ap.add_argument(
        "--pair", action="store_true", help="design.pxdesign.pair_graph = true"
    )
    ap.add_argument(
        "--nopair",
        action="store_true",
        help="design.pxdesign.pair_graph = false (the chunks one after the other)",
    )
    ap.add_argument("--tag", default="")
    ap.add_argument("--work", default=str(Path.home() / "kw-x3pxd/work/pxd"))
    a = ap.parse_args()
    ckpt, ccd, UP = P.W / "weights/checkpoint", P.W / "weights/ccd_cache", P.UPSTREAM
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    base = (UP / "examples/PDL1_quick_start.yaml").read_text()
    fj = P.FJ_BASE
    for rep in range(1, a.reps + 1):
        for b in [int(x) for x in a.binders.replace("+", ",").split(",")]:
            task = work / f"pdl1_b{b}.yaml"
            task.write_text(base.replace("binder_length: 80", f"binder_length: {b}"))
            for arm in ("tight",):
                out = work / f"{a.tag}{arm}_b{b}_{rep}"
                log = work / f"{a.tag}{arm}_b{b}_r{rep}.log"
                os.system(f"rm -rf {out}")
                opts = P.infer_options(a.n, out, ckpt)
                opts[opts.index("-i") + 1] = str(task)
                opts[opts.index("--sample_diffusion_chunk_size") + 1] = str(a.n)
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
                    **fjconf.env(
                        {
                            "design.tight_extent": arm == "tight",
                            "runtime.off": [t for t in a.off.split(",") if t],
                            **(
                                {"design.pxdesign.graph_reuse": bool(a.reuse)}
                                if (a.reuse or a.noreuse)
                                else {}
                            ),
                            **(
                                {"design.pxdesign.fused_step": False}
                                if a.nofuse
                                else {}
                            ),
                            **({"design.pxdesign.pair_graph": True} if a.pair else {}),
                            **(
                                {"design.pxdesign.pair_graph": False}
                                if a.nopair
                                else {}
                            ),
                            **(
                                {"design.pxdesign.ahead": a.ahead}
                                if a.ahead >= 0
                                else {}
                            ),
                        }
                    ),
                }
                argv = [
                    "python",
                    "-u",
                    str(Path(P.__file__).resolve().parent / "shim" / "fj_generate.py"),
                    "pxdesign",
                    a.seeds.replace("+", ",").split(",")[0],
                    ("--deterministic" if a.det else "--no-deterministic"),
                    "--",
                    "infer",
                    *opts,
                    "--seeds",
                    a.seeds.replace("+", ","),
                ]
                wrapper = (
                    (
                        "/usr/local/cuda/bin/nsys",
                        "profile",
                        "--trace=cuda",
                        f"--cuda-graph-trace={a.nsys_trace}",
                        "--force-overwrite=true",
                        "-o",
                        f"{a.nsys}{a.tag}{b}",
                    )
                    if a.nsys
                    else ()
                )
                run = T.run_ts(argv, cwd=UP, env=env, log=log, wrapper=wrapper)
                sp = F.spans(str(log))
                secs = [round(e - s, 3) for s, e in sp]
                warm = sp[1:]
                util = (
                    C.measure_window(run.smi, warm[0][0], warm[-1][1]) if warm else {}
                )
                spanutil = [
                    C.measure_window(run.smi, s, e).get("steady") for s, e in sp
                ]
                gaps = [round(sp[i + 1][0] - sp[i][1], 3) for i in range(len(sp) - 1)]
                row = {
                    "spanutil": spanutil,
                    "gaps": gaps,
                    "arm": arm,
                    "binder": b,
                    "L": 116 + b,
                    "rep": rep,
                    "rc": run.rc,
                    "seed_loop_s": secs,
                    "warm_loop_s": round(statistics.median(secs[1:]), 3)
                    if len(secs) > 1
                    else None,
                    "steady_util": util.get("steady"),
                    "warm_whole": util.get("whole"),
                    "cmd_whole": round(run.stats.get("whole", float("nan")), 2),
                    "cmd_steady": run.stats.get("steady"),
                    "cmd_wall_s": round(run.wall_s, 2),
                    "backend": (run.grep("backends:") or [""])[-1][-160:],
                    "slurm_job": os.environ.get("SLURM_JOB_ID", "-"),
                }
                with open(OUT, "a") as f:
                    f.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
