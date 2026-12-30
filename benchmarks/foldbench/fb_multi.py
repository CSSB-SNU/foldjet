"""FoldBench end to end on N GPUs with one command: `foldjet.runtime.batch` (the bucket-affine scheduler + one worker per GPU) with the FoldBench layout.

  run_py.sh fb_multi.py MODEL TARGETS_FILE SPEC_DIR OUT_DIR [--gpus 0,1] [--lookahead 2] [--order total|largest] [worker args, e.g. --recycles 11]

FoldBench-specific here: the size table (fast_sort: exact AF3 tokens / atoms of every target from foldbench_af3_sizes.tsv, else counted from
the spec files), the cost estimate from the measured seconds of earlier runs (foldbench_cost_s.tsv), the runner's defaults (5 trunk seeds
42,66,101,2024,8888 x 5 samples, 200 steps, trunk_seeds grouped by 5 up to 512 tokens, bf16 + compile + CUDA graphs, scope trunk) and the
output layout (fb_layout.py: CIFs with FoldBench chain ids, ranking.csv, run.json, done). Scheduling, failures, resume and small-target
concurrency: `foldjet.runtime.batch.runner`. Every unknown option goes to the workers (`python -m foldjet.runtime.batch.worker --help`).
Per target: CIFs, ranking.csv, run.json, done (README.md). Parent events: OUT/multi_events.log; per-target rows:
OUT/multi_targets.tsv; summary: OUT/multi_summary.json; worker logs: OUT/workers/w{k}_{incarnation}.log.
PYTORCH_CUDA_ALLOC_CONF defaults to expandable_segments:True (the FoldJet default, applied at `import foldjet`; a value set by the user is kept)."""

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from foldjet.runtime.batch import runner, schedule

#: the FoldBench runner's worker defaults (the package worker's own defaults are `foldjet fold`'s)
WORKER_DEFAULTS = {
    "--seeds": "42,66,101,2024,8888",
    "--nd": "5",
    "--steps": "200",
    "--group": "5",
}

p = argparse.ArgumentParser(allow_abbrev=False)
p.add_argument("model")
p.add_argument("targets")
p.add_argument("specs")
p.add_argument("out")
p.add_argument(
    "--gpus",
    default=None,
    help="comma list of devices (default: CUDA_VISIBLE_DEVICES, else 0)",
)
p.add_argument(
    "--lookahead",
    type=int,
    default=2,
    help="targets assigned ahead of the running one per worker",
)
p.add_argument(
    "--order",
    default="total",
    choices=("total", "largest", "input"),
    help="claim the bucket with the largest remaining summed cost, or with the largest single target; input = no size ordering: targets in the order of TARGETS_FILE (ablation; the Anthropic kit runs its input list in order)",
)
p.add_argument("--max-fails", type=int, default=2)
p.add_argument("--max-respawns", type=int, default=8, help="per GPU")
p.add_argument(
    "--stall",
    type=float,
    default=1800.0,
    help="seconds without any message from a worker running a target -> killed + respawned",
)
p.add_argument("--startup-timeout", type=float, default=2400.0)
p.add_argument(
    "--per-target-tsv",
    default=str(HERE / "foldbench_cost_s.tsv"),
    help="measured per-target seconds for the cost estimate (target, af3_tokens, seconds)",
)
p.add_argument(
    "--calib-runs",
    default="",
    help="comma list of earlier output dirs whose run.json total_s calibrate the cost estimate (read-only; empty = none)",
)
p.add_argument(
    "--simulate",
    action="store_true",
    help="dry run of the schedule with the estimated costs (CPU only), then exit",
)
p.add_argument(
    "--kill-test",
    default=None,
    help="SECONDS:WID: SIGKILL that worker's python once, SECONDS after the start (requeue/respawn test)",
)
p.add_argument(
    "--small-concurrency",
    type=int,
    default=1,
    help="workers per GPU for small targets (token bucket <= --small-max-tokens); 1 = one worker per GPU (unchanged)",
)
p.add_argument(
    "--small-max-tokens",
    type=int,
    default=512,
    help="a target is small when its token bucket is <= this (512 = exactly the targets with <= 512 AF3 tokens)",
)
p.add_argument(
    "--small-min-left-s",
    type=float,
    default=120.0,
    help="extra small workers of a GPU are (re)started only while the unassigned small targets hold at least this many estimated seconds per GPU (a slot costs ~30 s to load)",
)
p.add_argument(
    "--mps",
    default="auto",
    choices=("auto", "on", "off"),
    help="CUDA MPS daemon for the job (auto: on when --small-concurrency > 1); a failed start falls back to no MPS",
)
args, worker_args = p.parse_known_args()
args.specs = str(
    Path(args.specs).resolve()
)  # the workers run in their own working directory
if "--recycles" not in worker_args:
    print(
        "MW note: no --recycles given; the FoldBench runs use --recycles 11", flush=True
    )
for flag, value in WORKER_DEFAULTS.items():
    if flag not in worker_args:
        worker_args += [flag, value]
worker_args += ["--layout", "fb_layout:FoldBenchLayout", "--specs", args.specs]

out = Path(args.out).resolve()
out.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- the list, sorted + bucketed, with costs
all_targets = Path(args.targets).read_text().split()
todo = runner.pending(all_targets, out)
import fast_sort

fast_sort.size_sort(todo, args.specs, 32, out / "sort_order.tsv") if todo else None
_sizes = (
    {
        line.split("\t")[0]: int(line.split("\t")[1])
        for line in fast_sort.SIZES.read_text().splitlines()[1:]
    }
    if fast_sort.SIZES.exists()
    else {}
)
est, cost_desc = schedule.cost_model(
    Path(args.per_target_tsv), [d for d in args.calib_runs.split(",") if d], _sizes
)
_pos = {t: i for i, t in enumerate(todo)}  # position in TARGETS_FILE (order=input)
items = []
for line in (out / "sort_order.tsv").read_text().splitlines() if todo else []:
    t, tok, at, tb, ab = line.split("\t")
    items.append(
        {
            "t": t,
            "path": str(Path(args.specs) / f"{t}.yaml"),
            "tokens": int(tok),
            "atoms": int(at),
            "bucket": (int(tb), int(ab)),
            "cost": round(est(t, int(tok)), 2),
            "idx": _pos[t],
        }
    )
gpus = (args.gpus or os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")

if args.simulate:
    for order in ("total", "largest"):
        r = schedule.simulate(items, len(gpus), order)
        print(
            f"SIM order={order}: makespan {r['makespan_s'] / 3600:.2f} h (ideal {r['ideal_s'] / 3600:.2f} h), finish spread {r['spread_s'] / 60:.1f} min, "
            f"per-GPU finish {[round(x / 3600, 2) for x in r['finish_s']]} h, picks {r['picks']}",
            flush=True,
        )
    sys.exit(0)

summary = runner.run(
    items,
    out,
    model=args.model,
    worker_args=worker_args,
    gpus=gpus,
    lookahead=args.lookahead,
    order=args.order,
    max_fails=args.max_fails,
    max_respawns=args.max_respawns,
    stall=args.stall,
    startup_timeout=args.startup_timeout,
    small_concurrency=args.small_concurrency,
    small_max_tokens=args.small_max_tokens,
    small_min_left_s=args.small_min_left_s,
    mps=args.mps,
    kill_test=args.kill_test,
    worker_env={
        "PYTHONPATH": os.pathsep.join(
            filter(None, [str(HERE), os.environ.get("PYTHONPATH", "")])
        )
    },
    listed=len(all_targets),
    cost_desc=cost_desc,
)
sys.exit(0 if summary["done"] + len(summary["failed"]) >= len(items) else 1)
