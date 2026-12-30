"""Fair Caliby loop timing: kit (``off`` / ``fast``) and FoldJet, ONE process per arm, ``--calls`` consecutive design calls of ``--n`` sequences.

Unit = one design call of N sequences of one backbone (500 sweeps, T 0.01, lcp, the defaults of both sides): the encoder / Potts-parameter pass plus the
sampling loop, with start-up, input cleaning, model load and graph capture OUTSIDE the timed region (call 0 captures / compiles and is dropped, call 1
is dropped as the 2nd; the rest are kept: median + spread). Every call is bracketed by ``torch.cuda.synchronize()``; an ``nvidia-smi`` 100 ms sampler runs
for the whole process and the util of the kept calls' wall span is reported (steady) next to the util of the whole process.

  kit arm   (run with the kit venv python, CALIBY_OPT=fast for the fast row, unset for stock):  fair_caliby.py kit --input X --mode off|fast
            ``model.sample(cleaned, out_dir=..., num_seqs_per_pdb=N, batch_size=N)`` as the kit's own writer ``xcaliby_design.py`` calls it
            (seed_everything(seed + call) before each call). The kit's call also writes the sample CIFs (fast: forked background writers).
  foldjet   (FoldJet python): fair_caliby.py foldjet --input X --precision bf16|fp32
            ``generate.generate(model, structure, sequences=N, seed=seed + call)`` = what ``design sample --model caliby`` calls per backbone; no file writes.

One JSON line per process to ``--results`` (default ~/kit-results/fair_k6/caliby.jsonl).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path


def sampler_start(path: str) -> subprocess.Popen:
    f = open(path, "w")
    p = subprocess.Popen(
        [
            "nvidia-smi",
            "--query-gpu=timestamp,utilization.gpu",
            "--format=csv,noheader,nounits",
            "-lms",
            "100",
        ],
        stdout=f,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(0.5)
    return p


def util_between(path: str, t0: float, t1: float) -> float | None:
    vals = []
    for line in Path(path).read_text().splitlines():
        try:
            ts, u = line.split(",")
            t = dt.datetime.strptime(ts.strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
            if t0 <= t <= t1:
                vals.append(float(u))
        except ValueError:
            continue
    return round(sum(vals) / len(vals), 1) if vals else None


def summarize(times: list[float], drop: int, n: int) -> dict:
    kept = times[drop:]
    med = statistics.median(kept)
    return {
        "calls_s": [round(t, 4) for t in times],
        "kept_s": [round(t, 4) for t in kept],
        "median_call_s": round(med, 4),
        "min_s": round(min(kept), 4),
        "max_s": round(max(kept), 4),
        "per_seq_s": round(med / n, 5),
        "spread_pct": round(100 * (max(kept) - min(kept)) / med, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("arm", choices=["kit", "foldjet"])
    ap.add_argument("--input", required=True)
    ap.add_argument(
        "--mode",
        default="off",
        help="kit: off|fast (informational, the env decides); foldjet: label",
    )
    ap.add_argument(
        "--precision",
        default="bf16",
        help="foldjet encoder precision: bf16 (the CLI default) | fp32",
    )
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--calls", type=int, default=7)
    ap.add_argument("--drop", type=int, default=2)
    ap.add_argument("--seed", type=int, default=37)
    ap.add_argument("--checkpoint", default=None, help="foldjet: caliby.ckpt")
    ap.add_argument("--work", default=str(Path.home() / "kit-runs/fair_caliby"))
    ap.add_argument(
        "--nocif",
        action="store_true",
        help="kit: replace the sample-CIF serialiser by a no-op (the loop without the file writes)",
    )
    ap.add_argument("--label", default="")
    ap.add_argument(
        "--results", default=str(Path.home() / "kit-results/fair_k6/caliby.jsonl")
    )
    a = ap.parse_args()
    work = (
        Path(a.work)
        / f"{a.arm}_{a.mode}_{a.precision}_{Path(a.input).stem}_{os.getpid()}"
    )
    work.mkdir(parents=True, exist_ok=True)
    Path(a.results).parent.mkdir(parents=True, exist_ok=True)
    smi = str(work / "smi.csv")
    sampler = sampler_start(smi)
    t_proc0 = time.time()
    import torch

    marks: list[tuple[float, float]] = []  # (wall start, wall end) of each call
    times: list[float] = []
    extra: dict = {}

    def timed(fn):
        torch.cuda.synchronize()
        w0, t0 = time.time(), time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        marks.append((w0, time.time()))
        times.append(t1 - t0)
        return out

    if a.arm == "kit":
        import lightning as L
        from caliby import clean_pdbs, load_model

        cleaned = clean_pdbs([a.input], out_dir=str(work / "cleaned"))
        model = load_model()
        if a.nocif:
            import caliby.eval.eval_utils.seq_des_utils as su

            su.to_cif_string = lambda *_a, **_k: ""
        n_out = 0
        for c in range(a.calls):
            L.seed_everything(a.seed + c)
            res = timed(
                lambda c=c: model.sample(
                    cleaned,
                    out_dir=str(work / f"raw{c}"),
                    num_seqs_per_pdb=a.n,
                    batch_size=a.n,
                )
            )
            n_out = len(res["seq"])
            print(f"[kit {a.mode}] call {c} {times[-1]:.3f}s n={n_out}", flush=True)
        extra = {
            "n_out": n_out,
            "caliby_opt": os.environ.get("CALIBY_OPT", ""),
            "switches": {
                k: v for k, v in os.environ.items() if k.startswith("CALIBY_")
            },
        }
    else:
        from foldjet.models.design.models.caliby import generate
        from foldjet.models.design.shared.structure import read_structure

        structure = read_structure(a.input)
        model = generate.load_model(
            a.checkpoint, backend="auto", device="cuda", precision=a.precision
        )
        for c in range(a.calls):
            ds = timed(
                lambda c=c: generate.generate(
                    model, structure, sequences=a.n, seed=a.seed + c
                )
            )
            print(
                f"[foldjet {a.precision}] call {c} {times[-1]:.3f}s n={len(ds)}",
                flush=True,
            )
        extra = {
            "n_out": len(ds),
            "backend": model.backend,
            "residues": len(structure.sequence),
        }
    t_proc1 = time.time()
    time.sleep(0.3)
    sampler.terminate()
    sampler.wait()
    kept = marks[a.drop :]
    row = {
        "kit": "caliby",
        "arm": a.arm,
        "mode": (a.mode + ("-nocif" if a.nocif else ""))
        if a.arm == "kit"
        else f"foldjet-{a.precision}",
        "input": Path(a.input).name,
        "n": a.n,
        "calls": a.calls,
        "drop": a.drop,
        "gpu": torch.cuda.get_device_name(0),
        "host": os.uname().nodename,
        "slurm_job": os.environ.get("SLURM_JOB_ID", "-"),
        "torch": torch.__version__,
        **summarize(times, a.drop, a.n),
        "steady_util": util_between(smi, kept[0][0], kept[-1][1]),
        "whole_util": util_between(smi, t_proc0, t_proc1),
        "label": a.label,
        **extra,
    }
    with open(a.results, "a") as f:
        f.write(json.dumps(row) + "\n")
    print("ROW " + json.dumps(row), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
