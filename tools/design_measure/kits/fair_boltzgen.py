"""k6fair BoltzGen: FoldJet arm re-run with timestamps and matched precision; kit arms read from the final-run logs.

Unit = the time the pipeline's progress bars (Lightning ``Predicting DataLoader``) are open, per step, UNION over the FoldJet lanes
(so the two concurrent lanes count once), summed over the four steps: model load, process start-up and between-step reloads are NOT in it.
FoldJet graph-capture seconds that the run prints (``[handoff] ... in X s``) are reported separately and also subtracted once
(``loop_minus_capture``). Kit arm: the same bars from ``~/kit-runs/boltzgen_final_logs`` (1 s resolution), steps run one after the other.

    python fair_boltzgen.py fj  --prec default,tf32,ieee --reps 5
    python fair_boltzgen.py kit --logs ~/kit-runs/boltzgen_final_logs
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import boltzgen as B
import common as C
import fair_ts as T

OUT = Path.home() / "kit-results/fair_k6/boltzgen.jsonl"
BAR = re.compile(
    r"\[Step (\d)/4\] (\w+) - Predicting DataLoader 0: : +(\d+)%\|[^|]*\| (\d+)/(\d+) \[(\d+):(\d+)<"
)
STEPS = ("design", "inverse_folding", "folding", "design_folding")


def union(iv: list[tuple[float, float]]) -> float:
    tot, cur = 0.0, None
    for a, b in sorted(iv):
        if cur is None or a > cur[1]:
            if cur:
                tot += cur[1] - cur[0]
            cur = [a, b]
        else:
            cur[1] = max(cur[1], b)
    return tot + (cur[1] - cur[0] if cur else 0.0)


def fj_spans(log: str) -> dict:
    start: dict[str, float] = {}
    end: dict[str, float] = {}
    cap = 0.0
    for ts, txt in T.lines(log):
        m = BAR.search(txt)
        if m:
            name, pct = m.group(2), int(m.group(3))
            if pct == 0:
                start.setdefault(name, ts)
            if pct == 100:
                end[name] = max(end.get(name, 0.0), ts)
        for c in re.finditer(r"(?:captured|ready) in ([0-9.]+) s", txt):
            cap += float(c.group(1))
    iv = [(start[n], end[n]) for n in STEPS if n in start and n in end]
    per = {n: round(end[n] - start[n], 3) for n in STEPS if n in start and n in end}
    return {
        "per_step_s": per,
        "loop_union_s": round(union(iv), 3),
        "capture_s": round(cap, 3),
        "win": (min(a for a, _ in iv), max(b for _, b in iv)) if iv else None,
    }


def kit_bars(log: Path) -> dict:
    t = log.read_text(errors="replace").replace("\r", "\n")
    best: dict[str, int] = {}
    for m in BAR.finditer(t):
        if int(m.group(3)) == 100:
            best[m.group(2)] = max(
                best.get(m.group(2), 0), int(m.group(6)) * 60 + int(m.group(7))
            )
    return best


def run_fj(a) -> None:
    work = Path(a.work) / "boltzgen_fair"
    B.SPEC_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(B.SPEC_SRC / "1g13.cif", B.SPEC_DIR / "1g13.cif")
    B.SPEC.write_text(
        (B.SPEC_SRC / "1g13prot.yaml").read_text().replace("80..140", "100")
    )
    for prec in a.prec.split(","):
        for rep in range(1, a.reps + 1):
            out = work / f"fj_{prec}_{rep}"
            shutil.rmtree(out, ignore_errors=True)
            log = work / f"fj_{prec}_r{rep}.log"
            env = B.fj_env(a.fjsrc, a.engsrc)
            if prec != "default":
                env["BOLTZGEN_DIFFUSION_PREC"] = prec
            argv = [
                "python",
                "-u",
                str(Path(B.__file__).resolve().parent / "shim" / "fj_generate.py"),
                "boltzgen",
                "0",
                "--no-deterministic",
                "--",
                "run",
                str(B.SPEC),
                "--output",
                str(out),
                "--cache",
                str(B.W / "weights"),
                "--devices",
                "1",
                *B.upstream_options(a.n, a.n),
                *a.extra.replace("+", " ").split(),
            ]
            run = T.run_ts(argv, cwd=B.W / "tmp", env=env, log=log)
            sp = fj_spans(str(log))
            util = C.measure_window(run.smi, *sp["win"]) if sp["win"] else {}
            prof = next((ln for _, ln in T.lines(str(log)) if "GPU profile:" in ln), "")
            row = {
                "model": "boltzgen",
                "arm": "foldjet",
                "prec": prec,
                "rep": rep,
                "n": a.n,
                "rc": run.rc,
                "wall_s": round(run.wall_s, 2),
                **{k: sp[k] for k in ("per_step_s", "loop_union_s", "capture_s")},
                "loop_minus_capture_s": round(sp["loop_union_s"] - sp["capture_s"], 3),
                "loop_steady_util": util.get("steady"),
                "whole_util": run.stats.get("whole"),
                "profile": prof[-160:],
                "slurm_job": __import__("os").environ.get("SLURM_JOB_ID", "-"),
                "tag": a.tag,
                "note": a.steps_scale,
            }
            OUT.parent.mkdir(parents=True, exist_ok=True)
            with open(OUT, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            shutil.rmtree(out, ignore_errors=True)


def run_kit(a) -> None:
    for mode in ("off", "exact", "fast", "big"):
        for rep in range(1, 6):
            p = Path(a.logs) / f"kit_{mode}_r{rep}.log"
            if not p.exists():
                continue
            b = kit_bars(p)
            ok = all(s in b for s in STEPS)
            row = {
                "model": "boltzgen",
                "arm": "kit",
                "mode": mode,
                "rep": rep,
                "n": 8,
                "per_step_s": b,
                "loop_union_s": sum(b.values()) if ok else None,
                "complete": ok,
                "src": str(p),
            }
            with open(OUT, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fj")
    f.add_argument("--prec", default="default,tf32,ieee")
    f.add_argument("--reps", type=int, default=5)
    f.add_argument("--n", type=int, default=8)
    f.add_argument("--tag", default="")
    f.add_argument(
        "--extra",
        default="",
        help="extra upstream CLI words, words joined by +, e.g. --extra=--config+design+matmul_precision=highest",
    )
    f.add_argument(
        "--steps-scale",
        default="",
        help="free-text note stored in the row (e.g. smaller N used for scaling)",
    )
    f.add_argument("--work", default=str(Path.home() / "kit-runs"))
    f.add_argument("--fjsrc", default=str(Path(__file__).resolve().parents[3] / "src"))
    f.add_argument("--engsrc", default=str(Path.home() / "foldjet-engine/src"))
    k = sub.add_parser("kit")
    k.add_argument("--logs", default=str(Path.home() / "kit-runs/boltzgen_final_logs"))
    a = ap.parse_args()
    (run_fj if a.cmd == "fj" else run_kit)(a)
    _ = statistics


if __name__ == "__main__":
    main()
