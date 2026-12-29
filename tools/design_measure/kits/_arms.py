"""The shared repeat-and-row loop of the proteinmpnn / caliby / esm_if1 / esmc runners, on top of the canonical ``common.py`` (kit launcher,
``window.py`` wrapper, row writer): an :class:`Arm` is one command (a kit mode, or FoldJet), :func:`measure_arm` runs it ``reps`` times, one process per
repeat, each under the 100 ms ``nvidia-smi`` sampler, and writes ONE row (median wall of the warm repeats; util from the repeat nearest that median).
:func:`kit_main` is the one ``main``: option parsing, ``--dry-run``, the arm loop. Stdlib only; run it with any python inside the GPU job (or through
``~/mwe/gpu.sh`` on the RTX 5090 box). A kit script supplies only its command lines (``build``) and the log lines to quote.
"""

from __future__ import annotations

import argparse
import os
import statistics
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import common as C


@dataclass
class Arm:
    """One measured command. ``cmd`` is None while it cannot be built (pending, the reason is written into the row)."""

    kit: str
    mode: str  # kit mode (off|exact|fast|exact_nohybrid ...) or "foldjet"
    model: str
    cmd: list[str] | None
    env: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None
    wrapper: Sequence[str] = ()
    backend_pattern: str = "ACTIVE"  # the log line quoted as backend_line (last line containing this substring)
    pending: str = ""
    notes: str = ""

    @property
    def arm(self) -> str:
        return "foldjet" if self.mode == "foldjet" else "kit"


def gpu_env() -> str:
    out = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    first = out.stdout.strip().splitlines()[0] if out.stdout.strip() else "?, ?, ?"
    return f"{first}; host={os.uname().nodename}; slurm_job={os.environ.get('SLURM_JOB_ID', '-')}"


def warm(values: list[float]) -> tuple[float, int]:
    """Median of the warm repeats: cold + 2nd dropped at >= 5 reps, only the cold one at 3-4, none below."""
    n = len(values)
    k = 2 if n >= 5 else 1 if n >= 3 else 0
    return (C.warm_median(values, drop=k) or statistics.median(values)), k


def measure_arm(
    arm: Arm,
    *,
    input_label: str,
    total: int,
    reps: int,
    work: Path,
    results: Path,
    timeout: float,
    tag: str,
    note_from: Callable[[Path, str], str] | None = None,
    per_design_from: Callable[[Path, str], float | None] | None = None,
) -> dict:
    env_s = gpu_env()
    common = {
        "kit": arm.kit,
        "arm": arm.arm,
        "mode": arm.mode,
        "model": arm.model,
        "input": input_label,
        "n": total,
        "env": env_s,
    }
    if arm.cmd is None:
        return C.write_row(
            results,
            **common,
            wall_s=None,
            per_design_s=None,
            steady=None,
            whole=None,
            backend_line="",
            notes=f"{tag.upper()} PENDING: {arm.pending}",
        )
    run_one = C.run_foldjet_command if arm.arm == "foldjet" else C.run_kit_command
    runs: list[C.Run] = []
    for i in range(reps):
        out = work / f"{arm.kit}_{arm.mode}_r{i}"
        out.mkdir(parents=True, exist_ok=True)
        argv = [c.replace("{OUT}", str(out)) for c in arm.cmd]
        r = run_one(
            argv,
            cwd=arm.cwd,
            env=arm.env,
            wrapper=list(arm.wrapper),
            log=str(out / "run.log"),
            timeout=timeout,
        )
        runs.append(r)
        print(
            f"[{arm.kit}/{arm.mode}] rep {i} rc={r.rc} wall={r.wall_s:.2f}", flush=True
        )
        if r.rc != 0:
            break
    bad = [r for r in runs if r.rc != 0]
    if bad:
        last = bad[-1]
        tail = " | ".join(last.text().strip().splitlines()[-3:])[:500]
        return C.write_row(
            results,
            **common,
            wall_s=None,
            per_design_s=None,
            steady=None,
            whole=None,
            backend_line=last.grep(arm.backend_pattern),
            notes=f"{tag.upper()} FAILED rc={last.rc} after {len(runs)} rep(s); log {last.log}; tail: {tail}",
            rc=last.rc,
            log=last.log,
        )
    walls = [r.wall_s for r in runs]
    med, dropped = warm(walls)
    rep = min(runs[dropped:] or runs, key=lambda r: abs(r.wall_s - med))
    pd = per_design_from(Path(rep.log).parent, rep.text()) if per_design_from else None
    extra = note_from(Path(rep.log).parent, rep.text()) if note_from else ""
    row = C.row_from_run(
        rep,
        kit=arm.kit,
        arm=arm.arm,
        mode=arm.mode,
        model=arm.model,
        input=input_label,
        n=total,
        backend_line=rep.grep(arm.backend_pattern),
        env=env_s,
        notes=f"{tag.upper()}: reps={len(walls)} dropped={dropped} walls={[round(w, 2) for w in walls]}; whole command incl. start-up; util from rep {Path(rep.log).parent.name}. {arm.notes} {extra}".strip(),
        per_design_s=pd
        if pd is not None
        else (round(med / total, 4) if total else None),
    )
    row["wall_s"] = round(med, 3)
    return C.write_row(results, **row)


def kit_main(
    kit: str,
    modes: Sequence[str],
    build: Callable[[argparse.Namespace], tuple[str, list[Arm], int]],
    extend: Callable[[argparse.ArgumentParser], None] | None = None,
    **hooks,
) -> int:
    p = argparse.ArgumentParser(
        prog=f"{kit}.py",
        description=f"{kit}: kit modes vs FoldJet on one input, one JSON row per arm",
    )
    C.common_args(p, modes=",".join(modes))
    p.set_defaults(reps=3, tag="smoke")
    p.add_argument(
        "--n",
        type=int,
        default=8,
        help="designs (sequences / samples) per backbone or batch",
    )
    p.add_argument(
        "--results", type=Path, default=None, help="default ~/kit-results/<kit>.jsonl"
    )
    p.add_argument("--timeout", type=float, default=900.0)
    p.add_argument(
        "--dry-run", action="store_true", help="print the command lines and exit"
    )
    if extend:
        extend(p)
    a = p.parse_args()
    label, arms, total = build(a)
    wanted, which = set(a.modes.split(",")), set(a.arms.split(","))
    arms = [x for x in arms if x.mode in wanted and x.arm in which]
    if a.dry_run:
        for x in arms:
            print(
                f"# {x.kit}/{x.mode} ({x.arm})"
                + (f" PENDING: {x.pending}" if x.cmd is None else "")
            )
            if x.cmd:
                print(
                    "  env:",
                    " ".join(
                        f"{k}={v}"
                        for k, v in x.env.items()
                        if k
                        in {
                            "MPNN_DIR",
                            "ESMC_OPT",
                            "MODEL_PARAMS_DIR",
                            "ESM_IF1_WEIGHTS",
                            "PYTHONPATH",
                        }
                    ),
                )
                print("  ", " ".join([*x.wrapper, *x.cmd]))
        return 0
    results = a.results or C.results_path(kit)
    work = Path(a.work) / kit
    work.mkdir(parents=True, exist_ok=True)
    rc = 0
    for x in arms:
        row = measure_arm(
            x,
            input_label=label,
            total=total,
            reps=a.reps,
            work=work,
            results=results,
            timeout=a.timeout,
            tag=a.tag,
            **hooks,
        )
        rc |= 1 if (row["wall_s"] is None and x.cmd is not None) else 0
    return rc
