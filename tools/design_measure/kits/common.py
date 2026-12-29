"""Shared plumbing of the Anthropic-kit comparison runners (``tools/design_measure/kits/<kit>.py``).

Stdlib only: a runner is started with ANY python (the FoldJet pixi python is fine) inside ONE ``sbatch`` GPU job; it never
imports torch itself. The kit and the FoldJet command are started as *subprocesses* in their own environments, each under an
``nvidia-smi`` 100 ms sampler, and the one steady window of ``tools/design_measure/window.py`` (never edited, imported here)
is read off the sampler log.

API (everything returns plain dicts / paths, nothing is global):

``run_kit_command(argv, *, cwd, env=None, wrapper=(), log, timeout=1500) -> Run``
    the kit arm: ``argv`` is e.g. ``["bash", "run.sh", "design", "--mode", "fast", ...]``; ``wrapper`` is a command prefix
    (e.g. ``[".../cu130run.sh"]`` for the cu130 kits on the 575 driver); ``env`` is merged over ``os.environ``.
``run_foldjet_command(argv, *, cwd, env=None, wrapper=(), log, timeout=1500) -> Run``
    the FoldJet arm: the same call, kept as its own name so a row's arm is explicit. ``argv`` is the FoldJet python plus
    ``-c "<CLI>" design generate|hallucinate ...`` (see each runner).
``measure_window(smi_csv, t0, t1) -> {"steady", "whole", "window_s", "min1s", "idle"}``
    ``window.py`` on a sampler log (steady = mean over the first-to-last busy-run window, whole = T0..T1). ``nan`` when none.
``write_row(path, **row) -> dict``
    validates the required keys, appends ONE JSON line to ``path`` (a file under ``$HOME``, see ``results_path``), prints it.
``results_path(kit, model=None) -> Path``
    the convention: ``$HOME/kit-results/<kit>.jsonl`` (one file per kit, both arms, every run).

Row schema (one JSON line per run): ``kit`` (kit directory name), ``arm`` (``"kit"`` or ``"foldjet"``), ``mode`` (off|exact|fast|big
for the kit arm, ``"foldjet"`` for the FoldJet arm), ``model``, ``input`` (short text: target, binder length, steps, seed), ``n``
(designs the run produced), ``wall_s`` (command wall), ``per_design_s`` (``wall_s / n`` unless the runner passes a warm figure it
parsed from the log), ``steady``, ``whole`` (window.py), ``backend_line`` (the kit's ACTIVE line / FoldJet's backend line),
``env`` (stack summary), ``notes`` (``"SMOKE"`` for setup runs, ``rc=...``, deviations). Extra keys are allowed (``rc``, ``rep``, ``log``).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

_TOOLS = Path(__file__).resolve().parent.parent  # tools/design_measure
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))
import window

REQUIRED = (
    "kit",
    "mode",
    "model",
    "input",
    "n",
    "wall_s",
    "per_design_s",
    "steady",
    "whole",
    "backend_line",
    "env",
    "notes",
)


@dataclass
class Run:
    """One command run under the sampler."""

    rc: int
    t0: float
    t1: float
    log: str
    smi: str
    stats: dict = field(default_factory=dict)

    @property
    def wall_s(self) -> float:
        return self.t1 - self.t0

    def text(self) -> str:
        return Path(self.log).read_text(errors="replace")

    def grep(self, needle: str) -> str:
        """The last log line containing ``needle`` ('' when none): used for ACTIVE / backend lines."""
        hit = [ln for ln in self.text().splitlines() if needle in ln]
        return hit[-1].strip() if hit else ""


def results_path(kit: str, model: str | None = None) -> Path:
    d = Path(os.environ.get("KIT_RESULTS_DIR", str(Path.home() / "kit-results")))
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{kit}.jsonl"


def measure_window(smi_csv: str, t0: float, t1: float) -> dict:
    samples, whole = window.smi_series(smi_csv, t0, t1)
    nan = float("nan")
    w = window.window(samples) if samples else None
    if w is None:
        return {
            "steady": nan,
            "whole": whole if samples else nan,
            "window_s": 0.0,
            "min1s": nan,
            "idle": nan,
        }
    lo, hi = w
    win = samples[lo:hi]
    bins = [win[i : i + 10] for i in range(0, len(win) - 9, 10)]
    return {
        "steady": round(sum(win) / len(win), 2),
        "whole": round(whole, 2),
        "window_s": round(len(win) * window.BIN, 2),
        "min1s": round(min(sum(b) / len(b) for b in bins), 1) if bins else nan,
        "idle": round(100.0 * sum(u < 50 for u in win) / len(win), 2),
    }


def _run(argv, cwd, env, wrapper, log, timeout) -> Run:
    full_env = {**os.environ, **{k: str(v) for k, v in (env or {}).items()}}
    cmd = [*wrapper, *argv]
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    smi = str(log) + ".smi.csv"
    with open(smi, "w") as sf:
        sampler = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=timestamp,utilization.gpu",
                "--format=csv,noheader,nounits",
                "-lms",
                "100",
            ],
            stdout=sf,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(0.5)
        t0 = time.time()
        with open(log, "w") as lf:
            try:
                rc = subprocess.run(
                    cmd,
                    cwd=cwd,
                    env=full_env,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    timeout=timeout,
                    check=False,
                ).returncode
            except subprocess.TimeoutExpired:
                rc = 124
        t1 = time.time()
        time.sleep(0.3)
        sampler.terminate()
        sampler.wait()
    return Run(rc, t0, t1, str(log), smi, measure_window(smi, t0, t1))


def run_kit_command(argv, *, cwd, env=None, wrapper=(), log, timeout=1500) -> Run:
    """Run the kit's own command (``run.sh ...``) under the sampler; see the module docstring."""
    return _run(argv, cwd, env, wrapper, log, timeout)


def run_foldjet_command(argv, *, cwd, env=None, wrapper=(), log, timeout=1500) -> Run:
    """Run the FoldJet counterpart under the sampler; see the module docstring."""
    return _run(argv, cwd, env, wrapper, log, timeout)


def write_row(path, **row) -> dict:
    missing = [k for k in REQUIRED if k not in row]
    if missing:
        raise ValueError(f"row misses {missing}")
    for k, v in row.items():
        if isinstance(v, float) and math.isnan(v):
            row[k] = None  # JSON has no NaN
    with open(path, "a") as f:
        f.write(json.dumps(row, sort_keys=False) + "\n")
    print("ROW " + json.dumps(row), flush=True)
    return row


def row_from_run(
    run: Run,
    *,
    kit,
    arm,
    mode,
    model,
    input,  # noqa: A002 - the kit's own column name
    n,
    backend_line="",
    env="",
    notes="",
    per_design_s=None,
    **extra,
) -> dict:
    """The one row of a run: wall / steady / whole come from ``run``; ``n`` = designs produced (count them from the outputs)."""
    wall = round(run.wall_s, 2)
    pd = (
        per_design_s
        if per_design_s is not None
        else (round(wall / n, 3) if n else None)
    )
    return {
        "kit": kit,
        "arm": arm,
        "mode": mode,
        "model": model,
        "input": input,
        "n": n,
        "wall_s": wall,
        "per_design_s": pd,
        "steady": run.stats.get("steady"),
        "whole": run.stats.get("whole"),
        "backend_line": backend_line,
        "env": env,
        "notes": f"rc={run.rc}; {notes}".strip("; "),
        "rc": run.rc,
        "window_s": run.stats.get("window_s"),
        "log": run.log,
        **extra,
    }


def warm_median(values: list[float], drop: int = 2) -> float | None:
    """Median of the warm repeats: the first ``drop`` (cold + 2nd) are dropped; None when fewer than 3 repeats ran."""
    v = sorted(values[drop:])
    if not v:
        return None
    return v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2


def count_files(root: str, pattern: str) -> int:
    return len(list(Path(root).glob(pattern)))


def common_args(ap, *, modes: str = "off,exact,fast"):
    """The options every kit runner shares (``ap``: an ``argparse.ArgumentParser``)."""
    ap.add_argument(
        "--modes",
        default=modes,
        help="kit modes to run (comma list of off|exact|fast|big)",
    )
    ap.add_argument("--arms", default="kit,foldjet", help="kit,foldjet")
    ap.add_argument(
        "--reps",
        type=int,
        default=2,
        help="repeats per arm (cold, 2nd, then warm); >=5 for final numbers",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--tag",
        default="smoke",
        help="run tag; 'smoke' rows are setup checks, never final numbers",
    )
    ap.add_argument(
        "--work",
        default=str(Path.home() / "kit-runs"),
        help="outputs (deleted after each run)",
    )
    return ap


if __name__ == "__main__":
    print(__doc__)
