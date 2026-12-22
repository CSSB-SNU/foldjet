"""Thin local stand-in for ``tools/design_measure/kits/common.py`` (agent A's canonical helper).

Replace by ``from common import ...`` once it lands; the four names below are the common brief's API:
``run_kit_command``, ``run_foldjet_command``, ``measure_window``, ``write_row``. Stdlib only (the runners are driven by a plain
interpreter inside an sbatch job; the kit and FoldJet commands run as subprocesses in their own environments).
"""

from __future__ import annotations

import json
import os
import re
import sys
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WINDOW = HERE.parent / "window.py"  # never edited
HOME = Path(os.environ["HOME"])
KITENV = HOME / "kitenv"
RESULTS = HOME / "kitcmp"  # one JSON-lines file per kit, private, outside git


def _num(text: str, key: str) -> float:
    m = re.search(rf"{key}=([-0-9.e+]+|nan)", text)
    return float(m.group(1)) if m else float("nan")


def measure_window(cmd: list[str], *, env: dict[str, str], log: Path, cwd: Path | None = None) -> dict:
    """Run ``cmd`` under a 100 ms nvidia-smi sampler; steady/whole come from ``window.py smi`` (the one definition)."""
    log.parent.mkdir(parents=True, exist_ok=True)
    smi = log.with_suffix(".smi.csv")
    with smi.open("w") as handle:
        sampler = subprocess.Popen(  # noqa: S603
            ["nvidia-smi", "--query-gpu=timestamp,utilization.gpu", "--format=csv,noheader,nounits", "-lms", "100"],  # noqa: S607
            stdout=handle,
        )
        time.sleep(0.5)
        t0 = time.time()
        with log.open("w") as out:
            rc = subprocess.run(cmd, env=env, cwd=cwd, stdout=out, stderr=subprocess.STDOUT, check=False).returncode  # noqa: S603
        t1 = time.time()
        sampler.terminate()
        sampler.wait()
    res = subprocess.run(  # noqa: S603
        [sys.executable, str(WINDOW), "smi", str(smi), str(t0), str(t1)],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
        cwd=WINDOW.parent,
    )
    text = res.stdout + res.stderr
    return {
        "rc": rc,
        "wall_s": t1 - t0,
        "t0": t0,
        "t1": t1,
        "steady": _num(text, "steady"),
        "whole": _num(text, "whole"),
        "window_s": _num(text, "window_s"),
        "window_raw": text.strip(),
        "log": str(log),
    }


run_kit_command = measure_window  # a kit command is measured exactly like a FoldJet command
run_foldjet_command = measure_window


def write_row(kit: str, row: dict) -> None:
    """Append the row (JSON-line schema of the brief) to ``~/kitcmp/<kit>.jsonl`` and print it."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    keys = ("kit", "mode", "model", "input", "n", "wall_s", "per_design_s", "steady", "whole", "backend_line", "env", "notes")
    out = {k: row.get(k) for k in keys}
    line = json.dumps(out, sort_keys=False)
    with (RESULTS / f"{kit}.jsonl").open("a") as handle:
        handle.write(line + "\n")
    print("ROW " + line, flush=True)
