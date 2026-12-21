# ruff: noqa: T201 - the printed lines are the record
"""Compare two training run directories (log rows and ``last.pt`` tensors).

usage: train_run_compare.py DIR_A DIR_B
Timing columns are left out of the rows. One ``COMPARE`` line: rows equal, largest
row difference, tensors bitwise equal, largest tensor difference.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

TIMING = {"ms_per_step", "data_wait_fraction", "minutes", "residues_per_second"}


def rows(path: Path) -> list[dict]:
    """Return the log rows of a run without the timing columns."""
    lines = (path / "log.jsonl").read_text().splitlines()
    return [
        {k: v for k, v in json.loads(line).items() if k not in TIMING} for line in lines
    ]


def flat(state: object, prefix: str = "") -> dict[str, torch.Tensor]:
    """Return every tensor of a nested state by path."""
    if isinstance(state, torch.Tensor):
        return {prefix: state}
    if isinstance(state, dict):
        return {
            k: v
            for key, value in state.items()
            for k, v in flat(value, f"{prefix}/{key}").items()
        }
    return {}


def main() -> int:
    """Print the ``COMPARE`` line; exit 1 when the runs differ."""
    a, b = Path(sys.argv[1]), Path(sys.argv[2])
    ra, rb = rows(a), rows(b)
    diff_rows = max(
        (
            abs(x[k] - y[k])
            for x, y in zip(ra, rb, strict=False)
            for k in x
            if isinstance(x[k], float) and k in y
        ),
        default=float("nan"),
    )
    ta = flat(torch.load(a / "last.pt", map_location="cpu", weights_only=False))
    tb = flat(torch.load(b / "last.pt", map_location="cpu", weights_only=False))
    keys_equal = ta.keys() == tb.keys()
    equal = keys_equal and all(torch.equal(ta[k], tb[k]) for k in ta)
    worst = max(
        (
            float((ta[k].double() - tb[k].double()).abs().max())
            for k in ta
            if k in tb and ta[k].numel()
        ),
        default=float("nan"),
    )
    print(
        f"COMPARE rows_equal={ra == rb} n_rows={len(ra)}/{len(rb)} "
        f"max_row_diff={diff_rows:.3g} tensors={len(ta)} keys_equal={keys_equal} "
        f"tensors_bitwise_equal={equal} max_tensor_diff={worst:.3g}"
    )
    return 0 if ra == rb and equal else 1


if __name__ == "__main__":
    raise SystemExit(main())
