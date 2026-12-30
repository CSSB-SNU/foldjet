"""Per-step fingerprints of an RFD4 autoencoder training run, to find where two runs part.

usage: FOLDJET_TRACE=out.jsonl [TRACE_BATCH=1] python ae_trace.py design train --model autoencoder ...   (the ``foldjet`` console, traced)

One JSON line per training step: the loss (hex of the float32), the fp64 per-tensor sums of the parameters before the step and of the
gradients after it, as md5 of the vector and the global gradient norm. All of it stays on the card until the run ends, so the host
never waits for a step (a waiting host would hide a race). ``TRACE_BATCH=1`` also hashes every batch tensor as the step received it
(a host copy per step, therefore a wait: use it to tell data differences from compute differences, not for the timing of a race).
Two runs are compared with ``ae_trace_diff.py``.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sys

import torch

from foldjet.models.design.models.rfd4 import ae_train

_PATCHED = ae_train.graph_training_step

if os.environ.get("DETERMINISTIC"):
    # every PyTorch op without a deterministic implementation warns the first time it runs (which one is the finding)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _md5(tensor: torch.Tensor) -> str:
    return hashlib.md5(
        tensor.detach()
        .cpu()
        .contiguous()
        .reshape(-1)
        .view(torch.uint8)
        .numpy()
        .tobytes()
    ).hexdigest()


def _sums(tensors: list[torch.Tensor]) -> torch.Tensor:
    return torch.stack([t.detach().double().sum() for t in tensors])


@contextlib.contextmanager
def _traced(**kwargs):
    from rfproteina.partial_autoencoder.autoencoder import AutoEncoder

    rows: list[dict] = []
    names: list[str] = []
    with _PATCHED(**kwargs) as runners:
        inner = AutoEncoder.training_step

        def step(self, batch, batch_idx):
            params = [p for p in self.parameters() if p.requires_grad]
            row: dict = {
                "step": batch_idx,
                "global_step": int(self.global_step),
                "before": _sums([p.data for p in params]),
            }
            names[:] = [n for n, p in self.named_parameters() if p.requires_grad]
            if os.environ.get("TRACE_BATCH"):
                data = {
                    k: _md5(v)
                    for k, v in sorted(batch.items())
                    if isinstance(v, torch.Tensor)
                }
                row["batch_parts"] = data
                row["batch"] = hashlib.md5(json.dumps(data).encode()).hexdigest()
            result = inner(self, batch, batch_idx)
            row["loss"] = (
                result.detach().float().clone() if result is not None else None
            )
            grads = [p.grad for p in params if p.grad is not None]
            if grads:
                row["grads"] = _sums(grads)
                row["grad_norm"] = (
                    torch.stack([g.detach().double().pow(2).sum() for g in grads])
                    .sum()
                    .sqrt()
                )
            rows.append(row)
            return result

        AutoEncoder.training_step = step
        try:
            yield runners
        finally:
            AutoEncoder.training_step = inner
            torch.cuda.synchronize()
            with open(os.environ["FOLDJET_TRACE"], "w") as out:
                for row in rows:
                    record = {
                        k: v for k, v in row.items() if not isinstance(v, torch.Tensor)
                    }
                    record["loss"] = (
                        float(row["loss"]).hex() if row["loss"] is not None else None
                    )
                    record["params_before"] = _md5(row["before"])
                    record["before_vec"] = [float(v).hex() for v in row["before"].cpu()]
                    record["names"] = names if row is rows[0] else None
                    if "grads" in row:
                        record["grad_md5"] = _md5(row["grads"])
                        record["grad_vec"] = [
                            float(v).hex() for v in row["grads"].cpu()
                        ]
                        record["grad_norm"] = float(row["grad_norm"])
                    else:
                        record["grad_md5"] = None
                    out.write(json.dumps(record) + "\n")


ae_train.graph_training_step = _traced

if __name__ == "__main__":
    from foldjet.cli import console

    sys.exit(console())
