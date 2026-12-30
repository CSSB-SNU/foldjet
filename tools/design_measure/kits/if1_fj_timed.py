"""FoldJet ESM-IF1 sampling with per-call CUDA-synchronised timers (FoldJet python): ``--calls`` calls of ``--num`` samples of one backbone, one process.

Call 1 is cold (graph capture of the prologue + decoding step); calls 2.. are the warm steady figure. Same loader, sampler and settings as ``foldjet design sample esmif1``
(``Sampler.sample``: encoder once, ``--num`` rows, CUDA-graph decoding step, read-back and sequence decoding included). Prints one JSON line.
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from foldjet.models.design.models import esmif1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("structure")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--chain", default="C")
    ap.add_argument("--num", type=int, default=16)
    ap.add_argument("--calls", type=int, default=6)
    ap.add_argument("--precision", default="fp32")
    ap.add_argument("--seed", type=int, default=37)
    a = ap.parse_args()
    from pathlib import Path

    path = Path(a.structure)
    t0 = time.perf_counter()
    model = esmif1.load_model(Path(a.checkpoint), device="cuda")
    every = esmif1.read_chains(path)
    bb = esmif1.backbone_of(every, a.chain, path.stem)
    sampler = esmif1.Sampler(model, precision=a.precision)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    times, first = [], 0
    for _ in range(a.calls):
        torch.cuda.synchronize()
        t = time.perf_counter()
        sampler.sample([bb], num=a.num, temperature=1.0, seed=a.seed, first=first)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
        first += a.num
    calls = [
        {
            "backbones": [bb],
            "num": a.num,
            "first": first + i * a.num,
            "temperature": 1.0,
            "seed": a.seed,
        }
        for i in range(4)
    ]
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in sampler.sample_stream(calls):
        pass
    torch.cuda.synchronize()
    stream = (time.perf_counter() - t) / len(calls)
    print(
        "IF1FJ "
        + json.dumps(
            {
                "load_s": load_s,
                "call_s": times,
                "stream_call_s": stream,
                "num": a.num,
                "length": bb.target_length,
                "precision": a.precision,
                "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                "matmul_precision": torch.get_float32_matmul_precision(),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
