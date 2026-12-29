"""ESM-IF1 sampling time, upstream (esm, imported unmodified, one sequence per call)
against the port (R samples of a backbone per call, CUDA-graph step).

usage: esmif1_bench.py ARM STRUCTURE CHAIN N REPEATS [--complex] [--pipeline]  (ARM:
upstream | ours | ours-bf16). Prints one ``RUN`` line per repeat and a ``SUMMARY``:
cold and 2nd repeat dropped, median and min / max of the rest. Wall time of a call
includes the encoder, the draws' noise and the read-back.
"""

from __future__ import annotations

import argparse
import statistics
import time

import torch

p = argparse.ArgumentParser()
p.add_argument("arm")
p.add_argument("structure")
p.add_argument("chain")
p.add_argument("n", type=int)
p.add_argument("repeats", type=int)
p.add_argument("--complex", action="store_true")
p.add_argument(
    "--pipeline",
    action="store_true",
    help="ours: Sampler.sample_stream (call k + 1 enqueued before the designs of "
    "call k are built)",
)
p.add_argument("--temperature", type=float, default=1.0)
p.add_argument(
    "--checkpoint",
    default="/home/psk6950/ext/esmif1-weights/esm_if1_gvp4_t16_142M_UR50.pt",
)
a = p.parse_args()
torch.serialization.add_safe_globals([argparse.Namespace])
dev = torch.device("cuda")
times = []
if a.arm == "upstream":
    import biotite.structure as _bs

    if not hasattr(_bs, "filter_backbone"):
        _bs.filter_backbone = _bs.filter_peptide_backbone
    import esm
    import esm.inverse_folding as eif

    model, _ = esm.pretrained.load_model_and_alphabet_local(a.checkpoint)
    model = model.eval().to(dev)
    if a.complex:
        cd, _ = eif.multichain_util.extract_coords_from_complex(
            eif.util.load_structure(a.structure)
        )
    else:
        coords, native = eif.util.load_coords(a.structure, a.chain)
    print("READY", flush=True)
    for _ in range(a.repeats):
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.no_grad():
            for _ in range(a.n):
                if a.complex:
                    eif.multichain_util.sample_sequence_in_complex(
                        model, cd, a.chain, temperature=a.temperature
                    )
                else:
                    model.sample(coords, temperature=a.temperature, device=dev)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
        print("RUN", times[-1], flush=True)
else:
    from foldjet.design.models.esmif1 import (
        Sampler,
        backbone_of,
        load_model,
        read_chains,
    )

    bb = backbone_of(read_chains(a.structure, () if a.complex else (a.chain,)), a.chain)
    sampler = Sampler(
        load_model(a.checkpoint, device=dev, quiet=True),
        precision="bf16" if a.arm == "ours-bf16" else "fp32",
    )
    print(
        "BACKENDS esmif1 decoding step:",
        sampler.step_backend,
        "| triton BUG if triton",
        flush=True,
    )
    t = time.perf_counter()
    sampler.sample([bb], num=a.n, temperature=a.temperature, seed=0)  # cold: capture
    print("READY cold", time.perf_counter() - t, flush=True)
    # call k + 1 is enqueued before the designs of call k are built; a call's time is
    # the gap between consecutive results
    if a.pipeline:
        torch.cuda.synchronize()
        calls = (
            {"backbones": [bb], "num": a.n, "temperature": a.temperature, "seed": i + 1}
            for i in range(a.repeats)
        )
        last = time.perf_counter()
        for _ in sampler.sample_stream(calls):
            now = time.perf_counter()
            times.append(now - last)
            last = now
            print("RUN", times[-1], flush=True)
    else:
        for i in range(a.repeats):
            torch.cuda.synchronize()
            t = time.perf_counter()
            sampler.sample([bb], num=a.n, temperature=a.temperature, seed=i + 1)
            times.append(time.perf_counter() - t)
            print("RUN", times[-1], flush=True)
kept = times[2:] if len(times) > 3 else times
print(
    "SUMMARY",
    a.arm,
    "N",
    a.n,
    "median_s",
    statistics.median(kept),
    "min_s",
    min(kept),
    "max_s",
    max(kept),
    "n_kept",
    len(kept),
    "per_seq_ms",
    1000 * statistics.median(kept) / a.n,
    "peak_mem_GB",
    torch.cuda.max_memory_allocated() / 2**30,
)
