"""Caliby speed: ``generate`` with the CUDA-graph sampler against the eager one, same process, alternating (random-init weights).

    python caliby_bench.py STRUCTURE.pdb [--q 1 8 32] [--sweeps 500] [--reps 7] [--backend auto] [--precision fp32] [--only graph]

Per Q: ``reps`` alternating (graph, eager) pairs of the whole ``generate`` call (Potts model + sampling), cold and 2nd dropped, median and
range of the rest, and whether the two paths drew the same sequences (replay == eager, same noise). ``--only graph`` runs just the graph path
(the utilisation window is taken around the whole command by the caller).
"""

from __future__ import annotations

import argparse
import statistics
import time

import torch

from foldjet.models.design.models.caliby import generate
from foldjet.models.design.shared.structure import read_structure


def timed(
    model, structure, q: int, sweeps: int, graph: bool, precision: str
) -> tuple[float, list[str]]:
    torch.cuda.synchronize()
    started = time.perf_counter()
    designs = generate.generate(
        model, structure, sequences=q, sweeps=sweeps, seed=0, graph=graph
    )
    torch.cuda.synchronize()
    return time.perf_counter() - started, [d.sequence for d in designs]


def accuracy(model, structure) -> None:
    """The Potts model of this backend/precision against float64 (same random weights), relative rms and max over the real positions."""
    from foldjet.models.design.models.caliby import core
    from foldjet.models.design.shared.structure import bucketed

    padded = bucketed(structure, 64)
    parts = generate._arrays(padded, torch.device("cuda"))
    total = len(padded.sequence)
    tokens = torch.as_tensor(core.tokens_of(padded.sequence), device="cuda")[None]
    out = {}
    reference = (
        core.CalibyNetwork()
        .load_released(core.random_released_state(0))
        .to(device="cuda", dtype=torch.float64)
    )
    for name, net in (("fp64", reference), ("run", model)):
        with torch.no_grad():
            out[name] = net.potts_parameters(
                parts["backbone"][None],
                parts["mask"][None],
                parts["index"][None],
                parts["chain"][None],
                tokens,
                torch.zeros(1, total, device="cuda"),
            )
    n = len(structure.sequence)
    for field in ("field", "coupling_t"):
        got, want = (
            getattr(out["run"], field)[0][:n].double(),
            getattr(out["fp64"], field)[0][:n],
        )
        print(
            f"potts {field}: rms {float((got - want).pow(2).mean().sqrt() / want.pow(2).mean().sqrt()):.2e} max {float((got - want).abs().max() / want.abs().max()):.2e} (relative to fp64)",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("structure")
    parser.add_argument("--q", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--sweeps", type=int, default=500)
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--precision", default="fp32")
    parser.add_argument("--accuracy", action="store_true")
    parser.add_argument("--only", choices=("graph", "eager"))
    args = parser.parse_args()
    generate.graph_limit = lambda device: (
        10**9
    )  # the A/B compares the two paths at every Q
    structure = read_structure(args.structure)
    model = generate.load_model(
        None,
        backend=args.backend,
        device="cuda",
        precision=args.precision,
        random_seed=0,
    )
    print(
        f"{args.structure}: {len(structure.sequence)} residues, {torch.cuda.get_device_name()}, backend={args.backend} precision={args.precision}",
        flush=True,
    )
    if args.accuracy:
        accuracy(model, structure)
    for q in args.q:
        times: dict[bool, list[float]] = {True: [], False: []}
        seqs: dict[bool, list[str]] = {}
        for _ in range(args.reps):
            for graph in (True, False):
                if args.only and (args.only == "graph") != graph:
                    continue
                t, seqs[graph] = timed(
                    model, structure, q, args.sweeps, graph, args.precision
                )
                times[graph].append(t)
        row = [f"Q={q:<3}"]
        for graph, label in ((True, "graph"), (False, "eager")):
            kept = times[graph][2:]
            if kept:
                row.append(
                    f"{label} median {statistics.median(kept):.3f} s range {min(kept):.3f}-{max(kept):.3f} (n={len(kept)}, cold {times[graph][0]:.2f})"
                )
        if len(times[True]) and len(times[False]):
            row.append(
                f"graph/eager {statistics.median(times[False][2:]) / statistics.median(times[True][2:]):.2f}x identical={seqs[True] == seqs[False]}"
            )
        print("  ".join(row), flush=True)


if __name__ == "__main__":
    main()
