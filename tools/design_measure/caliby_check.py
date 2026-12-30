"""FoldJet's Caliby against the original's own output (``caliby_ref_dump.py`` writes the reference).

    python caliby_check.py REF.npz CHECKPOINT.ckpt [--device cpu] [--num 32] [--sweeps 500]

Reports, with the released weights: the Potts model FoldJet's network writes against the original's (fields, couplings, graph; relative rms and
max, FoldJet fp32 and fp64), the penalty gradient against the original's autograd at the original's own samples, the energy function on the original's
model, and the energies of FoldJet's samples under the original's model and its own against the original's samples (the sampler's streams differ,
so the sequences cannot be compared: the energy distributions are).
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from foldjet.models.design.models.caliby import core, generate, sampler
from foldjet.models.design.shared.structure import read_structure


def relative(
    got: np.ndarray, want: np.ndarray, mask: np.ndarray | None = None
) -> tuple[float, float]:
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    if mask is not None:
        got, want = got[mask], want[mask]
    rms = np.sqrt(np.mean((got - want) ** 2)) / max(np.sqrt(np.mean(want**2)), 1e-30)
    return float(rms), float(np.abs(got - want).max() / max(np.abs(want).max(), 1e-30))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("reference")
    parser.add_argument("checkpoint")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num", type=int, default=32)
    parser.add_argument("--sweeps", type=int, default=500)
    args = parser.parse_args()
    device = torch.device(args.device)
    ref = np.load(args.reference, allow_pickle=False)
    structure = read_structure(str(ref["cleaned"]))
    length = len(structure.sequence)
    print(
        f"structure {ref['cleaned']}: {length} residues, upstream tokens {ref['h'].shape[1]}",
        flush=True,
    )
    state = core.read_state(args.checkpoint)

    from foldjet.models.design.shared.structure import bucketed

    padded = bucketed(structure, 64)
    parts = generate._arrays(padded, device)
    total = len(padded.sequence)
    tokens = torch.as_tensor(core.tokens_of(padded.sequence), device=device)[None]
    models = {}
    for name, dtype in (("fp64", torch.float64), ("fp32", torch.float32)):
        network = (
            core.CalibyNetwork().load_released(state).to(device=device, dtype=dtype)
        )
        started = time.perf_counter()
        with torch.no_grad():
            potts = network.potts_parameters(
                parts["backbone"][None],
                parts["mask"][None],
                parts["index"][None],
                parts["chain"][None],
                tokens,
                torch.zeros(1, total, device=device),
            )
        models[name] = potts
        print(
            f"[{name}] potts_parameters {time.perf_counter() - started:.2f} s",
            flush=True,
        )
    h_ref, j_ref = ref["h"][0], ref["J"][0]  # [L, 22], [L, K, 22(a_i), 22(a_j)]
    edge_ref, mask_ref = ref["edge_idx"][0], ref["mask_ij"][0]
    for name, potts in models.items():
        h = potts.field[0, :length].double().cpu().numpy()
        j = (
            potts.coupling_t[0, :length].double().cpu().numpy().transpose(0, 1, 3, 2)
        )  # -> [i, k, a_i, a_j]
        graph = (potts.neighbor_indices[0, :length].cpu().numpy() == edge_ref).mean()
        edge_mask = mask_ref > 0
        print(
            f"[{name}] vs upstream: graph identical {graph:.4f}; h rms/max {relative(h, h_ref)}; "
            f"J rms/max {relative(j, j_ref, edge_mask[..., None, None].repeat(22, -1).repeat(22, -2))}",
            flush=True,
        )
    h64 = models["fp64"].field[0, :length].cpu().numpy()
    h32 = models["fp32"].field[0, :length].double().cpu().numpy()
    j64 = models["fp64"].coupling_t[0, :length].cpu().numpy()
    j32 = models["fp32"].coupling_t[0, :length].double().cpu().numpy()
    print(
        f"[fp32 vs fp64 own] h rms/max {relative(h32, h64)}; J rms/max {relative(j32, j64)}",
        flush=True,
    )

    # the energy function and the penalty gradient on the original's model and samples
    up_field = torch.as_tensor(h_ref, dtype=torch.float64, device=device)
    up_edges = torch.as_tensor(edge_ref, device=device)
    up_mask = torch.as_tensor(mask_ref, dtype=torch.float64, device=device)
    rows_masked = (
        torch.as_tensor(j_ref.transpose(0, 1, 3, 2), dtype=torch.float64, device=device)
        * up_mask[..., None, None]
    ).reshape(-1, 22)
    up_s = torch.as_tensor(ref["S"], device=device)
    keep = torch.as_tensor(core.POTTS_TOKENS, device=device)
    reduced = torch.searchsorted(
        keep, up_s
    )  # the sampled sequences came out as token indices; back to the 22-state alphabet
    energy, _ = sampler.energies(up_field, rows_masked, up_edges, reduced)
    print(
        f"[energy] upstream U {ref['U'][:4]} / ours on upstream's model {energy[:4].cpu().numpy()}; max |dU| {np.abs(energy.cpu().numpy() - ref['U']).max():.3e}",
        flush=True,
    )
    chain = torch.as_tensor(
        padded.chain_index[:length] - padded.chain_index.min() + 1, device=device
    )
    windows = sampler.Windows.build(chain, torch.float32)
    ours = sampler.complexity_gradient(reduced, windows).cpu().numpy()
    print(
        f"[penalty gradient] vs upstream autograd, {len(reduced)} sampled sequences: rms/max {relative(ours, ref['penalty_grad'])}",
        flush=True,
    )

    # samples
    model = generate.load_model(args.checkpoint, device=device, precision="fp32")
    for graph in (False,) if device.type == "cpu" else (False, True):
        started = time.perf_counter()
        designs = generate.generate(
            model,
            structure,
            sequences=args.num,
            sweeps=args.sweeps,
            seed=0,
            graph=graph,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        energies_ = np.array([d.energy for d in designs])
        print(
            f"[samples graph={graph}] {args.num} sequences, {args.sweeps} sweeps: {seconds:.2f} s; U mean {energies_.mean():.3f} std {energies_.std():.3f} "
            f"(upstream {ref['U'].mean():.3f} std {ref['U'].std():.3f}, {len(ref['U'])} sequences); recovery mean {np.mean([d.recovery for d in designs]):.3f}",
            flush=True,
        )
    mine = np.array(
        [[core.STATE_LETTERS.index(c) for c in d.sequence] for d in designs]
    )
    under_upstream, _ = sampler.energies(
        up_field, rows_masked, up_edges, torch.as_tensor(mine, device=device)
    )
    print(
        f"[samples] energies under the ORIGINAL's model: mean {under_upstream.mean():.3f} std {under_upstream.std():.3f}",
        flush=True,
    )
    print(
        f"upstream sequence 0: {ref['seq'][0][:60]}...\nours     sequence 0: {designs[0].sequence[:60]}...",
        flush=True,
    )


if __name__ == "__main__":
    main()
