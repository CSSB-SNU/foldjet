"""How far is the bf16 Triton score from an fp32 PyTorch reference, single and batched?

    python refcheck.py SET_DIR CHECKPOINT K ITEMS

Teacher-forced per-position log-probabilities of each backbone's own sequence, one decoding
order drawn from ``backbone_seed(0, name)``: (a) one structure at a time through
``mpnn.score`` (bf16, Triton), (b) ``score_many`` with ITEMS backbones per batch (bf16,
Triton), (c) the same model on the PyTorch backend in fp32 without autocast. Prints rms and
max |d log p| over scored positions of (a)-(c), (b)-(c) and (a)-(b), and the |dNLL|.
"""

from __future__ import annotations

import sys

import numpy as np
import torch
from foldjet.models.design import inputs, mpnn, mpnn_batch
from foldjet.models.design._prefetch import read_backbone
from foldjet.models.design.structure import ALPHABET
from foldjet.models.design.sequence.core import (
    counted_positions,
    decoding_orders,
    encode,
    encode_sequence,
    log_probabilities,
)


@torch.no_grad()
def reference(model, structure, seed):
    device = next(model.parameters()).device
    counted = counted_positions(structure)
    order = decoding_orders(torch.as_tensor(counted, device=device), 1, seed)
    encoded = encode(model, structure, device)
    tokens = encode_sequence(structure.sequence, len(structure.sequence)).to(device)[None]
    patch = torch.arange(len(structure.sequence), device=device)[None]
    return log_probabilities(model, encoded, tokens, order, patch)[0].cpu().numpy()


def stats(a, b, mask):
    d = (a - b)[mask]
    return float(np.sqrt((d**2).mean())), float(np.abs(d).max())


def main() -> None:
    root, checkpoint, count, items = sys.argv[1:5]
    paths = inputs.expand([root])[: int(count)]
    model = mpnn.load_model(checkpoint, backend="triton", device="cuda")
    ref_model = mpnn.load_model(checkpoint, backend="pytorch", device="cuda").float()
    got = {}
    mpnn_batch.score_many(
        model, [(i, p.stem, read_backbone(p)) for i, p in enumerate(paths)],
        lambda r: got.__setitem__(r.name, r), seed=0, orders=1, items=int(items), probabilities=True,
    )  # fmt: skip
    rows = {"single-bf16 vs fp32-ref": [], "batched-bf16 vs fp32-ref": [], "single vs batched": []}
    nll = []
    vs_ref = {"single": [], "batched": []}
    for path in paths:
        structure = read_backbone(path)
        seed = inputs.backbone_seed(0, path.stem)
        single = mpnn.score(model, structure, orders=1, seed=seed)[0]
        ref = reference(ref_model, structure, seed)
        mask = single.scored.astype(bool)[:, None] & np.ones((1, 21), bool)
        batched = got[path.stem]
        rows["single-bf16 vs fp32-ref"].append(stats(single.log_probabilities, ref, mask))
        rows["batched-bf16 vs fp32-ref"].append(stats(batched.log_probabilities, ref, mask))
        rows["single vs batched"].append(stats(single.log_probabilities, batched.log_probabilities, mask))
        nll.append(abs(single.negative_log_likelihood - batched.negative_log_likelihood))
        tokens = np.array([ALPHABET.index(a) if a in ALPHABET else 20 for a in structure.sequence])
        on = single.scored.astype(bool)

        def mean_nll(table):
            return float(-(table[np.arange(len(tokens)), tokens][on]).mean())

        vs_ref["single"].append(abs(mean_nll(single.log_probabilities) - mean_nll(ref)))
        vs_ref["batched"].append(abs(mean_nll(batched.log_probabilities) - mean_nll(ref)))
    for label, values in rows.items():
        r = np.array(values)
        print(f"{label:<28} rms mean {r[:, 0].mean():.2e}  rms max {r[:, 0].max():.2e}  max|d| {r[:, 1].max():.2e}")
    for label, values in vs_ref.items():
        print(f"|NLL - NLL_fp32ref| {label}-bf16: mean {np.mean(values):.2e} max {np.max(values):.2e}")
    print(f"|dNLL| single vs batched: mean {np.mean(nll):.2e} max {np.max(nll):.2e}  ({len(paths)} backbones, items {items})")


if __name__ == "__main__":
    main()
