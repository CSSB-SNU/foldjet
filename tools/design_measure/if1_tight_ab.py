"""if1_tight_ab.py LEN [NUM] [REPS]: same-process alternating A/B of ESM-IF1 sampling (one backbone cropped to LEN residues of 5YH2 chain C, NUM samples per call) with the encoder rows at the 64-row bucket (A) and the 8-row tight extent (B);
the sampled sequences of both must be identical (the padded rows are masked keys of the cross attention)."""

import dataclasses
import statistics
import sys
import time
from pathlib import Path

import torch

from foldjet.design.generation.sampler_base import round_up
from foldjet.design.models import esmif1
from foldjet.design.models.esmif1 import generate as G
from foldjet.design.models.esmif1.core import pack as real_pack

LEN = int(sys.argv[1])
NUM = int(sys.argv[2]) if len(sys.argv) > 2 else 32
REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 7
path = Path("/home/psk6950/kitenv/inputs/5YH2.pdb")
model = esmif1.load_model(
    Path("/home/psk6950/kitenv/weights/esm_if1/esm_if1_gvp4_t16_142M_UR50.pt"),
    device="cuda",
)
bb = esmif1.backbone_of(esmif1.read_chains(path), "C", path.stem)
bb = dataclasses.replace(
    bb, coords=bb.coords[:LEN], target_length=LEN, sequence=bb.sequence[:LEN]
)
print("backbone", bb.length, bb.target_length, flush=True)
sampler = esmif1.Sampler(model, precision="bf16")
mode = {"v": "A"}


def pack(backbones, device, length=None):
    if mode["v"] == "B":
        length = round_up(max(b.length for b in backbones) + 2, 8)
    return real_pack(backbones, device, length)


G.pack = pack
times = {"A": [], "B": []}
seqs = {}
for r in range(REPS + 2):
    for tag in ("A", "B") if r % 2 == 0 else ("B", "A"):
        mode["v"] = tag
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = sampler.sample([bb], num=NUM, temperature=1.0, seed=37)
        torch.cuda.synchronize()
        times[tag].append(time.perf_counter() - t)
        seqs[tag] = [d.sequence for d in out[0]]
print(f"L={LEN} rows A={round_up(bb.length + 2)} B={round_up(bb.length + 2, 8)}")
for tag in "AB":
    w = times[tag][2:]
    print(
        f"{tag} s/call reps {[round(x, 4) for x in w]} median {statistics.median(w):.4f} spread {(max(w) - min(w)) / statistics.median(w) * 100:.2f}%"
    )
print(
    f"speedup A/B median {statistics.median(times['A'][2:]) / statistics.median(times['B'][2:]):.3f}x; sequences identical: {seqs['A'] == seqs['B']}"
)
