# ruff: noqa: E501, T201
"""seq_tight_ab.py esm3 LEN [B] [REPS]: same-process alternating A/B of one ESM3 trunk forward (captured graph, sequence track) at the 64-token bucket width (A) and the tight 8-row width (B), real tokens LEN + 2; accuracy of B against A on the real tokens."""
import statistics
import sys
import time

import torch

from foldjet.design.esm3 import constants as C
from foldjet.design.esm3.generate import Esm3

LEN = int(sys.argv[2])
B = int(sys.argv[3]) if len(sys.argv) > 3 else 16
REPS = int(sys.argv[4]) if len(sys.argv) > 4 else 7
Q = int(sys.argv[5]) if len(sys.argv) > 5 else 8
real_n = LEN + 2
wa = -(-real_n // 64) * 64
wb = -(-real_n // Q) * Q
model = Esm3.from_directory("/home/psk6950/esm3-weights", structure=False)
dev = model.trunk.device
g = torch.Generator(device=dev).manual_seed(0)
seq = torch.randint(4, 24, (B, real_n), device=dev, generator=g)
graphs = {}
for tag, w in (("A", wa), ("B", wb)):
    sg = model._graph_for(B, w, "sequence", False, True)
    sg.sequence[:, :real_n] = seq
    sg.real.zero_()
    sg.real[:, :real_n] = True
    graphs[tag] = sg
print(f"L={LEN} B={B} real={real_n} width A={wa} B={wb}", flush=True)
times = {"A": [], "B": []}
out = {}
for r in range(REPS + 2):
    for tag in ("A", "B") if r % 2 == 0 else ("B", "A"):
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(20):
            o = graphs[tag]()
        torch.cuda.synchronize()
        times[tag].append((time.perf_counter() - t) / 20)
        out[tag] = o[:, :real_n].float().clone()
for tag in "AB":
    w = times[tag][2:]
    print(f"{tag} ms/forward reps {[round(x * 1e3, 3) for x in w]} median {statistics.median(w) * 1e3:.3f} spread {(max(w) - min(w)) / statistics.median(w) * 100:.2f}%")
print(f"speedup A/B median {statistics.median(times['A'][2:]) / statistics.median(times['B'][2:]):.3f}x")
e = out["B"] - out["A"]
print(f"B vs A on real tokens: rms {e.square().mean().sqrt().item():.3e} max {e.abs().max().item():.3e} (logit rms {out['A'].square().mean().sqrt().item():.3f})")
