"""Fixed-shape MPNN step loop for utilisation rows (FoldJet arm only, Triton, CUDA
graph).

usage: stepu.py --model protein|ligand --mode train|score --length L --samples B
[--seconds 20]
train: forward + backward in one CUDA graph (bf16 autocast), fused Adam outside it (as
step10k.py's foldjet arm).
score: teacher-forced forward only (no_grad, bf16 autocast), one CUDA graph replayed.
Random-init weights (timing only). Prints one RESULT line: median ms/step of 10-step
windows (first 2 dropped).
"""

from __future__ import annotations

import argparse
import statistics
import time
import warnings

import torch

warnings.filterwarnings("ignore")
p = argparse.ArgumentParser()
p.add_argument("--model", default="protein")
p.add_argument("--mode", default="train")
p.add_argument("--length", type=int, required=True)
p.add_argument("--samples", type=int, required=True)
p.add_argument("--seconds", type=float, default=20.0)
a = p.parse_args()
LIGAND, TRAIN = a.model == "ligand", a.mode == "train"

from foldjet_engine.modules.mpnn.ligand import (
    LigandMPNN,
    LigandMPNNConfig,
)
from foldjet_engine.modules.mpnn.module import (
    ProteinMPNN,
    ProteinMPNNConfig,
)

from foldjet.models.execution import capture_graph

torch.manual_seed(0)
if LIGAND:
    cfg = LigandMPNNConfig(
        k_neighbors=32,
        neighbor_scale=30,
        coordinate_noise=0.1,
        atom_context_num=25,
        dropout=0.1,
    )
    model = LigandMPNN(cfg, backend="triton")
else:
    cfg = ProteinMPNNConfig(
        k_neighbors=48, neighbor_scale=30, coordinate_noise=0.2, dropout=0.1
    )
    model = ProteinMPNN(cfg, backend="triton")
model = model.to("cuda").train() if TRAIN else model.to("cuda").eval()
g = torch.Generator(device="cuda")
g.manual_seed(0)
data = model.make_inputs(
    length=a.length,
    samples=a.samples,
    depth=None,
    dtype=torch.float32,
    device="cuda",
    generator=g,
)
data["residue_mask"] = torch.ones_like(data["residue_mask"])
seq = data["sequence"]

if TRAIN:
    opt = torch.optim.Adam(
        model.parameters(), lr=1e-4, betas=(0.9, 0.98), eps=1e-9, fused=True
    )
    for q in model.parameters():
        q.grad = torch.zeros_like(q)

    def body() -> None:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lp = model(**data, return_log_prob=True)
            loss = -lp.float().gather(-1, seq[..., None]).sum() / 2000
        loss.backward()
else:

    @torch.no_grad()
    def body() -> None:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(**data, return_log_prob=True)


s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(5):
        body()
torch.cuda.synchronize()
if TRAIN:
    with capture_graph() as graph:
        body()
else:
    with torch.no_grad(), capture_graph() as graph:
        body()


def step() -> None:
    graph.replay()
    if TRAIN:
        opt.step()


for _ in range(3):
    step()
torch.cuda.synchronize()
print("LOOP_START", flush=True)
vals, end = [], time.perf_counter() + a.seconds
while time.perf_counter() < end:
    t = time.perf_counter()
    for _ in range(10):
        step()
    torch.cuda.synchronize()
    vals.append((time.perf_counter() - t) / 10 * 1e3)
vals = vals[2:]
print(
    f"RESULT {a.model} {a.mode} L={a.length} B={a.samples} "
    f"tokens={a.length * a.samples}: {statistics.median(vals):.2f} ms/step "
    f"({min(vals):.2f}-{max(vals):.2f}, windows={len(vals)}) "
    f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
    flush=True,
)
