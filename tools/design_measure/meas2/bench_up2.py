"""Upstream arm: the release's ESM3.generate, bf16 as shipped. usage: bench_up.py MODE N
BATCH OUT
MODE: seq (sequence from structure), fold (structure from sequence), free (sequence then
structure from a length),
      ss8 / sasa (sequence from a secondary-structure / SASA prompt), func (function of
a sequence)."""

import pathlib
import sys
import time

mode, n, batch, out = (
    "seq",
    int(sys.argv[2]),
    int(sys.argv[3]),
    pathlib.Path(sys.argv[4]),
)
import torch

W = "/home/psk6950/esm3-weights/"
import esm.pretrained as P

P.data_root = lambda m: pathlib.Path(W)
from esm.utils.constants import esm3 as UC

UC.data_root = lambda m: pathlib.Path(W)
from esm.sdk.api import ESMProtein, GenerationConfig
from esm.utils.structure.protein_chain import ProteinChain

out.mkdir(parents=True, exist_ok=True)
model = P.ESM3_sm_open_v0("cuda").eval().to(torch.bfloat16)
chain = ProteinChain.from_pdb(__import__("os").environ["STRUCT"], chain_id="A")
native = ESMProtein.from_protein_chain(chain)
torch.manual_seed(0)
LEN = 150
SS8 = (("CCCC" + "H" * 20 + "CCCCC" + "E" * 8 + "CCCCC") * 4)[:LEN]
SASA = ([10.0, 40.0, 90.0, 150.0] * 40)[:LEN]
stages = None
if mode == "seq":
    prompt, track = (
        ESMProtein(sequence="_" * len(native.sequence), coordinates=native.coordinates),
        "sequence",
    )
elif mode == "fold":
    prompt, track = ESMProtein(sequence=native.sequence), "structure"
elif mode == "free":
    prompt, track = ESMProtein(sequence="_" * LEN), "sequence"
    stages = "structure"
elif mode == "ss8":
    prompt, track = ESMProtein(sequence="_" * LEN, secondary_structure=SS8), "sequence"
elif mode == "sasa":
    prompt, track = ESMProtein(sequence="_" * LEN, sasa=SASA), "sequence"
elif mode == "func":
    prompt, track = ESMProtein(sequence=native.sequence), "function"
else:
    raise SystemExit(f"unknown mode {mode}")


def one(p, t):
    return model.generate(p, GenerationConfig(track=t))


t0 = time.perf_counter()
results = []
if batch == 1:
    for _ in range(n):
        r = one(prompt, track)
        if stages:
            r = one(ESMProtein(sequence=r.sequence), stages)
        results.append(r)
else:
    for lo in range(0, n, batch):
        k = min(batch, n - lo)
        res = model.batch_generate(
            [prompt] * k, [GenerationConfig(track=track) for _ in range(k)]
        )
        if stages:
            res = model.batch_generate(
                [ESMProtein(sequence=r.sequence) for r in res],
                [GenerationConfig(track=stages) for _ in range(k)],
            )
        results += res
torch.cuda.synchronize()
print("generate", time.perf_counter() - t0, flush=True)
with open(out / "designs.fasta", "w") as f:
    for i, r in enumerate(results):
        f.write(f">esm3_{i:03d}\n{r.sequence}\n")
        if mode in ("fold", "free"):
            r.to_pdb(str(out / f"esm3_{i:03d}.pdb"))
        if mode == "func":
            (out / f"esm3_{i:03d}.function.txt").write_text(
                ";".join(
                    f"{a.start}-{a.end}={a.label}"
                    for a in (r.function_annotations or [])
                )
            )
