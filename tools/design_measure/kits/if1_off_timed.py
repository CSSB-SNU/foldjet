"""Stock ESM-IF1 (kit ``off`` = upstream's sample_sequences.py statements) with per-sample CUDA-synchronised timers (kit venv python).

Loads exactly as the example script does (``esm.pretrained.esm_if1_gvp4_t16_142M_UR50()``, ``.eval()``, ``.cuda()``, ``load_coords``) and calls ``model.sample(coords, temperature, device)`` once per
sample, ``--samples`` times, in one process: sample 1 is cold. Prints one JSON line with every per-sample time. No kit lever, no inference_mode (as the stock script).
"""

import json
import sys
import time

import esm
import esm.inverse_folding
import torch

pdb, chain, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
coords, native = esm.inverse_folding.util.load_coords(pdb, chain)
model, alphabet = esm.pretrained.esm_if1_gvp4_t16_142M_UR50()
model = model.eval().cuda()
times = []
for _ in range(n):
    torch.cuda.synchronize()
    t = time.perf_counter()
    model.sample(coords, temperature=1.0, device=torch.device("cuda"))
    torch.cuda.synchronize()
    times.append(time.perf_counter() - t)
print(
    "IF1OFF "
    + json.dumps(
        {
            "sample_s": times,
            "length": len(native),
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "matmul_precision": torch.get_float32_matmul_precision(),
            "torch": torch.__version__,
        }
    ),
    flush=True,
)
