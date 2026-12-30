"""One ESM-C forward loop, driven by ``esmc.py`` in either environment: the kit's (``--arm kit``, ``ESMC_OPT=off|exact``) or FoldJet's (``--arm foldjet``).

The timed op is the model-level masked-LM forward of a batch ``[B, L+2]`` token ids (cls + L random amino acids + eos, the same ids from ``--seed`` on both arms),
bf16, ``inference_mode``, ``torch.cuda.synchronize`` around every call: ``model(input_ids, attention_mask)`` (``output_hidden_states`` only with ``--hidden``).
Kit arm: ``ESMC.from_pretrained('esmc_<v>')`` (upstream ``esm`` 3.4.0), its ``.model`` under ``torch.autocast(bf16)`` as the kit README does.
FoldJet arm: ``foldjet.models.modules.language_model.load_esmc_masked_lm(path, cuda, bfloat16)`` (the vendored Biohub ESMC, the tower of ``ef2inv``).
Prints ``DRV_LOAD <s>``, one ``DRV_FWD <ms>`` per call and a final ``DRV_SUMMARY <json>``; ``esmc.py`` turns them into the row.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import torch

p = argparse.ArgumentParser()
p.add_argument("--arm", choices=["kit", "foldjet"], required=True)
p.add_argument("--variant", default="6b", choices=["300m", "600m", "6b"])
p.add_argument(
    "--weights", default="", help="foldjet arm: the checkpoint directory (HF layout)"
)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--length", type=int, default=256)
p.add_argument("--reps", type=int, default=30)
p.add_argument("--seed", type=int, default=0)
p.add_argument(
    "--hidden",
    action="store_true",
    help="also return every hidden state (the kit README's second call shape)",
)
p.add_argument(
    "--dump",
    default="",
    help="write the last logits (fp32, first sequence) here for an accuracy check",
)
a = p.parse_args()

dev = torch.device("cuda")
g = torch.Generator().manual_seed(a.seed)
ids = torch.randint(
    4, 24, (a.batch, a.length), generator=g
)  # ESM-C tokens 4..23 = the 20 amino acids
ids = torch.cat(
    [
        torch.zeros(a.batch, 1, dtype=torch.long),
        ids,
        torch.full((a.batch, 1), 2, dtype=torch.long),
    ],
    dim=1,
).to(dev)  # <cls> .. <eos>
mask = torch.ones_like(ids)

t0 = time.perf_counter()
info: dict[str, object] = {
    "arm": a.arm,
    "variant": a.variant,
    "B": a.batch,
    "L": a.length,
    "torch": torch.__version__,
}
if a.arm == "kit":
    from esm.models.esmc import ESMC

    client = ESMC.from_pretrained(f"esmc_{a.variant}", device=dev)
    model = client.model
    try:
        import esmc_opt

        info["kit_status"] = str(esmc_opt.status())[:400]
    except Exception as exc:
        info["kit_status"] = f"esmc_opt not importable: {type(exc).__name__}"
    ctx = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
else:
    from foldjet.models.modules.language_model import load_esmc_masked_lm

    model = load_esmc_masked_lm(a.weights, dev, torch.bfloat16)
    ctx = lambda: torch.autocast("cuda", enabled=False)
    info["attn"] = str(getattr(model.config, "_attn_implementation", "?"))
torch.cuda.synchronize()
print(f"DRV_LOAD {time.perf_counter() - t0:.2f}", flush=True)

times = []
out = None
with torch.inference_mode():
    for i in range(a.reps):
        torch.cuda.synchronize()
        t = time.perf_counter()
        with ctx():
            out = model(
                input_ids=ids, attention_mask=mask, output_hidden_states=a.hidden
            )
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t) * 1e3)
        print(f"DRV_FWD {times[-1]:.3f}", flush=True)
if a.dump and out is not None:
    torch.save(out.logits[0].float().cpu(), a.dump)
warm = times[2:] or times
info.update(
    cold_ms=times[0],
    warm_median_ms=statistics.median(warm),
    warm_min_ms=min(warm),
    warm_max_ms=max(warm),
    peak_gib=torch.cuda.max_memory_allocated() / 2**30,
    tokens_per_s=a.batch * (a.length + 2) / (statistics.median(warm) / 1e3),
)
print("DRV_SUMMARY " + json.dumps(info), flush=True)
