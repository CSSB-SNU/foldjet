"""One FoldBench target the way fb_multi_worker runs it (run_trunk then sample_diffusion per trunk_seed, worker config), NVTX ranges per phase,
for an nsys timeline: where the GPU idles inside a seed.   python seed_nsys.py SPEC.yaml NSEEDS"""
import sys
import time

import torch

import foldforge as ff

spec, nseeds = sys.argv[1], int(sys.argv[2])
config = {
    "precision": "bf16",
    "backend": "miniworld",
    "diffusion": {"steps": 200},
    "trunk": {"recycles": 11},
    "execution": {"compile": True, "cuda_graph": True, "bucketing": True, "scope": "trunk", "max_graphs": 32},
}
nv = torch.cuda.nvtx
with ff.load_model("af3", config=config, device="cuda:0") as model:
    inputs = ff.load_inputs(spec)
    for i, s in enumerate([42, 66, 101, 2024, 8888][:nseeds]):
        torch.cuda.synchronize()
        nv.range_push(f"seed{i}")
        t0 = time.perf_counter()
        nv.range_push("run_trunk")
        trunk = model.run_trunk(inputs, seed=s)
        torch.cuda.synchronize()
        nv.range_pop()
        t1 = time.perf_counter()
        nv.range_push("sample_diffusion")
        res = model.sample_diffusion(trunk, samples=5, steps=200, seed=s)
        nv.range_pop()
        t2 = time.perf_counter()
        trunk.close()
        nv.range_pop()
        print(f"SEED {i} trunk_s={t1 - t0:.3f} diffusion_s={t2 - t1:.3f}", flush=True)
