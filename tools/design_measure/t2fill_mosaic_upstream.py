"""Upstream Mosaic (JAX, jfold Boltz-2) on the same task: PD-L1 chain A + a 60-residue binder, README objective, 150 APGM steps."""

import os
import sys
import time

import numpy as np

os.environ.setdefault("MOSAIC_CACHE_DIR", "/home/psk6950/mosaic-upstream-cache")
import jax
import mosaic.losses.structure_prediction as sp
from mosaic.models.boltz2 import Boltz2
from mosaic.optimizers import simplex_APGM
from mosaic.structure_prediction import TargetChain

AA3 = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}
seq = []
for line in open("data/PDL1.pdb"):
    if line.startswith("ATOM") and line[12:16].strip() == "CA" and line[21] == "A":
        seq.append(AA3.get(line[17:20], "X"))
target = "".join(seq)
bl = int(sys.argv[1])
accel = sys.argv[2] == "accel"
print(
    "target length",
    len(target),
    "binder",
    bl,
    "accelerate",
    accel,
    "devices",
    jax.devices(),
)
boltz2 = Boltz2()
if accel:
    boltz2 = boltz2.accelerate()
features = boltz2.binder_features(
    binder_length=bl,
    chains=[TargetChain(sequence=target, use_msa=False)],
    key=jax.random.key(0),
)
loss = boltz2.build_loss(
    loss=4 * sp.BinderTargetContact()
    + sp.DistogramRadiusOfGyration(target_radius=15.0)
    + sp.WithinBinderContact()
    + 0.3 * sp.HelixLoss(),
    features=features,
    recycling_steps=1,
)
x0 = jax.nn.softmax(0.5 * jax.random.gumbel(key=jax.random.key(0), shape=(bl, 20)))
t0 = time.time()
x, best, traj = simplex_APGM(
    loss_function=loss,
    n_steps=int(os.environ.get("NSTEPS", "40")),
    x=x0,
    stepsize=0.1,
    momentum=0.9,
    key=jax.random.key(1),
    trajectory_fn=lambda aux, x: (float(aux["time"]), float(aux["loss"])),
)
print("total s", time.time() - t0)

times = [t for t, _ in traj]
print(
    "first step s",
    times[0],
    "median step ms (steps 3..150)",
    1e3 * float(np.median(times[2:])),
    "p10/p90 ms",
    1e3 * float(np.percentile(times[2:], 10)),
    1e3 * float(np.percentile(times[2:], 90)),
)
print("loss first/best/last", traj[0][1], min(l for _, l in traj), traj[-1][1])


ms = jax.devices()[0].memory_stats()
print(
    "RESULT_MEM peak_GiB",
    ms["peak_bytes_in_use"] / 2**30,
    "limit_GiB",
    ms["bytes_limit"] / 2**30,
)
print("RESULT_STEPS_MS", [round(1e3 * t, 1) for t in times[2:12]])
