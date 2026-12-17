"""Regenerate the README speed figure (per-model bars; the speed-up table is in the README) (docs/images/speed_h100.{svg,png}) and its data CSV.

Reads only recorded measurements (nothing is hard-coded; a baseline that failed or is missing is drawn as "OOM"):
  docs/records/data/5i28_foldforge_20261117_engine_2512.csv  (nine models: FoldJet cuda vs official/kit, engine 2.5.12)
  docs/records/data/opendde-v2-mol1-20261217_5i28.csv        (OpenDDE-v2, Mol-1: cuda vs PyTorch backend, engine newshapes)
Run: python docs/images/make_speed.py   (needs matplotlib, numpy)
"""
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
REC = HERE.parent / "records" / "data"
VIOLET, ORANGE, GREY = "#7048C8", "#D9622B", "#8A93A3"
NS = [1, 2, 4, 8, 12, 16]
INK = "#333"
ANN = (1, 16)  # speed-up labels only here (README table gives 1 / 8 / 16)

# (key, label, source model, source kit)
OLD = [
    ("af3_jax", "AlphaFold 3 (JAX kit)", "af3", "af3_jax"),
    ("af3_torch", "AlphaFold 3 (PyTorch kit)", "af3", "af3_torch"),
    ("openfold3", "OpenFold3", "openfold3", "openfold3"),
    ("protenix1", "Protenix v1", "protenix1", "protenix_v1"),
    ("protenix2", "Protenix v2", "protenix2", "protenix_v2"),
    ("boltz2", "Boltz-2", "boltz2", "boltz2"),
    ("rosettafold3", "RoseTTAFold3", "rosettafold3", "rosettafold3"),
    ("esmfold2", "ESMFold2", "esmfold2", "esmfold2"),
    ("opendde", "OpenDDE (v1)", "opendde", "opendde"),
    ("chai1", "Chai-1", "chai1", "chai1"),
]
NEW = [("opendde-v2", "OpenDDE-v2"), ("mol1", "Mol-1")]

ours = {}  # key -> {n: s}
ref = {}  # key -> {n: s or None}
for r in csv.DictReader(open(REC / "5i28_foldforge_20261117_engine_2512.csv")):
    for key, _, m, k in OLD:
        if r["model"] == m and r["kit"] == k:
            n = int(r["n"])
            ours.setdefault(key, {})[n] = float(r["foldforge_warm_s"])
            ref.setdefault(key, {})[n] = float(r["kit_warm_s"]) if r["kit_status"] == "ok" else None
for r in csv.DictReader(open(REC / "opendde-v2-mol1-20261217_5i28.csv")):
    if r["arm"] in ("cuda", "pytorch") and r["model"] in dict(NEW):
        n = int(r["n"])
        if n not in NS:
            continue
        v = float(r["warm_median_s"]) if r["status"] == "ok" else None
        d = ours if r["arm"] == "cuda" else ref
        d.setdefault(r["model"], {})[n] = v

rows = [(k, l, "Anthropic kit") for k, l, *_ in OLD] + [(k, l, "PyTorch backend") for k, l in NEW]
with open(HERE / "speed_h100.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "n_copies", "tokens", "foldjet_cuda_s", "baseline", "baseline_s", "speedup"])
    for k, l, b in rows:
        for n in NS:
            o, rr = ours[k][n], ref[k][n]
            w.writerow([l, n, 128 * n, o, b, "" if rr is None else rr, "" if rr is None else f"{rr / o:.2f}"])

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.edgecolor": INK, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False,
                     "hatch.linewidth": 0.5})
fig = plt.figure(figsize=(7.4, 6.4), facecolor="white")
top = fig.add_gridspec(3, 4, hspace=0.66, wspace=0.42, top=0.88, bottom=0.07, left=0.07, right=0.99)
BW = 0.38
x = np.arange(len(NS))
for i, (k, l, b) in enumerate(rows):
    ax = fig.add_subplot(top[i // 4, i % 4])
    kitcol = ORANGE if b.startswith("Anthropic") else GREY
    vals = [v for v in list(ours[k].values()) + list(ref[k].values()) if v is not None]
    lo = 10 ** np.floor(np.log10(min(vals)) - 0.0)
    hi = max(vals) * 4.0
    ax.set_yscale("log"); ax.set_ylim(lo, hi)
    for j, n in enumerate(NS):
        o, rr = ours[k][n], ref[k][n]
        if rr is not None:
            ax.bar(j - BW / 2, rr - lo, BW, bottom=lo, color=kitcol, lw=0)
        else:
            ax.bar(j - BW / 2, hi / 1.6 - lo, BW, bottom=lo, facecolor="none", edgecolor=kitcol, hatch="////", lw=0.5)
            ax.text(j - BW / 2, lo * 1.25, "OOM", rotation=90, ha="center", va="bottom", fontsize=5.5,
                    color=INK, bbox=dict(fc="white", ec="none", pad=0.1))
        ax.bar(j + BW / 2, o - lo, BW, bottom=lo, color=VIOLET, lw=0)
        if n in ANN and rr is not None:
            ax.text(j, max(o, rr) * 1.18, f"{rr / o:.1f}x", ha="center", va="bottom", fontsize=5.5,
                    color=INK, fontweight="bold", clip_on=False)
    ax.set_xticks(x); ax.set_xticklabels([f"{n}\n{t}" for n, t in zip(NS, ["128", "256", "512", "1k", "1.5k", "2k"])], fontsize=5.5)
    ax.tick_params(axis="x", length=2, pad=1.5)
    ax.tick_params(axis="y", labelsize=6)
    ax.minorticks_off()
    ax.set_title(l.replace(" (JAX kit)", " (JAX)").replace(" (PyTorch kit)", " (PyTorch)"), fontsize=7, loc="left")
    ax.grid(axis="y", color="#ddd", lw=0.5); ax.set_axisbelow(True)
    if i % 4 == 0:
        ax.set_ylabel("seconds")
    if i >= 8:
        ax.set_xlabel("copies / tokens", fontsize=6, labelpad=1)
fig.text(0.53, 0.995, "NVIDIA H100 80GB  ·  bf16  ·  warm time per 5I28 size (copies of 5I28 / tokens)", ha="center", va="top", fontsize=8, fontweight="bold")
leg = fig.add_axes([0.07, 0.90, 0.92, 0.07]); leg.axis("off")
h = [Patch(color=VIOLET, label="FoldJet (engine CUDA kernels)"), Patch(fc="none", ec="none", label=""),
     Patch(color=ORANGE, label="Anthropic kit"),
     Patch(fc="none", ec=ORANGE, hatch="////", lw=0.8, label="OOM: Anthropic kit"),
     Patch(color=GREY, label="FoldJet PyTorch backend (OpenDDE-v2, Mol-1)"),
     Patch(fc="none", ec=GREY, hatch="////", lw=0.8, label="OOM: PyTorch backend")]
leg.legend(handles=h, loc="center", ncol=3, frameon=False, fontsize=6.5, columnspacing=1.6, handlelength=1.4)

for ext in ("svg", "png"):
    fig.savefig(HERE / f"speed_h100.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
print("ok")
