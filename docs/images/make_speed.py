"""Regenerate the README speed figure (docs/images/speed_h100.{svg,png}) and its data CSV.

Reads only recorded measurements:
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
from matplotlib.colors import LinearSegmentedColormap, LogNorm

HERE = Path(__file__).resolve().parent
REC = HERE.parent / "records" / "data"
VIOLET, ORANGE, GREY = "#7048C8", "#D9622B", "#8A93A3"
NS = [1, 2, 4, 8, 12, 16]
INK = "#333"

# (key, label, ref label, source model, source kit)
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

rows = [(k, l, "official release / kit") for k, l, *_ in OLD] + [(k, l, "PyTorch backend") for k, l in NEW]
with open(HERE / "speed_h100.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "n_copies", "tokens", "foldjet_cuda_s", "baseline", "baseline_s", "speedup"])
    for k, l, b in rows:
        for n in NS:
            o, rr = ours[k][n], ref[k][n]
            w.writerow([l, n, 128 * n, o, b, "" if rr is None else rr, "" if rr is None else f"{rr / o:.2f}"])

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.edgecolor": INK, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False})
fig = plt.figure(figsize=(7.4, 9.6), facecolor="white")
gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.05], hspace=0.22)
top = gs[0].subgridspec(3, 4, hspace=0.55, wspace=0.38)
toks = [128 * n for n in NS]
for i, (k, l, b) in enumerate(rows):
    ax = fig.add_subplot(top[i // 4, i % 4])
    ax.plot(toks, [ours[k][n] for n in NS], "o-", color=VIOLET, ms=3, lw=1.2)
    xs = [(128 * n, ref[k][n]) for n in NS if ref[k][n] is not None]
    kitcol, mk, ls = (ORANGE, "D", "--") if b.startswith("official") else (GREY, "s", "-")
    ax.plot(*zip(*xs), marker=mk, ls=ls, color=kitcol, ms=3, lw=1.2)
    if len(xs) < len(NS):
        ax.annotate("OOM", (xs[-1][0], xs[-1][1]), xytext=(3, 6), textcoords="offset points", color=kitcol, fontsize=6)
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xticks([128, 512, 2048]); ax.set_xticklabels(["128", "512", "2048"])
    ax.minorticks_off()
    ax.set_title(l.replace(" (JAX kit)", " (JAX)").replace(" (PyTorch kit)", " (PyTorch)"), fontsize=7, loc="left")
    ax.grid(color="#ddd", lw=0.5)
    if i % 4 == 0:
        ax.set_ylabel("seconds")
    if i >= 8:
        ax.set_xlabel("tokens")
fig.text(0.07, 0.915, "a", fontsize=11, fontweight="bold")
leg = fig.add_axes([0.1, 0.935, 0.8, 0.04]); leg.axis("off")
from matplotlib.lines import Line2D
h = [Line2D([], [], marker="o", color=VIOLET, ls="-", ms=4, label="FoldJet (engine CUDA kernels)"),
     Line2D([], [], marker="D", color=ORANGE, ls="--", ms=4, label="official release / Anthropic kit"),
     Line2D([], [], marker="s", color=GREY, ls="-", ms=4, label="PyTorch backend (OpenDDE-v2, Mol-1)")]
leg.legend(handles=h, loc="center", ncol=3, frameon=False, fontsize=7)

ax = fig.add_subplot(gs[1])
M = np.full((len(rows), len(NS)), np.nan)
for i, (k, _, _) in enumerate(rows):
    for j, n in enumerate(NS):
        if ref[k][n] is not None:
            M[i, j] = ref[k][n] / ours[k][n]
cmap = LinearSegmentedColormap.from_list("v", ["#EEE8F8", VIOLET, "#2E1A63"])
im = ax.imshow(M, aspect="auto", cmap=cmap, norm=LogNorm(1, 15), origin="upper")
for i in range(len(rows)):
    for j in range(len(NS)):
        if np.isnan(M[i, j]):
            ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, color="#EEE", lw=0))
            ax.text(j, i, "baseline\nOOM", ha="center", va="center", fontsize=6)
        else:
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if M[i, j] > 3 else INK)
ax.axhline(len(OLD) - .5, color="white", lw=3)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([l for _, l, _ in rows])
ax.set_xticks(range(len(NS))); ax.set_xticklabels([f"{n}\n{128*n}" for n in NS])
ax.set_xlabel("Copies of 5I28 / tokens")
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.04)
cb.set_ticks([1, 2, 5, 10]); cb.set_ticklabels(["1x", "2x", "5x", "10x"])
cb.set_label("baseline time / FoldJet time"); cb.outline.set_visible(False)
ax.set_title("Speed-up of FoldJet over the baseline (rows 1-10: official release or kit; last two: PyTorch backend)",
             fontsize=7, loc="left")
fig.text(0.07, 0.50, "b", fontsize=11, fontweight="bold")
for ext in ("svg", "png"):
    fig.savefig(HERE / f"speed_h100.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
print("ok")
