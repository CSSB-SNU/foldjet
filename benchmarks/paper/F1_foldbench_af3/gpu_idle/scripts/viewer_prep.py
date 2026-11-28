"""7qrj viewer data: ground truth + selected samples of engine eager / PyTorch eager / engine compile, backbone atoms (N CA C O), each prediction
superposed onto the ground truth on CA atoms (best chain permutation, residues matched by label_seq_id); per sample: CA RMSD to GT, DockQ (evaluator),
pairwise RMSD engine vs PyTorch.   python prep.py OUT.json"""
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from biotite.structure.io import pdbx

T = "7qrj-assembly1"
G = Path("/home/psk6950/foldforge-scratch/paper/F1/h100/gpu_idle/dyn")
GT = Path("/home/psk6950/data/foldbench/ground_truth") / f"{T}.cif"
ARMS = {"engine_eager": G / "pyref2/ENG/pred", "pytorch_eager": G / "pyref2/PYT/pred", "engine_compile": G / "BASE/pred"}
EV = Path("/home/psk6950/foldforge-scratch/paper/F1/h100/gpu_idle/gt7qrj")
EVN = {"engine_eager": "eng_eager", "pytorch_eager": "pyt_eager", "engine_compile": "eng_compile_graph"}
BB = {"N", "CA", "C", "O"}


def read(f, model1=True):
    s = pdbx.CIFFile.read(str(f)).block["atom_site"]
    cols = {c: s[c].as_array() for c in ("label_asym_id", "label_seq_id", "label_atom_id", "label_comp_id", "type_symbol")}
    xyz = np.stack([s[c].as_array(float) for c in ("Cartn_x", "Cartn_y", "Cartn_z")], 1)
    keep = np.isin(cols["label_atom_id"], list(BB))
    if "pdbx_PDB_model_num" in s:
        keep &= s["pdbx_PDB_model_num"].as_array() == s["pdbx_PDB_model_num"].as_array()[0]
    keep &= cols["label_seq_id"] != "."
    atoms = [(c, int(r), a, n, e) for c, r, a, n, e in zip(*(cols[k][keep] for k in ("label_asym_id", "label_seq_id", "label_atom_id", "label_comp_id", "type_symbol")))]
    return atoms, xyz[keep]


def ca(atoms, xyz):
    d = {}
    for (c, r, a, _, _), p in zip(atoms, xyz):
        if a == "CA":
            d[(c, r)] = p
    return d


def kabsch_fit(P, Q):
    """R, t with P @ R + t ~ Q."""
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt
    return R, qc - pc @ R


gta, gtx = read(GT)
gca = ca(gta, gtx)
gchains = list(dict.fromkeys(a[0] for a in gta))


def to_gt(atoms, xyz):
    pca = ca(atoms, xyz)
    pch = list(dict.fromkeys(a[0] for a in atoms))
    best = None
    for perm in itertools.permutations(gchains, len(pch)):
        m = dict(zip(pch, perm))
        keys = [k for k in pca if (m[k[0]], k[1]) in gca]
        P = np.array([pca[k] for k in keys]); Q = np.array([gca[(m[k[0]], k[1])] for k in keys])
        R, t = kabsch_fit(P, Q)
        r = float(np.sqrt((((P @ R + t) - Q) ** 2).sum(1).mean()))
        if best is None or r < best[0]:
            best = (r, R, t, m, len(keys))
    r, R, t, m, n = best
    return r, xyz @ R + t, m, n


def pdb(atoms, xyz, chainmap=None):
    out = []
    for i, ((c, r, a, n, e), p) in enumerate(zip(atoms, xyz)):
        cc = (chainmap or {}).get(c, c)[:1]
        out.append(f"ATOM  {i + 1:5d} {a:<4s} {n:>3s} {cc}{r:4d}    {p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}  1.00  0.00          {e:>2s}")
    return "\n".join(out) + "\nEND\n"


def dockq(arm):
    f = EV / EVN[arm] / EVN[arm] / "raw/interface_protein_protein_ost.csv"
    d = {}
    for row in csv.DictReader(open(f)):
        d[(int(row["seed"]), int(row["sample"]))] = (float(row["dockq_score"]), float(row["lddt"]), float(row["tm_score"]))
    return d


dq = {a: dockq(a) for a in ARMS}
files = sorted((ARMS["engine_eager"] / T).glob("*_pred.cif"))
# engine vs pytorch per-sample (in the GT frame, CA, after each was fitted to the GT)
info = []
for f in files:
    seed = int(f.name.split("_seed")[1].split("_")[0]); k = int(f.name.split("_sample")[1].split("_")[0])
    row = {"file": f.name, "seed": seed, "sample": k}
    fitted = {}
    for arm, d in ARMS.items():
        atoms, xyz = read(d / T / f.name)
        r, xg, m, n = to_gt(atoms, xyz)
        row[arm] = {"rmsd_ca_gt": round(r, 2), "dockq": dq[arm].get((seed, k), (None,))[0], "lddt": dq[arm].get((seed, k), (None, None))[1],
                    "chainmap": m, "n_ca": n}
        fitted[arm] = (atoms, xg, m)
    # engine vs PyTorch directly: CA, best chain permutation, superposed (in the GT frame the two may sit on different chain mappings)
    a1, x1, m1 = fitted["engine_eager"]; a2, x2, m2 = fitted["pytorch_eager"]
    c1, c2 = ca(a1, x1), ca(a2, x2)
    ch = list(dict.fromkeys(k[0] for k in c1))
    bestr = None
    for perm in itertools.permutations(ch):
        mm = dict(zip(ch, perm))
        keys = [k for k in c1 if (mm[k[0]], k[1]) in c2]
        P = np.array([c1[k] for k in keys]); Q = np.array([c2[(mm[k[0]], k[1])] for k in keys])
        R, t = kabsch_fit(P, Q)
        r = float(np.sqrt((((P @ R + t) - Q) ** 2).sum(1).mean()))
        bestr = r if bestr is None else min(bestr, r)
    row["eng_vs_pyt_ca_gtframe"] = round(bestr, 2)
    row["same_gt_mapping"] = m1 == m2
    row["_fitted"] = fitted
    info.append(row)
# choose samples: smallest / median / largest engine-vs-PyTorch difference
order = sorted(info, key=lambda r: r["eng_vs_pyt_ca_gtframe"])
pick = {"closest": order[0], "median": order[len(order) // 2], "farthest": order[-1]}
out = {"target": T, "gt": pdb(gta, gtx), "samples": {}, "table": []}
for label, r in pick.items():
    out["samples"][label] = {"file": r["file"], "eng_vs_pyt": r["eng_vs_pyt_ca_gtframe"],
                             "models": {arm: pdb(r["_fitted"][arm][0], r["_fitted"][arm][1], r["_fitted"][arm][2]) for arm in ARMS},
                             "metrics": {arm: {**{k: v for k, v in r[arm].items() if k != "chainmap"}, "chainmap": r[arm]["chainmap"]} for arm in ARMS}}
for r in info:
    out["table"].append({"seed": r["seed"], "sample": r["sample"], "eng_vs_pyt": r["eng_vs_pyt_ca_gtframe"],
                         **{f"{arm}_{k}": r[arm][k] for arm in ARMS for k in ("rmsd_ca_gt", "dockq", "lddt")}})
json.dump(out, open(sys.argv[1], "w"))
print("picked", {k: (v["file"], v["eng_vs_pyt_ca_gtframe"]) for k, v in pick.items()}, "size", Path(sys.argv[1]).stat().st_size)
