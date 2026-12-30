"""Native featuriser vs the upstream featuriser, tensor by tensor.

Input: the dumps of ``apnovo_reference/oracle_features.py`` (one directory per example,
produced in the private reference environment, containing the manifest next to the
dumps).
Every design is featurised natively with the oracle's sampled motif string and its
rotation; indices / masks / aatypes must be equal, coordinates are compared by rms /
max.

usage: apnovo_features_parity.py ORC_ROOT MANIFEST [MANIFEST ...] --ccd
components.cif[.gz]   (dumps in ORC_ROOT/<example>_<manifest stem>/)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from foldjet.models.design.models.apnovo import features, ligand


def fixed_rotation(seed: int) -> np.ndarray:
    q, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q.astype(np.float32)


def _cmp(
    rows: list, label: str, ours: np.ndarray, ref: np.ndarray, *, exact: bool
) -> None:
    ours, ref = np.asarray(ours), np.asarray(ref)
    if ours.shape != ref.shape:
        rows.append((label, "SHAPE", f"ours {ours.shape} ref {ref.shape}"))
        return
    if exact:
        bad = int((ours.astype(np.float64) != ref.astype(np.float64)).sum())
        rows.append(
            (label, "exact", "equal" if bad == 0 else f"{bad} of {ours.size} differ")
        )
    else:
        d = ours.astype(np.float64) - ref.astype(np.float64)
        rows.append(
            (
                label,
                "rms/max",
                f"{np.sqrt((d**2).mean()) if d.size else 0:.2e} / "
                f"{np.abs(d).max() if d.size else 0:.2e}",
            )
        )


def compare(orc: Path, manifest: Path, ccd: Path | None) -> tuple[list, bool]:
    jobs, _ = features.read_manifest(manifest)
    out: list = []
    ok = True
    for job in jobs:
        struct = features.read_structure(
            job.input_file, ligand.ComponentSource({}, components=ccd) if ccd else None
        )
        partial = (
            features.read_structure(job.partial_diffusion_input_file, struct.components)
            if job.partial_diffusion_input_file
            else None
        )
        for i in range(job.design_count):
            name = f"{job.name}_{i}"
            meta = json.loads((orc / f"{name}_meta.json").read_text())
            raw = np.load(orc / f"{name}_raw.npz")
            pre = np.load(orc / f"{name}_pre.npz")
            seed = job.seed_for(i)
            rows: list = []
            # the linker sampler reproduces the oracle's motif string
            to_internal = struct.auth_to_internal if job.is_author_naming else None
            motif = (
                job.motif_str
                if to_internal is None
                else features.renumber_motif(job.motif_str, to_internal)
            )
            mine = features._drop_missing(
                features.sample_designable_lengths(
                    motif, np.random.default_rng(seed), job.seq_length
                ),
                struct,
            )
            rows.append(
                (
                    "sampled motif_str",
                    "exact",
                    "equal"
                    if mine == meta["sampled_motif_str"]
                    else f"{mine} != {meta['sampled_motif_str']}",
                )
            )
            p = features.prepare(
                job,
                i,
                struct,
                seed,
                partial,
                rotation=fixed_rotation(123),
                sampled=meta["sampled_motif_str"],
            )
            n, r = p.length, p.raw
            g = lambda k: raw[k][:n]
            _cmp(rows, "aatype", r.aatype, g("protein.aatype"), exact=True)
            _cmp(rows, "atom_mask", r.atom_mask, g("protein.atom_mask"), exact=True)
            _cmp(
                rows, "chain_index", r.chain_index, g("protein.chain_index"), exact=True
            )
            _cmp(
                rows,
                "residue_index",
                r.residue_index,
                g("protein.residue_index"),
                exact=True,
            )
            _cmp(
                rows,
                "is_ligand_mask",
                r.is_ligand,
                g("protein.is_ligand_mask"),
                exact=True,
            )
            _cmp(
                rows,
                "fixed_atom_mask",
                r.fixed_atom_mask,
                g("fixed_atom_mask"),
                exact=True,
            )
            _cmp(
                rows,
                "fixed_seq_mask",
                r.fixed_seq_mask,
                g("fixed_seq_mask"),
                exact=True,
            )
            _cmp(rows, "ligand_charge", r.ligand_charge, g("ligand_charge"), exact=True)
            _cmp(
                rows,
                "ligand_hybridization",
                r.ligand_hybridization,
                g("ligand_hybridization"),
                exact=True,
            )
            _cmp(
                rows,
                "atom_positions",
                r.atom_positions * r.atom_mask[..., None],
                g("protein.atom_positions") * g("protein.atom_mask")[..., None],
                exact=False,
            )
            _cmp(
                rows,
                "crop_cond_aatype(raw)",
                r.crop_aatype,
                g("crop_cond_aatype"),
                exact=True,
            )
            _cmp(
                rows,
                "crop_cond_positions(raw)",
                r.crop_positions,
                g("crop_cond_atom_positions"),
                exact=False,
            )
            k = len(r.u_aatype)
            for ours, key, exact in (
                (
                    r.u_positions * r.u_mask[..., None],
                    "unindexed_motif_atom_positions",
                    False,
                ),
                (r.u_mask, "unindexed_motif_atom_mask", True),
                (r.u_aatype, "unindexed_motif_aatype", True),
                (r.u_aatype_mask, "unindexed_motif_aatype_mask", True),
                (r.u_res_id, "unindexed_motif_orig_res_id", True),
                (r.u_chain, "unindexed_motif_orig_chain_index", True),
            ):
                if key not in raw.files:
                    rows.append((key, "MISSING", "not in oracle dump"))
                    continue
                ref = raw[key][:k]
                if key == "unindexed_motif_atom_positions":
                    ref = ref * raw["unindexed_motif_atom_mask"][:k, :, None]
                _cmp(rows, key, ours, ref, exact=exact)
                extra = raw[key][k:]
                if extra.size and np.any(extra != 0):
                    rows.append((key + " (padding)", "exact", "ORACLE HAS MORE ROWS"))
            # preprocessed (centred, rotated) tensors
            _cmp(
                rows,
                "pre.atom_mask(super-all-atom)",
                p.atom_mask,
                pre["protein.atom_mask"][:n],
                exact=True,
            )
            _cmp(
                rows,
                "pre.positions",
                p.positions * p.atom_mask[..., None],
                pre["protein.atom_positions"][:n]
                * pre["protein.atom_mask"][:n, :, None],
                exact=False,
            )
            for key, ours in (
                ("crop_cond_atom_positions", p.crop_positions),
                ("crop_cond_aatype", p.crop_aatype),
            ):
                if key in pre.files:
                    _cmp(
                        rows,
                        "pre." + key,
                        ours,
                        pre[key][:n],
                        exact=key.endswith("aatype"),
                    )
            if "unindexed_motif_atom_positions" in pre.files:
                ref = (
                    pre["unindexed_motif_atom_positions"][:k]
                    * pre["unindexed_motif_atom_mask"][:k, :, None]
                )
                _cmp(rows, "pre.unindexed_positions", p.u_positions, ref, exact=False)
            _cmp(
                rows,
                "length (rows)",
                np.array(n),
                np.array(
                    int(
                        raw["protein.aatype"].shape[0]
                        - (
                            raw["protein.sequence_mask"][:].size
                            - raw["protein.sequence_mask"].sum()
                        )
                    )
                ),
                exact=True,
            )
            bad = [
                x
                for x in rows
                if (
                    x[1] == "SHAPE"
                    or x[1] == "MISSING"
                    or (x[1] == "exact" and x[2] != "equal")
                    or (x[1] == "rms/max" and float(x[2].split("/")[1]) > 1e-4)
                )
            ]
            ok &= not bad
            out.append((name, rows, bad))
    return out, ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("manifests", nargs="+")
    ap.add_argument("--ccd", default=None)
    a = ap.parse_args()
    ccd = Path(a.ccd) if a.ccd else None
    allok = True
    for m in a.manifests:
        manifest = Path(m)
        d = Path(a.root) / f"{manifest.parent.name}_{manifest.stem}"
        print(f"== {d.name}", flush=True)
        try:
            res, ok = compare(d, manifest, ccd)
        except Exception as e:
            import traceback

            traceback.print_exc()
            print("   ERROR", type(e).__name__, e, flush=True)
            allok = False
            continue
        allok &= ok
        for name, rows, bad in res:
            print(
                f"  {name}: {'ALL MATCH' if not bad else str(len(bad)) + ' MISMATCH'}"
            )
            for label, kind, val in bad or rows:
                print(f"      {label:34s} {kind:8s} {val}")
    print("RESULT", "ALL MATCH" if allok else "MISMATCHES", flush=True)


if __name__ == "__main__":
    main()
