"""Agreement of foldjet.runtime.eval.ranking with a reference ranking table on saved FoldBench predictions.

The reference CSV holds AlphaFold3's own confidence terms (fraction_disordered / has_clash, computed once in the af3_jax kit's stock
environment): columns target,seed,sample,ptm_iptm,fraction_disordered,has_clash,ranking_score_af3,error. Every sample CIF
PRED_DIR/<target>/<target>_seed<S>_sample<K>_pred.cif is first given back FoldJet's own chain ids (fb_io.to_foldjet_ids: the files of
the 2026-11 runs were renamed by a writer that left some per-entity tables, e.g. pdbx_poly_seq_scheme, naming other chains), i.e. the
CIF FoldJet wrote, then ranked by foldjet.runtime.eval.ranking and compared: fraction_disordered (|d| <= 1e-9 counts as equal), has_clash,
and the top-1 (seed, sample) per target. Writes one row per sample to OUT_CSV.

    python verify_ranking.py REF_CSV PRED_DIR OUT_CSV [WORKERS] [MAX_TARGETS] [OFFSET]
"""

from __future__ import annotations

import csv
import multiprocessing as mp
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _one(job: tuple[str, str, str, str]) -> tuple:
    import fb_io

    from foldjet.runtime.eval import ranking

    try:
        atoms = ranking.read_sample(fb_io.to_foldjet_ids(Path(job[3]).read_text())[0])
        return (
            job,
            ranking.fraction_disordered(atoms),
            int(ranking.has_clash(atoms)),
            "",
        )
    except Exception as exc:
        return job, float("nan"), -1, f"{type(exc).__name__}: {exc}"[:150]


def _best(items: list[tuple[float, tuple]]) -> tuple:
    top = max(s for s, _ in items)
    return next(k for s, k in items if s == top)  # first on a tie, file order


def main() -> None:
    ref_csv, pred, out_csv = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    limit = int(sys.argv[5]) if len(sys.argv) > 5 else None
    offset = int(sys.argv[6]) if len(sys.argv) > 6 else 0
    with ref_csv.open() as fh:
        rows = [
            r
            for r in csv.DictReader(fh)
            if not r["error"] and r["fraction_disordered"] not in ("", "nan")
        ]
    targets = list(dict.fromkeys(r["target"] for r in rows))[offset:][:limit]
    keep = set(targets)
    rows = [r for r in rows if r["target"] in keep]
    jobs = [
        (
            r["target"],
            r["seed"],
            r["sample"],
            str(
                pred
                / r["target"]
                / f"{r['target']}_seed{r['seed']}_sample{r['sample']}_pred.cif"
            ),
        )
        for r in rows
    ]
    t0 = time.time()
    with mp.Pool(workers) as pool:
        results = {
            res[0][:3]: res[1:] for res in pool.imap_unordered(_one, jobs, chunksize=4)
        }
    print(
        f"{len(jobs)} samples of {len(targets)} targets in {time.time() - t0:.0f}s",
        flush=True,
    )
    d_fd, eq_fd, eq_clash, err = [], 0, 0, 0
    per_target_ref, per_target_new = defaultdict(list), defaultdict(list)
    with out_csv.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "target",
                "seed",
                "sample",
                "ref_fd",
                "fd",
                "ref_clash",
                "clash",
                "ref_score",
                "score",
                "err",
            ]
        )
        for r in rows:
            key = (r["target"], r["seed"], r["sample"])
            fd, clash, e = results[key]
            ref_fd, ref_clash = (
                float(r["fraction_disordered"]),
                int(float(r["has_clash"])),
            )
            ref_score = float(r["ranking_score_af3"])
            score = float(r["ptm_iptm"]) + 0.5 * fd - 100 * clash
            w.writerow([*key, ref_fd, fd, ref_clash, clash, ref_score, score, e])
            if e:
                err += 1
                continue
            d_fd.append(abs(fd - ref_fd))
            eq_fd += abs(fd - ref_fd) <= 1e-9
            eq_clash += clash == ref_clash
            per_target_ref[r["target"]].append((ref_score, key))
            per_target_new[r["target"]].append((score, key))
    n = len(rows) - err
    d = np.array(d_fd) if d_fd else np.zeros(1)
    top1 = sum(
        _best(per_target_ref[t]) == _best(per_target_new[t]) for t in per_target_ref
    )
    print(
        f"errors {err}; fraction_disordered equal (|d|<=1e-9): {eq_fd}/{n}; mean |d| {d.mean():.4g}, "
        f"p99 {np.quantile(d, 0.99):.4g}, max {d.max():.4g}"
    )
    print(f"has_clash equal: {eq_clash}/{n}")
    print(f"top-1 sample equal: {top1}/{len(per_target_ref)} targets")


if __name__ == "__main__":
    main()
