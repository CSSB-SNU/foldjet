"""Real AF3 tokens / atoms of FoldBench targets (-> foldbench_af3_sizes.tsv): the runner's own featurisation path (fb_data.FeatureDataset ->
dense_atoms._prefetch_job; model af3, trunk_seed 42, bucketing on), counted as models.bucketing.bucket_af3 counts them (tokens = token mask,
atoms = named atoms of the token layout). Appends `target<TAB>tokens<TAB>atoms` (or `target<TAB>ERROR<TAB>message`) to OUT; targets already
in OUT are skipped (resumable). CPU only: the 1,522 targets take ~5 min with 30 processes.

    benchmarks/foldbench/run_py.sh fb_sizes.py TARGETS_FILE SPEC_DIR OUT [processes]
    # then: header `target<TAB>af3_tokens<TAB>atoms` + OUT rows -> foldbench_af3_sizes.tsv"""

import sys
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent


def count(target: str, specs: str) -> str:
    try:
        import numpy as np
        from alphafold3.model import feat_batch

        sys.path.insert(0, str(HERE))
        from fb_data import FeatureDataset  # noqa: PLC0415

        item = FeatureDataset([target], [42], specs, "af3", 16, True)[0]
        if item["error"]:
            return f"{target}\tERROR\t{item['error']}"
        batch = feat_batch.Batch.from_data_dict(item["result"][0][0])
        tokens = int(np.asarray(batch.token_features.mask).sum())
        atoms = int(np.count_nonzero(batch.convert_model_output.token_atoms_layout.atom_name))
        return f"{target}\t{tokens}\t{atoms}"
    except Exception as exc:  # noqa: BLE001
        return f"{target}\tERROR\t{type(exc).__name__}: {str(exc)[:200]}"


def _count(args: tuple[str, str]) -> str:
    return count(*args)


if __name__ == "__main__":
    targets_file, specs, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    procs = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    done = {line.split("\t")[0] for line in out.read_text().splitlines()} if out.exists() else set()
    todo = [t for t in Path(targets_file).read_text().split() if t and t not in done]
    print(f"todo {len(todo)} of {len(todo) + len(done)}, {procs} processes", flush=True)
    with get_context("spawn").Pool(procs, maxtasksperchild=20) as pool, out.open("a") as fh:
        for line in pool.imap_unordered(_count, [(t, specs) for t in todo]):
            fh.write(line + "\n")
            fh.flush()
    print("done", flush=True)
