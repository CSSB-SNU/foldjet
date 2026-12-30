# MPNN over many backbones: measurement harness

`make_set.py` builds the real backbone sets; `bench.sh` times the batched command against
the one-structure call and the original runner; `equal.py` compares batched outputs with the
single-structure path at the seed the batched run gave each backbone. Run on the RTX 5090
(`~/mwe/gpu.sh`) and the A5000 only.

## Branch status

Final branch: `mpnn4-seed` (worktree `~/fj-mpnn4-seed`, based on `seed-unify`, uses `foldjet.runtime.utils.seed`).
The older `mpnn4` branch (worktree `~/fj-mpnn4`, from `mpnn3-fj`) is superseded; nothing in it is missing here.
`repro2.sh` checks that a backbone's outputs are byte-identical whatever else is in the run (1/2/8/64 backbones).
