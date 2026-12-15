# MPNN over many backbones: measurement harness

`make_set.py` builds the real backbone sets; `bench.sh` times the batched command against
the one-structure call and the original runner; `equal.py` compares batched outputs with the
single-structure path at the seed the batched run gave each backbone. Run on the RTX 5090
(`~/mwe/gpu.sh`) and the A5000 only.
