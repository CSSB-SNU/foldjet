# Frozen references

`forward_fixtures.pt` holds reference OUTPUTS (bf16 tensors, no weights) of
three released-layout compositions -- the diffusion token transformer, the MSA
block and the template embedding -- produced once, on 2026-12-07, by the
pre-unification AF-family port. That port's source is not kept here.
`tests/models/test_forward_equivalence.py` rebuilds the same parameters and
inputs from fixed CPU seeds and compares the production modules against these
values, so the operation order is pinned without carrying the port's code.

`attention_oracles.json` freezes the pre-MiniWorld-format Protenix/OpenDDE
`_attention` functions and `layout_oracles.json` the Protenix layout helpers
(both Apache-2.0, provenance in the corresponding model trees). The tests load
these bodies into isolated namespaces; they do not read a mutable "old"
checkout.
