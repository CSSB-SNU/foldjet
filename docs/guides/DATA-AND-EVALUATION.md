# Data and evaluation ownership

| Responsibility | Implementation |
| --- | --- |
| Chemical constants and per-frame reference geometry | `data/constants/` |
| The shared CCD database (MiniWorld BioMol LMDB) | `data/ccd/` |
| Dense featurization, the per-family input conventions, structural tokens, bond orders, chirality | `data/features/` |
| MiniWorld input specs, FASTA and LMDB resources (MSA, templates), validation | `data/inputs/` |
| JSON, pickle and structure serialization helpers | `data/io.py` |
| Judging FoldJet against the released implementations | `eval/references.py` |
| Confidence decoding (pLDDT, PAE, PDE) | `modules/dense/confidence.py` |
| Structure reading and comparison helpers | `eval/structure.py` |

Featurization is FoldJet's own `data/featurise/` (the AF3 input featurisation,
re-implemented and checked feature-for-feature against it), applied once for
every family; `data/features/dense_conventions.py` then applies the conventions a
family's release needs (its reference conformer frame, dropped atoms, MSA
deduplication, random reference pose, ...), all selected by `DenseSpec` fields.
There is one featurization path.

Prediction output stays under repository `$FOLDJET_HOME/runs/`, enforced by
`models/io/paths.py` for the CLI and direct output writers.
