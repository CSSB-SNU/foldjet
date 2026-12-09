# Design models

Connected today: **ProteinMPNN and LigandMPNN sequence scoring**. Not connected: sequence generation (autoregressive sampling),
training through the FoldJet command line, RFD4-Proteina, BoltzGen, PXDesign, BindCraft.

## Engine

The MPNN modules are not in the pinned `foldjet-engine==1.0.1`. Until a release carries them, install the engine's `design`
branch over it, without touching the lock:

```bash
source tools/activate_env.sh
pip install --no-deps "foldjet-engine @ git+https://github.com/CSSB-SNU/foldjet-engine.git@design"
```

That install command has not been tried (the checks below used the engine sources on `PYTHONPATH`), and the other predictors
were not re-validated against that engine build.

## Score

```bash
foldjet design score complex.pdb --checkpoint ligandmpnn_v_32_010_25.pt --orders 4 --out logp.npz
foldjet design score backbone.cif --checkpoint v_48_020.pt --chain A --sequence MKT... --sequence MRS...
```

Weights are the released files (dauparas/ProteinMPNN, dauparas/LigandMPNN), given by path; `foldjet weights` does not fetch them.
The checkpoint's contents decide which model it is.

The result is the original's score: mean negative log-likelihood of the sequence under teacher forcing, with a random decoding
order in which the chains that are not scored come first. The random orders are drawn from `--seed` and are not the original's
random stream, so a single order differs from an original run the way two seeds do.

`--backend triton` (default) is the optimised path, tuned for the RTX 5090 and A5000; it raises on a shape or card it does not
cover instead of falling back. `--backend pytorch` runs everywhere.

Inputs follow the original LigandMPNN parser: zero-occupancy atoms are dropped, residues missing N, CA, C or O are masked,
everything that is neither protein nor water is ligand context (hydrogens excluded). Not supported: tied positions, membrane
labels, side-chain context, biases.

## Checked

RTX 5090, released weights (`v_48_020`, `ligandmpnn_v_32_010_25`), LigandMPNN's own inputs 1BC8 (93 residues, DNA), 4GYT (354)
and 2GFB (3464), one shared decoding order: the parsed inputs equal the original's, and the per-residue log-probability error
against the original in fp32 is, in rms, 0.91 to 1.06 times that of the original under bf16 autocast (`--backend triton`).
Speed was not measured through this command; some of its shapes have no entry in the engine's 5090 launch tables and run on
default kernel configurations.
