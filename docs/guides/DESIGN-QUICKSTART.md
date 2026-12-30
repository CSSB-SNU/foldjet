# Protein Design Quickstart

`foldjet design` runs protein-design models on the same GPU kernels as structure prediction (`foldjet fold`).
Every command is organized by **capability**, then **model name**:

```
foldjet design models                         # list all design models (--json / --plain / --capability)
foldjet design sequence sample [MODEL] ...    # fixed-backbone sequence design (ProteinMPNN, LigandMPNN, ESM-IF1)
foldjet design sequence score  [MODEL] ...    # fixed-backbone sequence scoring
foldjet design generate MODEL ...             # backbone / binder diffusion (RFD4, PXDesign, BoltzGen, AP-Novo, ESM3, Genie 3)
foldjet design hallucinate MODEL ...          # gradient-based binder design (BindCraft, BindCraft2, BoltzDesign1, ef2inv, Mosaic, ColabDesign)
foldjet design train ...                      # train a design model
```

---

## 1. Check your GPU and available models

```bash
foldjet gpu
foldjet design models
```

`foldjet design models` prints each model's capability, whether it runs natively inside FoldJet (`native`) or wraps an upstream package (`upstream`), whether an in-process MPNN stage is wired (`stage` / `handoff`), and a one-line summary. Add `--json` for machine-readable output or `--capability sequence` to filter.

---

## 2. Three common workflows

### A. Fixed-backbone sequence design (ProteinMPNN / LigandMPNN)

No extra upstream packages are required. Download a released checkpoint from [ProteinMPNN](https://github.com/dauparas/ProteinMPNN/tree/main/vanilla_model_weights) (`v_48_020.pt`) or [LigandMPNN](https://github.com/dauparas/LigandMPNN) (`ligandmpnn_v_32_010_25.pt`) — FoldJet inspects the checkpoint automatically to tell ProteinMPNN and LigandMPNN apart:

```bash
# Sample 8 sequences for a backbone
foldjet design sequence sample backbone.pdb \
  --checkpoint /path/to/v_48_020.pt \
  --num 8 --temperature 0.1 --seed 0 --out designed.fa

# Score sequences against a backbone
foldjet design sequence score complex.pdb \
  --checkpoint /path/to/ligandmpnn_v_32_010_25.pt \
  --orders 4 --out logp.npz
```

### B. Backbone / binder generation (diffusion & flow matching)

Download RFD4-Proteina weights from [RosettaCommons/RFD4-Proteina](https://github.com/RosettaCommons/RFD4-Proteina) into a local directory, write a minimal `in.yaml`:

```yaml
designs:
  binder_0:
    input: target.cif
    contig: "80-100/0 A1-120"
```

Then run:

```bash
# Native RFD4-Proteina backbone generation
foldjet design generate rfd4 \
  --spec in.yaml \
  --weights /path/to/rfd4_weights_dir/ \
  --num 8 --seed 0 --out rfd4_out/

# Upstream-connected binder diffusion (PXDesign / BoltzGen)
foldjet design generate pxdesign --help
foldjet design generate boltzgen --help
```

### C. Binder hallucination (gradient through a predictor)

Download AlphaFold2-multimer parameters (`params_model_1_multimer_v3.npz`) from [google-deepmind/alphafold](https://github.com/google-deepmind/alphafold#model-parameters) (or your BindCraft installation):

```bash
# Native BindCraft binder hallucination against a target PDB/CIF
foldjet design hallucinate bindcraft \
  --target target.pdb --chain A --binder-length 80 \
  --weights /path/to/params_model_1_multimer_v3.npz \
  --num-designs 4 --seed 0 --out bindcraft_out/

# Native ESMFold2 inverse folding / hallucination
foldjet design hallucinate ef2inv --help
```

---

## 3. Weights and licences

Unlike the automatic structure-prediction models in `foldjet weights`, FoldJet does not host or redistribute design checkpoints: pass your own copy via `--checkpoint` / `--weights`. Models whose upstream weights carry separate terms of use print those terms on startup and require `--accept-terms` on the command line.

See [LICENSES.md](LICENSES.md) and [THIRD_PARTY_NOTICES.md](../../licenses/THIRD_PARTY_NOTICES.md) for per-model terms.

---

## 4. Python API

`import foldjet.models.design` is lightweight (does not import `torch` until a model function is called):

```python
import foldjet.models.design as fd

# Inspect registered models without loading torch
for row in fd.describe_models("sequence"):
    print(row["model"], "-", row["summary"])

# Sample or score sequences directly from Python
designs = fd.sample_sequence(
    "backbone.pdb",
    checkpoint="/path/to/v_48_020.pt",
    num=4,
    temperature=0.1,
    seed=0,
)
for d in designs:
    print(f"nll={d.negative_log_likelihood:.3f} recovery={d.recovery:.2%} {d.sequence[:30]}...")

# Or invoke any `foldjet design ...` command programmatically
fd.run_design("models", "--json")
```

---

## 5. Deeper references

- Full architecture, per-model flags, and upstream connectors: [DESIGN.md](DESIGN.md)
- Reproducibility and `--seed` / `--deterministic` contract: [DESIGN_SEED.md](DESIGN_SEED.md)
- Benchmarks and GPU utilisation tables: [design_benchmark_results.md](../design_benchmark_results.md)
