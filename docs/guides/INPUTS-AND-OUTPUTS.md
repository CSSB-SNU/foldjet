# Inputs and outputs

What a fold needs, how to write the input, and what a run leaves behind. Every model takes the same input; this page is enough
for ordinary folds. The full format (MSA / template LMDBs, species pairing, every option) is the advanced reference
[MINIWORLD-FORMAT.md](MINIWORLD-FORMAT.md).

## Before the first fold

| what | command | where it goes |
|---|---|---|
| weights of a model | `foldjet weights download <model>` then `foldjet weights convert <model>` ([WEIGHTS.md](WEIGHTS.md)) | `$FOLDJET_HOME/checkpoints/` |
| the chemical component database (every model, once) | `foldjet ccd download` (fetches the pinned wwPDB CCD + RDKit files, ~630 MB, and builds it; a few minutes on a CPU) | `$FOLDJET_HOME/ccd/preprocessed_CCD.lmdb` |

`FOLDJET_HOME` defaults to `~/.cache/foldjet`; `FOLDJET_CHECKPOINT_DIR` and `FOLDJET_CCD_DB` move the two parts separately.

## The input: a YAML spec and one FASTA file per chain

```yaml
name: 3ptb                 # output file stem
chain_letters:             # chain order (numeric keys) -> FASTA letter; a repeated letter is a homomer copy
  0: A
  1: B
  2: C
fasta:                     # letter -> FASTA file, paths relative to this YAML
  A: A.fasta
  B: B.fasta
  C: C.fasta
a3m:                       # optional: letter -> A3M alignment (protein / RNA chains)
  A: A.a3m
n_trunk_samples: 1
n_diffusion_samples: 5     # structures written
diffusion_batch_size: 5    # samples per denoiser call
save_trajectory: false
```

Each FASTA file holds one chain; the header states its type:

```text
> 3ptb_A | polypeptide(L) | Chain:A
IVGGYTCGANTVPYQVSLNSGYHFCGGSLINSQWVVSAAHCYKSG...
```

| type in the header | sequence |
|---|---|
| `polypeptide(L)` | one-letter amino acids; a modified residue inline as its CCD code in parentheses, e.g. `LPKGL(SEP)ASL` |
| `polyribonucleotide` | `A C G U` |
| `polydeoxyribonucleotide` | `A C G T` |
| `non-polymer` | one ligand or ion as its CCD code: `(BEN)`, `(CA)`, `(ZN)` |
| `branched` | a glycan: CCD codes and their bonds (see [MINIWORLD-FORMAT.md](MINIWORLD-FORMAT.md)) |

Worked inputs, each loadable with `foldjet.load_inputs`:

| example | what it shows |
|---|---|
| [1ubq.yaml](../examples/inference/1ubq.yaml) | one protein, no MSA |
| [5i28-msa/](../examples/inference/5i28-msa/5i28-msa.yaml) | one protein with an A3M alignment |
| [3ptb/](../examples/inference/3ptb/3ptb.yaml) | protein + calcium ion + ligand (benzamidine) |
| [1a1k/](../examples/inference/1a1k/1a1k.yaml) | two DNA strands + protein + three zinc ions |
| [3ptb/3ptb-smiles.json](../examples/inference/3ptb/3ptb-smiles.json) | a ligand given as SMILES (AF3 JSON input; see below) |

### A ligand without a CCD code (SMILES)

The YAML / FASTA input names ligands by CCD code. For a molecule that has none, use AlphaFold 3's JSON input format, whose
`ligand` entries take `smiles` (or `ccdCodes`), through the Python API:

```python
import foldjet as ff
with ff.load_model("boltz2", device="cuda:0") as model:
    result = model(ff.load_inputs("docs/examples/inference/3ptb/3ptb-smiles.json"), samples=5)
    result.save("results/3ptb-smiles")
```

```json
{"name": "3ptb-smiles", "dialect": "alphafold3", "version": 2, "modelSeeds": [0],
 "sequences": [{"protein": {"id": "A", "sequence": "IVGGYTCG..."}},
               {"ligand":  {"id": "B", "smiles": "NC(=N)c1ccccc1"}}]}
```

## MSAs and templates

FoldJet does not search sequence databases. Bring an alignment from any tool that writes **A3M** (e.g. an MMseqs2 or jackhmmer /
HHblits pipeline); the first record must be the chain's query sequence exactly. Map it with `a3m: {A: file.a3m}`. Every model keeps
up to 16,384 rows and embeds a fresh random 1,024 per trunk pass (the AF3 rule). Without `a3m` a chain runs single-sequence,
which usually costs accuracy for the models trained with MSAs.

Large collections can be kept in MiniWorld MSA / template LMDBs instead of files (`msa_db` / `msa`, `template_db` / `template`);
templates come only from a template LMDB in that format, and FoldJet ships no tool that builds one: outside the MiniWorld data
pipeline a fold runs without templates. Format, key rules and which models read which inputs: [MINIWORLD-FORMAT.md](MINIWORLD-FORMAT.md).

## Running

```bash
foldjet fold boltz2 --spec docs/examples/inference/3ptb/3ptb.yaml --out boltz2-3ptb      # CLI
foldjet fold boltz2 --spec my/input.yaml --config my-config.yaml --out ...                # recycles, steps, precision ...
```

```python
import foldjet as ff
with ff.load_model("boltz2", device="cuda:0") as model:
    result = model(ff.load_inputs("docs/examples/inference/3ptb/3ptb.yaml"))
    result.save("results/3ptb")
```

Config keys (`mode`, `precision`, recycles, steps, `engine.*`): [CONFIG.md](CONFIG.md); the Python API: [PYTHON-API.md](PYTHON-API.md).

## Outputs

`--out NAME` writes to `$FOLDJET_RUNS/NAME` (default `$FOLDJET_HOME/runs/NAME`; no `--out`: `<runs>/<model>/<timestamp-id>/`).
`result.save(dir)` writes the prediction files to `dir`. Files are named `<name>-seed<trunk seed>`; with `name: 3ptb`, seed 0 and five
samples:

| file | contents |
|---|---|
| `3ptb-seed0-0.cif` .. `3ptb-seed0-4.cif` | one mmCIF per sample; the B-factor column is pLDDT on 0..100 |
| `3ptb-seed0.json` | the run report: confidence units, the CIF paths, `af3_ranking` (AF3's sample ranking: pTM / ipTM + 0.5 fraction disordered - 100 has_clash; `best_sample`, `best_cif`) where the model has a pTM head, seeds, recycles, steps, token / atom / MSA buckets, the checkpoint and its resolved spec, the CCD hashes, precision, compile and CUDA-graph settings as actually run |
| `3ptb-seed0.prediction.pt` | the raw outputs as a dict of tensors (`torch.load`; no FoldJet class needed): `coords` `[samples, atoms, 3]`, `plddt` `[samples, tokens]` 0..1, `pae` / `pde` `[samples, tokens, tokens]` in angstrom, `ptm` / `iptm` `[samples]`, `distogram_logits`; a head the model lacks is `None` |
| `3ptb-seed0.npz` (and `.pt`) | model-specific extra arrays, where the model emits them |
| `chain-map.json` | chain index -> output chain ID -> FASTA letter (output chain IDs are unique even for homomers) |
| `input.spec.json`, `input.resources.json`, `input.adapter.json`, `model.config.json` | the resolved input, its files and hashes, the per-model input as fed to the network, the config used (CLI runs) |
| `prepared-msa/`, `msa-species-aliases.json` | the MSA as cropped / paired for the run (CLI runs) |

To pick one structure, use `af3_ranking.best_cif` in the report where present, else the sample with the highest mean pLDDT.
