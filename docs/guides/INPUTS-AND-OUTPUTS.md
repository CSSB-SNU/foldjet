# Inputs and outputs

What a fold needs, how to write the input, and what a run leaves behind. Every model takes the same input; this page is enough
for ordinary folds. The full format (MSA / template LMDBs, species pairing, every option) is the advanced reference
[MINIWORLD-FORMAT.md](MINIWORLD-FORMAT.md).

## Before the first fold

Nothing: `foldjet fold MODEL INPUT` (and `foldjet fold-batch`, `foldjet.load_model`) fetch what is missing on first use, once:

| what | when it happens | where it goes |
|---|---|---|
| weights of a model | automatic models download on the first fold of that model (hosted, converted, no `foldjet weights convert`); `af3`, `openfold3`, `opendde`, `protenix2` need a one-time `foldjet weights register <model> <file>` ([WEIGHTS.md](WEIGHTS.md)) | `$FOLDJET_HOME/checkpoints/` |
| the chemical component database (every model) | the first fold downloads the prebuilt database (~90 MB; without one it fetches the pinned wwPDB `components.cif`, ~490 MB, and builds it in a minute or two on a CPU) | `$FOLDJET_HOME/ccd/preprocessed_CCD.lmdb` |

`foldjet weights download <model>` and `foldjet ccd download` do the same ahead of time (for an offline node, or to separate the download from
the fold); `--no-download` turns the automatic download off. `FOLDJET_HOME` defaults to `~/.cache/foldjet`; `FOLDJET_CHECKPOINT_DIR` and
`FOLDJET_CCD_DB` move the two parts separately.

## The simple input: FASTA

Most folds need nothing but a FASTA file (also accepted by `foldjet fold-batch` and `foldjet.load_inputs`), or a bare sequence
(`SEQ1:SEQ2`). `foldjet fold MODEL INPUT` takes a sequence, a FASTA file, an AlphaFold 3 JSON file (the AF3 server / AF3 input format)
or a FoldJet YAML file (below). FASTA headers are `>ID|TYPE` or `>ID|TYPE|MSA`:

```
>A|protein
IVGGYTCGANTVPYQVSLNSGYHFCGGSLINSQWVVSAAHCYKSGIQVRLGEDNINVVEGNEQFISASKSIVHPSYNSNTLNNDIMLIKLKSAASLNSRVASISLPTSCASAGTQCLISGWG
>B|ccd
CA
>C|smiles
NC(=N)c1ccccc1
```

FASTA rules:

- `TYPE` is `protein`, `dna`, `rna`, `ccd` (one or more CCD codes, e.g. `ATP` or `NAG NAG`) or `smiles`. Any other word
  (`>A|prot`) is an error that lists the valid types.
- `MSA` is an `.a3m` file next to the FASTA (protein and RNA chains), or `--msa-server` fetches one.
- **Modified residues**: write the residue inline as its CCD code in parentheses, in a protein, DNA or RNA sequence:
  `...DYNIQKE(SEP)TLHLV...` (phosphoserine), `AT(5CM)GC`. FoldJet turns each into an AF3 `modifications` entry (`ptmType` /
  `modificationType`) and, with `--msa-server`, searches the sequence with the parent residue (`SEP` as `S`; unknown codes as `X`).
- **RCSB headers** work as they come: `>1HSG_1|Chains A, B|HIV-1 PROTEASE|...` gives one copy per listed chain (here A and B),
  `Chains A[auth H], B[auth L]` names them H and L (the author ids). Other headers are labels: the type is read from the
  header or the sequence and chain ids are given in order (A, B, ...). This includes `>ATP_lig|ccd`: its first field is not a chain
  id (letters only), so it is a label, the record gets the next free letter and a warning says so. Write `>A|protein` or `>A|ccd` to be explicit.
- A protein sequence with an `X` (unknown residue) triggers a warning: for a modified residue use `(CCD)` instead.
- A glycan written as `>B|ccd` with `NAG NAG` is **one ligand of two unconnected components** (non-covalent); a FASTA header cannot
  state covalent bonds, so no covalent glycan or glycosylation site comes from a FASTA. Covalent bonds are `bondedAtomPairs` in an AF3
  JSON input, or `bonded_atom_pairs` in the YAML spec.
- Templates: FoldJet reads templates only from a template LMDB in the MiniWorld format (YAML `template_db`); there is no option to
  pass a template structure file, so with FASTA, JSON or sequence input a fold runs without templates.
- Contact / pocket constraints are not available for most models: the released models define no such input, and the options raise
  (distance constraints for `opendde-v2`: [below](#distance-constraints-opendde-v2-only)).

Example inputs: [docs/examples/inference/](../examples/inference/). They are in the repository, not in the pip package. Get them with
`git clone --depth 1 https://github.com/CSSB-SNU/foldjet.git && cd foldjet`; the commands below that name `docs/examples/...` run from
that directory. One file alone:
`curl -O https://raw.githubusercontent.com/CSSB-SNU/foldjet/main/docs/examples/inference/3ptb/3ptb-smiles.json`.

Modified residues, with a FASTA: `...QKE(SEP)TLH...` for a protein, `AT(5CM)GC` for DNA or RNA; each becomes an AF3 `modifications` entry
(`ptmType` / `modificationType`). In AF3 JSON write them yourself (`"modifications": [{"ptmType": "SEP", "ptmPosition": 65}]`); in a YAML
spec's chain FASTA the same `(CCD)` notation works (below).

## The YAML spec: one FASTA file per chain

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
save_trajectory: false      # the default; true (per-step trajectories) is refused by the released models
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

In a FASTA (or on the command line) write the molecule as a `smiles` record:

```
>A|protein
IVGGYTCGANTVPYQVSLNSGYHFCGGSLINSQWVVSAAHCYKSG...
>B|smiles
NC(=N)c1ccccc1
```

An AlphaFold 3 JSON input says the same with a `ligand` entry that takes `smiles` (or `ccdCodes`), for the CLI and the Python API:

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

A YAML spec names ligands by CCD code only (`non-polymer` FASTA, `(BEN)`); for a SMILES ligand use the FASTA or JSON form.

## MSAs and templates

FoldJet itself does not search sequence databases. Three ways to give a chain an alignment:

- **`--msa-server`** (`foldjet fold` and `foldjet fold-batch`; FASTA, JSON or a bare sequence, not YAML specs): the protein chains without
  an MSA are searched on the public ColabFold MMseqs2 server (UniRef30 + environmental databases; paired rows for a complex), which
  **sends your sequences to api.colabfold.com** (or `$FOLDJET_MSA_SERVER`). It prints the search progress with elapsed seconds, waits at
  most 600 s per search (`$FOLDJET_MSA_TIMEOUT`), and on a rate limit (HTTP 429) or outage stops with a message: it never retries by
  itself. The A3M files are kept in `<out>/msa/` and reused for the same sequence. Please cite ColabFold and MMseqs2.
- **An A3M file** from any tool (an MMseqs2 or jackhmmer / HHblits pipeline), the first record being the chain's query sequence exactly:
  `>A|protein|file.a3m` in a FASTA, or `a3m: {A: file.a3m}` in a YAML spec.
- Nothing: the chain runs single-sequence, which usually costs accuracy for the models trained with MSAs (FoldJet warns).

Every model keeps up to 16,384 rows and embeds a fresh random 1,024 per trunk pass (the AF3 rule).

Large collections can be kept in MiniWorld MSA / template LMDBs instead of files (`msa_db` / `msa`, `template_db` / `template`);
templates come only from a template LMDB in that format, and FoldJet ships no tool that builds one: there is no option to pass a template
structure file, and outside the MiniWorld data pipeline a fold runs without templates. Format, key rules and which models read which
inputs: [MINIWORLD-FORMAT.md](MINIWORLD-FORMAT.md).

## Distance constraints (`opendde-v2` only)

`opendde-v2` was trained with a distance-constraint embedder; every other model refuses the key. A `distance_constraint` block in
the YAML spec gives it two kinds of entries. Chains are named by their **index** in `chain_letters` (0-based); `positions` are
1-based residue numbers inside the chain, and no `positions` selects the whole chain.

```yaml
distance_constraint:
  pair:                          # every left token within [min_distance, max_distance] A of every right token
    - left:  [{chain: 0, positions: [10, 11]}]
      right: [{chain: 1}]
      min_distance: 0.0          # optional
      max_distance: 8.0
  site:                          # every site token within max_distance A of its nearest source token (a pocket / epitope hint)
    - source: [{chain: 1}]
      site:   [{chain: 0, positions: [69]}]
      max_distance: 8.0
```

`max_distance` is in (0, 32] A and `min_distance` in [0, 32] A (the embedder reads distances divided by 32 A); overlapping entries
on one pair intersect, a pair of a token with itself is refused, and a site token and its source must be different tokens. The
constraint conditions the trunk: the output follows it only as far as the model learned to, so check the distance in the result.
The format is FoldJet's own (it is not OpenDDE's JSON); the five embedder channels are described in
[MODEL-INTEGRATION.md](MODEL-INTEGRATION.md#opendde-v2).

## Running

```bash
foldjet fold boltz2 docs/examples/inference/3ptb/3ptb.yaml --out boltz2-3ptb           # CLI, from a checkout of the repository
foldjet fold boltz2 docs/examples/inference/3ptb/3ptb.yaml --config docs/examples/inference/graph-bf16.yaml --out boltz2-3ptb-graph   # recycles, steps, precision ...
```

```python
import foldjet as ff
with ff.load_model("boltz2", device="cuda:0") as model:
    result = model(ff.load_inputs("docs/examples/inference/3ptb/3ptb.yaml"))
    result.save("results/3ptb")
```

Config keys (`mode`, `precision`, recycles, steps, `engine.*`): [CONFIG.md](CONFIG.md); the Python API: [PYTHON-API.md](PYTHON-API.md).

### GPU memory

Memory grows with the square of the token count (one token per residue / nucleotide, one per ligand or ion atom). The largest input
that completed one fold, and the peak at 2,048 tokens, measured with a real MSA, 4 templates, 5 diffusion samples, bf16, compile +
CUDA graphs, 1 GPU (paper experiment F9, `benchmarks/paper/F9_inference_limit/`; engine 3.0.10, A100 3.0.6 -- the releases before
the rename to foldjet-engine 1.0.0):

| model | H100 80 GB: largest | H100: peak at 2,048 tokens | A100 80 GB: largest | RTX 5090 32 GB: largest |
|---|---:|---:|---:|---:|
| `af3`, `openfold3` | 5,120 | 20 GiB | 4,736 | 3,200 |
| `protenix1` | 4,608 | 19 GiB | 4,352 | 2,944 |
| `boltz2` | 4,352 | 24 GiB | 4,352 | 2,304 |
| `rosettafold3` | 4,224 | 19 GiB | 3,968 | 2,432 |
| `protenix2` | 3,840 | 36 GiB | 3,968 | 2,432 |
| `esmfold2`, `esmfold2-fast` | 3,200 | 38 GiB | 3,200 | not measured |
| `chai1` | 2,816 | 45 GiB | 2,688 | 1,408 |
| `opendde` | 2,432 | 52 GiB | 2,176 | 896 |
| `opendde-v2` | 2,432 | 62 GiB | not measured | not measured |
| `mol1` | 2,560 | 48 GiB | not measured | not measured |
| `intellifold2` | 2,304 | 58 GiB | 2,176 | 1,152 |

`opendde-v2` and `mol1` (added 2026-12-17) were measured differently: n identical 5I28 chains with the real MSA and 4 templates, 5 samples, engine `newshapes` kernels (foldjet-engine 1.0.5; the 1.0.4 wheel fits fewer tokens, [record](../records/opendde-v2-mol1-official-20261217.md)); their peak is the allocated (not reserved) bytes at 2,048 tokens.

Up to 896 tokens every measured model fitted on the 32 GB card. Out of memory: fewer samples per call (`--samples`), a shallower MSA
(`--msa-depth`), confidence samples one at a time (`execution.confidence_sample_chunk: 1`, [CONFIG.md](CONFIG.md)), or a larger
GPU.

## Outputs

`--out DIR` writes to `DIR` (any path). Without `--out`: `./foldjet_out/<input name>/` (`$FOLDJET_RUNS/<input name>/` when set), with
`_2`, `_3`, ... added when that directory is already in use. `--msa-server` also keeps the fetched alignments in `msa/`.
`result.save(dir)` writes the prediction files to `dir`. Files are named `<name>-seed<trunk seed>`; with `name: 3ptb`, seed 0 and five
samples:

| file | contents |
|---|---|
| `best.cif` | the top-ranked sample (a copy of `3ptb-seed0-<best>.cif`), named by the `Best:` line the CLI prints; written where the model has a pTM head (it is `af3_ranking.best_cif`) |
| `3ptb-seed0-0.cif` .. `3ptb-seed0-4.cif` | one mmCIF per sample; the B-factor column is pLDDT on 0..100 |
| `3ptb-seed0.json` | the run report: confidence units, the CIF paths, `af3_ranking` (AF3's sample ranking: pTM / ipTM + 0.5 fraction disordered - 100 has_clash; `best_sample`, `best_cif`) where the model has a pTM head, seeds, recycles, steps, token / atom / MSA buckets, the checkpoint and its resolved spec, the CCD hashes, precision, compile and CUDA-graph settings as actually run |
| `3ptb-seed0.prediction.pt` | the raw outputs as a dict of tensors (`torch.load`; no FoldJet class needed): `coords` `[samples, atoms, 3]`, `plddt` `[samples, tokens]` 0..1, `pae` / `pde` `[samples, tokens, tokens]` in angstrom, `ptm` / `iptm` `[samples]`, `distogram_logits`; a head the model lacks is `None` |
| `3ptb-seed0.npz` (and `.pt`) | model-specific extra arrays, where the model emits them |
| `model.config.json` | the config used (CLI runs) |
| `input.adapter.json` | the input as fed to the network; for a FASTA, sequence or AF3 JSON input it is the AF3-format JSON FoldJet built from it (CLI runs) |
| `prepared-msa/` | the MSA as cropped for the run (YAML runs) |

What else a run leaves depends on the input. A **FASTA / sequence / AF3 JSON** run writes only the files above (plus `msa/` with
`--msa-server`). A **YAML** run also writes the resolved input: `chain-map.json` (chain index -> output chain ID -> FASTA letter; output
chain IDs are unique even for homomers), `input.spec.json`, `input.resources.json` (its files and hashes) and `msa-species-aliases.json`.

To pick one structure, take `best.cif` (or `af3_ranking.best_cif` in the report); where a model has no pTM head there is no ranking, so take the sample with the highest mean pLDDT.
