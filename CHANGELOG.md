# Changelog

Versions follow `MAJOR.MINOR.PATCH`: PATCH for bug fixes, MINOR for new features, MAJOR for breaking changes.

## [Unreleased]

- Weights, two ways. `boltz2`, `chai1`, `esmfold2`, `esmfold2-fast`, `intellifold2`, `protenix1` and `rosettafold3` download
  automatically as before, but FoldJet now fetches its converted copy of the release from Hugging Face
  ([PSK1123/foldjet-weights](https://huggingface.co/PSK1123/foldjet-weights), checked by SHA-256): nothing is converted on your
  machine. Chai-1's ESM2 and ESM-C 6B still come from their publishers.
- `af3`, `opendde`, `openfold3`, `openfold3-preview2`, `protenix2` and `mol1` are no longer downloaded by FoldJet. Get the official file
  yourself and run `foldjet weights register <model> <file>`: the file is identified by SHA-256, converted once and left
  untouched. `foldjet fold <model>` (and `fold-batch`, `foldjet.load_model`, `foldjet.predict`) without registered weights stops
  with the official page, the terms to read and the register command; `foldjet weights register <model>` prints the same.
  FoldJet accepts no terms on your behalf. **Breaking:** `foldjet weights download af3|opendde|openfold3|openfold3-preview2`
  no longer fetches anything (an install made earlier keeps working).
- `foldjet weights download --all` installs the automatic models and lists the others instead of failing; `foldjet weights
  list` shows how each model installs and whether it is installed; `foldjet checkpoints verify` reports an unregistered model
  as "not registered", not as a failure.
- Documentation: README model table, [WEIGHTS.md](docs/guides/WEIGHTS.md) and [LICENSES.md](docs/guides/LICENSES.md) say which
  weights are hosted, under which licence, and how to register the rest.
- Second user study (usability fixes):
  - The input is checked before any weights are downloaded: the small CCD database comes first, then chain ids, CCD and
    modification codes and SMILES are checked, and only then the multi-GB weights (`fold`, `fold-batch`, `foldjet.predict`). A
    typo such as `XYZ9` fails in seconds on a fresh install.
  - The weights lock: a second process now prints `another foldjet process is installing weights in <dir>; waiting ...` with
    elapsed-time updates instead of blocking silently; a fold, or `weights download`, of a model that is already fully installed
    does not take the lock at all.
  - `>ATP_lig|ccd` (a first field that is not a chain id) is a label like other plain headers: the record gets the next free
    letter, with a warning. The remaining chain-id error says how to fix it.
  - `foldjet.load_model("af3")` without weights raises `foldjet.WeightsNotFoundError` (a `FoldJetError` and a
    `FileNotFoundError`, like `download=False`), not a click exception; the CLI prints it as one line. `PredictionResult` has a short
    `repr`.
  - `foldjet weights list` shows `partial` for a model whose language model or sidecar is missing or half downloaded. `weights
    --help` lists the models from the catalog (with `opendde-v2` and `mol1`); `weights download --dry-run` prints the size per model
    and says `already installed`; registering the wrong file names the model it belongs to. `foldjet ccd --help` is in the same style as
    the other commands.
  - `fold-batch`: a model-configuration YAML in an input directory is skipped with a warning, and an unreadable input is a one-line
    error naming the file, not a traceback. Every target directory gets `best.cif`, the best sample over all seeds.
  - The CLI prints the output path as given (`foldjet_out/query`, not an absolute path); RDKit `UFFTYPER` warnings (metal ions) are
    no longer printed.
  - Documentation: model table with download sizes and one row per model name, a glossary under the speed table, BATCH, INSTALL,
    INPUTS-AND-OUTPUTS and WEIGHTS commands that run as written, FASTA-run and YAML-run output files told apart, example files named
    as repository files, the broken af3-any-model link replaced by sokrypton/colabfold-jax.
- FASTA inputs, from a new-user study:
  - RCSB headers (`>1HSG_1|Chains A, B|HIV-1 PROTEASE|...`, also `Chain A` and `Chains A[auth H], B[auth L]`) now give one copy
    per listed chain, named by the listed ids (author ids where given). Before, they silently gave one copy. A chain list that
    cannot be read warns that one copy is folded.
  - Modified residues: write `(CCD)` inline in a protein, DNA or RNA sequence (`QKE(SEP)TLH`); it becomes the AF3
    `modifications` entry. Other non-letters now say how to write a modified residue or a ligand.
  - `>A|prot` and other unknown types are an error that lists the valid types (before, the header was taken as a label). A
    protein sequence containing `X` warns. A CCD code that does not exist is reported with its chain (`Chain B: unknown CCD
    code 'XYZ9'`) before any weights load.
- `foldjet fold-batch --msa-server` (and `predict_batch(msa_server=True)`): MSAs from the ColabFold server for FASTA / JSON inputs,
  searched one after the other, cached in `<out>/msa/`, finished targets not searched again.
- `--msa-server` prints the elapsed time of a search, stops after 600 s (`$FOLDJET_MSA_TIMEOUT`) and on a rate limit (HTTP 429 /
  RATELIMIT) with a message pointing to `>A|protein|file.a3m`; it never retries by itself. Server problems are one-line errors,
  not tracebacks.
- `best.cif` in the output directory: a copy of the top-ranked structure (the one the `Best:` line names).
- YAML: `save_trajectory` now defaults to false (true is still refused by the released models), so it need not be written.
  A YAML input that uses the default CCD database fetches it on first use like the other inputs.
- `foldjet.__version__`; `import foldjet` (before `import torch`) no longer lets the engine print `ln_vg_kernel ... blocks/SM` kernel diagnostics
  (`TORCH_CPP_LOG_LEVEL=WARNING` shows them).
- Documentation made consistent with the program: SMILES ligands work in FASTA, `--msa-server`, no manual `ccd download` or
  `weights convert` before a fold, FASTA accepted by `fold-batch` and `load_inputs`, install size (about 11 GB) and Boltz-2's
  download size, output files (`best.cif`, report JSON, `.prediction.pt`), and the limits: a FASTA glycan (`NAG NAG`) is a
  non-covalent ligand (covalent bonds only via `bondedAtomPairs` / `bonded_atom_pairs`), no user template files, no contact
  constraints.
- New models: **OpenDDE-v2** (`opendde-v2`: OpenDDE 2.0.0, 512 channels, with the distance-constraint embedder) and **Mol-1** (`mol1`:
  Molence Bio, the Protenix v2 graph with a PairMixer trunk). Both work through every entry point (`foldjet fold`, `fold-batch`,
  `foldjet weights`, the Python API) and are checked against their releases' own code ([validation](docs/validation/newmodels.md); [record](docs/records/opendde-v2-mol1-official-20261217.md)).
  Weight terms: the OpenDDE-v2 weights are under the OpenDDE-v2 Community License (running the model as a service for third parties
  needs notice to Aureka), Mol-1's weights terms are not stated by its authors ([LICENSES.md](docs/guides/LICENSES.md)). Weights: `opendde-v2`
  downloads from its publisher (Hugging Face `aurekaresearch/OpenDDE`) and is converted on your machine; `mol1` is registered
  yourself (`foldjet weights register mol1 mol-1-base.pt`; official page and terms are printed). Both run on
  foldjet-engine CUDA kernels on H100 with no Triton launches (foldjet-engine 1.0.5).
- `engine.unsupported: pytorch`: a module the engine has no CUDA kernel for runs on PyTorch, skipping Triton (`fallback` stays the
  default).
- Mol-1 runs its trunk single-track Transitions on fp32 activations (one outlier channel makes bf16 rounding move the fold by up to
  13 pLDDT).
- Batch scheduling cost rows for `opendde-v2` and `mol1`.
- `distance_constraint` input for OpenDDE-v2 (YAML block with `pair` and `site` entries; chains by index in `chain_letters`, residues by
  number): [INPUTS-AND-OUTPUTS](docs/guides/INPUTS-AND-OUTPUTS.md#distance-constraints-opendde-v2-only). Every other model refuses it.
  Not included: OpenDDE's TFG sampler guidance and the design checkpoint `opendde_v2_co.pt`.
- Mol-1 at bf16 loses about 15 pLDDT points on DNA complexes, as the release does at its default precision (64.6 against 79.1 at
  fp32 on 1A1K); set `precision: fp32` for DNA / RNA inputs ([validation](docs/validation/newmodels.md)).

## [0.2.1] - 2026-12-17

The first release on PyPI (`pip install foldjet`). Runs on foldjet-engine 1.0.4. The package contains no model weights: each model's
weights are downloaded from its own release on first use and converted on your machine.

- `foldjet fold <model> <input>` takes a sequence, FASTA, AlphaFold 3 JSON or FoldJet YAML; `--msa-server` fetches MSAs from the
  ColabFold server; `--out` can be any directory. `foldjet fold-batch` also takes FASTA files.
- Weights and the chemical component database are installed on first use (CLI and Python API). Downloads say their total size,
  report progress (also in log files) and resume after an interruption. After conversion the release files are deleted
  (`--keep-originals` keeps them).
- `foldjet fold` and `foldjet fold-batch` sample with CUDA graphs by default (`--no-cuda-graph` turns them off): faster, same outputs.
- Faster startup: the checkpoint is memory-mapped.
- `foldjet gpu` checks torch, the driver and the GPU; `foldjet fold` checks the machine before downloading anything.
- Transformers is no longer needed: ESMFold2 runs from a plain install.
- The CCD database is downloaded prebuilt, or built from `components.cif` alone (the RDKit pickle and `--rdkit` are gone). Model inputs
  are unchanged; existing databases keep working.
- foldjet-engine 1.0.4: fixes a model computing with a previous model's cached weights in the same process.

## [0.2.0] - 2026-12-13

- Runs on foldjet-engine 1.0.3 (faster A100 inference).
- Atom cross-attention: masks in the activation dtype; the no-grad decoder path gathers token rows directly.
- Design training: MPNN CUDA graphs are captured in thread-local error mode.

## [0.1.0] - 2026-12-09

The release that accompanies the FoldJet bioRxiv preprint. Runs on foldjet-engine 1.0.2.
