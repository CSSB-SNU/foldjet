# Changelog

Versions follow `MAJOR.MINOR.PATCH`: PATCH for bug fixes, MINOR for new features, MAJOR for breaking changes.

## [Unreleased]

- Tidying, with no change to what FoldJet computes:
  - The pre-rename `foldforge` package is gone: `src/` holds one package. `import foldforge`, the `foldforge` command and the
    `FOLDFORGE_*` environment names are no longer served (use `foldjet`, `foldjet` and `FOLDJET_*`). Converted weights and databases
    already under `~/.cache/foldforge` are still read, so nothing has to be fetched again.
  - `foldjet.models.design`'s three command-line modules say what they are: `design/commands.py` holds the per-model commands (it was
    `cli.py`), `design/cli.py` is the `foldjet design` command tree (it was `cli_v2.py`, and its group `design_v2` is `design_group`),
    and `design/colabdesign_options.py` holds the ColabDesign options (it was `colabdesign_cli.py`).

- Usability, sixth round (options that are honoured where they are offered):
  - `fold-batch --ccd-db` / `predict_batch(ccd_db=)` is folded with, not only checked against: the workers take `--ccd-db` and
    fold AF3 JSON inputs against that database (a YAML spec still names its own). It used to be dropped between the check and the
    fold, so a batch either folded against the default database or -- where the option stopped that database being fetched -- lost
    every worker to "CCD database not found" and ended as `no worker left (respawn limit)`.
  - `foldjet.predict_batch` fetches the weights and the CCD database before it starts the workers, which load with the download
    off, as `foldjet fold-batch` does for them; `download=False` refuses with the message `foldjet fold --no-download` gives.
    The first Python batch on a fresh machine used to end as `no worker left (respawn limit)`, with the actionable line in each
    worker's own log.
  - `foldjet scaling` answers a mistake with one line instead of a traceback: the model name is checked as `fold`'s is (a typo gets
    the closest names and `foldjet models`), and an AF3 JSON input, an `execution.scope: model` configuration or a bad `--save`
    arrive as errors, not as `ValueError` through `app.main`.
  - `foldjet scaling --samples` leaves a YAML spec's own `n_diffusion_samples` alone, as every other entry point does; it is no
    longer defaulted to 5 and applied over the file (`scaling` takes YAML specs only, so this hit every run of it).
  - `foldjet fold --device cuda:9` stops before the weights are downloaded and names the indices the machine has, as
    `fold-batch --gpus` already did, instead of printing no GPU line and failing afterwards with `CUDA device index 9 is unavailable`.
  - `foldjet fold SPEC.yaml --msa-server` is refused before the weights, as `fold-batch` refuses it; the refusal lives in one place
    (`foldjet.runtime.msa_server.NO_MSA_SERVER_FOR_YAML`) and all three paths say it in the same words.
  - `--name` names the output files of an AF3 JSON or YAML input too, not only their directory: a JSON input is folded as the payload
    it holds (its own relative MSA and template paths keep their directory) and a spec's `spec.name` follows, so `--name trypsin` no
    longer writes `3ptb-smiles-seed0.cif` into `trypsin/`. The hidden `--spec` / `--input` forms honour it as well.
  - `fold-batch --seeds` takes `1-4` ranges, as `foldjet scaling --seeds` does (a bare number stays the one seed it was here); a range
    that counts down or names more than 10000 seeds is one line.
  - `fold-batch` reaches the fold options that decide what the model computes: `--mode`, `--ref-conformers` and
    `--download/--no-download` (the guide promised the last one), instead of only through a hand-written `--config`.
  - `fold --no-download` says that it holds back the chemical component database as well as the weights, which is what it does.

- Usability, second round (one sample count, seeds, and mistakes reported before downloads):
  - **Breaking for Python callers and `fold-batch`:** five structures are sampled wherever no count is given -- `foldjet fold`, `foldjet fold-batch`,
    `foldjet.predict`, `Predictor.__call__` and `sample_diffusion` alike (`foldjet.api.DEFAULT_SAMPLES`), where the Python API and
    `fold-batch` sampled one. A YAML spec keeps its own `n_diffusion_samples`. Pass `samples=1` for the old count; a run without one
    now costs five samples of diffusion time, memory and files. The count lives in `foldjet.api.DEFAULT_SAMPLES`;
    `foldjet.models.inference.DEFAULT_SAMPLES`, which was the same 5, is gone.
  - An AF3 JSON input's `modelSeeds` is honoured by `foldjet fold`: the seed the file names is folded and recorded in
    `model.config.json`, and `--seed` / `--trunk-seed` / `--diffusion-seed` or a configuration's own seed overrides it, saying so;
    against an explicit 0, which cannot be told from the default, the command asks which was meant. A lone `[0]`, which the format
    requires of a file that cares nothing for seeds, asks for nothing. Several seeds stop the run and name the `fold-batch --seeds`
    command that folds them all -- unless a seed was asked for, which is folded instead with a line saying so, so a batch never dies
    on a multi-seed input. The values are checked as `--seed` is, before any download, instead of raising a bare `ValueError`.
  - `fold-batch` folds every input at the seeds of `--seeds` (it names each `seed-<s>/` directory) and now warns about the inputs
    whose own `modelSeeds` it therefore does not fold, instead of dropping them without a word. It also checks what it was given
    before the weights (the small CCD database first, so an unknown CCD code is reported too): `--config` / `--checkpoint` /
    `--ccd-db` as `foldjet fold` does (`~` expanded once, for the checks and the fold alike), `--seeds` itself (a seed out of range,
    unreadable, or a trunk seed twice), the GPUs of `--gpus` (an index the machine does not have), an empty batch, two inputs of one
    target name (the name `plan_batch` will use), an input FoldJet cannot read, a YAML spec that cannot be loaded, `--msa-server`
    against a YAML spec, an unknown CCD code; and it names the inputs with no MSA in one warning, as `fold` did. Every input is
    checked before the first is reported, and every failure names its file, as one line rather than a traceback.
  - `fold-batch` folds an input named twice -- the same path given twice, or a directory and a file inside it -- once.
  - `foldjet fold` validates the configuration file, the residues, the SMILES strings and the seeds before any download.
  - An AlphaFold Server job file (`"dialect": "alphafoldserver"`, one job or a list) is refused at once, naming the formats FoldJet
    reads and how to write a server job as a FASTA, instead of failing after the weights were fetched.
  - `foldjet gpu` describes the kernels as foldjet-engine now ships them: extras (`pip install "foldjet-engine[h100]"` and friends),
    else unpacked into the engine's kernel cache on first use, or compiled where that download is off (read as the engine reads it,
    so `FOLDJET_ENGINE_NO_DOWNLOAD=0` is not "off"). The device lines stay one line each and the `pip install` that installs the
    kernels is a footnote under the report, which is one line more than the report had (a script that parses the output sees it).
    "Installed" now means what it means to the engine: every wheel of the architecture, at the engine's own version.
  - `foldjet scaling --seeds` is checked where it is typed, as `fold-batch --seeds` is: a seed that is not a whole number, out of
    range, repeated, a range that counts down, or a count larger than this command holds in memory is one line, not a traceback
    after the weights were loaded.
  - `foldjet.predict` checks the input, its seeds and the model's reach before it downloads the weights, as `foldjet fold` does;
    `predict_batch` refuses an empty `seeds=[]` before it searches for MSAs.
  - README, INPUTS-AND-OUTPUTS.md, BATCH.md and PYTHON-API.md follow, including the correction that contact / pocket constraints are
    available in no released model and that `opendde-v2`'s `distance_constraint` is a separate input, not an exception to them.

## [0.2.2] - 2026-12-24

0.2.1 on PyPI (foldjet-engine 1.0.4) lacks `mol1` and `distance_constraint`; this version carries everything below, on foldjet-engine 1.0.5.

- Usability fixes from a clean-environment audit:
  - Input is checked before any weights are downloaded: `foldjet fold` reads the input, checks residue letters and SMILES, fetches only the
    small CCD database (about 90 MB) if it is missing, checks the CCD codes, and only then downloads the multi-GB weights.
  - A bad SMILES is one line, `Chain B: invalid SMILES 'C1CC(CC'`, without RDKit's log lines. A protein letter that is no amino acid
    (J, O, U, B, Z; X stays allowed and warns) and a DNA / RNA letter outside ACGT(N) / ACGU(N) are refused with chain, position and
    letter; before, they were folded silently.
  - A bare command-line sequence of only A/C/G/T (or A/C/G/U) is still typed as DNA (RNA) but says so, with how to override.
  - No network: one line (`cannot reach huggingface.co: check your network/proxy, or install offline: see ...WEIGHTS.md#offline`) instead
    of a `MaxRetryError` dump.
  - `--no-download` with missing weights: one message, `weights for <model> are not installed and --no-download is set; run: foldjet
    weights download <model>` (a model you register yourself still prints the register steps). The library error for a missing
    converted file no longer offers `weights convert` where no blob exists.
  - `--checkpoint` / `--config` / `--ccd-db` naming a missing file: `--checkpoint: file not found: PATH`.
  - An explicit `--out DIR` that is not empty prints a warning (files with the same name are overwritten, older samples stay).
  - `--name NAME` names the outputs and the default output directory (a bare sequence was always `query`). The final lines print
    paths relative to the current directory, as the README shows.
  - Download progress without a terminal: a line every 10 s with bytes, percent and MB/s.
  - `foldjet weights --help` lists the automatic and register-yourself models from the same catalog as `weights list` (it missed
    `opendde-v2`, `mol1`, `openfold3-preview2`); `weights list` has a `Download GB` column with the total including shared language
    models (ESMFold2 26.4 GB, Chai-1 7.0 GB), the README model table has it too.
  - Help text: `INPUT` everywhere in `foldjet fold --help`, `--download` and the "Start here" block wrap cleanly, `foldjet models` drops its
    constant Status column, the FASTA header is `>ID|TYPE|MSA` in the help and the README; `foldjet design` is in the README.
  - Docs: README install says how to get Python 3.12, that an NVIDIA GPU is required, and shows the "no MSA" warning a first run prints;
    DEVELOPING.md names the real engine pin; INPUTS-AND-OUTPUTS.md lists the files each kind of run writes; WEIGHTS.md leads with
    `foldjet fold` / `foldjet weights download`, has an `#offline` anchor; the hidden `--spec` / `--input` in the guides became the
    positional `foldjet fold MODEL INPUT`.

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
