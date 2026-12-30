# Design models: functional code unification

One section per area; each lists the features that existed more than once, the single owner, and what a model still supplies itself.

## Training layer (`foldjet.train.design`, u3train, 2026-12-23)

Scope: the trainers of PXDesign, RFD4 (flow + autoencoder), AlphaProtein Novo, BoltzGen, ProteinMPNN / LigandMPNN
(`design/<model>/train.py`, `rfd4/ae_train.py`) and the checkpoint / optimizer / EMA / graph glue around them.
Rule of the refactor: training results unchanged (checked below), steady util unchanged, nobody else's area touched.

### Audit: feature by feature

| feature | where it existed | decision / single owner |
|---|---|---|
| `--set KEY=VALUE` | `training/config.py` | already one (AP-novo, MPNN, PXDesign; RFD4 / BoltzGen take upstream's OmegaConf dotlist) |
| training loop (resume, loader, precapture, window, rows, hook, final checkpoint) | `training/loop.py` `Trainer` | already one (AP-novo, MPNN); PXDesign / BoltzGen / RFD4 run upstream's loop (Lightning / Protenix step), see "kept" |
| CUDA graph per key (side-stream warm-up, one pool, `capture_graph`) | `training/graphs.py` `GraphCache` (AP-novo, MPNN) **and** PXDesign `GraphedMicroStep` (own side stream, own pool, own `capture_graph` call) | **`GraphCache`**; `GraphedMicroStep` now only holds the shape key and the static copies |
| autocast state re-entered inside a capture (`cache_enabled=False`) | BoltzGen `GraphedNoGrad` and `GraphedGradModule`, two copies | **`graphs.ambient_autocast()`** |
| EMA of the parameters | PXDesign `Ema` class (`lerp`), AP-novo inline foreach (sub / mul / add with a tensor weight), RFD4 / BoltzGen upstream callbacks | **`training/optim.py` `Ema`** (`update()` = lerp path, `update(weight_tensor)` = ramp path; both keep their exact ops). Upstream's own EMA callbacks (RFD4 `SimpleEMA`, BoltzGen `EMA`) stay upstream's, only fast-pathed |
| optimizer step as one CUDA graph (`OptimizerGraph`, `unsupported`) | `rfd4/optim.py`, imported *by PXDesign from the RFD4 package* | moved to **`training/optim.py`** (legacy alias `foldjet.models.design.rfd4_optim` kept) |
| deterministic mode | RFD4 only, own context manager that copied `foldjet.runtime.utils.seed._deterministic_mode` | **`training/runtime.py` `deterministic_run()`** (on `foldjet.runtime.utils.seed.seed_context`), entered once by `training/cli.run` for every trainer; `runtime.deterministic=1` now also makes AP-novo / PXDesign / BoltzGen / MPNN deterministic where torch can |
| process seed (`seed_all(derive(seed, "process"))`) | `loop.seed_process` (AP-novo, RFD4 cli) and a hand-written copy in MPNN | **`loop.seed_process`** |
| `last.pt` write / read of `"model"` | `checkpoint.save/resume`, AP-novo `load_init` and MPNN-style `torch.load` + `load_state_dict` | **`checkpoint.load`** (resume uses it; AP-novo `load_init` uses it) |
| summary JSON (`dump`) | `training/logs.dump_summary` plus two one-line wrappers `pxdesign.train.dump`, `boltzgen.train.dump` | **`logs.dump_summary`** called by the dispatch; wrappers deleted |
| launching an upstream `main()` (`DATA_PATH`, `WANDB_MODE=disabled`, `sys.argv` swap) | RFD4 flow `train()` and autoencoder `train()`, two copies | **`training/upstream.py` `launched(argv, data)`** |
| backend line | `loop.announce` | already one (all trainers) |
| dataloader (forked workers, unpinned, prefetch) | `loop.make_loader` (AP-novo, MPNN); PXDesign `data.loader`; BoltzGen `_fast_training_loader`; RFD4 `fast_data_pipeline` | `loop.make_loader` is the owner for loaders FoldJet builds; the other three wrap *upstream's* datasets / samplers and keep their own wrappers |

### Kept per model (not duplicates: different maths or different upstream)

* **Learning-rate schedules**: AP-novo linear warm-up, MPNN Noam, PXDesign AF3 warm-up / step decay; RFD4 / BoltzGen upstream's schedulers. Different formulas; a shared function would change results.
* **Optimizer construction**: AP-novo AdamW (fused, capturable, engine `optimizer_tail` kernel), MPNN Adam (fused, Noam), PXDesign Adam (fused) + `OptimizerGraph`; RFD4 / BoltzGen build Muon / Adam in Lightning's `configure_optimizers`.
* **Mixed precision**: bf16 autocast in MPNN's step and validation, AP-novo `attn_dtype`, BoltzGen `--dtype`; each is a model option.
* **Gradient accumulation**: PXDesign micro-batch loop, RFD4 / BoltzGen `accumulate_grad_batches` (Lightning).
* **Process seed of PXDesign** (`seed_all(cfg.seed)`) and BoltzGen (`seed_everything`) stay: changing them would change the random stream and so the results.
* **BoltzGen graph classes** (`GraphedStructure`, `GraphedNoGrad`, `GraphedGradModule`) and RFD4 `TrainStepRunner` capture *upstream modules* with accumulating graphs, `mutable_weights` and shared streams; they use `capture_graph` and now `ambient_autocast`, but not `GraphCache` (its key/warm-up contract does not fit). Open item for a later round.
* **MPNN `load_weights`** also reads the released `model_state_dict` layout, PXDesign `load_released` reads the release's `module.` prefix: format converters, not the trainer checkpoint.
* **Loss terms**: smooth LDDT is the engine's `SmoothLddtLoss` module (PXDesign; upstream's for BoltzGen / RFD4), not a trainer feature.

### Equivalence evidence (H100, `runtime.deterministic=1`, fixed seed)

Harness `~/kw-u3train/equiv/equiv.py`: loss trace (all columns except timing), sha256 of final model weights and EMA; the unchanged `design` tree (`~/kw-u3train/base`) against the refactored tree, each reproducible against itself (two runs equal).

| run | steps | result |
|---|---|---|
| AP-novo through `training.cli.run` (`apnovo`, synthetic, 2 blocks, batch 4, graph, fused tail) | 12 | trace, model sha, EMA sha **identical** |
| same, `fused_tail=0` (the non-fused EMA path through `Ema.update(tensor)`) | 12 | **identical** |
| PXDesign `train()` (engine, graph, `OptimizerGraph` + `Ema`, batch 2 x 2 samples, PDB smoke set) | 6 | trace, model sha, EMA sha **identical** |

Steady util / speed (same job, alternating base and refactored tree, `tools/design_measure/window.py smi`): AP-novo 200 steps, 34.4-35.4 ms/step both, steady 100.0 / 99.8 % vs 100.0 / 100.0 %; PXDesign 60 steps, 70.3-70.7 ms/step both (steady 94.6 / 90.8 % base vs 90.9 / 96.0 % after, a 4 s window of a loader-bound smoke: the spread is run noise, the base itself is below 98 %: open item, not caused here).

Tests (changed modules only, FINAL code, `tests/design/`): `test_training_shared` (+3 new tests: deterministic switch, `Ema` both paths, `checkpoint.load`), `test_apnovo_train`, `test_apnovo_train_race`, `test_pxdesign_train`, `test_rfd4_optim`, `test_rfd4_train`, `test_rfd4_ae_train`, `test_rfd4_data`, `test_design_cli` (then `test_cli_v2`), `test_boltzgen_recycle_graph_workspace`: 58 passed, 12 skipped (upstream packages / engine kernels not in that environment), 0 failed.

### How to add a trainer

Register `@trainer("model")` in `training/cli.py`; own the loop with `loop.Trainer` + `GraphCache` + `optim.Ema` / `optim.OptimizerGraph` + `checkpoint`, or wrap an upstream `main()` with `upstream.launched`. Do not write a deterministic switch, a process seed, a summary writer, an EMA or a graph cache in the model file.


## Family layer (u2fam, 2026-12-23)

Three families of design models must share one implementation of every feature that is not the network itself. This section is the audit
(what was duplicated, who owns each feature now) and the rule for adding a model. Per-model differences are data (spec rows) or hooks.

| family | models | shared modules |
|---|---|---|
| hallucination | BindCraft, BindCraft2, BoltzDesign1, Mosaic, ColabDesign, ef2inv | `design/hallucination/{spec,loop,runner,graph,optim,optimiser,supervised,targets,designs,handoff,validate}.py` |
| generation | RFD4 native, Genie3, PXDesign, AlphaProtein-novo, BoltzGen (glue only) | `design/generation/{sampler_base,driver,spec,native}.py`, `design/graphs.py`, `design/fused.py` |
| sequence design | ProteinMPNN, LigandMPNN, ESM-IF1, ESM3, Caliby | `design/generation/sequence_base.py`, `design/sequence/core.py`, `design/graphs.py`, `design/fused.py` |

### Single owner per feature

| feature | owner (one implementation) | what a model still supplies |
|---|---|---|
| design bucket (64) and rounding | `generation/sampler_base.BUCKET`, `round_up` (re-exported by `sequence_base`, `connector`) | its own extra rows (ESM-IF1: +2 legacy rows; ESM3: +2 specials) |
| per-sample seeded streams, Gumbel | `sampler_base.sample_streams` over `foldjet.runtime.utils.seed` | the distribution it draws from |
| CUDA-graph capture (warm-up, side stream, reset, pool) | `design/graphs.capture_step` over `models.execution.capture_graph`; step loop `sampler_base.StepGraph` | the step body |
| temperature check | `sequence_base.require_positive_temperature` | - |
| FASTA records, chain `/` split | `sequence_base.fasta_text`, `sequence_base.chain_fasta` | the header text (NLL / Potts energy / ESM3 name) |
| `summary.tsv` (row by row) | `sequence_base.SummaryTable` | its column tuple |
| reader worker count | `sequence_base.reader_workers` | - |
| backend line `<model>: backends: ...; Triton: none` | `design/report.say_backends` via `announce_backend(s)` | its module -> backend map |
| MPNN hand-off (generator -> sequence stage) | `design/fused.SequenceStage` (+ `caliby.run.CalibyStage` as a sampler hook); per-model `sequence_handoff` only patches the point where the generator holds final atoms | the patched upstream function |
| hallucination trajectory, schedule, optimiser step | `hallucination/{loop,spec,optim}.py`, one row per model in `spec.py` | spec row + `spec_from_settings` |
| hallucination graph capture / replay key | `hallucination/{graph,loop}.py` | - |
| hallucination filters / ranking / result writers | `hallucination/{validate,designs}.py` (`_pdb_text`, summary csv/json) | per-model verdict (BindCraft clash/pLDDT gates; BindCraft2 stage gates) |
| structure read/write | `design/structure.py` (read, `Structure`), `foldjet.data.structure` writers; `generation/sampler_base.write_design_cif` | - |

### What this pass removed

* `mpnn/run._Table` and `mpnn/run._workers` were imported by Caliby (a private cross-import) and by `fused.py`: now `SummaryTable` / `reader_workers`
  in `sequence_base`, one owner for the MPNN family and Caliby.
* The "chains split by `/`" FASTA body was written twice (`mpnn/generate.fasta`, `caliby/generate.fasta`): now `sequence_base.chain_fasta`.
* Caliby's summary row hard-coded the bucket as `-(-n // 64) * 64`: now `round_up`.
* Three hand-rolled graph captures (`mpnn/generate._Decode.capture`, `mpnn/core._Orders._capture`, `mpnn/batch._ScoreStep`) repeated
  `Stream / wait_stream / warm-up / reset / capture_graph`: now `graphs.capture_step` with `around=uncached_autocast()`.

* Per-model tables folded into `design/registry.MODELS` rows (torch-free, one owner): `NATIVE_MODELS` / `NOT_NATIVE` (`generation/native.py`), `hallucination/handoff.CONNECTED` / `NOT_CONNECTED`, `fused.UPSTREAM_DEFAULTS` (fields `native`, `not_native`, `mpnn`, `mpnn_refusal`, `mpnn_defaults`); the old names stay as views of the registry. `mpnn/settings.py` has no per-model table (only the `upstream` flag per setting), so nothing to fold.
* The "create the CUDA context on a thread" helper existed three times (`generation/driver.start_cuda`, `hallucination/runner._warm_cuda`, `loading.warm_the_card` / `warm_first_step`): now `loading.create_cuda_context` (+ `loading.warm_cublas` as a `warm_the_card` loader); the driver's thread still imports torch itself so the main thread's imports are not delayed. BoltzGen has no copy of it (glue untouched).

### Audited and left as is (with the reason)

* `backend_for_this_gpu` in `boltzdesign`, `ef2inv`, `pxdesign`, `af2.connect`: each is one `connector.backend_for_gpu(table, blocks=..., kind=...)` call with the model's own table and labels (data).
* `hallucination/bindcraft.interface_residues` vs `validate.held_residues`: same idea, different arithmetic (`cdist <` vs upstream's `sqrt(d^2+1e-4) <=`); merging would change bytes at the cut-off.
* `rfd4/handoff` and `pxdesign/handoff`: each patches a different upstream function; the shared part (`fused.structure_from_columns`, `SequenceStage.offer`) is already shared.
* `rfd4.undrawn_weights` / `pxdesign.undrawn_weights`: patch different upstream constructors.
* `boltzdesign._engine_forward` / `ef2inv._engine_forward`: different upstream signatures (`Pairformer(s, z, ...)` vs `FoldingTrunk(pair)`), different checkpointing.
* BoltzGen paths: frozen by the user.
* CLI / registry / options (`cli.py`, `cli.py`, `native.py`, `terms.py`, `loading.py`) and training (`design/training`, `*/train.py`): other agents' areas.

### Adding a model to a family

Sequence designer: pad with `round_up`, draw with `sample_streams`, capture with `capture_step`, write with `chain_fasta` / `fasta_text` and
`SummaryTable`, announce with `announce_backend`. Generator: wrap the step in `StepGraph`, draw noise from `sample_streams`, write with
`DesignWriter`. Hallucination: add a row to `spec.py` and a `spec_from_settings`.

### Generation and hallucination families, second pass (u4fam, 2026-12-23)

Audit of `design/hallucination`, `generation`, `genie3`, `pxdesign`, `apnovo`, `rfd4` (inference side). Already one, kept: the bucket (`connector.BUCKET` / `round_up`),
per-sample streams (`sampler_base.sample_streams` over `foldjet.runtime.utils.seed`; the hallucination loop derives `derive(seed, "trajectory", i)`), the step graph (`StepGraph` over
`graphs.capture_step`), the backend line (`report.say_backends`), the atom-table writers (`foldjet.data.structure`).

| feature | existed more than once | owner now |
|---|---|---|
| one-letter <-> CCD residue names | `structure._THREE_TO_ONE`, `fused._ONE_LETTER` + a private import of `sampler_base._AA1_TO_AA3`, `sampler_base._AA1_TO_AA3`, `hallucination/designs._THREE`, `targets._AA3_TO_1` + `_RESTYPE_ORDER`, `esm3/io._ONE_TO_THREE`, `apnovo/constants.AA_ONE/AA_THREE`, `rfd4_native` inline `aa3_to_1`, private `_THREE_TO_ONE` imports in `esm3/io` and `esmif1/core` | **`design/residues.py`** (`ONE_TO_THREE`, `THREE_TO_ONE`, `AA_ONE`, `AA_THREE`, over `data.constants.residue_names`) |
| atom37 slot names, backbone slots | `hallucination/designs._ATOM37`, `targets._ATOM37_ORDER`, `apnovo/constants.ATOM37`, `fused.ATOM37_BACKBONE`, `sampler_base._BACKBONE` | **`residues.ATOM37`, `ATOM37_ORDER`, `ATOM37_BACKBONE`** |
| atom37 array -> atom rows (PDB) | a per-atom Python loop in `hallucination/designs.atom_table`, a second in `apnovo/postprocess.write_complex` | **`residues.atom37_columns`** (vectorised; both writers call it; AlphaProtein Novo adds its ligand rows and keeps residue order with a stable sort) |
| "capture the step once, then reload the buffers" | `genie3/sampler.Run.sample`, `apnovo/runner.Run._replay` (the same four statements) | **`StepGraph.settle(load)`** |
| side-stream warm-up + capture by hand | `rfd4/sampler._Bundle.replay`, `generation/rfd4_native._TrunkGraph` | **`graphs.capture_step`** (`reset=` restores the state the warm-up wrote) |
| design bucket 64 | `pxdesign/pad.BUCKET = 64` | `connector.BUCKET` |
| model-prefixed progress line | `click.echo(f"{model}: ...", err=True)` in `hallucination/runner` | `report.say` |

Bug found on the way: `rfd4_native._load_target` called `foldjet.data.structure.cif.read_cif`, which does not exist, so the native RFD4 path with a target never ran. It now reads the
target with `design.structure.read_atoms` (protein C-alpha only: a HETATM calcium named `CA` is no longer a residue).

Audited and kept, with the reason: `rfd4/core.py` (three captures hold upstream's autocast / RNG / `_INSIDE_STEP_GRAPH` state and the training `mutable_weights`; `capture_step` has no hook
for that); `pxdesign/core._GraphedStep._capture` (another agent edits exactly that call site: `static_inputs` / `static_weights`); the per-model noise drawing (Genie 3 normal, AlphaProtein Novo
normal + Gumbel from float64 uniform, RFD4 native from the global stream: different distributions, and moving RFD4 native onto per-sample streams would change its designs); the two optimiser
files in `hallucination` (`optimiser.py` = ColabDesign's optax-style updates, `optim.py` = Mosaic's simplex APGM: different algorithms); `hallucination/designs.DesignWriter` (a forked writer
*process* that verifies its files) vs `sampler_base.DesignWriter` (two threads); `validate.structure_of` vs `fused.structure_from_atom37` (different residue filtering: a merge would change the
MPNN input); the contact losses of Mosaic / BindCraft / ColabDesign are already rows of `losses.py` (`ContactSpec`).

Tests: `tests/design/test_residues.py` (tables; `atom_table` and `write_complex` byte-equal to a frozen copy of the loops they replaced).

## CLI layer

Scope: `foldjet design ...` command registration, the option sets every model repeats, start-up helpers, error translation.
Files: `src/foldjet/models/design/{registry,options,loading,cli,cli}.py` (`registry` and `options` are torch-free: `foldjet design --help`
imports them and must stay light).

### Audit (before)

| feature | where it was copied | what it was |
|---|---|---|
| capability -> model lists | `cli.CAPABILITIES`; help text of `cli.design` / `cli._HELP`; the `Choice` of a skeleton `hallucinate` command in `cli` | hand-kept lists of the same 16 names |
| `--deterministic` default per model | `cli._DETERMINISTIC_BY_DEFAULT` | a dict beside the generators' wiring |
| models wired to `--mpnn` | `cli._MPNN_CONNECTED`, `cli._HANDOFF_MODELS`, `cli._NO_MPNN` (always empty) | three module constants, one dead |
| a model with its own command line behind a verb | `cli._GENERATE_MODELS/_SAMPLE_MODELS/_SCORE_MODELS` filled by three assignments at the end of `cli.py` | model -> command, hand-wired |
| `--seed` | 8 option definitions in `cli.py` (one with help, one without a type), one in `cli.seed_option`, one `click.Option(...)` in `cli._wrapped` | same default / `show_default` / type |
| `--deterministic/--no-deterministic` | 2 definitions (`generate`, `hallucinate`) | same envvar, default, switch |
| `--accept-terms` (+ per-model older spellings) | 3 definitions (`train`, `generate`, `esm3`) | same flag, three aliases |
| `--graph/--no-graph`, `--device`, `--precision`, `--backend`, `--num`, `--out`, `--weights` | 4 + 2 + 1 + 1 + 3 + 6 + 3 definitions | the same click option with other help text |
| error translation | 19 `try: ... except (ImportError, OSError, ValueError[, RuntimeError]) as error: raise click.ClickException(str(error)) from error` | one policy, hand-copied |
| reversed-decorator loops | `_many_options`, `_esmif1_options` | the loop `for option in reversed(...)` twice |
| first-step / card warm-up | `cli._warm_the_card` (decoding-step warm-up) next to `loading.warm_the_card` (context + loaders) | two helpers in two files; `cli` kept its own copy |
| checkpoint page-cache read-ahead | `cli._esmif1` private `_warm_file` thread, identical to `prefetch.prefetch` | a copy of an existing helper |
| dead skeleton | `cli.hallucinate` (67 lines; the group always used `cli.hallucinate`) | dead since the real command exists |

Found but not changed here (other owners, listed for them): `generation/driver.py` (`foldjet-cuda` warm thread),
`hallucination/runner.py` (`foldjet-cuda-warm`), `boltzgen/core.py` / `boltzgen/handoff.py` (import / preload threads) are four more
"create the CUDA context on a thread" copies of `loading.warm_the_card`; `generation.native.NATIVE_MODELS` / `NOT_NATIVE`,
`hallucination.handoff.CONNECTED` and `fused.UPSTREAM_DEFAULTS` are further per-model tables keyed by the same names (they carry data
the registry does not: backends, upstream pipelines); `terms.require("af2" | "genie3" | "esmif1", accepted=...)` passes a constant
`accepted` for terms that need none; `mpnn/settings.MODELS` lists `caliby` (a `sample --model` value, not a `sequence` word).

### The registry

`registry.MODELS` is a tuple of `Model(name, capability, deterministic, mpnn, commands)` rows. Everything below is *derived* from it:

* `registry.capabilities()` -> `cli.CAPABILITIES` (the `generate | hallucinate | sequence` model lists, in row order);
* `registry.deterministic_defaults()` -> `cli._DETERMINISTIC_BY_DEFAULT` (`deterministic=False` rows);
* `registry.mpnn_stage_models()` / `mpnn_handoff_models()` -> `cli._MPNN_CONNECTED` / `cli._HANDOFF_MODELS` (`mpnn="stage" | "handoff"`);
* `registry.dispatch_commands(verb)` -> the tables `_GENERATE_MODELS`, `_SAMPLE_MODELS`, `_SCORE_MODELS` (`commands=(("generate", "esm3_command"),)`
  names the command of that model's own options in `cli.py`; the tables are filled from the rows when `cli.py` has defined its commands).

`options.py` holds the shared options as functions that return the click option: `seed`, `seed_parameter`, `deterministic`, `accept_terms`
(`accept_terms("--accept-apn-terms", help=...)`), `graph`, `device`, `precision`, `backend`, `num`, `out_dir`, `weights_dir`, the combinator
`apply` (first listed = first in `--help`), and `user_errors(*errors)`, the one `ClickException` translation (`RUN_ERRORS` for a run,
`BUILD_ERRORS` for the data builders whose `RuntimeError` is a bug). `loading.warm_first_step(device)` is the decoding-step warm-up;
the ESM-IF1 checkpoint read-ahead is `prefetch.prefetch`.

### Adding a model to the command line

1. A row in `registry.MODELS` (capability; `deterministic=` only if the model has a measured default; `mpnn=` if `--mpnn` reaches it).
2. If it has its own options: a click command in `cli.py` built from `options.*` for the shared ones, wrapped in `with options.user_errors():`,
   and `commands=((verb, "<command attribute>"),)` on the row. No edit to any table.
3. Weights terms: a row in `terms.REGISTRY` and `terms.require(...)` in the model's loader; backend line: `report.say_backends(...)`.

### Gates

Recorded in the report of the unification round (output identity of `generate genie3`, `sample --model caliby` single / many, `generate esm3`
(+ the old `design esm3` spelling), `--help` text of every `design` command, usage / terms error paths, `foldjet design --help` imports no torch).

## Third pass: function-by-function audit (u5audit, 2026-12-23)

Method: a duplicate-window scan of `src/foldjet/models/design` (normalised 6- and 8-line windows, vendored `_openfold` excluded, run as a CPU job) plus greps per function
class (seeds, `torch.load`, streams / captures, readers, run records, option lists) over all 16 models. Most hits of the scan are the vendored OpenFold files and
`connector.Leaves` tables; the rest is ranked below.

### Found, ranked

| # | function | copies | decision |
|---|---|---|---|
| 1 | checkpoint read "memory-mapped, legacy format falls back" | `esm3/model.load_trunk`, `esm3/vqvae.read_state`, `esmif1/core.load` (3 x the same try / except) | **done**: `loading.read_state` |
| 2 | "`torch.load` of upstream's own paths with `mmap=True` during start-up" | `rfd4/core._fast_ckpt_load`, `rfd4/train._fast_ckpt_load`, `boltzgen/core` (a third, byte-identical) | **done** for RFD4: `loading.mmap_torch_load` (the two names stay as aliases). BoltzGen's copy untouched (frozen): it can switch to the same function the day its area opens |
| 3 | the `torch.nn.init` draw list a strict checkpoint load makes unnecessary | `rfd4.DRAWS`, `pxdesign.DRAWS`, and `loading._RANDOM_INITIALISERS` (superset) | **done**: `loading.INIT_DRAWS` |
| 4 | side-stream warm-up + `capture_graph` written by hand | `caliby/sampler._Block` (the last sequence-design model that did) | **done**: `graphs.capture_step(warmup=1, reset=..., static=None)` |
| 5 | the JSON run record of `sample` / `score` (11 shared keys, one order) | `caliby/run.run`, `mpnn/run.run_sample`, `mpnn/run.run_score` | **done**: `sequence_base.run_record` |
| 6 | Boltz-1 leaf tables (`_TRIMUL`, `_TRIATTN`, `_TRANSITION`, ...) | `boltzgen/core.py`, `hallucination/boltzdesign.py` (identical), plus the OpenFold `mha` leaves again in `af2/connect.py` | **not done**: moving them touches BoltzGen's connector glue (frozen); candidate for one `connector` table when BoltzGen is open |
| 7 | tensors-only unpickler for Lightning checkpoints | `genie3/checkpoint._Unpickler` (regex allow-list, inert placeholder), `caliby/core._TensorsOnly` (explicit allow-list, opaque placeholder with container methods) | **kept**: different allow-lists decide which files load at all; a merged list would either refuse a released checkpoint or admit more globals than a model needs |
| 8 | side-stream warm-up + capture | `rfd4/core._Bundle`, `rfd4/train`, `rfd4/ae_train`, `boltzgen/train`, `pxdesign/core._GraphedStep` | **kept** (see the earlier passes): they hold upstream autocast / RNG / `mutable_weights` state and training's accumulating graphs; `capture_step` has no hook for that |
| 9 | structure readers `esm3/io.read_complex`, `esmif1/core.read_chains`, `hallucination/targets.read_chain`, `structure.read_structure` | four | **kept**: four different residue filters and chain orders (ESM3 `|`-joined N/CA/C, ESM-IF1 one residue per CA with NaN, BindCraft per-chain atom37); a merge changes the model's input. Common pieces (`THREE_TO_ONE`, `read_atoms`, `_backbone_atoms`) are already shared |
| 10 | `mpnn/core`, `mpnn/run`, `mpnn/train`, `mpnn/settings` `torch.load(..., weights_only=True)` of the released state | four one-line calls | **kept**: one line each, no fallback logic; MPNN is only run on 5090 / A5000 so no output gate here |

Seeds / RNG: no `manual_seed` outside `foldjet.runtime.utils.seed` and upstream's own `seed_everything` wrappers (PXDesign, BoltzGen), which are the models' own streams.
Option declarations: all through `design/options.py` (pass 1). Weight terms, backends line, bucket, FASTA, summary: already one owner (pass 2).

### Identity evidence (H100)

Old tree = `design` at cedfe0ff (`~/kw-u5audit/base`), new tree = this branch; each run twice with the same seed, every output file sha256-compared
(`~/u5audit/gate/gate.sbatch`, job 103092: 20 files identical, 4 of 5 commands wrote files; timing values and the old / new directory name normalised): Caliby `sample` (single and many, on the card: the captured graph),
ESM3 `generate` (sequence + structure: both checkpoint reads), ESM-IF1 `sample` (checkpoint read), RFD4 `generate` (mmap load, `undrawn_weights`).
PXDesign's `DRAWS` change is covered by `tests/design/test_pxdesign.py`; `run_record` for ProteinMPNN / LigandMPNN by a test against the old literal
(`tests/design/test_unify_third_pass.py`; no MPNN run on H100 by the standing rule).
