# Design models: functional code unification

One section per area; each lists the features that existed more than once, the single owner, and what a model still supplies itself.

## Training layer (`foldjet.design.training`, u3train, 2026-12-23)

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
| optimizer step as one CUDA graph (`OptimizerGraph`, `unsupported`) | `rfd4/optim.py`, imported *by PXDesign from the RFD4 package* | moved to **`training/optim.py`** (legacy alias `foldjet.design.rfd4_optim` kept) |
| deterministic mode | RFD4 only, own context manager that copied `foldjet.utils.seed._deterministic_mode` | **`training/runtime.py` `deterministic_run()`** (on `foldjet.utils.seed.seed_context`), entered once by `training/cli.run` for every trainer; `FOLDJET_DETERMINISTIC=1` now also makes AP-novo / PXDesign / BoltzGen / MPNN deterministic where torch can |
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

### Equivalence evidence (H100, `FOLDJET_DETERMINISTIC=1`, fixed seed)

Harness `~/kw-u3train/equiv/equiv.py`: loss trace (all columns except timing), sha256 of final model weights and EMA; the unchanged `design` tree (`~/kw-u3train/base`) against the refactored tree, each reproducible against itself (two runs equal).

| run | steps | result |
|---|---|---|
| AP-novo through `training.cli.run` (`apnovo`, synthetic, 2 blocks, batch 4, graph, fused tail) | 12 | trace, model sha, EMA sha **identical** |
| same, `fused_tail=0` (the non-fused EMA path through `Ema.update(tensor)`) | 12 | **identical** |
| PXDesign `train()` (engine, graph, `OptimizerGraph` + `Ema`, batch 2 x 2 samples, PDB smoke set) | 6 | trace, model sha, EMA sha **identical** |

Steady util / speed (same job, alternating base and refactored tree, `tools/design_measure/window.py smi`): AP-novo 200 steps, 34.4-35.4 ms/step both, steady 100.0 / 99.8 % vs 100.0 / 100.0 %; PXDesign 60 steps, 70.3-70.7 ms/step both (steady 94.6 / 90.8 % base vs 90.9 / 96.0 % after, a 4 s window of a loader-bound smoke: the spread is run noise, the base itself is below 98 %: open item, not caused here).

Tests (changed modules only, FINAL code, `tests/design/`): `test_training_shared` (+3 new tests: deterministic switch, `Ema` both paths, `checkpoint.load`), `test_apnovo_train`, `test_apnovo_train_race`, `test_pxdesign_train`, `test_rfd4_optim`, `test_rfd4_train`, `test_rfd4_ae_train`, `test_rfd4_data`, `test_cli_v2`, `test_boltzgen_recycle_graph_workspace`: 58 passed, 12 skipped (upstream packages / engine kernels not in that environment), 0 failed.

### How to add a trainer

Register `@trainer("model")` in `training/cli.py`; own the loop with `loop.Trainer` + `GraphCache` + `optim.Ema` / `optim.OptimizerGraph` + `checkpoint`, or wrap an upstream `main()` with `upstream.launched`. Do not write a deterministic switch, a process seed, a summary writer, an EMA or a graph cache in the model file.
