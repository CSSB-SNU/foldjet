# Protenix v1 fine-tuning (training script, phases 0 / 1)

`scripts/train_protenix1.py` and `src/foldjet/train/` fine-tune the FoldJet model (protenix1) with **MiniWorld's training recipe**.
The current implementation covers phase 0 (gradient and engine backward checks) and phase 1 (eager step, single GPU, gradient accumulation). The data loader (phase 2) and
the whole-step CUDA graph (phase 3) do not exist yet.

## Recipe (`foldjet.train.config.TrainConfig`)

The source is MiniWorld's `configs/miniworld/phase2a_diffusion_medium_v200_b200_joint.yaml` family, `loss/diffusion_v102_ft.yaml` and `train/default.yaml`
(not Protenix's `finetune_demo.sh`).

| Item | Value |
|---|---|
| Loss | diffusion 4.0, alpha_dna 5, alpha_rna 5, alpha_ligand 10, bond 1.0, distogram 0.03, smooth LDDT 0.0 (not implemented) |
| Optimizer | Adam(0.9, 0.95), max_lr 5e-3, min_lr 1e-4, warmup 1000, x0.95 every 5e4 steps |
| clip / EMA | grad clip 1.0, EMA 0.999 |
| Effective batch | batch 1 x grad_accum 32 x number of GPUs |
| Precision | fp32 master weights + bf16 autocast, loss in fp32 |
| recycle | drawn uniformly from 1 to 4, gradient only on the last pass |
| Diffusion | 48 augmentations, EDM P_mean -1.2, P_std 1.5, sigma_data 16 |

## Protenix recipe (`--recipe protenix`)

The default is the MiniWorld recipe above; `--recipe protenix` switches to Protenix v1's own fine-tuning recipe (`src/foldjet/train/recipes.py`; the Protenix file and line number
for each value are in `PROTENIX_REFERENCES`). Command-line flags (`--max-lr`, `--warmup-steps`, `--grad-clip`, `--weight-decay` ...) override the recipe values. Data and sampler are unchanged.

| Item | Protenix | MiniWorld (default) |
|---|---|---|
| grad clip | 10 (`configs_base.py:80`) | 1.0 |
| Adam | `torch.optim.Adam`, betas (0.9, 0.95), weight decay 1e-8 (coupled L2, not AdamW), one parameter group | same betas, weight decay 0, two groups (head / trunk) |
| Learning rate | 1e-3, warmup 2000, x0.95 every `step // 50000` (counted from step 0), no floor (`finetune_demo.sh`, `lr_scheduler.py:85-91`) | 5e-3 (usually 1e-4 on the CLI), warmup 1000, counted after warmup, floor 1e-4 |
| Loss | diffusion 4, bond 4 (=4x1), smooth LDDT 0, distogram 0.03, pLDDT/PDE/resolved 1e-4, PAE 0 (fine-tuning stage 1 of the docs table) | bond 1, pLDDT/PDE/PAE 1, no resolved |
| resolved loss | implemented (`loss/confidence.py::resolved_loss_value`), head is trained | none, head frozen |
| PAE weight 0 | the head parameters get no gradient, so they are frozen by `pae_zero_weight` (not a defect) | trained |
| Confidence targets | pLDDT neighbours = polymer Cα/C1', `<` threshold, PDE/PAE bin edges shifted by one (`targets_protenix`) | MiniWorld's way |

The loss terms of one step are printed separately on the STEP line (`diffusion bond distogram plddt pde pae resolved`).
## Warning: learning rate

`max_lr=5e-3` is the value MiniWorld uses with a **frozen trunk + a newly initialised diffusion head**. Running it with the pretrained Protenix trunk unfrozen can
destroy the weights. In the smoke run (one fixed example, warmup 0), 5e-3 made the mean loss of the first 10 steps jump by 4.5x (start 1.02 -> 4.50) and it recovered within 50 steps.
1e-4 decreased stably. For a real fine-tune, start lower with `--trunk-lr-scale` (trunk LR multiplier) or `--max-lr`.

## Dead modules

Protenix v1 has modules whose parameters are all around 1e-37 (they are skipped at inference, `engine.skip_dead_modules` in [CONFIG.md](CONFIG.md)). In training these modules must run too,
so that their parameters are trained. The training script loads the model with `config={"engine": {"skip_dead_modules": False}}`, and `prepare.enable_training` also clears the remaining `dead` flag.
Known limitation: the gradients of these 494 parameters underflow to 0 in bf16 (the dead weights themselves are 1e-37 to 1e-12, and the same holds on the pytorch backend). This is not an engine problem.

## Frozen parameters and the gradient check

One table in `src/foldjet/train/freeze.py` (`RULES`) decides which parameters training does not update. `prepare.enable_training` turns off `requires_grad`, and the optimizer does not receive
those parameters. Checkpoint keys do not change (the save / load format stays as it is). Each rule has a reason.

| Rule | Target | Reason |
|---|---|---|
| `atom_pair_unused` | `single_to_pair_cond_row/col`, `embed_pair_offsets`, `embed_pair_distances` of the input embedder and the diffusion head (the ones without `_1`, 8 per model) | `prepare` discards the atom-pair output of `_per_atom_conditioning` (AF3 discards it too). What is actually used is the `_1` side, and the converter copies one original weight into both places. Not an engine backward problem (R16 investigation: independent of the backend, the same in all 10 models) |
| `last_msa_block` | `msa_attention1`, `msa_transition` of the last MSA block (models where OPM comes first: Protenix, AF3 family, ESMFold2) | The MSA updated by the last block is discarded and never reaches the loss. The Protenix and ESMFold2 checkpoints have zeros here. The Boltz order (MSA update before OPM) does not apply |
| `experimentally_resolved` | `experimentally_resolved_ln/logits` of the confidence head | The MiniWorld recipe has no such loss (weight 0). Not frozen when the weight is non-zero (`--recipe protenix`) |
| `pae_zero_weight` | `pae_logits_ln`, `pae_logits`, `pae_inter_logits` of the confidence head | When the PAE weight is exactly 0 (`--recipe protenix`), these parameters do not reach the loss |
| `boltz2_contact_fourier` | `contact_fourier` of Boltz-2 (input and confidence re-embedding, weight and bias) | Fixed in the original (fixed Fourier features) but was being trained in FoldJet |
| `esmfold2_*` | single track of ESMFold2 (`single_*`, `single_activations`, `prev_single_embedding*` of the confidence pairformer), atom pair slots (`pair_mlp_*`, `*_1`, `embed_trunk_*_cond`, `pair_logits_projection`), contact and bond re-embedding of the confidence head | Slots that are absent in the original and that the converter filled with zeros. Training them would add capacity that the original does not have. Frozen **only when the value is exactly 0** (not frozen if a later checkpoint fills these slots) |

The gradient check (`GRAD_COVERAGE`, `scripts/train_protenix1.py`) classifies the parameters after one step. Only `none` (no gradient), `zero_live` (zero gradient of a live weight) and
`nonfinite` count as defects. The rest are classifications with a reason.

- `frozen`: the frozen parameters of the table above.
- `data_dependent`: `embed_ref_charge` and `bond_embedding`, whose gradient flows only if the example has charged atoms / shared bonds. 8ayg has neither, so the gradient is 0, and **a smoke run on 7fvu (26 charged atoms, 41 ligand bonds) gets a gradient**
  (`DATA_DEPENDENT ... gradient_flows=True` is printed).
- `underflow`: zero gradient and a weight smaller than 1e-6 times the model's typical weight (median over parameters of the maximum absolute value). The test is relative instead of an absolute 1e-30, so confidence pairformer blocks that decayed to about 1e-12 are caught too.

The template-side gradient is checked with a target that has real templates. In the FoldBench template LMDB the `7fvu_A` record of 7fvu is empty (0 templates, a fact of the data), so no template enters the batch.
For template checks use 7t9r (38 residues, 4 templates) or 8oys, and read `TEMPLATES real_templates=... real_atoms=...` in the smoke log to see whether the templates actually went in.

## Shared MSA block of RoseTTAFold3

The original RoseTTAFold3 runs one MSA module 4 times. The converter copied the same weights into `msa_stack.0 ~ 3`, and these used to be built as 4 independent copies, so in training copies 0 to 2 changed separately and copy 3
(the last block) was not trained. With `DenseSpec.msa_shared_block` (True only for RoseTTAFold3), one block is registered 4 times. The keys `msa_stack.0 ~ 3` stay in `state_dict` (checkpoint format unchanged),
and `parameters()` yields it only once, so the optimizer and EMA see one set of parameters. The inference result equals that with 4 copies (`tests/train/test_freeze.py`, comparison with the RoseTTAFold3 inference CIF).

## Engine 2.5.3: removal of the atom-block workaround in the training script

In 2.5.1 the atom-DiT `cuda` backward was broken (R20), so the training script ran `atom_blocks` on `pytorch`. It is fixed in 2.5.3 and the workaround was removed (engine default backend). The 5-step smoke passes without the workaround.

## Data

FoldJet does not import MiniWorld. The data source is `--batch-source module:callable`. The callable takes `(cfg, device)` and returns an iterator of `TrainBatch`
(`foldjet.train.data`). The adapter is provided on the MiniWorld side (the BioMolDB catalogue and LMDB paths are in MiniWorld's
`configs/miniworld/data/H100_default.yaml`).

## Running

```bash
# smoke: overfit one fixed example (FoldBench target, ground truth replaced by the model's own prediction) + gradient check + kernel table + checkpoint round trip
python scripts/train_protenix1.py --smoke --target 8ayg-assembly1 --steps 50 --warmup-steps 0 --run-dir RUN
# training
python scripts/train_protenix1.py --batch-source my_pkg.adapter:batches --steps 100000 --run-dir RUN [--ckpt X.miniworld.pt]
```

The checkpoint is saved as a native `*.miniworld.pt` (+ a `.train.pt` of the same name: optimizer, EMA, step). There is no conversion back to the `protenix1.bin.zst` format.

## Speed measurement of the three backends

`scripts/train_protenix1.py --bench` times REAL optimizer steps (trunk + diffusion + confidence, backward, gradient all-reduce, clip, Adam, EMA); it is not a finetune
(stand-in data, nothing is saved, divergence does not stop it). The same command line with `--backend pytorch | cueq | miniworld` gives the three options:

| `--backend` | what runs |
|---|---|
| `pytorch` | every engine module on its engine `pytorch` reference backend |
| `cueq` | the engine's connection to NVIDIA cuEquivariance for the classes that have it: `TriangleMultiplication`, `TriangleAttention`, `AttentionPairBias`, `TokenDiTProtenix` (forward and backward, served with the gradient enabled); `OuterProductMean`, `MSAPairWeightedAveraging`, `Transition`, `AtomDiTProtenix` and the sampler glue have no `cueq` backend and run `pytorch` (`engine.unsupported: fallback`, listed in `LOAD_REPORT`) |
| `miniworld` (default) | our kernels per module class: `cuda` on an H100 where the class has it, else `triton`, else `pytorch` |

The effective batch is `micro batch 1 x grad_accum x number of GPUs`: 256 = 32 x 8 GPUs. `--effective-batch 256` derives `grad_accum = 256 / world size` (an error if it
does not divide). Data parallelism is NOT DDP (the step runs a forward, several partial backwards and accumulates): every rank runs its own micro steps, the gradients are
summed over the ranks in a few flattened buckets (`train/dist.py`) with the micro-step scale `1 / (grad_accum x world size)` (the same loss scale as one process with that many
micro steps), then clip / Adam / EMA run replicated. Parameters are broadcast from rank 0 once. In `--bench` every micro step is a pure function of
`(--seed, global micro index)` (`train/bench.py::micro_plan`: pool example, 1-4 recycles, torch RNG seed for noise / rotations), rank `r` takes the micro steps `r, r + W, ...`:
the three backends and any GPU count see the same data stream, and a 2-rank run equals the 1-process run with twice the accumulation.

```bash
# one GPU, 30 steps x 256 micro steps (long: see the per-micro-step time below), one pool file shared by all runs
POOL=/path/to/pool.pt        # built by the first run (rank 0), loaded by every later run and rank: identical stand-in labels
for B in pytorch cueq miniworld; do
  python scripts/train_protenix1.py --bench --backend $B --effective-batch 256 --steps 30 --warmup-steps 10 --bench-pool-cache $POOL
done
# 8 GPUs: 8 x 32 = 256
for B in pytorch cueq miniworld; do
  torchrun --nproc-per-node 8 scripts/train_protenix1.py --bench --backend $B --effective-batch 256 --steps 30 --warmup-steps 10 --bench-pool-cache $POOL
done
# smoke of the plumbing: 3 steps of 2 micro steps
python scripts/train_protenix1.py --bench --backend cueq --steps 3 --grad-accum 2 --warmup-steps 1 --bench-pool-cache $POOL
```

Output (rank 0 only):

- `LOAD_REPORT`: the loader's plan and the engine modules that are not on the requested backend, with the reason.
- `ENGINE_AFTER_MICRO1` / `ENGINE_AFTER_MICRO2` / `ENGINE_FINAL`: the engine dispatch per module class from `report_observations` while the gradient is enabled.
  `selected` = the backend each module of the class is set to, `served` = host calls that ran on each backend (a refused call is served by `pytorch`), `refused` = calls the
  selected backend refused, with the reason (for example a backward the cuEquivariance op does not take). Counts are Python calls in the eager training step; nothing here
  is a kernel trace. The comparison is only honest when this table is read with the times: a class listed as `selected=cueq ... refused=...` ran `pytorch` for those calls.
- `POOL targets=... tokens=[...]`: the examples (tokens after FoldJet's featurisation).
- `BENCHSTEP it=.. wall_s=.. loss=.. lr=.. peak_gib=.. micro_steps=.. gnorm=..`: CUDA-synchronized wall time of the whole optimizer step (micro steps, all-reduce, clip, Adam, EMA).
  `micro_steps` is per optimizer step over all ranks (the effective batch); `peak_gib` is rank 0's peak allocated memory of the step. With `--profile-phases` the per-phase
  `PHASES` lines are printed too (they add synchronizations).
- `BENCH {json}`: backend, world size, grad_accum, effective batch, steps, `first_step_s` (includes first-call overheads, reported separately), mean / median / min / max over steps 2..N,
  `total_wall_s`, `micro_steps_per_s` (all ranks), `seconds_per_micro_step_per_gpu`, `tokens_per_s`, `nonfinite_steps` (counted, the run goes on), peak allocated / reserved GiB, the
  engine table, git commit, engine version and `foldjet_engine.__file__`, GPU name, and `ranks_identical` (the parameter checksum equals on every rank).

Data are STAND-INS: FoldJet's featurisation of FoldBench targets (`--bench-pool default` = 8 targets with 0.7 x N .. N tokens (size table of the featurisation, <= 4096 atoms), N = `--bench-tokens`; an example that featurises above N tokens is dropped, default 384 = MiniWorld's recipe crop
`crop.max_tokens: 384`, bucket 384; or `--bench-pool a,b,c`), the ground truth is the model's own pre-training prediction. Step time depends on the shapes, not on the label values,
but the featurisation is FoldJet's inference one (MSA bucket 1024 rows, 4 templates where the target has them, no recipe crop / sampling): the recipe uses `bucket_msa_size: 128`,
so the MSA part of a measured step is heavier than in the real run. Without `--bench-pool-cache` every process builds its own pool and the labels come from the backend being measured.

Memory (80 GB H100, 384 tokens, 48 augmentations): the 48 augmentations run in ONE diffusion forward / backward (`--augment-chunk 0`, the recipe; `--bench` has no chunk default:
a chunk of 8 slowed eager by about 60 %). `--bench` uses `--activation-checkpointing` (the pair-stack blocks are recomputed in the backward): `miniworld` fits an 80 GB card either way
(peak 68 GiB without, 17 GiB with; 5 % slower with). `pytorch` and `cueq` at chunk 0 were NOT re-measured after the chunk default was removed (their earlier numbers were taken at chunk 8
and are invalid). `--no-activation-checkpointing` / `--augment-chunk N` change the flags. Build the pool in a separate first run (`--bench-pool-cache`, one short `--steps 1`): the training numerics of a process that has just run the pool-building
inference differ by ~1 % from a fresh process (pre-existing state of the inference calls; the loaded pool does not have it).
Peak numbers in `BENCHSTEP` are wrong with `--profile-phases` (the phase timer resets the peak counters).

Planning (H100 80GB, default pool 268-384 tokens, 48 augmentations in chunks of 8, activation checkpointing, 1-4 recycles, steps 2..4 of a 4 x 4 micro-step run, 2026-11-13): seconds per micro step per GPU
`pytorch` 6.2, `cueq` 4.0, `miniworld` 2.2. A bench of 30 steps x 256 micro steps is 960 micro steps per GPU on 8 GPUs (about 100 / 65 / 36 minutes) and 7680 on one GPU (13.2 / 8.6 / 4.8 hours);
the optimizer, EMA and the gradient all-reduce add well under a second per step. `--bench` is not resumable: give the job a time limit above that.
`--micro-log` prints one `MICRO rank=.. g=.. example=.. passes=.. loss=..` line per micro step (the global index `g` is the same in a 1-process and an N-rank run).

### Whole micro step as a CUDA graph (`--step-graph`)

`--step-graph` (default off; `train/step_graph.py`) captures the WHOLE micro step (trunk recycles, diffusion forward / backward, distogram, trunk backward, the 20-step mini-rollout,
confidence forward / backward) as one CUDA graph per recycle count and replays it; the eager step stays the default and the fallback. Use it with `--bench-bucket` (one input shape; without
it every distinct shape signature is another graph, at most 8, the rest runs eager) and `--rollout-order graph` or `after` (the rollout is recorded inline in the step graph).
Gradients accumulate in place into persistent `.grad` tensors (the loop zeroes them with `zero_()`, not `set_to_none`); weights are read at every replay (pack / table builds are part of the
capture); the random numbers come from the CUDA generator of the replay (`torch.manual_seed` before a replay seeds it; measured: bitwise the eager numbers for the same seed).
Memory: the graphs share one private pool that stays reserved, on top of the eager peak (the `STEP_GRAPH` line of a `--bench` run reports captures, replays, fallbacks, pool GiB).
Measured on one H100 (stand-in pool, bucketed, activation checkpointing): `miniworld` 2.2 -> 0.95 s per micro step at 4 recycles (GPU idle 64 % -> 3 %), `cueq` and `pytorch` are GPU bound
(1.1x / 1.05x). Do not use `--profile-phases` with it (the phases are inside the graph).

### torch.compile (`--compile`)

`--compile [blocks|diffusion|all]` (default off, bare flag = `all`; `train/compile.py`) wraps the `forward` of the repeated blocks in ONE `torch.compile(dynamic=False)` function
per process: the pair-stack blocks (`PairformerBlock` of trunk / templates / confidence head, `EvoformerBlock`: `blocks`) and the diffusion transformers (`TokenDiTProtenix`,
`AtomDiTProtenix`: `diffusion`). It is meant for the `pytorch` backend (the engine modules are plain ops that Inductor fuses; the kernel backends are opaque autograd nodes).
The granularity is the block, not the recycle or the step: the micro step has host control flow (random recycle count, chunk loop, loss-part host read) that a whole-step trace would
specialise on; the blocks run on identical shapes 100+ times per step, so one graph per (class, grad mode, shape) serves all instances (nn.Module passed as an argument: 91 modules, 13 graphs).
Rules: `dynamic=False` with bucketed shapes (`--bench-bucket` / the recipe crop), `recompile_limit` 32 (past it dynamo runs a block eagerly), `triton.cudagraphs` off (the step graph is our
capture), `fallback_random` (dropout scales come from eager's RNG ops: same seed, same random numbers; CUDA-graph safe). The checkpoint wrapper (`--activation-checkpointing`) recomputes the
compiled forward (compile is applied first). Warm-up: `--bench` / training run one scale-0 micro step at the deepest recycle count before the loop (compiles the no-grad, grad / recompute, 48-sample diffusion and
1-sample rollout variants); `--bench` then runs the timed steps under `error_on_recompile`. With `--step-graph` the first capture warms up at the deepest recycle count, does a throwaway
capture (code that branches on "is the stream capturing"), and every kept capture runs under `error_on_recompile` (a failing capture falls back to eager and is reported in `STEP_GRAPH`).
`COMPILE_WARMUP seconds=..` and a final `COMPILE {...}` line (dynamo `unique_graphs`, `graph_breaks`, `recompiles`) are printed. Persist the compile caches between jobs with `TORCHINDUCTOR_CACHE_DIR` / `TRITON_CACHE_DIR`
(cold warm-up about 170 s on an H100, 20-30 s with a warm cache). Compiled regions do not update the host dispatch counters (`ENGINE_*` tables show `served=-`).

Measured (2026-11-15, one H100 80 GB, `pytorch` backend, stand-in pool 268-384 tokens bucketed to 384 / 4096 atoms, 48 augmentations, activation checkpointing, random 1-4 recycles, median over timed steps 2..N of 8-micro steps, seconds per micro step):
eager chunk 0 OOM (peak above 75 GiB, OOM at step 1); eager chunk 24 5.45 (peak 46.7 GiB); eager chunk 8 5.84 (32 GiB); eager + `--step-graph` chunk 8 5.11 (chunk 24 and 0 OOM: graph pool on top of the eager peak);
`--compile` chunk 0 2.50 (2.57 over 3 x 32 micro steps; peak 49.7 GiB); `--compile --step-graph` chunk 0 2.12 (2.23 over 3 x 32 micro steps; 4 captures, 0 fallbacks, graph pool 45 GiB on top of a 47 GiB warm-up peak).
Region choice at chunk 0: `blocks` alone OOMs (the 48-sample diffusion activations: peak above 75 GiB) and `diffusion` alone is no faster than eager (about 5.2); `all` is the one that fits and is 2x faster.
Numerics: eager is bitwise reproducible run to run; a compiled step is not (compile vs compile: step-0 gradient relative L2 1.4e-2, cosine 0.9999; eager vs compile 2.9e-2 / 0.9996), per micro step the loss
agrees to 0.2 % at 1 recycle and 1-4 % at 4 recycles. Dynamo: 13 graphs for 91 wrapped modules, 0 graph breaks, 0 recompiles after the warm-up.
`--bench-dump DIR` writes the step-0 gradients and the final parameters for run-to-run comparison; `--msa-rows N` sets the MSA rows drawn per recycle (recipe 128, default 1024).
### L768 stand-in bench

`--bench-tokens 768 --bucket-atoms 8192 --num-augment 32 --augment-chunk 0 --bench-bucket` (MiniWorld `distogram_diffusion_medium_v130_bioai_L768.yaml`: `crop.max_tokens 768`, `max_atoms 8192`; Protenix v1 fine-tuning stages 2-3: crop 768, diffusion batch 32).
`--bucket-atoms` also bounds the default pool (targets above it are skipped) and sets the length of the present-atom index of every example (`bench.FIXED_LENGTH`), so that all examples have ONE step-graph signature.
`FF_BENCH_PASSES_SEQ=1,2,3,4` (bench only) replaces the random recycle count by that cycle over the global micro index (capture-order tests); `FF_STEP_GRAPH_DEBUG=1` logs what differs when a second graph signature appears.
