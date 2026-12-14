# Design models

Connected today: **ProteinMPNN and LigandMPNN sequence scoring**, **RFD4-Proteina generation**, **RFD4-Proteina training** and
**PXDesign binder design** (below). Not connected: MPNN sequence generation (autoregressive sampling), BoltzGen, BindCraft.

## Engine

The design modules are not in the pinned `foldjet-engine==1.0.1`. Until a release carries them, install the engine's `main`
branch over it, without touching the lock:

```bash
source tools/activate_env.sh
pip install --no-deps "foldjet-engine @ git+https://github.com/CSSB-SNU/foldjet-engine.git@main"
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

## Generate (RFD4-Proteina)

```bash
foldjet design generate binder.yaml --weights /path/to/RFD4-Proteina --out runs/binder --num 8
```

This is the upstream pipeline ([RosettaCommons/RFD4-Proteina](https://github.com/RosettaCommons/RFD4-Proteina)) with one step
replaced: the flow model's trunk runs on `RFD4Trunk`. Input YAML, sampler, autoencoder and output files are upstream's.

Needed, none of it installed by FoldJet:

- the upstream `rfd4-proteina` package and its dependencies, in the same environment as FoldJet (checked with commit `6805869` and
  `atomworks` 3.0.4);
- an engine with `RFD4Trunk`: the engine's `main` branch (the install command above);
- the `nvidia/RFD4-Proteina` weights directory (`model.safetensors`, `config.json`, ...), given with `--weights`;
- on the H100, whose kernels are compiled at first use: `CUDA_HOME` (with `nvcc`) and `CUTLASS_PATH`.

| option | meaning |
|---|---|
| `--num`, `--seed` | designs per input entry; random seed (default 0) |
| `--engine auto\|off` | `auto` (default): engine trunk, H100 and RTX 5090 only. `off`: plain upstream, with its own `torch.compile` |
| `--graph/--no-graph` | replay the engine trunk from one CUDA graph per padded shape (default on) |
| `--network-graph/--no-network-graph` | with `--graph`: replay the whole network call of a sampling step as one graph, not only the trunk. Default: on from 64 designs. A graph is captured per recycle depth and padded length (about 1 s each, 12 for the example on an H100); a replayed step takes 20.7 ms instead of 27.5 ms, so 32 designs break even (93 s against 94 s) and larger runs gain. The sampled structures differ from the trunk-only mode at the same seed (the captures draw random numbers), the network output of a replay equals the eager call |
| `--compile/--no-compile` | `torch.compile` the engine trunk's blocks (default on). Costs a few seconds at the start of a run |
| `--set key=value` | any further `rfd4-generate` override; repeatable |

With the engine, designs are padded in steps of 64 tokens, up to 512
(on the RTX 5090 one trunk call takes 8.8 ms at 192 tokens and 14.0 ms at 256); longer ones need `--engine off`. The upstream refolding
metrics are switched off (`~metrics`). Designs already present in `--out` are skipped, as upstream does.

### Checked

H100, released weights, upstream's PD-L1 binder example, 8 designs of different binder lengths (seed 0, one run each):

| | sampling | whole command |
|---|---|---|
| `--engine off`, first run (compiling) | 68 s | 94 s |
| `--engine off`, compile cache warm | 30 s | 54 s |
| engine, `--no-graph` | 34 s | 57 s |
| engine, CUDA graph | 23 s | 49 s |

The engine rows had the H100 kernel extensions already built. Atom coordinates with and without the graph are identical. The
designs are not identical to upstream's: bf16 arithmetic differs, as it does between upstream's bf16 and fp32 runs. Trunk accuracy
against upstream in fp32 on these inputs was at least as good as upstream's bf16. Design quality (refolding) was not assessed.

The table was measured without `--compile`. With it, on the same example, the rate after the first design rose from 0.51 to 0.59
designs/s and the 8-design total did not change; one trunk call went from 7.8 to 6.45 ms (256 tokens), and the trunk error against
fp32 on real inputs did not grow. Compiled and uncompiled runs give different coordinates (rounding).

With the current defaults (compile, graph, padding in steps of 64), 32 designs of the same example took 62 s of sampling and 87 s
for the whole command, against 115 s and 140 s for `--engine off` with its compile cache warm. Padding in steps of 64 instead of
128 changed little there (62 s against 63 s): a third of the designs fit the shorter shape, which has to be compiled too.

On the RTX 5090 the trunk and the graph replay are tested, the full command has not been run.

## Train (RFD4-Proteina)

```bash
foldjet design train --weights /path/to/RFD4-Proteina --data /path/to/data --out runs/train \
    --set dataloaders.num_workers=7 --set dataloaders.prefetch_factor=4 \
    --set dataloaders.train.dataloader_params.persistent_workers=true
```

Upstream's `rfd4-train` (Hydra, Lightning, optimizer, checkpoints), starting from the released weights, with three parts
replaced: the flow model's trunk runs on `RFD4Trunk` (the engine trains upstream's own parameters, so checkpoints are upstream's),
the frozen autoencoder's encoder blocks run on the engine's kernels (H100), and forward + backward of a step are replayed from
one CUDA graph. `--data` is upstream's `DATA_PATH`; `--experiment` picks the config (default
`tutorial/finetune_test_dataset`, upstream's small PLINDER subset, which loads data in the main process: hence the three
`dataloaders` settings above).

| option | meaning |
|---|---|
| `--engine auto\|off` | `off`: upstream's trunk and encoder |
| `--graph/--no-graph` | CUDA graph of forward + backward (default on) |
| `--gpus N`, `--nodes M` | one process per GPU, under `srun --ntasks-per-node=N` (flow only) |
| `--recipe pretrain\|finetune` | the paper's training stage instead of `--experiment` |
| `--init pre.ckpt` | the pretrained flow checkpoint `--recipe finetune` starts from |
| `--set key=value` | any further Hydra override of `rfd4-train`; repeatable |

A graph is captured per batch shape, recycle depth and recycle condition; batches padded to one length (upstream's default,
256) need one per depth.

### Several GPUs

`--gpus N` (and `--nodes M`) runs one process per GPU; launch it under `srun --ntasks-per-node=N`, whose tasks Lightning's SLURM
environment numbers. The processes are not wrapped in `DistributedDataParallel` (its hooks never see the graph's backward):
rank 0's parameters are broadcast at the first step, and every optimizer update averages the gradients, flattened into buckets
of 256 MiB. Upstream shards the data by rank itself. `training.n_recycle_sync=true` (both release recipes) draws the recycle
depth from the step number, so the ranks stay in step.

### The paper's recipes

`--recipe` runs a stage of RFD4-Proteina's own flow training (its Table S12) instead of a tutorial config: upstream's release
experiment, its datasets under `--data`, the paper's global batch — 512 examples per update for `pretrain`, 256 for
`finetune` — kept with the gradient accumulation the GPUs given need, and its update count. Each example is four noise
candidates (`training.exploration_k=4`), so a GPU holds four rows of one example per micro-step. Upstream's release configs
leave the run unbounded (`opt.max_epochs` 10,000,000, the paper's checkpoints taken at the count below), so the recipe sets
whole epochs of upstream's own epoch length instead.

| | `pretrain` | `finetune` |
|---|---|---|
| upstream experiment | `sota` | `sota_finetune` |
| starts from | scratch (the autoencoder of `--weights`) | `--init`, LoRA rank 32, scaling 64 |
| crop / padding | 256 tokens | 384 tokens |
| updates | 320,000 (160 epochs of 2,000) | 60,000 (60 of 1,000) |
| activation checkpointing | none (upstream's) | `low` on a card the step does not fit (see below) |
| optimizers | Muon and Adam | Muon on the adapters |

`finetune` trains PEFT adapters on the attention `to_qkv` and `to_out_node` projections. The engine's kernels read a
projection's weight tensor past the adapter's own forward, so each adapter is registered as a parametrization of the engine
layer's weight: `W + scaling * B @ A` is what the kernels take, and its gradient reaches `A` and `B` through autograd. The
first step of a run prints the global batch it is actually training with.

Fine-tuning's four rows of 384 tokens do not fit an 80 GB card with upstream's `nn.checkpointing: none`: the step graphs run
out of memory after two recycle depths, and even `--no-graph` runs out within fifty steps (the paper's H200s have 141 GB).
What a step holds is almost all pair-shaped (B x N x N x C), so the crop costs 2.25 times the pretraining stage: at four
rows the forward saves 31.6 GiB, two thirds of it the triangle multiplications' own buffers and the rest the pair
transition's, and a step peaks at 38.0 GiB (upstream's trunk saves 51.8 and peaks at 58.0 for the same step).

The recipe therefore recomputes each pair update (`nn.checkpointing=low`) when that card cannot hold the step, and keeps
upstream's setting when it can, which is faster. Recomputing changes nothing but memory and speed. Measured on an H100,
crop 384, Poisson recycles, 14 graphs captured and no eager steps in every case:

| batch rows a step | `nn.checkpointing=none` | `low` |
|---|---|---|
| 1 (`--set dataloaders.batch_size=1 --set training.exploration_k=1`) | 48.7 ms, 37.7 GiB reserved | 54.9 ms |
| 2 | 65.6 GiB reserved | |
| 4 (the recipe's own) | out of memory at step 5 | 171 ms, 46.5 GiB reserved |

`--set nn.checkpointing=<level>` wins over the recipe either way. When a capture does run out of memory, the runner drops
its graphs and falls back to eager steps rather than ending the run.

### Checked

H100, released weights, `test_dataset`, 4 examples of 256 tokens per step, median of steps 11 to 60, 7 data workers:

| | forward + backward | whole step |
|---|---|---|
| `--engine off --no-graph` | 237 ms | 310 ms |
| engine, `--no-graph` | 84 ms | 146 ms |
| engine, CUDA graph | 64 ms | 125 ms |

The encoder kernels take the step's batch preparation from 14.1 ms to 4.8 ms; against fp64 their output is off by 0.6 %
(upstream's bf16: 0.8 %). With the weights held fixed (`opt.lr=0.0`), the three modes draw the same examples, times and noise and give the same
losses within bf16 rounding; with the optimizer on, 30 steps stayed within 0.3 of each other (loss around 40 to 90).

With `--graph` the host also keeps the GPU fed between the training graphs:

- the batch is moved and prepared on a side stream, where upstream's code may read values back;
- the NaN check, gradient clip, Muon and Adam are one more CUDA graph (same math on the optimizers' own states, checkpoints
  unchanged; a NaN step is dropped by a factor 0 on the GPU instead of a host decision);
- two callbacks do the same work with far less host time (NaN check without the graph, EMA).

The first step is upstream's own (it makes the optimizer states). With gradient accumulation, or a callback that reads
gradients before the step, the optimizer step stays upstream's.

Without recycles (`n_recycle_max` 1). Same node, alternating with upstream, 7 data workers, median of steps 11 to 60: a step took **301 ms upstream and 86 ms here**,
and the GPU was idle for about 4 ms of it (41 ms before these changes). The table above is from earlier code, measured with a
synchronization after each part.
With the recycles of the released training config (`n_recycle_max` 9, Poisson, lambda 3), `exploration_k` 1, batch 4 at 256
tokens, steps 61 to 160: mean **592 ms upstream and 167 ms here** (median 577 and 118). The recycle depth changes from step to
step, so compare the means.


Gradients of one real batch against upstream in fp64 (same weights and random draws, all 558 trainable tensors): relative L2
error 2.4 % for the engine (eager and graph give the same numbers) and 2.5 % for upstream's own bf16.

With `exploration_k` 4 and up to 3 recycles, the graph run gives the same losses as eager (one graph per recycle depth and
recycle condition).

### Autoencoder training

```bash
foldjet design train --model autoencoder --weights /path/to/RFD4-Proteina --data /path/to/data --out runs/ae
```

Upstream's `rfd4-train-ae`, starting from `ae_checkpoints/rfd4_proteina_ae-ema.ckpt`; `--experiment` picks an `experiment_ae` config
(default: the tutorial on upstream's `test_dataset`). One GPU. A step is replayed from CUDA graphs, as for the flow model: the loss
(KL, structure, sequence, atom presence) is upstream's own functions; the optimizer step (clip, `GroupedMuon`, Adam, NaN skip) is one
graph; the logged metrics are computed on the GPU and read back once. On an H100 the 12 + 12 blocks run on the engine's LayerNorm
kernels (`FOLDJET_AE_ENGINE=0` switches them off), and the Muon update runs through two fused engine passes
(`FOLDJET_FUSED_OPT=0` switches them off; the Newton-Schulz iterations are upstream's code). The released recipe's
`loss.struct.atom_permutation: true` searches permutations on the host, so with it the forward and backward run without a graph.

Batch 4 x 256 tokens, one H100, the same 16 batches replayed to take the data loader out, steps 31 to 80: a step took
**147.5 ms upstream (with its `torch.compile`) and 31.4 ms here** (median 143.2 and 30.7). The GPU was busy for about 29 ms of it:
forward + backward 12.8, optimizer 16.4, EMA 1.0. The optimizer graph alone went from 25.6 to 15.4 ms through the fused passes. The data
loader is the limit with real data (7 workers).

Against upstream: the first 12 losses (no reparameterization noise) follow upstream's own step to about 1e-3 relative; the logged
metric names are the same and equal to 2e-7 at the first steps. The engine blocks against fp64 (forward and every gradient, 1 and 3
blocks) are within the error of upstream's bf16 autocast (`tests/gpu/test_rfd4_ae_train.py` in the engine). The fused Muon passes
leave the momentum buffers bit-identical to the torch-op graph and the parameters within 7e-6 (relative), through a NaN step
(`tests/design/test_rfd4_optim.py`). Training quality (a run to convergence) was not assessed; resume and several GPUs were not tried.

### Memory

Memory grows with the physical batch, `dataloaders.batch_size`, which already counts upstream's noise candidates
(`training.exploration_k`: 4 candidates of 8 examples are a batch of 32). At 256 tokens the engine needs about 4 GiB per element.
Upstream's activation checkpointing is honoured (with the released weights it is set through the bundle override, since their
config turns it off), and the engine then recomputes every trunk block:

```bash
--set ++hf_bundle_overrides.nn.checkpointing=low
```

| batch of 256 tokens, H100, peak | no checkpointing | `low` |
|---|---|---|
| 8 | 38.6 GiB | 18.0 GiB |
| 16 | 72.0 GiB | 30.9 GiB |

Losses are the same with and without it; forward + backward of 8 elements took 144 ms instead of 125 ms (eager).

Not checked yet: more than one GPU, other cards, long runs, and the quality of a trained model.

## Design binders (PXDesign)

PXDesign ([bytedance/PXDesign](https://github.com/bytedance/PXDesign), Apache-2.0) designs a binder by diffusion alone: its
release holds no trunk, only a condition embedder (1.2 M parameters, run once a design) and a Protenix diffusion module
(137.8 M) that the sampler runs `N_step` times for every batch of samples. `foldjet.design.pxdesign.connect` puts all three
of that module's transformers on the engine's stacks, the same blocks the engine runs for Protenix folding:

| part | blocks | the engine's stack |
|---|---|---|
| `token` | 16 | `TokenDiTStack("protenix", ...)`, the pair the sampler broadcasts over the samples taken once |
| `encoder_atom` | 4 | `AtomDiTStack("protenix", ...)` over the trunked atom pair, 32 queries x 128 keys |
| `decoder_atom` | 4 | the same |

```python
from foldjet.design import pxdesign

with pxdesign.connect(model) as moved:   # model: upstream's ProtenixDesign
    ...                                  # upstream's sampler, now on the engine
```

or, for a whole run of upstream's CLI (it builds the model itself):

```
foldjet design binder -- infer -i target.yaml -o out --N_sample 16 --dtype bf16
```

The blocks share upstream's parameter objects, so the release's weights are what run and nothing is copied, and only the
modules' `forward` is replaced: upstream's data pipeline, conditioning, atom pair construction, sampler and output files are
its own. Tokens are padded up to a whole tile of 128 and the padding masked out of the keys, as the folding path pads its
buckets; the atoms need no padding (the atom blocks window them themselves).

The atom blocks hoist one pair bias for all the samples of a call. Upstream builds the trunked atom pair from the reference
features, the trunk single and the trunk pair, all of which the sampler expands over the samples, so the pair it writes
repeats over them -- but as a written tensor, not as a broadcast view, so the connector checks the repetition on every call
and refuses a pair that differs between samples rather than assuming it.

Needed, none of it installed by FoldJet: the upstream `pxdesign` and `protenix` packages (checked with PXDesign `0.1.0` and
`protenix v0.5.0+pxd`), the release checkpoints and the CCD cache that upstream's own first run downloads.

### Checked

H100, released weights (`pxdesign_v0.1.0`), upstream's quick-start target (PD-L1, 196 tokens, 1,250 atoms, an 80-residue
binder), `--dtype bf16`, 200 steps, one seed, the whole diffusion loop timed on the GPU:

`--N_sample` is how many designs one run draws for the target at once (upstream asks for 10,000+ in production, and the
samples share the target's conditioning, which is what the engine's hoisted pair bias exploits):

| designs (`--N_sample`) | diffusion loop, upstream | with the engine | end to end, upstream | with the engine |
|---|---|---|---|---|
| 1 | 4.19 s | 3.03 s (1.38x) | 4.69 s | 4.84 s (0.97x) |
| 4 | 6.90 s | 3.29 s (2.10x) | 8.19 s | 5.30 s (1.55x) |
| 16 | 23.26 s | 6.70 s (3.47x) | 24.15 s | 8.93 s (2.70x) |
| 64 | 91.02 s | 22.83 s (3.99x) | 95.5 s | 26.2 s (3.65x) |

End to end is featurised to written, one target in one process. Connecting the stacks costs 1.4 s of it, once a process
however many targets and designs follow -- which is the whole of the one-design row: a single design is launch-bound, and
there the engine saves nothing. It was 14.2 s until the engine stopped drawing initial values for the parameters that are
about to be replaced (the stacks are built on the meta device). The token blocks alone (no atom blocks) were 13.81 s at 16
designs and 53.84 s at 64.

Upstream's sampler does not run all the designs at once: `sample_diffusion_chunk_size` (10 by default) is how many share one
call of the diffusion module, whatever `--N_sample` is. The engine's saving is per call -- one pair bias for the designs in
it -- so that setting matters more here than upstream. 64 designs, 200 steps, the diffusion loop:

| designs a call | upstream | with the engine | |
|---|---|---|---|
| 10 (upstream's default) | 90.65 s | 23.34 s | 3.88x |
| 32 | 82.54 s | 12.26 s | 6.73x |
| 64 (one call) | 80.98 s | 10.52 s | **7.70x** (8.62x against upstream's default) |

```
foldjet design binder -- infer -i target.yaml -o out --N_sample 64 \
    --sample_diffusion_chunk_size 64 --dtype bf16
```

A larger chunk holds more of the sampler's state at once, so a long target may not take 64; upstream's own default is left
alone.

Where a step went before (16 samples, one call of the diffusion module, 58.1 ms): token transformer 28.0 ms (48 %), atom
attention encoder 15.1 ms (26 %, of which its atom transformer 12.8), decoder 12.8 ms (22 %, of which 12.8), conditioning
1.9 ms (3 %). What is left upstream's is the pair construction of the encoder (2.3 ms) and the conditioning.

On one call of each transformer with the released weights and a real step's inputs, the engine stack on its `pytorch` backend
is upstream's own block to a relative rms of 1e-6 (token), 2e-6 (encoder atom) and 1e-6 (decoder atom). The H100 kernels
(`cuda`, the default on that card) compute in bf16 whatever the input dtype, at a relative rms against upstream of 1.2e-3
(token), 1.6e-4 (encoder atom) and 1.0e-4 (decoder atom) -- so a sampling trajectory from a given seed follows a different
path, as two bf16 implementations of a diffusion sampler do, and the designs of a seed are not upstream's designs.

Not checked yet: the designs' quality against upstream's (the filtering pipeline needs AF2 and JAX), other targets and
lengths, other cards, and training.
