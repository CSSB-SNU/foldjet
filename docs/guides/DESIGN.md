# Design models

Connected today: **ProteinMPNN and LigandMPNN sequence scoring**, **RFD4-Proteina generation**, **RFD4-Proteina training**,
**PXDesign binder design**, **BoltzDesign1 hallucination**, **BoltzGen binder design** and **ef2inv gradient descent** (all
below). Not connected: MPNN
sequence generation (autoregressive sampling), and RFdiffusion2, Caliby and BindCraft, each measured first and left
upstream's for the reasons under "Looked at and not connected".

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
of that module's transformers on the engine's stacks, the same blocks the engine runs for Protenix folding, and takes the
samples out of one more piece of upstream's own work:

| part | blocks | the engine's stack |
|---|---|---|
| `token` | 16 | `TokenDiTStack("protenix", ...)`, the pair the sampler broadcasts over the samples taken once |
| `encoder_atom` | 4 | `AtomDiTStack("protenix", ...)` over the trunked atom pair, 32 queries x 128 keys |
| `decoder_atom` | 4 | the same |
| `encoder_pair` | 0 | no stack: upstream's own encoder, over one sample of the trunk (needs the two above) |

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

`encoder_pair` moves no blocks: it narrows the trunk single and the trunk pair back to one sample before upstream's own
encoder runs, so that pair is built once a call instead of once a sample. What comes out keeps the samples wherever they
differ -- the token representation and the atom single are built from the noisy coordinates, which are per sample -- and the
atom conditioning and the trunked atom pair come back with one sample, which is what the atom blocks take. It refuses an
input the sampler did not broadcast, and it needs `encoder_atom` and `decoder_atom`, the two parts that read what it narrows.

Needed, none of it installed by FoldJet: the upstream `pxdesign` and `protenix` packages (checked with PXDesign `0.1.0` and
`protenix v0.5.0+pxd`), the release checkpoints and the CCD cache that upstream's own first run downloads.

### Checked

H100, released weights (`pxdesign_v0.1.0`), upstream's quick-start target (PD-L1, 196 tokens, 1,250 atoms, an 80-residue
binder), `--dtype bf16`, 200 steps, one seed, the whole diffusion loop timed on the GPU:

`--N_sample` is how many designs one run draws for the target at once (upstream asks for 10,000+ in production, and the
samples share the target's conditioning, which is what the engine's hoisted pair bias exploits):

| designs (`--N_sample`) | diffusion loop, upstream | with the engine | end to end, upstream | with the engine |
|---|---|---|---|---|
| 1 | 4.19 s | 3.06 s (1.37x) | 4.66 s | 4.94 s (0.94x) |
| 4 | 6.90 s | 3.26 s (2.12x) | 7.66 s | 5.05 s (1.52x) |
| 16 | 23.26 s | 6.32 s (3.68x) | 23.76 s | 8.07 s (2.94x) |
| 64 | 91.02 s | 21.58 s (4.22x) | 91.73 s | 23.36 s (3.93x) |

End to end is featurised to written, one target in one process. Connecting the stacks costs 1.4 s of it, once a process
however many targets and designs follow -- which is the whole of the one-design row: a single design is launch-bound, and
there the engine saves nothing. It was 14.2 s until the engine stopped drawing initial values for the parameters that are
about to be replaced (the stacks are built on the meta device). The token blocks alone (no atom blocks) were 13.81 s at 16
designs and 53.84 s at 64. End to end is the prediction call plus, for the engine, the one `connect`.

Upstream's sampler does not run all the designs at once: `sample_diffusion_chunk_size` (10 by default) is how many share one
call of the diffusion module, whatever `--N_sample` is. The engine's saving is per call -- one pair bias for the designs in
it -- so that setting matters more here than upstream. 64 designs, 200 steps, the diffusion loop:

| designs a call | upstream | with the engine | |
|---|---|---|---|
| 10 (upstream's default) | 91.02 s | 21.58 s | 4.22x |
| 32 | 82.54 s | 8.54 s | 9.66x |
| 64 (one call) | 80.98 s | 6.89 s | **11.75x** (13.2x against upstream's default) |

```
foldjet design binder -- infer -i target.yaml -o out --N_sample 64 \
    --sample_diffusion_chunk_size 64 --dtype bf16
```

A larger chunk holds more of the sampler's state at once, so a long target may not take 64; upstream's own default is left
alone.

Where a step goes, 64 designs in one call of the diffusion module, the three transformer parts and then all four, measured
inside one job (200 steps each; the loop was 10.55 s and 6.89 s):

| | upstream | token, encoder_atom, decoder_atom | + encoder_pair |
|---|---|---|---|
| diffusion module | 404.3 ms | 52.26 ms | 33.98 ms |
| token transformer | 193.1 | 23.95 | 23.98 |
| atom attention encoder | 110.8 (atom transformer 96.5) | 19.50 (5.27) | 4.01 (2.47) |
| atom attention decoder | 96.9 (96.5) | 5.34 (5.01) | 2.52 (2.17) |
| diffusion conditioning | 3.2 | 3.02 | 3.02 |

What is left upstream's is the conditioning (3.0 ms) and, inside the encoder, the pair construction that `encoder_pair` now
runs once a call instead of once a sample.

On one call of each transformer with the released weights and a real step's inputs, the engine stack on its `pytorch` backend
is upstream's own block to a relative rms of 1e-6 (token), 2e-6 (encoder atom) and 1e-6 (decoder atom). The H100 kernels
(`cuda`, the default on that card) compute in bf16 whatever the input dtype, at a relative rms against upstream of 1.2e-3
(token), 1.6e-4 (encoder atom) and 1.0e-4 (decoder atom) -- so a sampling trajectory from a given seed follows a different
path, as two bf16 implementations of a diffusion sampler do, and the designs of a seed are not upstream's designs.

Not checked yet: the designs' quality against upstream's (the filtering pipeline needs AF2 and JAX), other targets and
lengths, other cards, and training.

## Design binders by hallucination (BoltzDesign1)

BoltzDesign1 ([yehlincho/BoltzDesign1](https://github.com/yehlincho/BoltzDesign1), MIT) designs a binder the other way
round from PXDesign: it holds a relaxed one-hot sequence as the optimisation parameter and descends the folding model's own
losses, so every step is a forward **and a backward** through Boltz-1's trunk. Its loop
(`boltzdesign/boltzdesign_utils.py`, `boltz_hallucination`) builds the batch once and then calls
`Boltz1.get_distogram_confidence` under grad and `total_loss.backward()` for `iters` steps; the diffusion module's outputs
are detached, so what the gradient actually crosses is the 48-block trunk and, unless `disconnect_pairformer` is set, the
4-block confidence stack. That is the hot path, and it is the engine's own block.

`foldjet.design.boltzdesign.connect` puts those stacks on `foldjet_engine.modules.pairformer.Pairformer`:

| part | blocks | where |
|---|---|---|
| `trunk` | 48 | `Boltz1.pairformer_module` |
| `confidence` | 4 | `Boltz1.confidence_module.pairformer_module` |

```python
from foldjet.design import boltzdesign

with boltzdesign.connect(model) as moved:   # model: upstream's Boltz1
    ...                                     # upstream's hallucination loop
```

BoltzDesign1 vendors Boltz-1 (`boltz` 0.4.1), and its `PairformerLayer` is the engine's `PairformerBlock` statement for
statement: the two triangle multiplications, the two triangle attentions and the pair transition, then (`no_update_s` off)
the pair-biased single attention and the single transition, each owning its residual. The leaf map is 1:1 but for two
places, both of them the layout `foldjet/models/checkpoints/converters/boltz2.py` already documents for Boltz-2:

* each gated triangle projection is one fused `Linear(c, 2c)` read as the blocks `[left | right]`, where the engine has four
  separate matrices. Those four are tied as **views** of upstream's fused parameters -- the same storage, no copy, and each
  half's gradient lands on the fused tensor through the slice;
* `attention.proj_z.0.bias`, the offset of the LayerNorm in front of the pair-bias projection, has no engine leaf and needs
  none: it reaches the logits as one constant per head on every logit of a row, and a constant shifts no softmax. It is the
  only upstream parameter the connected stack leaves without a gradient, and the outputs agree to fp32 rounding, which is the
  check that it really cancels.

Everything else is shared, nothing is copied, and only `PairformerModule.forward` is replaced: upstream's embedder, MSA
module, diffusion module, confidence heads, losses and optimiser are its own. Tokens are padded up to a bucket and the
padding masked out; the design bucket is 64, but the H100 TriMul **backward** takes whole granules of 128, so a kernel
backend buckets to 128.

Needed, none of it installed by FoldJet: BoltzDesign1's clone with its vendored `boltz` package, and the Boltz-1 release
(`boltz1_conf.ckpt`, `ccd.pkl`) its own instructions download.

### Checked

H100, the released 48-block trunk (`boltz1_conf.ckpt`), one sample, forward + backward of a scalar loss on both outputs,
median of 5 after two warm steps, against upstream's own fp32 chain on the same inputs:

```
python bench_trunk.py --blocks 48 --lengths 128 192 --repeats 5    # bd1-agent/
```

| tokens | backend | upstream | engine | | upstream peak | engine peak | rms pair | rms d_pair |
|---|---|---|---|---|---|---|---|---|
| 128 | `pytorch` | 305.6 ms | 309.5 ms | 0.99x | 26.7 GiB | 28.2 GiB | 1.6e-06 | 2.1e-03 |
| 128 | `cuda` | 305.6 ms | 330.3 ms | 0.93x | 26.7 GiB | **6.4 GiB** | 3.6e-01 | 1.2e+00 |
| 192 | `pytorch` | 616.1 ms | 647.0 ms | 0.95x | 61.9 GiB | 65.3 GiB | 1.5e-05 | 5.5e-02 |
| 192 | `cuda` | 616.1 ms | 331.1 ms | **1.86x** | 61.9 GiB | **20.3 GiB** | 4.2e-01 | 1.0e+00 |

256 tokens does not fit: upstream's trunk backward runs out of an 80 GiB card there, which is the other half of what the
kernels are worth here -- they hold the same step in 3 to 4 times less memory.

The `pytorch` backend is the engine's reference composition and it **is** upstream's, to fp32 rounding: over two released
blocks the pair agrees to 2.4e-07 and the single to 3.2e-06, and over the whole 48-block trunk to 1.6e-06 and 1.9e-05. The
gradient is the same statement amplified by the stack's own conditioning (1.0e-04 over two blocks, 2.1e-03 over 48).

The `cuda` numbers are not a kernel fault, and they are not small. Boltz-1 runs this trunk at fp32 **on purpose**:
`precision=32`, `torch.set_float32_matmul_precision("highest")`, and the triangle multiplication and both attentions cast
back to fp32 inside any autocast region. The engine's H100 Pairformer kernels are bf16. The control is upstream itself under
a bf16 autocast, on the same inputs and the same released weights:

| 48 blocks, L 128, against upstream fp32 | rms pair | rms single | rms d_pair | rms d_single |
|---|---|---|---|---|
| upstream under `autocast(bfloat16)` | 4.7e-01 | 4.0e-01 | 1.8e+00 | 1.9e+00 |
| engine `cuda` (bf16 kernels) | 3.6e-01 | 3.1e-01 | 1.2e+00 | 1.1e+00 |

So the kernels are *closer* to upstream's fp32 trunk than upstream's own cast would be -- but a relative rms of 1.1 on the
gradient means the descent direction is not upstream's. **bf16 is not a precision this trunk tolerates**, by anyone's
kernels, so the `cuda` backend is a different optimiser, not a faster one; `pytorch` is the backend that reproduces
upstream, and it is not faster. Whether the designs a bf16 hallucination finds are as good is an open question and the
measurement that would settle it (upstream's own filtering pipeline) is not run here.

Not checked: BoltzDesign1's loop end to end (this is the trunk in isolation, with synthetic trunk activations, not a
featurised target), the MSA module (4 more blocks of a different shape -- `PairWeightedAveraging` is not a Pairformer
block), the confidence stack's own timing, other lengths and cards, and the designs' quality.

## Design binders (BoltzGen)

BoltzGen ([HannesStark/boltzgen](https://github.com/HannesStark/boltzgen), MIT) designs a binder by running a Boltz-2 trunk
over the design spec (`recycling_steps` times, 4 by default) and then sampling coordinates with a fully fused, CUDA-graphed
diffusion module. Its layers *are* Boltz-2's, which the engine already has, so `foldjet.design.boltzgen.connect` puts the
trunk's two Pairformer stacks on `foldjet_engine.modules.pairformer` (`Pairformer`, `model="boltz2"`):

| part | upstream's module | blocks | the engine's stack |
|---|---|---|---|
| `trunk` | `pairformer_module` (`PairformerModule`) | 64 | `Pairformer`, `d_pair` 128, single track `d_single` 384, 16 heads |
| `token_distance` | `token_distance_module.pairformer` (`PairformerNoSeqModule`) | 2 | the same, pair only (`d_single = 0`), `d_pair` 64 |

```python
from foldjet.design import boltzgen

with boltzgen.connect(model) as moved:   # model: upstream's Boltz LightningModule
    ...                                  # upstream's trunk, now on the engine
```

or, for a whole run of upstream's CLI (it builds the models itself):

```python
boltzgen.design(["run", "target.yaml", "--output", "out", "--steps", "design"])
```

The blocks share upstream's parameter objects, so the release's weights are what run and nothing is copied, and only the
modules' `forward` is replaced: upstream's featuriser, input embedder, MSA module, recycling, diffusion sampler, inverse
folding and output files are its own. A design run swaps checkpoints half way through with `load_state_dict`, which writes
into those same parameters, so the connected stack follows the swap without re-connecting.

Two places where upstream's layout is not the engine's module tree:

* the triangle multiplication fuses each gated projection as one `Linear(c, 2c)` read as the blocks `[left | right]`, where
  the engine keeps two `Linear(c, c)`. Those two are **views** of upstream's weight (`weight[:c]`, `weight[c:]`, both
  contiguous rows), so it is still the release's storage that runs -- this is the one thing that is not literally upstream's
  own `Parameter` object;
* the single attention's pair bias is `Linear(LayerNorm(z))`, and the engine's `AttentionPairBias` builds that LayerNorm
  without a bias, because the bias adds the same constant to every logit of a head and cancels in the softmax. It is the
  only upstream leaf the connector does not map, and it is named in `boltzgen.ABSORBED` rather than skipped silently; every
  other leaf of either side must map or `engine_pairformer` raises.

Tokens are padded up to a multiple of 64 (`boltzgen.BUCKET`) before a kernel backend's blocks and the padding masked out of
every update's keys, as the folding path pads its buckets; a padded call is bit-equal to the unpadded one on the `pytorch`
backend. On a kernel backend the whole block is bf16. Upstream's pair track is bf16 too (its trunk is a bf16 autocast region
that keeps only the residual in fp32), but its **single** track is deliberately fp32 (`autocast(enabled=False)`), and the
engine's H100 block has no mixed schedule -- its triangle multiplications are bf16 by policy and its `AttentionPairBias`
takes bf16 activations or fp32 ones with fp32 parameters, not one of each. So the connector moves the single track to bf16
as well, which is the largest part of the drift measured below.

Upstream's own Pairformer is already CUDA-graphed (`pairformer_graphs=2`), and those graphs buy it 2 %: it is not
launch-bound. The engine's blocks are fast enough per launch that the same 64-block call *is*, so `connect` replays each
stack from a CUDA graph of its own once a shape repeats (`boltzgen.MAX_GRAPHS`, `CAPTURE_AFTER`; `graphs=False` turns it
off). That is where most of the saving is.

### Checked

H100, released weights (`boltzgen-1`, `boltzgen1_diverse` + `boltzgen1_adherence`), upstream's quick-start target
`example/vanilla_protein/1g13prot.yaml`, `--steps design --diffusion_batch_size 4 --devices 1 --no_subprocess`, upstream's
own defaults otherwise (`triton=on, diffusion_graph=on, pairformer_graphs=2`, cuEq kernels).

Where a design run's trunk time goes (16 designs; the first call of each module carries that module's kernel JIT, which is
why it is given separately):

| module | share of `Boltz.forward` | first call | steady per call |
|---|---|---|---|
| `structure_module.sample` (diffusion) | 32.2 % | 1,624 ms | 1,269-2,500 ms |
| `token_distance_module` | 38.3 % | 7,963 ms | 4-5 ms |
| `pairformer_module` | 13.7 % | 194 ms | 176-185 ms |
| `msa_module` | 12.5 % | 994 ms | 12-16 ms |
| `input_embedder` | 2.6 % | 531 ms | 7-15 ms |

So `pairformer_module` is the trunk's one steady cost, and the only module whose share does not collapse once the kernels
are warm. The diffusion module is a third of the time and is left alone: it is already a fused Triton + CUDA-graph rollout.

One call of each stack, released weights, a real call's inputs, B = 1 (`L` is the design's own length, padded to the bucket):

| stack | shape | upstream (bf16, triton + cuEq, its graphs) | engine `cuda`, eager | engine `cuda`, replayed |
|---|---|---|---|---|
| `pairformer_module` | 64 blocks, L 267 -> 320 | 189.8 ms | 134.2 ms (1.41x) | **63.4 ms (2.99x)** |
| `pairformer_module` | 64 blocks, L 259 -> 320 | 182.4 ms | 134.2 ms (1.36x) | **63.3 ms (2.88x)** |
| `token_distance.pairformer` | 2 blocks, L 242 -> 256 | 4.53 ms | 3.04 ms (1.49x) | -- |

Upstream's own graphs are worth 2 % to it (182.4 ms with them, 178.6 ms without), which is why the engine's are worth 2.1x.
The `triton` backend is 0.96x on the small stack and 0.54x on the trunk: on an H100 the `cuda` backend is the one to use,
and `backend="auto"` picks it (sm_90 -> `cuda`, sm_120 -> `triton`, anything else raises).

Capturing a shape costs about 0.67 s once (three warm-up passes plus the capture). With the 64-token bucket a target's
designs fall into very few padded shapes, so in a 16-design run the trunk's 16 calls were 1 first call, 2 captures and 13
replays -- a mean of 144 ms against upstream's 184 ms -- and a production run (thousands of designs) amortises the captures
away entirely. In that run `Boltz.forward` went from 2,818 ms to 2,368 ms a call (1.19x).

End to end the design step did **not** move (26.6 s against 26.5 s for 16 designs): the trunk is ~45 % of
`Boltz.forward`, `Boltz.forward` is about half the step, and the rest is the diffusion sampler, featurisation and writing,
none of which this touches. The honest summary is that the connector is a 2.9x on the trunk's Pairformer and a 1.19x on the
trunk, and that a design run is not trunk-bound enough for that to show up at the step level.

Accuracy. Against upstream's own reference composition (`use_kernels=False`, fp32, TF32 off) on released weights and a real
call's inputs, the engine's `pytorch` backend is upstream's block:

| stack | one block | the whole stack | padded |
|---|---|---|---|
| `token_distance.pairformer` (2 blocks) | rms 4.4e-08 | rms 1.19e-07 | rms 1.19e-07 (bit-equal) |
| `pairformer_module` (64 blocks), pair | rms 1.6e-08 | rms 3.99e-07 | rms 3.99e-07 (bit-equal) |
| `pairformer_module` (64 blocks), single | rms 2.1e-07 | rms 8.23e-07 | rms 8.23e-07 (bit-equal) |

With TF32 left on, which is BoltzGen's own default, the same comparison is rms 2.0e-07 (one block, pair) and 3.2e-04 (64
blocks, pair): that is the TF32 GEMM's own rounding at a different tiling, not the mapping, which is why the table above
turns it off.

The H100 kernels (`cuda`, the default on that card) compute the whole block in bf16, against upstream's default (bf16 pair,
fp32 single, cuEq + triton kernels):

| stack | pair | single |
|---|---|---|
| `token_distance.pairformer` (2 blocks) | rms 3.1e-03, max 1.0e-02 | -- |
| `pairformer_module` (64 blocks) | rms 2.6e-02, max 6.8e-02 | rms 3.5e-02, max 7.1e-02 |

Two bf16 implementations of a 64-block stack, one of which also moves the single track to bf16; a run from a given seed
therefore follows a different path and its designs are not upstream's designs.

Needed, none of it installed by FoldJet: the upstream `boltzgen` package (checked with `0.3.2`, commit 2841956) and the
release checkpoints and molecule cache that upstream's own first run downloads.

Not checked yet: the designs' quality against upstream's, other targets and lengths, other cards, the MSA module and the
inverse-folding module (neither is connected), the diffusion module (left to upstream's fused rollout), and training.

One thing the stacks do not reproduce, on purpose: upstream masks a triangle attention's keys with the **pair** mask, so at
a *masked* query row every key is masked and the softmax comes out uniform, where the engine's blocks mask the keys with the
token mask and a masked row still attends over the real ones. The two agree wherever the token mask is set -- a masked row's
value reaches no real row (the triangle multiplication zeroes its factors, the attentions drop it as a key, the transition
is elementwise) and every loss BoltzDesign1 descends masks it -- so the rows that differ are rows nothing reads. Over two
released-width blocks with a ragged mask: the whole pair 8.3e-02, the unmasked block 3.8e-07.

## Design binders by gradient descent (ef2inv, ESMFold2)

ef2inv is the ESM cookbook's `binder_design.py` ([Biohub/esm](https://github.com/Biohub/esm), MIT) driving
ESMFold2-Experimental. Like BoltzDesign1 it holds a soft sequence as the optimisation parameter, and every design step
folds the target-plus-binder complex, reads a loss off the distogram and back-propagates it into `res_type_soft`. **The
design loop needs a backward through the trunk**, and upstream's own code is where that is written down, not inferred:
`ESMFold2ExperimentalModel.forward` opens its trunk region with `torch.set_grad_enabled(res_type_soft is not None)`, and
`FoldingTrunk.forward` wraps every block in `torch.utils.checkpoint` exactly when `torch.is_grad_enabled()`. (The same
reading comes out of the kit notes in `third_party/anthropic/upstream/ef2inv/CHANGES.md`, whose two largest levers are a
backward checkpoint plan and a forward **and backward** CUDA graph of that trunk.)

The trunk is also the whole step. At a 210-token complex on an H100, on upstream's own best settings, the folding trunk's
forward and backward are about 90 % of a design step; the inputs embedder (1.7 %), the one-step diffusion sample (4.5 %)
and the confidence head (4.4 %) are all no-grad.

ESMFold2's trunk block, `PairUpdateBlock`, is a **pair-only Pairformer block with no triangle attention and no single
track**: `tri_mul_out`, `tri_mul_in`, `pair_transition`, each owning its residual (`DropoutResidual(0.0)` at inference).
That is `PairformerBlock(use_triangle_attention=False, d_single=0)`, and `foldjet.design.ef2inv.connect` puts upstream's
stacks on `foldjet_engine.modules.pairformer.Pairformer`:

| part | blocks | where |
|---|---|---|
| `trunk` | 24 (ESMFold2-Fast) / 48 (ESMFold2) | `folding_trunk` |
| `confidence` | 4 | `confidence_head.folding_trunk` |
| `lm_encoder`, `coda` | 4, 2 | the released (non-experimental) model's two extra pair stacks |

```python
from foldjet.design import ef2inv

with ef2inv.connect(model) as moved:    # model: the fork's ESMFold2ExperimentalModel
    ...                                 # upstream's design loop, now on the engine
```

**The widths.** `d_pair` is 256 and the triangle multiplication's hidden width is 256 as well, not AF3's 128:
`TriangleMultiplicativeUpdate(dim)` builds `TriangleMultiplicativeBlock(input_channels=dim, latent_channels=dim)`, so
`d_hidden == d_pair` is the released width, and the pair transition is a 4x SwiGLU (1024). That is inside the H100 TriMul
contract -- D256 is one of its training widths and `d_hidden == d_pair` is what `_hidden_ok` wants -- but only on the
Hopper port of the B200 algorithm, whose grad-enabled lengths are **the multiples of 128 up to 1024**. So the design bucket
of 64 does not reach the kernel: `ef2inv.BUCKET` is 64 for the no-grad calls and `ef2inv.GRANULE` 128 for the grad ones,
and past 1024 tokens a grad call is refused by name (`MAX_GRAD_TOKENS`) instead of raising inside the trunk. That granule
is measured in the test file, not read off the source.

Two upstream matrices are packed where the engine keeps separate ones, and both are tied as contiguous row **views** of
upstream's weight, so the release's storage is still what runs: `proj_bundle` is one `Linear(c, 4c)` whose quarters are
`left`, `right`, `left_gate`, `right_gate` (upstream splits `(signal, gate_logits)` first and chunks each in two), and the
SwiGLU's `w12` is `[silu half | gate half]`. Every other leaf is upstream's own `Parameter`; a leaf either side has and the
other does not raises. Only `FoldingTrunk.forward` is replaced, so upstream's featuriser, ESM-C features, loop, loss,
diffusion sampler and confidence head are its own.

The memory plan is a choice and it is the one that decides the speed. `connect(..., recompute=True)`, the default, keeps
upstream's per-block checkpointing; `recompute=False` keeps the activations instead and saves the backward's second
forward. The engine's blocks save less than upstream's statements do, so the trunk still fits -- at 256 tokens the whole
step holds 23 GiB instead of 3.7 -- but the peak grows with the pair area and with `num_loops` (two trunk calls per step
here), and at 384 tokens the trunk alone wants 46 GiB, so the default stays upstream's.

### Checked

H100, the fork's own `FoldingTrunk` and `ESMFold2ExperimentalModel` (`transformers` 4.57.6, the Biohub fork), 24 trunk
blocks at `d_pair` 256 (the Fast family's trunk, which is the design model's), a two-chain complex of a 150-residue target
and a 60-mer binder, one design step = forward with `res_type_soft` + backward of a distogram loss. **Weights are random**:
`biohub/ESMFold2-Experimental-Fast` is not on this machine, and the shapes, not the values, set the time. The baseline is
upstream's own best documented configuration, `set_chunk_size(None)` + `set_kernel_backend("cuequivariance")`; the
cookbook's third setting, `set_kernel_backend("fused")`, raises on this stack (`torch.addmm` dtype mismatch inside the
fused transition on the confidence head's no-grad trunk) and is not a baseline here.

The whole trunk, forward+backward, one arm per process, median of 7 after 3 warm steps:

| tokens (the grad path runs) | upstream cueq | engine, `recompute=True` | engine, `recompute=False` |
|---|---|---|---|
| 210 (-> 256) | 183.4 ms, 2.35 GiB | 183.9 ms (1.00x), **2.05 GiB** | 116.1 ms (**1.58x**), 11.6 GiB |
| 256 (-> 256) | 235.1 ms, 3.32 GiB | 181.5 ms (1.30x), **2.14 GiB** | 117.9 ms (**1.99x**), 11.6 GiB |
| 384 (-> 384) | 486.8 ms, 7.03 GiB | 188.3 ms (**2.59x**), 5.33 GiB | 152.6 ms (**3.19x**), 46.0 GiB |

The 210-token row is the 128-granule's bill: the engine runs 256 tokens' work where upstream runs 210, which is 1.49x the
pair area, and it eats the whole win. Give it a complex that is already a multiple of 128 and the same blocks are 1.30x on
upstream's memory plan and 1.99x without it. One block on its own at 256 tokens is 7.47 ms for cuEquivariance and 4.79 ms
for the engine (1.56x), 15.54 and 5.46 ms at 384 (2.84x).

End to end, one design step, median of 5 after two warm steps:

| tokens | upstream, chunk 64 | upstream cueq (stock best) | engine `recompute=True` | engine `recompute=False` |
|---|---|---|---|---|
| 210 | 694.6 ms | 374.2 ms, 3.39 GiB | 374.9 ms (1.00x), 3.70 GiB | 245.0 ms (**1.53x**), 23.1 GiB |
| 256 | -- | 449.9 ms, 4.44 GiB | 377.2 ms (1.19x), 3.73 GiB | 244.8 ms (**1.84x**), 23.3 GiB |

The trunk's share is high enough that the module ratio carries almost unchanged to the step, which is the opposite of the
BoltzGen result above. What is **not** in this step: the cookbook also runs ESM-C 6B once a fold for the language-model
features and a masked grad-enabled pass for its pseudo-perplexity loss. Neither goes through the folding trunk and neither
is touched here, so both can only lower these ratios. The feature pass was measured on the side for scale -- 6.35 B
parameters in bf16, 210 tokens, torch SDPA (this environment has neither flash-attn nor xformers, which the pinned stack
does): **45.3 ms**, which would take the 210-token step from 374 -> 245 ms (1.53x) to roughly 420 -> 290 ms (1.45x). The
pseudo-perplexity pass is a batch of masked copies with its own backward and is larger than that; it was not measured
(this `transformers`' `ESMCForMaskedLM` takes no `inputs_embeds`, so the soft-sequence pass could not be driven here).

Accuracy, against an fp64 reference written from ESMFold2's own statements (upstream's own path casts the contraction to
fp32, so it cannot be its own fp64 control). One block, 256 tokens, random weights:

| arm | forward rms | forward max | `d/dpair` rms | `d/dpair` max |
|---|---|---|---|---|
| upstream fp32, no autocast | 1.7e-06 | 1.3e-05 | 1.1e-05 | 8.5e-05 |
| upstream bf16 autocast, torch | 1.7e-02 | 1.1e-01 | 9.8e-02 | 5.9e-01 |
| upstream bf16 autocast, cuEq | 1.4e-02 | 8.0e-02 | 8.4e-02 | 5.4e-01 |
| engine `cuda` | 1.6e-02 | 9.6e-02 | 9.0e-02 | 5.5e-01 |

(the reference's own scale is 8.5 on the forward and 43.7 on the gradient; the worst parameter gradient is `norm_start.weight`
at a relative rms of 7.2e-07 in fp32, 5.6e-03 for cuEq and 6.1e-03 for the engine.) Over the whole 24-block trunk at 210
tokens the same three bf16 arms are 5.2e-01 / 4.4e-01 / 5.0e-01 on the forward (scale 36.8) and 3.7e+01 / 3.1e+01 /
3.6e+01 on `d/dpair` (scale 1877).

So the engine sits **between upstream's own two bf16 arms**, and that is the whole accuracy story: unlike Boltz-1,
ESMFold2 runs this trunk under `torch.amp.autocast("cuda", bfloat16)` on purpose, so bf16 is the model's own numerics
class, not a precision the connector imposes. The difference that remains is the residual chain -- upstream rounds the
updates to bf16 and adds them into the pair it was handed, the engine's kernels keep the whole block in bf16. At the step
level the design gradient `d loss / d res_type_soft` is 4.6e-05 rms from upstream's cuEq arm (cosine 0.9999855) where
upstream's own torch arm is 4.8e-05 from it (cosine 0.9999880): the engine's descent direction is inside upstream's own
arm-to-arm spread.

`backend="auto"` picks `cuda` on sm_90 and `triton` on sm_120 and raises on anything else; the per-module backend was
printed on every run above and was `cuda` for both triangle multiplications and the transition in all of them.

Not checked: upstream's cookbook end to end (its pinned stack -- torch 2.11, flash-attn, TransformerEngine, the esm
checkout -- is not installed here, and the design snapshot's weights are not on this machine, so this is the fork's model
classes at the released widths driven as the cookbook drives them, not `run.sh design`); the ESM-C terms; the released
48-block trunk (measured at the Fast family's 24, per block); design quality; other cards.

## Looked at and not connected

Three models were taken as far as a measurement and then left upstream's. The reasons are recorded because they are
properties of the models, not of a day's work, and the measurements are what would have to change for the answer to change.
None of them has a `foldjet.design` module.

**RFdiffusion2.** Its trunk is RoseTTAFold2-AllAtom, not a Pairformer. The triangle multiplication carries sixteen leaves,
six of them bias vectors that the engine's bias-free blocks have no slot for; `BiasedAxialAttention`, 54-60 % of the pair
block, is a different contraction over a different axis and has no engine equivalent at all. The H100 triangle-multiplication
kernel refuses `d_hidden=32`, which is the width RFdiffusion2 runs, and the engine's pytorch reference at that width is
slower than upstream's own torch implementation. RFdiffusion1 and RFantibody have no triangle multiplication in their design
models at all. Upstream also pins torch 2.4 with DGL and PyRosetta, which cannot share a process with the engine's torch.

**Caliby.** The whole release is 3.9 M parameters and all of it is `CalibyMPNN`: a small network in front of a very heavy
discrete sampler. On an H100, over a 231-residue complex with upstream's defaults, 92.8 % of a 6.80 s run is the Potts DLMC
sweep (the chroma low-complexity penalty 37.7 %, the Potts energy 12.4 %, the sweep body and its per-sweep host sync the
rest). The model runs once an input; the sampler runs five hundred times a sequence, so no setting makes the network hot --
at one sequence instead of eight the sweep is still 69.2 %. The three encoder layers are the only module the engine can
take, they map onto `mpnn.layers.EncoderLayer` leaf for leaf and agree with upstream's fp32 to 3.2e-07, and they are
**0.015 % of the run**: 231 tokens over 48 neighbours is launch-bound for the engine's kernels, which come out 0.81x
(`triton` 0.35x). The engine's MPNN family has no sm_90 build either, so on an H100 the only backend is the one this guide
calls a bug. Connecting Caliby means giving the engine a Potts sweep kernel family, which is engine work, not a connector.

**BindCraft.** 95.6 % of a 211.9 s hallucination trajectory (PD-L1, a 100-residue binder, 215 tokens) is AlphaFold2 under
JAX, and 61.2 % of it is XLA compilation, which no kernel replaces. The engine's pair kernels are genuinely faster than
AF2's at that size -- triangle multiplication 1.81x, triangle attention 1.77x, transition 1.90x on the forward -- and the
pair operations are 81.7 % of an Evoformer iteration. It still does not pay, for two independent reasons. The boundary:
`jax.dlpack` is zero-copy only outside `jit`, jax 0.6.0 has no in-`jit` device callback, and BindCraft's design step is one
`jit(value_and_grad(...))` program, so the only way out is `pure_callback` -- a host round trip that takes one triangle
multiplication's forward and backward from 1.80 ms to 52.03 ms. A step crosses it 240 times: 12.5 s against the 0.389 s
measured, 32x slower. The ceiling: even at zero boundary cost, 1.27x on an Evoformer iteration is 1.08x on the trajectory.
On top of that AF2's weights cannot be tied, only copied and reshaped, and its six bias leaves have no slot in the engine's
bias-free linears. The paying change here is a compilation cache, which has nothing to do with the engine.
