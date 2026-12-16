# Design models

Connected today: **ProteinMPNN and LigandMPNN sequence scoring and sampling**, **RFD4-Proteina generation**, **RFD4-Proteina
training**, **PXDesign binder design**, **BoltzDesign1 hallucination**, **BoltzGen binder design** and **ef2inv gradient
descent** (all below). Not connected: Caliby and BindCraft, each measured first and left
upstream's for the reasons under "Looked at and not connected".

## Layout: a package per capability, the models as data

`src/foldjet/design/` is organised by **what a run does**, not by which project it came from, the way
`foldjet.modules.dense.spec` organises the folding families. A capability is a package holding a spec and one
implementation; a model is a row of that spec plus a file for whatever is genuinely its own.

| capability | package | spec rows | one implementation |
|---|---|---|---|
| binder design by hallucination | `foldjet.design.hallucination` | `bindcraft`, `boltzdesign1`, `ef2inv` | `loop.py` + `losses.py` |
| design by diffusion | `foldjet.design.generation` | `pxdesign`, `boltzgen`, `rfd4` | `driver.py` |
| sequence design | `foldjet.design.sequence` | — (the checkpoint is the model) | `core.py` |

Under all of them: `foldjet.design.readout`, the contract a design loop reads a folded structure through
(`Prediction`/`Predicted`, with `AF2Output` kept as the name it had while AlphaFold 2 was the only predictor), and
`foldjet.design.connector`, the mechanism that puts an engine stack under an upstream model's forward.

**Why hallucination is one capability.** BindCraft, BoltzDesign1 and ef2inv are the same procedure read off their own
sources: the same `pseudo = hard * onehot_STE + (1 - hard) * (soft * softmax(alpha * logits / temp) + (1 - soft) * params)`
(ef2inv runs its `soft = 1` corner), the same linear `soft`/`hard`/`step` ramps, the same `lr = 0.1 * step * ((1 - soft) +
soft * temp)`, the same rescaling of the gradient to `sqrt(live positions)` before a plain SGD step, the same two-level
`min_k` contact loss over the same per-pair cross-entropy against the distogram renormalised below a cutoff, and the same
`elu(rg - 2.38 * n ** 0.365)` hinge. What differs is data: the predictor and its bins, the alphabet, the initial draw
(normal or Gumbel), the stage table, the temperature's decay (quadratic or cosine), which terms are on and at what weight,
and whether a stage is gated on pLDDT.

**Why generation is one capability.** PXDesign, BoltzGen and RFD4-Proteina all run their own sampler in this process with
the engine installed under it, and the driver is the same six statements for all three. What the user asked —
whether "binder design by diffusion" and "backbone generation" are two things — comes out as two fields, `conditioning`
(a target to bind against, or a spec file) and `output` (a complex that already carries a sequence, or a backbone that
still needs one): no statement of the driver reads either.

**Why sequence design has no spec.** `foldjet_engine.modules.mpnn` *is* the model and the released checkpoint says which
family it is, so there is no upstream to slide the engine under (no connector) and no table of rows to write. Scoring and
sampling share `sequence/core.py` — the counted-position mask, the ligand inputs, the encoder pass and the teacher-forced
score — and keep their own files for the decode and the order average.

## Engine

The design modules are not in the pinned `foldjet-engine==1.0.1`. Until a release carries them, install the engine's `main`
branch over it, without touching the lock:

```bash
source tools/activate_env.sh
pip install --no-deps "foldjet-engine @ git+https://github.com/CSSB-SNU/foldjet-engine.git@main"
```

That install command has not been tried (the checks below used the engine sources on `PYTHONPATH`), and the other predictors
were not re-validated against that engine build.

## Connectors

The four binder-design connectors below — PXDesign, BoltzDesign1, BoltzGen and ef2inv — are one contract and four
declarations. The contract is `foldjet.design.connector`; nothing in it knows about any particular upstream:

* **the backend.** `connector.backend_for_gpu(table, ...)` takes the model's own `CUDA capability -> backend` table, so the
  cards a model runs on are that model's data and not a constant: BoltzDesign1's blocks are the H100 ones, the other three
  also run the portable Triton path on a 5090. An unmeasured card raises, naming the cards the table allows; `auto` never
  falls back.
* **the tying.** `connector.on_meta` builds the engine stack with nothing drawn, `connector.tie` makes every engine leaf
  upstream's own `Parameter`, and `connector.real` refuses a stack with anything left on the meta device. A model declares
  `connector.Leaves(whole, packed, absorbed, as_parameter)`: `whole` is the leaves that are one tensor on both sides,
  `packed` is upstream's fused `Linear(c, 2c)` (or `4c`) read as the engine's separate matrices in row order, tied as
  contiguous views of the same storage, and `absorbed` is the only way an upstream leaf may have no engine slot — a leaf
  listed there with the reason it cancels. Anything else raises by name, on either side. `as_parameter` is off for a stack
  whose gradients are descended: a view is not a leaf, so the halves are hung as plain attributes and autograd writes
  through the slice onto upstream's fused tensor.
* **the bucket.** `connector.BUCKET` is 64 and `connector.GRANULE` 128 (the H100 triangle multiplication's training
  granule, which a call that records a backward takes instead); `connector.cast_and_pad` casts the pair and the single to
  the backend's dtype, pads both token axes up to the multiple and gives back the rows it grew by, with the padding masked
  out of the keys.
* **the context.** A model declares a table of `connector.Part(name, path, build, wrap)` and its `connect` is one call of
  `connector.connected(...)`: the names it takes, a part that needs another, a part a release has not got, `{part: blocks
  moved}`, and upstream's own `forward` back in a `finally`. `connector.on_first_use` is the same for a run that builds its
  models itself.

What stays in a model's own file is what is genuinely its own: PXDesign's sample-axis narrowing and its trunked-pair
tolerance, BoltzGen's CUDA graph cache, BoltzDesign1's mask reading, ef2inv's `recompute` switch and its grad-route length
contract. `tests/design/test_connector.py` holds the contract's own tests, on toy blocks; each model's tests are unchanged.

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

## Sample (ProteinMPNN / LigandMPNN)

```bash
foldjet design sample backbone.pdb --checkpoint v_48_020.pt --num 32 --temperature 0.1 --out seqs.fa
foldjet design sample complex.cif --checkpoint ligandmpnn_v_32_010_25.pt --num 8 --chain A \
    --fix A:1-12,40 --omit XC --bias W=-1.5 --probs probs.npz
```

The original's autoregressive sampling, on the engine's modules. One encoder pass per backbone, then one decoding step per
residue: each step decides one position of every sequence of the batch from `softmax((logits + bias) / temperature)`, writes
its choice into the sequence embedding and goes on. The decoding order is random per sequence, drawn as the original draws
it (`argsort((designable + 0.0001) * |randn|)`), so the positions that are not designed come first and keep the structure's
own residue. Each finished sequence is then scored by one teacher-forced pass under its own decoding order — the original's
own `score` of a sample — and that is the `negative_log_likelihood` printed and written into the FASTA header.

| option | meaning |
|---|---|
| `--num`, `--batch` | sequences; how many are decoded at once (0: all of them, one CUDA graph) |
| `--temperature` | the original's `--sampling_temp` |
| `--chain` | design only these chains; the others are context at their own sequence. Repeatable |
| `--fix` | keep these residues: `A:1-12,40`, the file's own numbering. Repeatable |
| `--omit` | amino acids no sample may use (default `X`, as the original) |
| `--bias` | add a value to one amino acid's logits: `W=-1.5`. Repeatable |
| `--argmax` | take the most probable amino acid at every step instead of a draw |
| `--graph/--no-graph` | replay the decoding step from one CUDA graph (default on) |
| `--precision bf16\|fp32` | `fp32` is the original's arithmetic; the Triton kernels have no fp32 range, so it needs `--backend pytorch` |
| `--out`, `--probs` | the sequences as FASTA (chains split by `/`); the per-position probabilities as `.npz` |

The step runs on `[B, 1, K]` tensors: the engine's decoder preactivation kernel (`kernels/mpnn_decoder_preact`), its message
reduction (`kernels/mpnn_message`, ProteinMPNN's 48 neighbours only — LigandMPNN's 32 take the reference reduction), the
residual transition and the output head. The neighbour tables the preactivation gathers from span every position, while the
query row is the decoded one; they are updated one row per step, so a step costs `O(B·K)` and not `O(B·L)`. The whole step,
including the draw and the state writes, is captured once in a CUDA graph and replayed `L` times, with the step counter on
the device — after the capture a decode issues no host work at all.

As with `design score`, the RNG stream is not the original's: the decoding orders come from `--seed` and the amino acids from
torch's own generator, so a run never reproduces an original run sequence by sequence. Not supported: tied positions and
symmetry, membrane labels, side-chain context, PSSM biases, per-position bias tables through the CLI (the `generate` API takes
one), and `--omit` per position.

Neither MPNN command is a `foldjet.design.connector` model, and neither has anything the contract above would carry. A
connector moves an installed upstream's own modules onto engine stacks: it needs a card table, a meta build, leaves tied to
upstream's `Parameter` objects, token buckets and a `forward` swapped for the length of a context. Here there is no upstream
in the process at all — `foldjet_engine.modules.mpnn` *is* the model, the released checkpoint is loaded straight into it
(`mpnn.load_model`), the backend is the caller's `--backend` and the engine refuses a shape or card itself, and the decode
runs exact `[B, 1, K]` shapes with nothing padded.

### Checked

Released weights. Upstream is dauparas/ProteinMPNN's own `sample` and dauparas/LigandMPNN's own `sample`, imported
unmodified; for the deterministic comparison `torch.multinomial` is replaced by an argmax on both sides, and upstream is
given the decoding orders our run uses. The arithmetic comparisons run on CPU in fp32 (`--backend pytorch --precision
fp32`), where the original's arithmetic is the one to match; the speed table is the RTX 5090 and the A5000 on the default
`--backend triton`, under bf16 autocast as `design score` runs.

**The same logits give the same sequence.** `--precision fp32 --backend pytorch` (the original's arithmetic) with upstream's
own decoding order and an argmax instead of the draw: the sequence is upstream's, position for position, in every case run —
ProteinMPNN `v_48_020` on 6MRR (68 residues, every one designed) and LigandMPNN `ligandmpnn_v_32_010_25` on 1BC8 (93
residues, 406 ligand atoms), at T=0.1 over 2 decoding orders and at T=0.3 over 16, so 1088 and 1488 positions with nothing
to spare. The sampling probabilities differ from upstream's by rms 4.8e-5 / max 9.1e-4 (ProteinMPNN, T=0.1); LigandMPNN's
conditional log-probabilities by rms 2.9e-4 / max 4.1e-3.

Against a float64 run of upstream (6MRR, T=0.1), that difference is the engine's existing one and not the sampler's:

| per-position quantity, rms / max against upstream in fp64 | ours | the engine's `design score` | upstream in fp32 |
|---|---|---|---|
| sampling probabilities of the step | 4.8e-5 / 9.1e-4 | — | 2.0e-6 / 3.2e-5 |
| teacher-forced log-probabilities of the sampled sequence | 1.9e-4 / 2.7e-3 | 1.9e-4 / 2.6e-3 | 5.3e-6 / 3.1e-5 |

Both pick upstream's fp64 argmax at every position. The last row is the point: the decode is exactly as close to fp64 as the
scoring path the guide already documents, so the distance to upstream is the engine module's arithmetic, not the sampler's.
Directly: the step's own conditional log-probabilities against one teacher-forced `score_sequence` pass over the finished
sequence under the same decoding order agree to rms 5.5e-5 / max 1.2e-3 — the decode *is* the scoring path, run one position
at a time. (The test suite checks that identity on CPU with random weights, for both models.)

**The draws have the right distribution.** Many sampled sequences, upstream's decoding orders, per-position amino-acid
frequencies against upstream's, cell by cell with a pooled two-proportion z:

| | draws | cells | max abs. difference | max \|z\| | cells over 3σ (expected) | mean per-position total variation (null band) |
|---|---|---|---|---|---|---|
| ProteinMPNN, 6MRR, T=0.3 | 1024 | 546 | 0.052 | 2.94 | 0 (1.5) | 0.0243 (0.0234 ± 0.0013) |
| LigandMPNN, 1BC8, T=0.3 | 512 | 445 | 0.080 | 2.71 | 0 (1.2) | 0.0209 (0.0201 ± 0.0012) |

The null band is the mean total variation between two independent samples of that size drawn from upstream's own measured
frequencies (200 resamples): our runs sit 0.7 standard deviations from it, so the two samplers are not distinguishable at
this many draws. The sequences themselves are not upstream's — the RNG stream is not the original's.

**Under bf16 on the 5090** (`--backend triton`, the default, with the CUDA graph) the frequencies hold and the argmax does
not quite: over 16 argmax sequences with 16 different decoding orders, 98.3 % of ProteinMPNN's positions and 98.5 % of
LigandMPNN's are upstream's, the first sequence of each exactly so. That is a cascade, not a per-step error: an argmax that
flips on a near tie changes the context of every later position. Given the same context the step is as close to upstream as
the scoring path is — teacher-forced log-probabilities of the sampled sequence against upstream in fp64, rms 1.26e-2 for the
decode and 1.24e-2 for `design score`, against 2.3e-6 for upstream in fp32. The sampled frequencies are unaffected:

| bf16 | draws | cells | max \|z\| | cells over 3σ (expected) | total variation (null band) |
|---|---|---|---|---|---|
| ProteinMPNN, 6MRR, T=0.3, 5090 | 512 | 497 | 3.16 | 2 (1.3) | 0.0319 (0.0319 ± 0.0018) |
| LigandMPNN, 1BC8, T=0.3, 5090 | 256 | 407 | 2.26 | 0 (1.1) | 0.0242 (0.0286 ± 0.0018) |
| ProteinMPNN, 6MRR, T=0.3, A5000 | 512 | 496 | 3.31 | 2 (1.3) | 0.0324 (0.0319 ± 0.0018) |
| LigandMPNN, 1BC8, T=0.3, A5000 | 256 | 408 | 2.25 | 0 (1.1) | 0.0233 (0.0286 ± 0.0018) |

The A5000 agrees with the 5090 throughout: 98.6 % and 98.7 % argmax agreement with upstream, the first sequence of each
exact, teacher-forced log-probabilities 1.25e-2 rms from fp64 against `design score`'s 1.27e-2.

### Speed

`v_48_020`, `--backend triton` under bf16 autocast against upstream's own `sample` on the same featurised inputs. "Decode"
is the loop without the encoder; "per step" divides it by the residue count.

| card | input | sequences at once | upstream `sample` | ours, decode | upstream per step | ours per step | ours per step, no graph |
|---|---|---|---|---|---|---|---|
| RTX 5090 | 6MRR, 68 residues | 8 | 54.0 ms | 15.9 ms | 759 µs | 234 µs (3.2x) | 1432 µs (0.53x) |
| RTX 5090 | 6MRR, 68 residues | 32 | 59.7 ms | 17.3 ms | 763 µs | 254 µs (3.0x) | 1460 µs (0.52x) |
| RTX 5090 | 4GYT, 354 residues | 8 | 273.9 ms | 82.8 ms | 743 µs | 234 µs (3.2x) | 1426 µs (0.52x) |
| A5000 | 6MRR, 68 residues | 8 | 208.7 ms | 24.8 ms | 2930 µs | 365 µs (8.0x) | 4423 µs (0.66x) |
| A5000 | 4GYT, 354 residues | 8 | 1061.9 ms | 126.9 ms | 2887 µs | 358 µs (8.1x) | 4352 µs (0.66x) |

Upstream's step costs the same at every length and batch width because it is driven by the host: on the 5090 box one
68-residue, 8-sequence `sample` issues 24 800 kernel launches for 41 ms of GPU time and 80 ms of CPU time — about 365
launches a step, the largest items being `addmm` (1114 calls, 6.1 ms), `gather` (1396, 4.0 ms), the scatter/gather element
kernels (1258, 3.7 ms) and `cat` (1648 calls, 1.1 ms on the GPU but 2.9 ms on the host). Ours is the same shape of problem
— a step is far too small to fill the card — so the whole win is the graph: without it the engine's kernels are *slower*
than upstream (0.52x), with it they are 3.2x.

That is also why the A5000 multiplier is larger: the gap is the host, not the card. The same 24 400 launches cost upstream
2.9 ms a step there (72 ms of GPU time against 365 ms of CPU time) against 0.76 ms on the 5090 box, while our replayed step
only goes from 234 µs to 360 µs — so the whole `sample` call is 6.4x at 354 residues instead of 2.9x.

Inside one replayed step (RTX 5090, 4GYT, 8 sequences) there are 103 kernels for 235 µs of GPU time. The three engine
kernel families are 41 % of it — the decoder preactivation 37 µs, the residual transition 32 µs, the message reduction
27 µs, three calls each — the per-step gathers and scatters another 21 % (22 `index_elementwise` launches, 50 µs), and the
rest is the node-side GEMMs (6 calls, 13 µs), the output head, the draw and small element-wise work. So what is left is
the step's own plumbing, not its arithmetic: fewer, larger index operations would be the next thing to try. Several of the
decode-step shapes also have no entry in the engine's launch tables on either card
(`mpnn_decoder_preact_fwd_gemm_gather`, `mpnn_output_fwd`, the LigandMPNN context kernels) and run on the kernels' default
configurations; pre-tuning them is untried.

End to end — the whole command against upstream's whole `protein_mpnn_run.py`, same input, same counts, warm caches, on
the RTX 5090:

| input | sequences | upstream, whole command | (its sampling) | this command |
|---|---|---|---|---|
| 6MRR, 68 residues | 32, batch 8 | 1.54 s | 0.29 s | 2.58 s (2.90 s without the graph) |
| 4GYT, 354 residues | 64, batch 16 | 2.83 s | 1.35 s | 2.86 s |
| 2GFB, 3576 residues | 8, batch 4 | 8.87 s | 5.78 s | 7.68 s |

**The decode win only reaches the command on the long chain.** Both commands pay a fixed start-up — about 2.4 s here for
`import foldjet.design.mpnn_generate` and the checkpoint, against upstream's torch import — and on a 68-residue monomer
there is not enough decoding to cover it; at 354 residues it is a tie; at 3576 residues the command is 1.16x. The gap
between that and the decode's 3.2x is the rest of the run, which the graph does not touch: the encoder, the expansion of
its output to the batch, the decoding masks, and the teacher-forced scoring pass that gives every sequence its score. On
the long chain those are most of the time, and none of them have been looked at.

## Generate (RFD4-Proteina)

```bash
foldjet design generate rfd4 --spec binder.yaml --weights /path/to/RFD4-Proteina --out runs/binder --num 8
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

`foldjet design hallucinate boltzdesign1` takes `--recycles`, **default 0 as in upstream** (`--recycling_steps` 0 in
`boltzdesign.py` and the notebook; the 3 recycles of upstream's code are those of the *final structure prediction*, not of
the gradient loop). `--recycles 3` is supported: the gradient flows through every round, as upstream's `get_distogram`, and
each round is checkpointed (a 3-recycle design costs about 5.3x a 0-recycle one: four trunk passes plus the recompute). Two
things are not upstream's path, by choice:

* **Dropout.** Upstream's `boltz_hallucination` runs with `set_train=True`, so the trunk's dropout is on in every
  gradient step; this command runs the model in `eval()` (no dropout), which is also what makes a captured graph and a
  same-seed rerun reproducible.
* **Semi-greedy stage.** Upstream's default config has `semi_greedy_steps` 0 and a distogram-only step has no pLDDT for the
  greedy stage to read, so the 155 gradient iterations (30+75+45+5) are the whole design; the stage is left out.

Measured (H100, PD-L1 target 124 residues + 100-residue binder, 155 iterations, per design, final structure prediction
excluded from upstream's number): recycles 0, upstream 196.2-197.3 s (3 designs) against 23.9 s here; recycles 3,
upstream 777 s (1 design) against 126.3 s here.

Does the dropout change what is found? Same target, recycles 0, helix weight -0.3, best loss over the run (distogram-only, no ipTM exists without a structure prediction): upstream with dropout (`set_train=True`) 1.19, 3.47, 3.21 (n=3, mean 2.62); upstream in eval 2.22, 3.14, 2.93, 3.82 (n=4, mean 3.03); this command (eval) 2.88, 4.01, 3.95, 2.43, 2.03, 4.19, 4.54, 2.80 (n=8, mean 3.36, sd 0.93). The three distributions overlap and the sample is too small to separate them (the spread between designs is about 1.0); no effect of dropout on the loss reached is visible here, none is excluded.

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
generation.generate(generation.BOLTZGEN, ["run", "target.yaml", "--output", "out", "--steps", "design"])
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

Where a whole `design` step goes, as upstream's own `✓ Step design completed successfully in N s` timer measures it. 16
designs at `--diffusion_batch_size 4` is **4 batches**, so `Boltz.forward` is called 4 times, once a batch:

| section of the step | wall | share |
|---|---|---|
| `Boltz.forward` (4 calls, 2.59 s each) | 10.35 s | 57 % |
| waiting on the dataloader (featurisation, `num_workers 2`) | 3.50 s | 19 % |
| `DesignWriter.write_on_batch_end` (4 calls, 0.62 s each) | 2.50 s | 14 % |
| the rest of `predict_step` around `Boltz.forward` | 0.83 s | 5 % |
| trainer setup, barriers, epoch end | 1.00 s | 5 % |
| **the step** | **18.18 s** | |

and inside `Boltz.forward`, by GPU time (CUDA events; they overlap the writer's wall, because the launches are asynchronous
and the writer is where the stream is waited on):

| module | of `Boltz.forward` | of the step | first call | steady per call |
|---|---|---|---|---|
| `structure_module.sample` (diffusion) | 50.1 % | 32.0 % | 1,610 ms | 1,405 ms |
| `pairformer_module` | 25.4 % | **16.2 %** | 188 ms | 184 ms |
| `token_distance_module.pairformer` | 11.9 % | 7.6 % | 1,293 ms | 5.7 ms |
| `msa_module` | 6.3 % | 4.0 % | 33 ms | 46.5 ms |

So the step is not trunk-bound and never was: the diffusion rollout alone is twice the Pairformer, and a third of the step
is featurisation and writing that no kernel touches. `pairformer_module` is 16 % of it -- the one module whose cost does
not collapse once the kernels are warm, which is why it is the one worth connecting, but 16 % is the whole budget.

One call of each stack, released weights, a real call's inputs, B = 1 (`L` is the design's own length, padded to the bucket):

| stack | shape | upstream (bf16, triton + cuEq, its graphs) | engine `cuda`, eager | engine `cuda`, replayed |
|---|---|---|---|---|
| `pairformer_module` | 64 blocks, L 267 -> 320 | 189.8 ms | 134.2 ms (1.41x) | **63.4 ms (2.99x)** |
| `pairformer_module` | 64 blocks, L 259 -> 320 | 182.4 ms | 134.2 ms (1.36x) | **63.3 ms (2.88x)** |
| `token_distance.pairformer` | 2 blocks, L 242 -> 256 | 4.53 ms | 3.04 ms (1.49x) | -- |

Upstream's own graphs are worth 2 % to it (182.4 ms with them, 178.6 ms without), which is why the engine's are worth 2.1x.
The `triton` backend is 0.96x on the small stack and 0.54x on the trunk: on an H100 the `cuda` backend is the one to use,
and `backend="auto"` picks it (sm_90 -> `cuda`, sm_120 -> `triton`, anything else raises).

Capturing a shape is not free, and at small design counts it is the whole story. Three warm-up passes plus the capture cost
**0.76 s** a shape; with the 64-token bucket a target's designs fall into very few padded shapes, so a 16-design run's 16
Pairformer calls were 1 first call (420 ms), 2 captures (0.76 s each) and 13 replays (63 ms). Accounting it out against
upstream's flat 184 ms a call:

| | engine | upstream | |
|---|---|---|---|
| the 13 replayed calls | 0.82 s | 2.39 s | **-1.57 s** |
| the first call + the 2 captures | 1.94 s | 0.55 s | **+1.39 s** |
| all 16 calls | 2.76 s | 2.95 s | -0.19 s |

So the connector only starts paying for itself at about **15 Pairformer calls** -- one a design -- and a 16-design run is
right at the break-even. Past it the captures are a fixed 1.4 s and every further design saves 121 ms of Pairformer.

End to end, at 16 designs, the step got **slower**: 18.18 s upstream against 19.46 s connected (upstream's own timer:
18.6 s against 20.1 s). That is the break-even table above playing out -- the 1.57 s the replays save is spent again on the
first call and the two captures -- plus one shift the connector causes elsewhere: with `pairformer_module` off upstream's
kernels, the cuEq / Triton JIT for `d_pair` 128 is no longer paid there, and `msa_module` becomes the first module to pay
it instead (its first call goes 33 ms -> 1,225 ms, its total 0.73 s -> 2.09 s). The JIT does not grow, it moves; but the
engine's own first call and captures are new work, and at 4 batches there is nothing to amortise them over.

The ceiling, from the step split above, is the thing to hold on to. At 16 designs `pairformer_module` is 16.2 % of the
step, so even an **infinitely fast** Pairformer caps the step at 1.19x, and the measured 2.99x caps it at 1.12x -- there
was never a step-level result to be had at that count. For the step to move further, what has to get faster is the
diffusion rollout (32 %), the dataloader wait (19 %) and the writer (14 %): 65 % of the step that no Pairformer kernel
touches.

Design count changes that budget, and not in the direction the 16-design run suggests. At **48 designs** (12 batches) a
longer design pushes `token_distance_module.pairformer` off its cheap path -- 5.7 ms steady at 16 designs, **181.4 ms** at
48, as large as the 64-block trunk -- so the two connected stacks go from 17 % of the step to 31 % of it, and the captures
become a fixed 1.4 s instead of most of the budget:

| | 16 designs | | 48 designs | |
|---|---|---|---|---|
| | upstream | engine | upstream | engine |
| **the step** | **18.18 s** | **19.46 s (0.93x)** | **61.48 s** | **54.70 s (1.12x)** |
| upstream's own timer | 18.6 s | 20.1 s | 61.9 s | 55.2 s |
| `Boltz.forward`, wall | 10.35 s | 11.46 s | 38.81 s | 23.78 s (1.63x) |
| `Boltz.forward`, GPU | 11.62 s | 12.73 s | 42.39 s | 27.54 s |
| `structure_module.sample`, GPU | 5.82 s | 6.24 s | 17.24 s | 17.73 s |
| `pairformer_module`, GPU | 2.95 s | 2.76 s | 8.82 s | **4.17 s** |
| `token_distance…pairformer`, GPU | 1.38 s | 0.90 s | 10.15 s | **1.08 s** |
| `msa_module`, GPU | 0.73 s | 2.09 s | 5.02 s | 3.60 s |
| dataloader wait, wall | 3.50 s | 3.44 s | 12.27 s | 12.49 s |
| writer, wall | 2.50 s | 2.43 s | 7.57 s | 7.34 s |

Per call, steady: `pairformer_module` 181.9 -> 79.5 ms and `token_distance…pairformer` 181.4 -> 3.2 ms at 48 designs. (The
79.5 ms mean is above the 63 ms a replay costs because this run's designs span more than one padded bucket; the 3.2 ms is
the small stack's own 1.49x plus the fact that the engine's blocks never take upstream's chunked triangle-attention path,
which is what makes that stack expensive at length.)

Note what does **not** convert. The two stacks give up 15.1 s of GPU time between them, and the step only gains 6.8 s. The
diffusion rollout is unchanged (17.24 -> 17.73 s), and the dataloader wait (12.3 s) and the writer (7.3 s) are wall-clock
sections that the GPU was partly hiding under: once the GPU work shrinks, saving more of it stops buying wall time at 1:1.
That is the real ceiling, and it is below the 1.45x the share arithmetic alone would predict.

The `msa_module` row moves in both directions and is a side effect, not a result: with `pairformer_module` off upstream's
kernels, the cuEq / Triton JIT for `d_pair` 128 is no longer paid there, so `msa_module` becomes the first module to pay
it (first call 33 -> 1,225 ms at 16 designs, 204 -> 1,592 ms at 48). At 16 designs that one-time move is most of why the
step goes backwards; at 48 it is amortised and the module is in fact faster (5.02 -> 3.60 s).

The summary that is supported: 2.99x on the 64-block Pairformer call, 1.49x on the small pair-only one, **1.12x on the
whole design step at 48 designs**, and a step that goes *backwards* (0.93x) at 16 because the captures and the moved JIT
have nothing to amortise over.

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

Not checked yet: the designs' quality against upstream's, other targets and cards, the MSA module (6-12 % of
`Boltz.forward` and not connected), the inverse-folding module (not connected; the `design` step does not run it, it is its
own step), the diffusion module (left to upstream's fused rollout), and training. The step was measured at 16 and 48
designs on one target; where exactly `token_distance_module.pairformer` crosses from 5.7 ms to 181 ms, and therefore which
targets get the 1.12x and which get nothing, has not been mapped.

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

Two models were taken as far as a measurement and then left upstream's. The reasons are recorded because they are
properties of the models, not of a day's work, and the measurements are what would have to change for the answer to change.
None of them has a `foldjet.design` module.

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

## Design binders by hallucination (BindCraft, reimplemented)

BindCraft's design step is the one the section above measured and left upstream's: 95.6 % of a trajectory is
AlphaFold2 under JAX inside a single `jit(value_and_grad(...))` program, with no way to call an engine kernel from
inside it. The answer to that is not a connector but a reimplementation -- AlphaFold2-Multimer in PyTorch over the
released v3 parameters, with BindCraft's protocol on top of `torch.autograd`. That protocol is
`foldjet.design.hallucination` over its `bindcraft` spec row, plus `foldjet.design.bindcraft` for what is BindCraft's
alone (its `settings_advanced` reader, its four-stage schedule and its end-of-trajectory verdict); the network itself is
`foldjet.design.af2`.

The protocol is ColabDesign's `AfDesign` binder trajectory plus the four losses BindCraft adds as callbacks. The
parameter is `[binder_len, 20]` of logits, initialised `0.01 * normal` from numpy's generator; the sequence AF2 sees is
`pseudo = hard * onehot + (1 - hard) * (soft * softmax(logits / temp) + (1 - soft) * params)` -- the raw parameters, not
a softmax, in the `soft = 0` limit, which is what makes the first stage a "logits" stage -- with a straight-through
estimator on the one-hot. `default_4stage_multimer.json` is 50 logit steps (`soft` 0 -> 0.9), 25 more that restart
`soft` at 0 and ramp it to 1, 45 softmax steps (`temp` 1 -> 0.01, quadratically), 5 one-hot steps and 15 semigreedy
point-mutation steps: 140 steps, with a strict pLDDT > 0.65 gate after the first, third and fourth of those. The whole
optimiser is `norm_seq_grad` (rescale the gradient to `sqrt(live positions)`) followed by
`params -= 0.1 * lr_scale * grad`, `lr_scale = (1 - soft) + soft * temp`; `optax.sgd(1.0)` is the identity in between.

Each loss is one function of the AF2 outputs: `plddt`, `pae` and `i_pae`, the two `min_k` contact terms `con` and
`i_con` (with a hotspot, `i_con` swaps the roles -- the inner `min_k` runs over the binder and the outer over the
hotspot residues), BindCraft's own `helix` over the `i - j == 3` diagonal of the binder block, `rg`, `NC`, `i_ptm`,
and the two ColabDesign always sums in at weight 0, `exp_res` and `seq_ent`.

### Checked

Against a recorded JAX trajectory, not against a second implementation: the vendored BindCraft was instrumented (a
post-model callback that copies the AF2 head outputs into `aux`, nothing else) and run on PD-L1 chain A with a
100-residue binder, hotspot 56, seed 0, `num_recycles_design=1` -- it terminated clean at pLDDT 0.92 -- dumping, at 11
of its 140 steps, every head output it saw and every loss value it computed. A second short run with no hotspot and
the termini loss switched on covers the two paths the defaults never take. Feeding those same outputs to the PyTorch
losses, over 16 recorded steps:

| term | rms | max | | term | rms | max |
|---|---|---|---|---|---|---|
| `plddt` | 3.1e-08 | 5.3e-08 | | `helix` | 1.6e-07 | 4.1e-07 |
| `pae` | 1.9e-08 | 3.8e-08 | | `rg` | 1.0e-06 | 2.0e-06 |
| `i_pae` | 3.7e-08 | 7.8e-08 | | `NC` | 1.5e-06 | 3.1e-06 |
| `con` | 2.1e-07 | 4.2e-07 | | `i_ptm` | 1.9e-08 | 3.0e-08 |
| `i_con` | 2.1e-07 | 4.9e-07 | | `exp_res` | 2.8e-08 | 6.2e-08 |
| `seq_ent` | 1.7e-07 | 2.8e-07 | | **total** | **6.4e-07** | **1.7e-06** |

which is float32 round-off: every term is reproduced, none is approximate. The sequence parameterisation reproduces
the `logits`, `soft`, `hard` and `pseudo` AF2 was actually handed at every dumped step, and `norm_seq_grad` plus the
step reproduce the next step's parameters from the recorded gradient to 1e-7 -- in float32, which matters: upstream
counts the live positions from a *squared* gradient, and the entries that underflow to zero in float32 do not. Late in
the trajectory that is half the positions. The schedule is checked step for step against the `soft`/`hard`/`temp` the
JAX run logged at all 140 steps, the initial sequence against its first parameters, and the model-sampling draws
against the parameter sets it chose at all 125 gradient steps. Every loss has a `torch.autograd.gradcheck` in float64,
individually and as one weighted total.

Not reproduced: `optimise_beta` (it needs DSSP), and three things that cross the AF2 interface rather than this
module -- dropout, which of the five parameter sets a step runs, and multimer's `pssm_hard`, which puts the *hard*
sequence in the profile channels of `msa_feat` while `pseudo` goes in the one-hot ones. A single `soft_sequence`
cannot say both.

## The network: AlphaFold2-Multimer in PyTorch (`foldjet.design.af2`)

The section above needs a network. This is it: AlphaFold2-Multimer as a PyTorch module over the released multimer v3
parameters, differentiable with respect to a soft (continuous) sequence, with no JAX anywhere.

```python
from foldjet.design.af2 import AF2Multimer, binder_features, straight_through_onehot

model = AF2Multimer.from_released_params("params_model_1_multimer_v3.npz").cuda()
feats = binder_features(target_aatype=..., target_all_atom_positions=...,
                        target_all_atom_mask=..., binder_length=100, device="cuda")
soft = torch.full((215, 20), 1 / 20, device="cuda", requires_grad=True)
out = model(feats, soft_sequence=soft, hard_sequence=straight_through_onehot(soft),
            num_recycles=1, dropout=True)
out.plddt.mean().backward()           # the gradient lands on `soft`
```

**The network is OpenFold's**, vendored under `src/foldjet/design/af2/_openfold/` (Apache-2.0, commit `e938c18`,
2025-04-26; what was taken and the eight edits are in that directory's `NOTICE.md`). Writing it again would have been
writing OpenFold again: its multimer path consumes **all 330 leaves** of `params_model_1_multimer_v3.npz` with nothing
left over on either side -- 93 223 705 parameters, the release's own count -- and reproduces the JAX model to the numbers
below. FoldJet's own code is the design path on top: the feature builder, the soft-sequence input, the recycling loop,
the output contract, and the seam the engine's pair kernels plug into (`pair_ops`: 48 Evoformer, 4 extra-MSA and 2
template pair blocks, each one module holding the same five operations).

The three sequence-derived features are ColabDesign's, not AlphaFold's own pipeline's. `target_feat` is the **soft**
sequence padded from 20 to 21 classes; `msa_feat[..., 0:20]` is the soft sequence again; `msa_feat[..., 25:45]` is the
**hard** (straight-through) one, because multimer always runs `pssm_hard`; and `aatype` -- which decides what sidechains
the structure module builds -- is the argmax of the soft sequence, recomputed every call. Every other channel of
`msa_feat` is zero, the extra-MSA row is one masked-out row, and the single template is the target's structure with the
binder's rows empty. That is why `forward` takes two sequences, not one.

**How deep the MSA is, and what that decides.** A design run's `msa_feat` is **one** row (ColabDesign's `_prep_binder`
asks `_prep_features(num_seq=1)`) and the extra-MSA stack is one masked row -- but the **Evoformer sees two**, because
AlphaFold-Multimer concatenates one row per template onto the MSA before the trunk (`modules_multimer.py` line 408,
OpenFold's `template_single_embedding` branch). Both sides of the check agree on that: the dumped JAX activations are
`(2, 215, 256)` at every block, against a `(1, 215, 49)` `msa_feat`. At that depth the MSA attentions are launch-bound --
the cost is the LayerNorms, the projections and the gate, not the attention core -- and the engine's
`MSAColumnAttention` `cuda` backend refuses an MSA below 128 rows outright, its query tile being the depth. So the
backend is a function of the input, not of the card: `msa_ops.msa_depths(feats)` reports the three depths and
`msa_ops.msa_backend_for(rows)` is the rule (`pytorch` below 128 rows, `cuda` from there), with
`msa_ops.replace_msa_ops` as the seam. For a BindCraft trajectory it answers `pytorch` for both attentions, which is
what the model already runs.

Two switches exist because ColabDesign's AlphaFold is not stock AlphaFold, and BindCraft runs ColabDesign's:
`globals.mask_template_interchain` (AlphaFold restricts the template embedder to intra-chain pairs; ColabDesign's
`rm_template_ic` is off, so this port's default is no restriction) and `globals.stop_rot_gradient` (AlphaFold cuts the
gradient through the structure module's backbone rotations between layers; ColabDesign has that `stop_gradient`
commented out and BindCraft descends what comes through, so this port's default is to let it through). The second one
changes no forward value at all -- only the backward.

### Checked, against ColabDesign's own AlphaFold

The oracle is the JAX model BindCraft actually runs (ColabDesign's `modules_multimer`, float32, dropout off, the
released `model_1_multimer_v3` parameters), on the real design input: PD-L1 chain A (115 residues) plus a 100-residue
binder, hotspot 56, one template, single sequence, no recycling. Every Evoformer block's output was captured by running
the haiku model eagerly with its `layer_stack` scan replaced by a Python loop over the same parameter slices; that
rewrite is itself checked -- eager against ColabDesign's own jitted call agrees to 3.3e-04 on pLDDT and 0.020 A RMSD on
the coordinates, which is the floor any comparison can reach.

| quantity | rms | max | reference rms |
|---|---|---|---|
| Evoformer block 0, msa / pair | 2.0e-03 / 4.3e-03 | 5.8e-02 / 8.0e-02 | 13.34 / 16.69 |
| Evoformer block 11, msa / pair | 3.3e-03 / 8.0e-03 | 1.4e-01 / 1.6e-01 | 25.62 / 24.38 |
| Evoformer block 23, msa / pair | 4.7e-03 / 8.7e-03 | 1.5e-01 / 1.8e-01 | 31.97 / 27.86 |
| Evoformer block 35, msa / pair | 6.3e-03 / 1.2e-02 | 1.9e-01 / 2.8e-01 | 35.98 / 26.11 |
| Evoformer block 47, msa / pair | 7.3e-03 / 1.1e-02 | 2.4e-01 / 7.6e-01 | 20.75 / 14.69 |
| `single` | 8.1e-02 | 1.91 | 271.1 |
| `pair` | 1.1e-02 | 7.6e-01 | 14.69 |
| `distogram_logits` | 2.0e-03 | 9.9e-02 | 4.90 |
| `aligned_error_logits` | 1.9e-03 | 1.0e-01 | 4.40 |
| `plddt` (0..1) | 9.4e-05 | 3.3e-04 | 0.636 |
| `pae` (A) | 3.4e-03 | 4.2e-02 | 20.75 |
| atom37 coordinates (A), 1690 real atoms | **0.031 A RMSD** | 0.214 A | -- |

and `ptm` 0.5424236 against 0.5424119, `iptm` 0.1378880 against 0.1378758. Relative to each tensor's own rms the trunk
agrees to 1.3e-04 .. 1.5e-04 (msa) and 2.6e-04 .. 7.7e-04 (pair) and does not drift with depth; pLDDT's max deviation,
3.3e-04, is exactly the floor above. The feature builder is checked separately: `binder_features` reproduces every one
of ColabDesign's structural features for this input bit for bit (max difference 0.0).

**The gradient.** A forward that agrees is not enough: the design loop descends `d(loss)/d(soft_sequence)`. Taking mean
pLDDT as the loss and `jax.grad` on the same JAX model, against `backward()` here, over the whole `[215, 20]` gradient.
The reference matters: XLA runs an fp32 dot at TF32 on a GPU unless told otherwise, and PyTorch does not, so the JAX
gradient was taken twice, at XLA's default precision and at `jax_default_matmul_precision="highest"` -- the second is
the one computing the same arithmetic as this port.

| | rms | max | cosine | norms |
|---|---|---|---|---|
| this port vs JAX at **highest** precision | 1.2e-04 | 1.3e-03 | **0.9979** | 0.12034 vs 0.12186 |
| this port vs JAX at XLA's default (TF32) | 3.1e-04 | 4.0e-03 | 0.9863 | 0.12034 vs 0.12401 |
| *control*: JAX against JAX, the two precisions | 2.9e-04 | 4.1e-03 | 0.9882 | 0.12401 vs 0.12186 |
| this port before the `stop_rot_gradient` fix | 2.1e-03 | 2.1e-02 | 0.248 | 0.07944 vs 0.13298 |

Read the first and third rows together: **this port's gradient is closer to the JAX model than the JAX model is to
itself** run at the other matmul precision, against a gradient whose own rms is 1.9e-03. The loss itself comes out bit
for bit the same -- `0.5578859448432922` in both -- and each implementation repeats itself exactly within a process. The
last row is why `stop_rot_gradient` exists and why the backward was checked rather than assumed: the forward agreed to
3.3e-04 with the rotation gradient cut or not, and only the gradient showed the difference.

The backward runs with OpenFold's activation checkpointing on (`set_activation_checkpointing(1)`): at 215 tokens, one
plain autograd graph over 48 Evoformer blocks does not fit in 80 GiB, and with checkpointing the whole backward peaks at
3.5 GiB. JAX pays the same with `use_remat`.

### Not checked

Dropout is wired (`forward(..., dropout=True)`) and its rates and placement are AlphaFold's -- 0.15 shared row-wise on
the MSA row attention, 0.25 shared row-wise on each of the four pair operations, none anywhere else -- but it is not
checked numerically: two implementations cannot draw the same masks, so there is nothing to compare sample for sample.
Recycling beyond the first pass, the other four parameter sets, bfloat16, and speed are all unmeasured; this round was
about the forward and the gradient being right, not fast.

## The native structure core in the design commands

Every design command reads and writes structures on FoldJet's own C++ core (`foldjet.structure`: `libfjstruct_*` for the
readers, writers, CCD and serialisers; `libfjgeom_*` for cell lists, neighbour queries, SASA and hydrogen bonds), not on
gemmi, biotite or atomworks. The packages those names belong to are not imported in the default path: upstream code that
imports them by name (`import biotite...`, `import gemmi`, `atomworks...`) gets FoldJet's stand-in modules, registered
before the first upstream import (`structure.aw_compat` for RFD4, `structure.px_compat` for PXDesign,
`structure.bg_compat` for BoltzGen; BoltzGen's `generation/spec.py` row registers `bg_compat` through its `imports=`
hook). The prediction side uses the same core: `foldjet.data.featurise.cif.parse` / `write` are the native
`structure.cifdict.parse` / `write`, with no opt-in flag; the Python implementations stay as `parse_python` /
`write_python` for tests.

* **There is no silent fall-back.** `FOLDJET_NATIVE_IO=0` is the one switch that leaves the stand-ins and runs upstream's
  own packages (a debugging aid, they must be installed); `FOLDJET_COPY_FALLBACK=1` makes the token-wise coordinate copy
  (`aw_copy`) run upstream's loop. One input the native copy does not support (`CopyNotSupported`, e.g. a SAM pocket
  whose annotations are partly constant) runs upstream's token loop for that call only and warns once; it is slower
  (about 140 ms per design) and gives the same coordinates.
* **Where the libraries come from.** `bash src/foldjet/structure/_native/build.sh` (inside a CPU job) builds, for each CPU
  level (`x86-64`, `x86-64-v3`), the two libraries, `MANIFEST.json` (sha256, size, flags, compiler, source digest) and runs
  `check_portable.sh` (glibc <= 2.28). The loader picks the best level the CPU supports. A platform wheel carries them
  (`hatch_build.py` refuses a wheel whose MANIFEST does not match the files).
* **Checked.** Against the upstream implementations on corpora of real structures: the RFD4 writer on 199 PDB arrays
  (199 equal, 0 mismatches, 5 reference errors), a second corpus (69 equal, 5 mismatches, 20 reference errors), PXDesign
  and BoltzGen CIF text byte-identical to the originals on the runs checked, and the SAM end-to-end run twice with
  byte-identical CIFs and no real `biotite` / `gemmi` / `atomworks` module loaded (a guard in the smoke test).

### A deterministic CIF header

`_entry.date` and `_entry.time` of every CIF FoldJet writes are the constants `1970-01-01` and `00:00:00`
(`ENTRY_DATE` / `ENTRY_TIME` in `structure/cif_out.py`; the prediction writer takes the same). A wall-clock header made
two runs of the same seed differ in one line of every file, which defeats the seed contract below. Nothing reads these
fields as a creation time.

## One seed module, and what sample `i` is a function of

All seed handling in `foldjet.design` goes through `foldjet.utils.seed` (the module the prediction side uses too; there is
no `foldjet.design.seeding`). A scan test (`tests/design/test_seed_single_module.py`) fails on a direct `manual_seed`,
`default_rng(`, `RandomState(`, `torch.Generator(` and so on in a design source file. The API is `derive(seed, *keys)`
(SHA-256 of the typed key path), `seed_all`, `seed_context`, `sample_generator`, `sample_noise`, `sample_gumbel` and
`rng_scope`.

The contract (full text, streams, measured grades: [DESIGN_SEED.md](DESIGN_SEED.md)): **sample `i` of a run is a function
of `(seed, i)` and the inputs, not of how many samples the run asked for or how they are batched.** Noise rows, the
featuriser's numpy draws (per dataset item), decoding orders and amino-acid draws all come from `derive(seed, "sample", i,
...)`; MPNN's `sample` takes `--seed` and gives the same sequence for the same backbone whatever the batch size is.

**The one exception is BoltzGen's schedule.** Upstream defines `step_scale_schedule`, `noise_scale_schedule` and the
checkpoint split as fractions of the item count, so item `i` of a 20-design run meets a different step scale than item `i`
of a 30-design run. That is kept as upstream defines it. With one checkpoint and fixed `--step_scale` / `--noise_scale`
the schedules are constant and design `i` is byte-identical for any number of designs (20 vs 30: 0 of 20 CIFs differ).

## BoltzGen on the engine: fp32 pair stream, bf16 for training

Upstream BoltzGen runs the Pairformer's single track in fp32 and keeps the pair's residual in fp32 while its kernels
compute in bf16. The glue (`design/boltzgen.py`, `_prepare`) hands the engine blocks the same layout where the engine can
run it:

| call | pair | single | why |
|---|---|---|---|
| inference, H100 kernel backend (default) | fp32 residual stream (bf16 update-only kernels, fp32 adds, fp32 Transition) | fp32 | a bf16 pair costs 5-6x upstream's error on the real trunk; a bf16 single costs 15x on the confidence heads' input |
| training or a grad-enabled call | bf16 | fp32 | the engine's fp32 pair stream has no backward (`BackendUnsupported` otherwise) |
| `pytorch` backend, other cards | the call's own dtype | fp32 | |

`FOLDJET_BOLTZGEN_SINGLE=bf16` opts both tracks out (bf16 pair and single). The part that moves the denoiser step
(`diffusion`) is off by default (`FOLDJET_ON=diffusion` or `parts=[..., "diffusion"]` turn it on): with a bf16 residual
stream its structures came out about 7x less accurate than upstream's, and the fp32-stream variant is slower than
upstream's own step. The confidence Pairformer (`confidence`) is likewise opt-in. Mask checks: the outer-product test of a
pair mask is a host synchronisation, so the connected stacks note the disagreement on the device and raise it once when
the connection ends (`connector.check_masks`); nothing reads it inside a CUDA graph capture.

## PXDesign-d training

`foldjet design train --model pxdesign --data DIR` trains PXDesign's diffusion module on the engine (the upstream
loss, one GPU; `--data` is a set built by `design pxdesign-build-data` from CIF files or by `pxdesign-smoke-data` for a
smoke test). The recipe is the paper's (lr 5e-4, diffusion batch 8, crop 640, distogram heads, sigma < 4 mask).

* **Shape buckets.** Tokens are padded to the next multiple of 64 strictly above the real count and atoms to a fixed
  capacity of 8 per bucketed token (`design/pxdesign_pad.py`); padding atoms belong to the last (padding) token and every
  reduction over atoms or tokens is weighted by a mask that is 0 on padding (augmentation centre, rigid alignment, MSE,
  smooth LDDT, distogram), so a padded example is the same example. An example with more atoms than the capacity is left
  out and counted by the loader. A run therefore holds a handful of CUDA graphs instead of one per example; the per-example
  `label_dict` metadata is dropped so a bucket is one graph shape.
* **Capturable step.** GPU-drawn augmentation, a weighted rigid alignment by Horn's quaternion (no SVD), a distogram by
  precomputed index, a capture-safe `scatter_sum` and optional per-block activation checkpointing (upstream's
  `blocks_per_ckpt=1`) keep the micro-step free of host reads; the loader pads in its workers (3 by default) and the loop
  prefetches batches to the card.
* Seeds come from `foldjet.utils.seed` only.

## CUDA graph rules for the design models

1. **Every capture site runs under `foldjet.models.execution.own_cublas_workspace()`.** torch keeps one cuBLAS workspace
   per (handle, stream) and the first capture on a shared capture stream allocates it from that graph's private pool;
   when that graph is evicted and its pool freed, every later graph still reads and writes the block (non-finite
   coordinates, or a segmentation fault in `cuGraphLaunch`). The context manager clears the workspaces before and after
   the capture so each graph owns its own. One wrapper per site; `_Graphed._capture` of BoltzGen, the structure and trunk
   graphs of BoltzGen training, the recycle graphs and the sampler graphs all use it.
2. **A stack is wrapped by at most one graph.** BoltzGen training's recycle graphs (`DEFAULT_GRAPHS`) cover the pair
   stack only (`pairformer_module`); the MSA, token-distance and template stacks are replayed by `connect_hoisted`'s
   tensor-body graphs, and wrapping them a second time crashed (illegal memory access). Anything that turns a stack's
   graph on has to check who already owns it; the BoltzGen training loop smoke (10 steps, graph captures and replays
   counted per stack) is the check.
3. **A capture does not sync the host.** Checks that would read the device (mask comparisons, finiteness) are skipped while
   `torch.cuda.is_current_stream_capturing()` (`connector._capturing()`, safe on a host without a device) and deferred to a
   device flag read when the run ends.
4. **A graph's inputs are static tensors copied into before each replay**; a stack keeps at most `MAX_GRAPHS` captured shapes
   and only captures a shape that has come round often enough to pay for the capture.
