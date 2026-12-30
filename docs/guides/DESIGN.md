# Design models

> **New to `foldjet design`?** Start with [DESIGN-QUICKSTART.md](DESIGN-QUICKSTART.md) or run `foldjet design models`.

Connected today (the CLI is `foldjet design models | generate | sequence score|sample | hallucinate | train MODEL`; the older verbs
`score`, `sample`, `binder`, `esm3`, `esmif1`, `mpnn-train` keep working as hidden aliases; the shared pieces are listed under
"What every design model shares"):

| capability | models |
|---|---|
| `generate` (diffusion / masked decoding) | **RFD4-Proteina** (generation and training), **PXDesign**, **BoltzGen** (inference and training), **AlphaProtein Novo** (inference and training, assumed recipe), **ESM3-open** |
| `hallucinate` (gradient through a predictor) | **BindCraft**, **BindCraft2**, **BoltzDesign1**, **ef2inv**, **ColabDesign** |
| `sequence` (fixed backbone) | **ProteinMPNN**, **LigandMPNN** (scoring, sampling, training), **ESM-IF1** |

Numbers: [../design_benchmark_results.md](../design_benchmark_results.md) (one unified table, steady and whole GPU utilisation).
Licences and weights terms: [LICENSES.md](LICENSES.md), [../../licenses/THIRD_PARTY_NOTICES.md](../../licenses/THIRD_PARTY_NOTICES.md); the seed
contract: [DESIGN_SEED.md](DESIGN_SEED.md); the `FOLDJET_*` switches: [ENV_FLAGS.md](ENV_FLAGS.md). Caliby is connected natively (see "Sequence design by Potts sampling"). Not connected: BindCraft through JAX
(BindCraft itself is reimplemented natively, see "Design binders by hallucination (BindCraft, reimplemented)"); the reasons are under "Looked at and
not connected".

## Layout: a package per capability, the models as data

`src/foldjet/models/design/` is organised by **what a run does**, not by which project it came from, the way
`foldjet.models.modules.dense.spec` organises the folding families. A capability is a package holding a spec and one
implementation; a model is a row of that spec plus a file for whatever is genuinely its own.

| capability | package | spec rows | one implementation |
|---|---|---|---|
| binder design by hallucination | `foldjet.models.design.hallucination` | `bindcraft`, `bindcraft2`, `boltzdesign1`, `ef2inv`, `mosaic`, `colabdesign` | `loop.py` + `losses.py` |
| design by diffusion | `foldjet.models.design.generation` | `pxdesign`, `boltzgen`, `rfd4` (AlphaProtein Novo and ESM3 have packages of their own: `design/apnovo`, `design/esm3`) | `driver.py` |
| sequence design | `foldjet.models.design.sequence` | — (the checkpoint is the model) | `core.py` |

Under all of them: `foldjet.models.design.shared.readout`, the contract a design loop reads a folded structure through
(`Prediction`/`Predicted`, with `AF2Output` kept as the name it had while AlphaFold 2 was the only predictor), and
`foldjet.models.design.shared.connector`, the mechanism that puts an engine stack under an upstream model's forward.

**Why hallucination is one capability.** BindCraft, BoltzDesign1 and ef2inv are the same procedure read off their own
sources: the same `pseudo = hard * onehot_STE + (1 - hard) * (soft * softmax(alpha * logits / temp) + (1 - soft) * params)`
(ef2inv runs its `soft = 1` corner), the same linear `soft`/`hard`/`step` ramps, the same `lr = 0.1 * step * ((1 - soft) +
soft * temp)`, the same rescaling of the gradient to `sqrt(live positions)` before a plain SGD step, the same two-level
`min_k` contact loss over the same per-pair cross-entropy against the distogram renormalised below a cutoff, and the same
`elu(rg - 2.38 * n ** 0.365)` hinge. What differs is data: the predictor and its bins, the alphabet, the initial draw
(normal or Gumbel), the stage table, the temperature's decay (quadratic or cosine), which terms are on and at what weight,
and whether a stage is gated on pLDDT.

**The hallucination family's shared code, and how to add a model to it.** One implementation per concern, each model supplies
only its own part: `loop.py` (relaxed-sequence parameterisation, stage schedule, SGD step, best-design tracking, `restart`),
`graph.py` (one `capture_graph`-captured step per stage shape), `losses.py`, `spec.py` (a row of data per model),
`designs.py` (N designs per process, the writer process, `design_NNNNN.npz`/`.pdb`, `summary.csv`/`json`) and
`runner.py` (what `design hallucinate MODEL` does: `Options`, the requirement checks, the procedure printout, the
writer fork + weight read-ahead + CUDA warm-up + lanes + validation hook + marks + file verification + exit code). A model
supplies (1) its row in `spec.py`, (2) a `<model>_setup(**options) -> Setup` in `targets.py` — the predictor, its feature
construction (AF2 templates, the ef2inv device complex, the Boltz featuriser), its connected engine modules and the
`report.say_backends` line — and (3) one `ModelEntry` in `runner.SETUPS` (the options it requires and how its setup is
called). The CLI in `cli.py` only declares options. Every model, `--no-graph` or not, prints
`<model>: backends: ...; Triton: none` once, before anything is timed.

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

Design modules are included in current `foldjet-engine` releases alongside the structure-prediction kernels. Run `foldjet gpu`
(or `foldjet-engine doctor` / `foldjet-engine modules`) to verify your installed engine version and kernel bundle.

## Connectors

The four binder-design connectors below — PXDesign, BoltzDesign1, BoltzGen and ef2inv — are one contract and four
declarations. The contract is `foldjet.models.design.shared.connector`; nothing in it knows about any particular upstream:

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
  out of the keys. A model whose own kernels need a larger multiple pads to it inside its forward and still publishes the
  design bucket (`pxdesign.token_tile`: the fused H100 token block does not serve a length off its 128 tile at all).
* **the context.** A model declares a table of `connector.Part(name, path, build, wrap)` and its `connect` is one call of
  `connector.connected(...)`: the names it takes, a part that needs another, a part a release has not got, `{part: blocks
- **PXDesign seed-to-seed pipelining.** The host runs ahead of the card across seeds: next-seed upload and trunk are queued during the last chunk (`ahead_last`), CIF writes and `SUCCESS_FILE` markers are deferred until the files are on disk (`settle_writers`), and host-sync points of the upstream sampler are patched out. `graph_reuse` (default on) refills the captured step in place instead of recapturing per seed. Its earlier NaN binder coordinates were a missing join in the engine: the pair-bias table of the H100 fp32 token block is built by a closure that holds the side stream it forked inside the capture, and `StaticTables.refresh()` ran that closure again eagerly, so the rebuild ran on the side stream and the copy into the graph's table read it unfinished (`bias_only_dit.cuda.side.on` now stays on the current stream outside a capture). No synchronisation is needed after the refresh.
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

The step runs on `[B, 1, K]` tensors: the decoder projection in its decoding-step form
(`PackedDecoderProjection.decode_step()` → `DecoderStepProjection`, which takes the query row and the two `[B, L, 128]`
neighbour tables as separate arguments and reaches `kernels/mpnn_decoder_preact` itself), its message reduction
(`kernels/mpnn_message`, ProteinMPNN's 48 neighbours only — LigandMPNN's 32 take the reference reduction), the
residual transition and the output head. The neighbour tables the step gathers from span every position, while the
query row is the decoded one; they are updated one row per step, so a step costs `O(B·K)` and not `O(B·L)`. The whole step,
including the draw and the state writes, is captured once in a CUDA graph and replayed once per residue, with the step
counter on the device — after the capture a decode issues no host work at all.

**The bucket.** The residues are padded up to a multiple of 64 — the package's design bucket, `connector.BUCKET`, the
number the hallucination and the binder paths pad to — before the encoder runs (`structure.bucketed`). The padding is
masked off (`residue_mask` false) and put in a chain of its own, which is exactly what MPNN already does with a residue
whose backbone is incomplete, so the neighbour search sorts it behind every real residue and no real position's neighbour
list, features or sampled residue can see it. Three further rules make the padding free rather than merely harmless:

* the decoding orders are **drawn at the structure's own length** and the padded positions appended after them, so the
  bucket moves neither the RNG stream nor a real residue's place in the order;
* the decode **steps the structure's own residue count**, not the bucket's: the padded positions are designed by nobody and
  read by nobody, so stepping over them would only cost time. The *shapes* are the bucket's, which is what the launch
  configurations and the captured graph are keyed by; the step count is the structure's;
* `design score` pads the same way, and both paths trim the padding out of every result.

What the bucket buys is a handful of shapes instead of one per input length: one tuned launch configuration and one
captured graph serve a 68-residue backbone and a 120-residue one. Measured, it is also a correctness improvement on the
A5000 — six of the encoder's launch keys at 68 residues had no table entry and ran the decorator default, and the bucketed
shapes land on tuned entries (see "What the bucket moved" below). What it does **not** buy is a cheaper capture: the
capture is once per `_Decode`, which owns the tensors the graph writes, and a `foldjet design sample` process reads one
structure, so there is nothing for a second call to share. A run whose `--num` is not a whole number of `--batch` still
captures twice, once per batch width; bucketing the batch would change which sequences come out (the draws would move), so
it is not done.

As with `design score`, the RNG stream is not the original's: the decoding orders come from `--seed` and the amino acids from
torch's own generator, so a run never reproduces an original run sequence by sequence. Not supported: tied positions and
symmetry, membrane labels, side-chain context, PSSM biases, per-position bias tables through the CLI (the `generate` API takes
one), and `--omit` per position.

Neither MPNN command is a `foldjet.models.design.shared.connector` model, and neither has anything the contract above would carry. A
connector moves an installed upstream's own modules onto engine stacks: it needs a card table, a meta build, leaves tied to
upstream's `Parameter` objects, token buckets and a `forward` swapped for the length of a context. Here there is no upstream
in the process at all — `foldjet_engine.modules.mpnn` *is* the model, the released checkpoint is loaded straight into it
(`mpnn.load_model`), the backend is the caller's `--backend` and the engine refuses a shape or card itself, and the decode
runs exact `[B, 1, K]` shapes. The one thing it does take from `connector` is the bucket (`BUCKET`, `pad_to`): what length
a kernel sees is one question for the whole package, and one answer to it is better than two.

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

| card | input | sequences at once | upstream `sample` | ours, decode | upstream per step | ours per step |
|---|---|---|---|---|---|---|
| RTX 5090 | 6MRR, 68 residues | 8 | 52.5 ms | 15.3 ms | 772 µs | 225 µs (**3.42x**) |
| RTX 5090 | 6MRR, 68 residues | 32 | 59.6 ms | 16.3 ms | 876 µs | 240 µs (**3.65x**) |
| RTX 5090 | 4GYT, 354 residues | 8 | 265.8 ms | 79.8 ms | 751 µs | 225 µs (**3.33x**) |
| RTX 5090 | 4GYT, 354 residues | 16 | 276.5 ms | 81.6 ms | 781 µs | 231 µs (**3.39x**) |
| RTX 5090 | 2GFB, 3464 residues | 4 | 2610.5 ms | 768.6 ms | 754 µs | 222 µs (**3.40x**) |
| A5000 | 6MRR, 68 residues | 8 | 214.4 ms | 24.4 ms | 3152 µs | 359 µs (**8.78x**) |
| A5000 | 6MRR, 68 residues | 32 | 227.4 ms | 24.7 ms | 3344 µs | 363 µs (**9.22x**) |
| A5000 | 4GYT, 354 residues | 8 | 1065.8 ms | 113.1 ms | 3011 µs | 320 µs (**9.42x**) |
| A5000 | 4GYT, 354 residues | 16 | 1094.8 ms | 113.9 ms | 3093 µs | 322 µs (**9.61x**) |
| A5000 | 2GFB, 3464 residues | 4 | 10127.7 ms | 1043.6 ms | 2924 µs | 301 µs (**9.70x**) |

Median of seven timing rounds after three warm-up rounds, engine `integrate-0`. Both sides are given the same structure
and timed on the decoding alone: ours is the captured step replayed `L` times, with `restart` — the decoding masks,
rebuilt once a batch, 0.07 ms on the 5090 and 0.27 ms on the A5000 — measured separately and subtracted. The spreads are
tight on both sides (ours within 0.1 % of its median at every cell bar one; upstream within 1 %).

Without the graph the engine's kernels are *slower* than upstream — 1432 µs a step at 68 residues on the 5090 against
upstream's 759, and 4423 against 2930 on the A5000, the last row-wise measurement of that column. The whole win is the
capture, which is why this table and the end-to-end one move together.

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
the step's own plumbing, not its arithmetic: fewer, larger index operations are what is left to try. Three of them went
when the step stopped re-gathering each layer's node row for the sequence table — the row the layer below has already
written is the one the layer read — 2.2 to 3.4 % of a step (204 → 198 µs at `B = 4`, 3576 residues; 226 → 221 µs at
`B = 16`, 354; 217 → 210 µs at `B = 8`, 68).

The engine has since tuned `mpnn_decoder_preact_fwd_gemm_gather` and the step's `mpnn_output_fwd` key on both cards
(`GROUPS=2`: 1.6-1.7x on the whole captured step).

### What the bucket moved

A launch key is a *row bucket* (`_shape_key.BOTH_ROWS`, flooring at 128) or a *length bucket*
(`_shape_key.TOKEN_SHAPES`, flooring at 128) plus the exact width axes, so padding to 64 does not move every key — it
moves the ones whose rung the padding crosses. Measured, with `PYTHONWARNINGS=always` reading off the table misses the
engine already warns about:

| card | input | keys with no table entry, unpadded | bucketed |
|---|---|---|---|
| 5090 | 6MRR 68 → 128 | none | none |
| 5090 | 4GYT 354 → 384 | none | `mpnn_backbone_atoms`, `mpnn_knn_select` at `float32\|M=384` |
| 5090 | 2GFB 3464 → 3520 | none | none |
| A5000 | 6MRR 68 → 128 | **nine**, six of them in the encoder's edge path | three (all three untuned at every length) |
| A5000 | 4GYT 354 → 384 | three | three (two of them re-rung, 256 → 384) |
| A5000 | 2GFB 3464 → 3520 | three | the same three |

So on the A5000 the bucket *removed* six misses at 68 residues — the tables hold the rungs a 128-row call lands on and
not the ones a 68-row call lands on. Every remaining miss was then pre-tuned over the real `generate` call on both cards
and merged as additions only (the pretuner re-times any key no shard of the run holds, which would move measured cells,
so the records are filtered to the ones the table does not have before the merge):

| card | family | added | changed | version |
|---|---|---|---|---|
| 5090 | `mpnn_edge_features` | 2 | 0 | 8 → 9 |
| 5090 | `mpnn_edge_tail` | 1 | 0 | 7 → 8 |
| 5090 | `mpnn_message` | 2 | 0 | 5 → 6 |
| A5000 | `mpnn_decoder_preact` | 4 | 0 | 6 → 7 |
| A5000 | `mpnn_edge_features` | 6 | 0 | 4 → 5 |
| A5000 | `mpnn_node_message` | 1 | 0 | 4 → 5 |
| A5000 | `mpnn_transition` | 2 | 0 | 4 → 5 |

Two of those are not about the bucket at all but about the **batch** width: `mpnn_message_fwd_gemm_gelu_reduce` is keyed
on `B · 48` rows, so `--num 32` and `--num 64` without `--batch` (the CLI's default, "all of them") reach `M=1024` and
`M=2048`, which the guide's own `--batch 8` / `--batch 16` runs never do. After the merge **no input of either card
reports a miss**, at the guide's widths or at the default one.

### What the bucket does to the numbers

Two things are exactly equal and one is not, and the difference between them is the whole of it.

**The features are exactly equal.** Encoding the same backbone padded and unpadded, in the same process, and comparing
the real rows: the **neighbour indices agree exactly** in every case, on both cards, on both backends — 68 → 128,
93 → 128, 354 → 384, 3464 → 3520 — and no padded row ever appears in a real position's list. The masking does what it
does for a residue with an incomplete backbone, which is what it was asked to do.

**The `pytorch` / `fp32` path gives the same sequences, exactly.** 6MRR, 4GYT, 2GFB and 1BC8 under
`--argmax --seed 0 --backend pytorch --precision fp32 --no-graph`: every sequence byte-identical, the largest difference
anywhere in the output 1.2e-7 on a `negative_log_likelihood`.

**The `triton` / bf16 path moves a handful of positions, because the launch configuration moves with the shape.** A key
that changes rung selects a different tile, a different tile sums the neighbours in a different order, and a bf16 sum in
a different order is a different number. So padded-against-unpadded is not a fair test of the padding — the two runs are
*keyed to different kernels on purpose* — and what it measures is the retune, not the bucket. With the tables as they now
stand, against the branch head:

| card | input | sequences | positions moved |
|---|---|---|---|
| 5090 | 6MRR 68 → 128 | identical | 0 / 544 |
| 5090 | 1BC8 93 → 128 | identical | 0 / 744 |
| 5090 | 4GYT 354 → 384 | differ | 64 / 2832 (2.3 %) |
| 5090 | 2GFB 3464 → 3520 | differ | 12 / 13856 (0.09 %) |
| A5000 | 4GYT 354 → 384 | identical | 0 / 2832 |
| A5000 | 2GFB 3464 → 3520 | identical | 0 / 13856 |
| A5000 | 6MRR 68 → 128 | differ | 1 / 544 (0.18 %) |
| A5000 | 1BC8 93 → 128 | differ | 3 / 744 (0.40 %) |

The pattern is the mirror image on the two cards, which is itself the answer: a cell is identical exactly where the two
runs happen to land on the same launch configuration. And the positions that move are ties. The A5000's single 6MRR
flip has a **gap of exactly 0.000 between the first and the second log-probability** — two amino acids the model calls
equally likely, decided by the last bit of a bf16 sum. Measured in the model's own log-probabilities, the median gap at
an unmoved designed position is 0.70-0.96 nats and at a moved one it is zero.

So the bucket is byte-identical where the kernels are identical and accurate everywhere else, which is the standard this
repository holds a kernel to (rms and max against a higher-precision reference, not bit-identity). What it is *not* is a
change a user can ignore: a bf16 run of a bucketed build will not reproduce a bf16 run of an unbucketed one position for
position at some lengths, and that is recorded here rather than smoothed over.

### End to end

**Every cell in this section is ProteinMPNN** (`v_48_020`) against upstream's whole `protein_mpnn_run.py`, same input,
same counts, warm caches and warm bytecode; median of five runs with the spread, `--backend triton`, the CUDA graph on.
LigandMPNN has its own table below, and a different story.

| ProteinMPNN, RTX 5090 | sequences | upstream, whole command | (its sampling) | this command | | ours, the decode loop alone |
|---|---|---|---|---|---|---|
| 6MRR, 68 → 128 residues | 32, batch 8 | 1.505 s (1.490-1.585) | 0.29 s | 1.355 s (1.343-1.396) | **1.11x** | 0.014 s |
| 4GYT, 354 → 384 residues | 64, batch 16 | 2.787 s (2.768-2.793) | 1.36 s | 1.596 s (1.591-1.624) | **1.75x** | 0.311 s |
| 2GFB, 3464 → 3520 residues | 8, batch 4 | 8.532 s (8.461-8.603) | 5.79 s | 2.676 s (2.667-2.756) | **3.19x** | 1.415 s |

Six runs of each, the first discarded as the cold one; the five that remain are within 20 ms of each other on both sides.
`--num 64` *without* `--batch` — the CLI's own default, the whole batch at once — is 1.875 s at 354 residues rather than
2.076 s, so the guide's `--batch 16` is not the fastest way to run it.

Each change in turn, same runs (the three ratios above are the last column):

| 5090, seconds | 6MRR 32/8 | 4GYT 64/16 | 2GFB 8/4 |
|---|---|---|---|
| upstream `protein_mpnn_run.py` | 1.524 | 2.820 | 8.556 |
| this command, before | 2.595 (0.59x) | 2.848 (0.99x) | 4.006 (2.14x) |
| + the step's three fewer gathers, the array parser | 2.583 | — | — |
| + the engine's Triton key memo and three tuned launch keys | 2.441 (0.62x) | 2.633 (1.07x) | 3.702 (2.31x) |
| + the console script's exit | 1.980 (0.77x) | 2.206 (1.28x) | 3.288 (2.60x) |
| + the warm-up thread | 1.845 (0.82x) | 2.104 (1.35x) | 3.155 (2.72x) |
| + the 64 bucket and the launch keys it reaches | 1.824 (0.83x) | 2.076 (1.34x) | 3.143 (2.70x) |
| + the engine imports no compiler (three places, below) | **1.355 (1.11x)** | **1.596 (1.75x)** | **2.676 (3.19x)** |

The bucket itself is worth nothing in time and is not meant to be: it is the same arithmetic on padded shapes, and the
decode steps the structure's own residue count either way, so the 68-residue cell moves by 20 ms — inside the spread.
What it buys is one set of shapes (see "What the bucket moved").

The A5000, same inputs and counts (its host is slower, so both commands' fixed cost is larger and upstream's host-bound
`sample` is slower still):

| input | sequences | upstream, whole command | before | after | |
|---|---|---|---|---|---|
| 6MRR, 68 → 128 residues | 32, batch 8 | 3.639 s (3.613-3.673) | 6.361 s | 3.448 s (3.341-3.519) | **1.06x** |
| 4GYT, 354 → 384 residues | 64, batch 16 | 8.170 s (8.086-8.241) | 6.770 s | 3.817 s (3.716-3.889) | **2.14x** |
| 2GFB, 3464 → 3520 residues | 8, batch 4 | 27.99 s | 8.455 s | 5.474 s (5.283-5.493) | **5.11x** |

The A5000 gains more because `triton_key()` reads `libtriton.so` over an NFS home there.
Measured inside `generate` with the memo switched off (a measurement switch of that build, not in this one) against
the default, counting every call:

| one-off host cost, inside `generate` | 5090 | A5000 (NFS home) |
|---|---|---|
| `triton.runtime.cache.triton_key`, memo off | 0.181 s (20 calls) | **1.693 s** (19 calls) |
| the same, memo on | not reached | not reached |
| JSON decode of the launch tables | 0.002 s (49 calls) | **0.139 s** (47 calls) |
| `ast.parse` (Triton's JIT reading its own source) | 0.005 s (23 calls) | 0.010 s (28 calls) |

The first row is what the memo is for and is already gone. The second was tried in the
warm-up thread and **dropped**: it moved the median 68-residue command by 22 ms on the
A5000 and by nothing on the 5090, because a JSON decode is Python holding the GIL and the
checkpoint load and structure read it would hide behind need the same GIL. The third is
7-10 ms and not worth a thread. `_warm_the_card`'s docstring records both.

#### LigandMPNN

Same command, `ligandmpnn_v_32_010_25`, T=0.3, the originals' own inputs. **The upstream column is in "Re-measured per model" below**: dauparas/LigandMPNN's `run.py` loads once its vendored OpenFold's
dependencies (`ml_collections`, `absl-py`, `dm-tree`) are on the path and `np.int` is aliased from outside its source tree
(an earlier version of this section said the comparison could not be made; that was a missing environment).

| LigandMPNN, 32 ligand neighbours | sequences | RTX 5090 | A5000 |
|---|---|---|---|
| 1BC8, 93 → 128 residues, 406 ligand atoms | 32, batch 8 | 1.371 s (1.369-1.380) | 3.667 s (3.624-3.710) |
| 4GYT, 354 → 384 residues | 64, batch 16 | 1.603 s (1.589-1.614) | 3.932 s (3.891-3.963) |
| 2GFB, 3464 → 3520 residues | 8, batch 4 | 2.610 s (2.596-2.720) | 5.441 s (5.409-5.467) |

LigandMPNN's 32 neighbours do not match the engine's message kernels, which take exactly 48, so its decoding step falls
back to the reference reduction (see "Sample"). That is the whole of why the ligand rows sit above the protein ones at
the same length: 1.603 s against 1.596 s at 354 residues is a coincidence of the fixed cost dominating, while at 3464
residues it is 2.610 s against 2.676 s — the ligand model is *not* slower there, because at that length both are decode-
bound and the ligand model's encoder does less pair work per residue than its 406 ligand atoms suggest.

### Training

`foldjet design mpnn-train`, one step of 10 000 tokens — the recipe's batch — with forward and backward captured as one
CUDA graph and the optimizer step outside it, which is what the command does. The original has no capture, so it is
timed eager; that is the comparison. `B = 10000 / L`, so a short length is a wide batch. Median of seven rounds of
twenty replays, random weights and synthetic backbones at matched shapes on both sides.

| ProteinMPNN, 48 neighbours | batch | upstream, RTX 5090 | ours, RTX 5090 | | upstream, A5000 | ours, A5000 | |
|---|---|---|---|---|---|---|---|
| L = 64 | 156 | 154.9 ms | 17.3 ms | **8.94x** | — | — | — |
| L = 128 | 78 | 155.6 ms | 17.4 ms | **8.95x** | — | — | — |
| L = 256 | 39 | 156.3 ms | 17.4 ms | **8.97x** | — | — | — |
| L = 1024 | 9 | 152.1 ms | 16.3 ms | **9.34x** | — | — | — |

Upstream's step costs the same at every length because the token count is the same and its cost is the host's: the
batch's shape moves, the number of launches does not. Ours is flat for the same reason and then *falls* at L = 1024,
where the batch is 9 and the padding waste is smallest.

LigandMPNN trains in the same command (`--model ligand`) at 69.3 / 69.4 / 69.5 / 64.4 ms for the same four lengths on
the 5090 — four times a ProteinMPNN step, which is the reference reduction again, this time in the backward as well.
**There is no upstream number at all**: dauparas/LigandMPNN ships no training code; its `training/` directory holds the
data splits and nothing else.

**Where the command's wall goes.** Every section with a CUDA synchronise either side, in the command's own process; the
last column is the same `generate` call a second time in that process, so it is the work with every first call paid.

| section | 6MRR 32/8 | 4GYT 64/16 | 2GFB 8/4 | second call | after this work |
|---|---|---|---|---|---|
| interpreter start | 0.009 | 0.009 | 0.009 | — | same |
| `import torch` | 0.532 | 0.530 | 0.530 | — | same |
| `import foldjet.cli` (click, no torch) | 0.057 | 0.057 | 0.057 | — | same |
| **`import foldjet_engine.modules`** | **0.504** | **0.511** | **0.510** | — | **0.046** |
| `import foldjet.models.design.models.mpnn*` | 0.005 | 0.005 | 0.006 | — | same |
| CUDA context + first cuBLAS GEMM | 0.166 | 0.166 | 0.164 | — | same |
| checkpoint (build, state dict, to device) | 0.021 | 0.021 | 0.021 | — | same |
| featurisation (`read_structure`) | 0.089 | 0.091 | 0.112 | — | 0.086 / 0.087 / 0.107 |
| **encoder** (first call) | **0.284** | 0.280 | 0.285 | 0.002 | **0.183** |
| batch expansion of the encoder's output | 0.000 | 0.000 | 0.000 | 0.000 | same |
| decode state + **CUDA graph capture** | **0.265** | 0.264 | 0.262 | 0.008 | 0.164 |
| the decoding masks | 0.001 | 0.001 | 0.000 | 0.000 | same |
| decode loop | 0.057 | 0.313 | 1.419 | same | 0.055 / 0.311 / 1.415 |
| the teacher-forced scoring pass | 0.020 | 0.022 | 0.021 | 0.007 | same |
| writing (FASTA + JSON) | 0.000 | 0.000 | 0.001 | — | same |
| **interpreter and CUDA teardown** | **0.55** | **0.56** | **0.55** | — | **0** (`os._exit`) |

**The sections the graph does not cover are not the problem.** The expansion is free (a `[B, L, K, 128]` copy is 0.35 ms
of bandwidth at 3576 residues), the decoding masks cost 0.5 ms a batch, and the teacher-forced scoring pass is 7 ms warm
— together under 1 % of any of the three commands. `generate` as a whole, warm, is 0.074 / 0.333 / 1.442 s against
upstream's own 0.29 / 1.36 / 5.79 s of sampling: **3.9x, 4.1x, 4.0x**, which is the decode's own multiplier reaching
every part of the call.

**What a 68-residue job loses to is fixed cost, and most of it is not the sampler's.** 1.9 s of the original 2.58 s was
paid before and after any decoding: `import torch` 0.53 s (upstream pays it too), `import foldjet_engine.modules` 0.50 s,
the CUDA context and the first cuBLAS GEMM 0.17 s, the first call of the Triton kernels 0.55 s (0.28 s in the encoder,
0.27 s in the graph capture; both are 2-8 ms on the second call in the same process), and 0.55 s of interpreter and CUDA
teardown after the command has returned. Upstream's own fixed cost is about 1.2 s, and its floor is lower because it
loads no Triton stack: a bare `python -c "import torch; torch.zeros(1, device='cuda')"` is 0.91 s of wall on this box.
Of that 1.9 s, 1.34 s has since gone (the last column above); what the Triton stack costs a short job was measured the
only honest way, with the *same* command on `--backend pytorch`, whose decode loop is seven times slower a step: 2.32 s
against triton's 2.58 s on the 5090 at the time, and 4.93 s against 6.38 s on the A5000. Triton is now ahead on both.
(It would not be a switch to make automatically in any case: the two backends round differently, and a flipped argmax on
a near tie changes the sequence.)

### The floor at 68 residues

Five of the six went. The Triton key memo took 0.18 s out of the encoder's first call, the console script's exit took
the 0.55 s of teardown, the warm-up thread took about 0.10 s of the capture's and the encoder's first-call work, the
tuned keys and the step's three fewer gathers took a little of the decode, and **the engine stopped importing a
compiler**, which took the rest. 2.58 -> 1.36 s, 0.59x -> 1.11x. What is left is the capture's 0.16 s, and it is torch's
own first-call work rather than anything this command does.

**A run that never compiles was importing `torch._dynamo` anyway, in three places.** Each was found with a meta-path
finder that records the stack at the first lookup of `torch._dynamo`, `torch._inductor`, `torch.onnx` and
`torch.export`, run at four points of the command: after `import torch`, after the engine's modules, after the model
load, and after one kernel launch. Dynamo is 0.40 s, and `torch.onnx` another 0.07 s behind it (Dynamo's polyfill loader
pulls it in).

| what asked for it | when | how it was answered |
|---|---|---|
| `device_constant` calling `torch._dynamo.assume_constant_result` | at DECORATION, so at `import foldjet_engine.modules` (`atom_dit` → `kernels/_device.py`) | that function's whole body is `fn._dynamo_marked_constant = True; return fn`, so set the attribute directly |
| `@torch.compiler.disable` on `_launch_config.choose` | at import of a module every Triton kernel imports | deferred into the compiling branch, which is the only branch a `disable` is ever about |
| torch's own `_disable_dynamo` around a `custom_op` launcher | at the FIRST KERNEL LAUNCH, through `CustomOpDef.register_kernel` | the launcher is called straight through; torch's wrapper is kept for a trace and for a disabled kernel |

After all three: **`torch._dynamo`, `torch._inductor` and `torch.onnx` are never looked up**, from interpreter start to
kernel launch, on either card. `import foldjet_engine.modules` falls from 0.528 s to 0.038 s and the encoder's first
call from 0.616 s to 0.183 s. The first two changes alone did not help — they moved the import from decoration time to
launch time and the command's wall did not move (1.728 s against 1.824 s, inside the spread) — which is the honest
reading of the earlier note in this section that "deferring it does not help, because calling a kernel loads it anyway".
The third change is what made the other two pay. The argmax sequences of 6MRR, 4GYT, 2GFB and 1BC8 are byte-identical
to the run before, on both cards, and the engine's CPU suite passes (3865 tests).

Two of the three replace something torch owns, so `tests/cpu/test_dynamo_free.py` pins the names —
`_dynamo_marked_constant` against torch's own function, `CustomOpDef._backend_fns` against a registered op — and
asserts the property itself in a subprocess. A torch whose launchers do not live in `_backend_fns` keeps its own
wrapper: slower, never wrong.

One scoped way out was tried before that and does not work, which is a finding rather than a result. An
**inference-only registration path** for MPNN's decode kernels — a named `inference_only=True` that skips
`torch.library.custom_op` — was measured in a copy of the engine with the `custom_op` registration shimmed out *and*
`modules/__init__` made lazy: `torch._dynamo` was absent after importing the engine and after loading the model, and
**present after one kernel launch anyway**, because `kernels/_device.py` was then simply imported at that launch. The
flag was not needed in the end: keeping the custom op and dropping torch's wrapper around its launcher gets the same
0.47 s without touching how anything is registered. What the same experiment did establish is that a non-`custom_op`
launch survives a manual CUDA-graph capture (0.024-0.027 s in every variant, replay equal to eager on all four inputs,
first sampled sequence unchanged) — useful to know, and no longer needed.

**The capture's 0.16 s is torch's own first-call work.** By self time, cProfile over exactly that call: 0.094 s building
dataclasses (Triton and torch modules imported on demand inside it), 0.048 s in `torch._C._nn.linear` over 36 calls
(cuBLAS choosing an algorithm per new shape), 0.027 s `torch.embedding`, 0.024 s `torch.multinomial`, 0.015 s custom-op
dispatch, 0.007 s `softmax`. The same capture a second time in the same process is 0.008 s. None of it is MPNN code and
none of it is Triton's JIT front end -- a warm `TRITON_CACHE_DIR` plus the key memo already made the Triton part a file
read.

So the floor, at 68 residues and 32 sequences, with everything above done: **1.355 s against upstream's 1.505 s, 1.11x**
on the 5090, and 3.448 s against 3.639 s, 1.06x on the A5000. What is left, and what it would take:

| 5090, 68 residues, 32 sequences | seconds | running total | against upstream 1.505 |
|---|---|---|---|
| the command as it stands | | 1.355 | 1.11x |
| − the capture's remaining first-call work (torch's, not ours) | 0.164 | 1.191 | 1.26x |
| − the CUDA context and the first cuBLAS GEMM | 0.172 | 1.019 | 1.48x |
| − `import torch` (upstream pays it too, so it cannot be taken) | 0.520 | — | — |

The A5000's margin is the thin one: 3.448 against 3.639 is 191 ms, and its spread is ±90 ms. Its host is slower at
everything fixed (`import torch` 1.41 s, the checkpoint 0.44 s off an NFS home), which is also why upstream's own short
command is slower there.

Interpreter and CUDA teardown used to be another 0.45 s and is now zero: the console entry point ends with `os._exit`
after flushing. `foldjet.cli.main` still returns an int, so every in-process caller — the suite included — is unchanged.

Two launch-table keys on this path had no entry and ran the decorator default, saying so on stderr on every run
(`mpnn_message_fwd_gemm_gelu_reduce`, `mpnn_output_fwd`). Both are now tuned for the bucketed shapes on both cards; no
input reports a miss at the guide's widths or at the default one.

**What a second structure in the same process would cost.** Not built — the command takes exactly one STRUCTURE, and
upstream's `--pdb_path_multi` analogue is an interface change — but measured, by calling `generate` eight times in one
process over eight backbones (68 to 3464 residues, 8 sequences each) against the same eight as eight separate commands:

| eight backbones, 8 sequences each | 5090 | A5000 |
|---|---|---|
| eight separate commands, as the interface stands | 11.744 s (1.468 s each) | 29.860 s (3.733 s each) |
| one process, eight structures | 2.652 s (**0.332 s each**) | 5.576 s (**0.697 s each**) |
| of which the opening (imports, context, checkpoint) | 0.743 s | 2.081 s |
| the eighth structure's own `generate` (3464 residues) | 0.756 s | 1.176 s |
| the second structure's own `generate` (68 residues) | **0.026 s** | **0.065 s** |

So a 68-residue backbone costs 26 ms on the 5090 and 65 ms on the A5000 once the process is open — 4.4x and 5.4x
cheaper per structure across the eight. Everything else in this section is the price of opening the process, paid once
per backbone today.

### Several backbones in one command: the design, not built

Both originals take a list — ProteinMPNN's `--pdb_path_multi` and LigandMPNN's own — and this command takes exactly one
`STRUCTURE`. The table above is what that costs, so the shape of the answer is worth writing down even though changing
the interface is not this work's to decide. **Nothing below is implemented.**

*The interface.* `STRUCTURE` becomes variadic and `--out` becomes a directory when more than one is given:

```bash
foldjet design sample a.pdb b.pdb c.pdb --checkpoint v_48_020.pt --num 8 --out designs/
foldjet design sample --structures list.txt --checkpoint v_48_020.pt --num 8 --out designs/
```

One structure keeps today's behaviour exactly — one FASTA and one JSON on stdout or at `--out` — so no existing command
line changes meaning. With several, each structure writes `<out>/<name>.fa` and `<name>.json`, which is where upstream
puts them too (`seqs/<name>.fa`).

*What it would actually save, and what it would not.* The opening is 0.743 s on the 5090 and 2.081 s on the A5000, and
it is paid once instead of once per backbone: imports, the CUDA context, the first cuBLAS GEMM, the checkpoint, and the
launch tables. On top of that the **bucket makes the capture shareable**: a captured graph is keyed by the padded length
and the batch width, so backbones that land in the same bucket at the same `--num` reuse one capture instead of paying
0.164 s each. Eight 68-to-128-residue backbones would capture once, not eight times. What it does not save is the decode
itself — 26 ms for a short backbone, 756 ms for a 3464-residue one — which is why the win is largest exactly where the
command is weakest today.

*What must not move.* Seeds. Each structure's decoding orders are drawn from `seed` and the sequence index, so every
structure must draw from its own stream and get the sequences a single-structure run at the same `--seed` gives it;
sharing one generator across structures would make the output depend on the order of the list. The test for the change
is that one command over N structures and N commands over one structure each produce byte-identical FASTA.

*What to watch.* Memory, and only memory: the encoder's tables are per structure and there is no reason to hold more
than one, so the loop frees each structure's state before reading the next — which is what the measurement above did,
within the 5090 box's 16 GB cap. A structure that fails to parse should not take the rest of the list down with it; it
should be reported and skipped, as upstream does.

### Re-measured per model, with the original's own runners (2026-12-15)

Engine `integrate-0` + FoldJet `mpnn3-fj`, `--backend triton`, the CUDA graph on, the original's runner the one upstream ships. Whole
command wall, same input and counts, interleaved with upstream; six runs, the cold one dropped, median with (min-max). **The two
models are separate tables.** LigandMPNN's runner now loads (the earlier "no upstream column" was a missing environment, not a missing
original): it needs `ml_collections`, `absl-py` and `dm-tree` on its path and `np.int` (removed in NumPy 1.24) back as a
`sitecustomize` alias, all of it outside the original's source tree.

*Sampling, the command against the runner (RTX 5090 / A5000), after the helper-process read below:*

| model | input | sequences | 5090 upstream | 5090 ours | | A5000 upstream | A5000 ours | |
|---|---|---|---|---|---|---|---|---|
| ProteinMPNN | 6MRR, 68 res | 32/8 | 1.483 (1.470-1.487) | 1.278 (1.266-1.290) | **1.16x** | 3.608 (3.548-3.656) | 3.139 (3.103-3.160) | **1.15x** |
| ProteinMPNN | 4GYT, 354 res | 64/16 | 2.776 (2.758-3.039) | 1.511 (1.502-1.519) | **1.84x** | 8.331 (8.134-8.388) | 3.513 (3.473-3.529) | **2.37x** |
| ProteinMPNN | 2GFB, 3464 res | 8/4 | 8.413 (8.361-8.456) | 2.502 (2.499-2.506) | **3.36x** | 28.19 (n = 1 warm run) | 4.951 (4.918-5.018) | **5.7x** |
| LigandMPNN | 1BC8, 93 res | 32/8 | 2.099 (2.089-2.107) | 1.318 (1.306-1.323) | **1.59x** | 5.638 (5.622-5.699) | 3.222 (3.185-3.258) | **1.75x** |
| LigandMPNN | 4GYT, 354 res | 64/16 | 3.386 (3.367-3.403) | 1.623 (1.611-1.626)* | **2.09x** | 10.26 (10.05-10.39) | 4.082 (3.961-4.137)* | **2.51x** |
| LigandMPNN | 2GFB, 3464 res | 8/4 | 8.273 (8.224-8.357) | 2.635 (2.619-2.645)* | **3.14x** | 28.18 (27.5-28.6) | 5.584 (5.531-5.623)* | **5.0x** |

`*` measured before the helper-process read and so without it (about 0.04-0.06 s on the 5090 and 0.2-0.35 s on the A5000
lower with it, on the cells measured both ways); the ratio there is a floor. Upstream 2GFB on the A5000 has too few warm runs to
carry a spread. The decode loop alone against upstream's `sample` (a table that had gone stale) is the one under "Speed": 3.3-3.7x
on the 5090 and 8.8-9.7x on the A5000, ours 222-240 µs a step on the 5090.

*Scoring, 16 decoding orders (4 on 2GFB) — `design score` against `protein_mpnn_run.py --score_only` / LigandMPNN's `score.py`:*

| model | input | 5090 upstream | 5090 ours | | A5000 upstream | A5000 ours | |
|---|---|---|---|---|---|---|---|
| ProteinMPNN | 6MRR, 68 res | 1.221 (1.219-1.258) | 1.129 (1.117-1.132) | **1.08x** | 2.669 (2.645-2.693) | 3.061 (2.969-3.119) | **0.87x** |
| ProteinMPNN | 4GYT, 354 res | 1.464 (1.457-1.476) | 1.125 (1.117-1.130) | **1.30x** | 3.256 (3.228-3.426) | 3.034 (2.998-3.107) | **1.07x** |
| ProteinMPNN | 2GFB, 3464 res | 2.752 (2.727-2.776) | 1.536 (1.519-1.542)* | **1.79x** | 6.157 (6.130-6.187) | 3.740 (3.710-3.786)* | **1.65x** |
| LigandMPNN | 1BC8, 93 res | 1.577 (1.566-1.588) | 1.200 (1.186-1.210) | **1.31x** | 3.934 (3.899-3.953) | 3.148 (3.098-3.196) | **1.25x** |
| LigandMPNN | 4GYT, 354 res | 1.624 (1.611-1.628) | 1.329 (1.320-1.339)* | **1.22x** | 4.142 (4.102-4.203) | 3.414 (3.350-3.442)* | **1.21x** |
| LigandMPNN | 2GFB, 3464 res | 2.365 (2.357-2.380) | 1.631 (1.618-1.637)* | **1.45x** | 5.881 (5.820-5.914) | 3.875 (3.848-3.913)* | **1.52x** |

`*` here: measured with only the exit change (no helper) or neither, a floor. One cell fails the 1.05x bar and is not hidden:
ProteinMPNN scoring of a 68-residue backbone on the A5000, **0.87x** (the same cell is 1.08x on the 5090). It is the fixed-cost
floor and not the kernels. In-process, from interpreter start to the first scoring call's end:
5090 `import torch` 0.516 s + CUDA context 0.117 + engine import 0.056 + checkpoint 0.055 + structure 0.086 + first call 0.277 =
1.11 s, the second call 0.016 s; A5000 1.32 + 0.20 + 0.38 + 0.095 + 0.30 + 0.72 = 3.0 s, the second call 0.054 s. Upstream pays
the first two terms as well (`import torch` + context are 0.64 s / 1.52 s of a bare `python -c`) and has no Triton cache to
open, which the engine's first call does (0.28 s / 0.72 s, a warm cache read from NFS on the A5000). What was removed this
round: the interpreter's teardown (0.37 s / 0.7 s: `design score` now ends with `os._exit` like `sample`) and the structure read
(0.09 s / 0.30 s, behind the helper): 1.502 -> 1.129 s on the 5090 and 3.745 -> 3.061 s on the A5000 for this cell. Left: the first call's cache read and the engine import, both Python holding the GIL. The
second structure of a scoring run costs 11 ms (5090) / 36 ms (A5000), which is where the multi-backbone table below wins.

*Training, one step, original at matched shapes (5090 / A5000).* ProteinMPNN: 8.9-9.3x on the 5090 (above) and
5.0-5.1x on the A5000 (69.4 / 71.3 / 72.0 / 69.2 ms against 350 / 356 / 361 / 356 ms at L = 64 / 128 / 256 / 1024).
LigandMPNN has no training code upstream; the original's own `score` (the teacher-forced pass the recipe trains through) is
timed under bf16 autocast, forward + backward, eager and under `torch.compile`, at ~2 900 tokens (the original's activations do
not fit at 10 000: out of memory on both cards, 32 GB and 24 GB, in a process that also holds ours' graph):

| LigandMPNN, ~2 900 tokens | original eager | original compiled | ours (graph) | vs eager | vs compiled |
|---|---|---|---|---|---|
| 5090, L = 64 (B = 46) | 78.9 ms | 48.2 ms | 21.2 ms | **3.7x** | **2.3x** |
| 5090, L = 128 (B = 23) | 79.0 ms | 48.2 ms | 21.2 ms | **3.7x** | **2.3x** |
| 5090, L = 256 (B = 11) | 75.7 ms | 46.3 ms | 20.4 ms | **3.7x** | **2.3x** |
| 5090, L = 1024 (B = 2) | 57.1 ms | 33.7 ms | 15.2 ms | **3.8x** | **2.2x** |
| A5000, L = 64 (B = 46) | 186.5 ms | 116.6 ms | 66.6 ms | **2.8x** | **1.75x** |
| A5000, L = 128 (B = 23) | 188.3 ms | 116.6 ms | 67.9 ms | **2.8x** | **1.72x** |
| A5000, L = 256 (B = 11) | 181.8 ms | 112.2 ms | 65.0 ms | **2.8x** | **1.73x** |
| A5000, L = 1024 (B = 2) | 140.6 ms | 83.3 ms | 48.1 ms | **2.9x** | **1.73x** |

Spreads are within 1 % everywhere bar one A5000 cell (L = 64 at 10 000 tokens, ours alone: 245.7-251.5 ms). The compiled original
is the earlier "compiled bf16 once beat ours" case: it does not, at these shapes, on either card. The original's `score` includes
its own feature extraction, which ours also does inside the step; neither side includes the optimizer.

#### A forked helper reads the structure beside the card's start-up (2026-12-15)

`design sample` and `design score` now start a `fork`ed helper (`design/_prefetch.py`) the moment the engine is imported and
before the CUDA context exists: it runs `read_structure` and sends the pickled `Structure` back through a pipe while the parent
opens the card, imports the engine and loads the checkpoint. The helper shares the already-imported torch and foldjet modules (a
fresh interpreter re-imports them, which is why the earlier child-process attempt lost: 1.5 s for a read that costs 0.09), has a
GIL of its own and never touches the card. It forks only with no thread and no context in the process; any helper failure makes
the parent read the file and raise its own error. Isolated finish line (context live, engine imported, checkpoint loaded,
structure in hand), six interleaved repeats: 5090 0.837 -> 0.757 s (0.750-0.776 against 0.824-0.857, the cold first run dropped), A5000 2.30 -> 2.00 s
(1.97-2.12 against 2.26-2.56). In the whole commands: 5090 `sample` 1.328 -> 1.278 (68 res), 1.573 -> 1.511 (354), 2.559 -> 2.502
(3464), A5000 3.319 -> 3.139, 3.825 -> 3.513, 5.303 -> 4.951; every difference is larger than both spreads. The output of both
commands is byte-identical to the previous code on both cards. What it cannot hide is the part that needs the GIL in the parent:
the engine import and the first call's cache read.

Not worth keeping (measured, dropped): a page-cache prefetch thread for the checkpoint and the structure. Both files are in the
page cache on every repeat, so it cannot be measured here without dropping the cache (not permitted on a shared box); a cold NFS
read is the case it would help and that case was not measured.

### Several backbones in one process: what it is worth, and what the command does not do (2026-12-15)

**`foldjet design sample` and `design score` take exactly one STRUCTURE**: a second backbone is a second process and pays the
whole fixed cost again. Both originals have a multi-input mode (LigandMPNN `--pdb_path_multi`, ProteinMPNN `--jsonl_path` built by
`helper_scripts/parse_multiple_chains.py`, whose parse time is excluded). Not built; this is the interface proposal and the gain it
would carry. **The scale is an assumption**: backbones of 68-354 residues cycled (6MRR, 5L33, 1BC8, 4GYT), 8 sequences or 8 orders
each, N = 4 / 16 / 48, ours = the existing `generate` / `score` called once per structure in one process (to the end of the loop;
the CLI's `os._exit` adds nothing after it), upstream = its multi-input mode in one process; two runs each. Wall seconds:

| sampling, 8 sequences per backbone | N = 4 | N = 16 | N = 48 | fixed + per backbone (fit) |
|---|---|---|---|---|
| 5090, ProteinMPNN, upstream | 1.71 | 3.51 | 8.23 | 1.12 s + 0.148 s |
| 5090, ProteinMPNN, ours | 1.42 | 1.89 | 3.20 | 1.26 s + 0.040 s (**3.7x** per backbone) |
| 5090, LigandMPNN, upstream | 2.30 | 4.22 | 9.34 | 1.66 s + 0.160 s |
| 5090, LigandMPNN, ours | 1.43 | 1.96 | 3.38 | 1.25 s + 0.044 s (**3.6x**) |
| A5000, ProteinMPNN, upstream | 4.72 | 11.59 | 29.0 | 2.5 s + 0.55 s |
| A5000, ProteinMPNN, ours | 3.74 | 4.57 | 7.29 | 3.4 s + 0.081 s (**6.8x**) |
| A5000, LigandMPNN, upstream | 6.74 | 13.7 | 32.1 | 4.4 s + 0.58 s |
| A5000, LigandMPNN, ours | 3.66 | 4.78 | 7.86 | 3.3 s + 0.095 s (**6.1x**) |

| scoring, 8 orders per backbone | N = 4 | N = 16 | N = 48 | per backbone, ours / upstream |
|---|---|---|---|---|
| 5090, ProteinMPNN, ours vs upstream | 1.20 vs 1.15 | 1.28 vs 1.34 | 1.59 vs 1.88 | 0.0087 s / 0.0166 s |
| A5000, ProteinMPNN, ours vs upstream | 3.34 vs 2.60 | 3.65 vs 3.13 | 4.70 vs 4.87 | 0.031 s / 0.052 s |
| 5090, LigandMPNN, ours vs upstream | 1.25 vs 1.67 | 1.39 vs 2.10 | 1.78 vs 3.17 | — |
| A5000, LigandMPNN, ours vs upstream | 3.48 vs 4.45 | 3.80 vs 5.84 | 5.17 vs 8.54 | — |

(LigandMPNN scoring rows: ours is the shell wall minus the interpreter teardown measured on the same card, 0.37 s / 0.6 s,
because that script did not use the CLI's exit; upstream is the shell wall. ProteinMPNN scoring upstream on the A5000: first run
of two.) The fixed cost is the same ~1.2 s (5090) / ~3.5 s (A5000) for every N; it is what a many-backbone user stops paying
once the command takes a list, and the per-backbone term is where the engine's decode (graph replayed, no per-step launches) is
3.6-6.8x ahead. Scoring a short ProteinMPNN backbone is the one place upstream's per-structure cost is not far above ours
(ProteinMPNN's scoring first call is the 0.36 s / 1.0 s above), so the multi-structure form is what turns the 0.87x
A5000 cell into 1.04x at N = 48 and not before.

*The interface that this would need* (kept from the design above, unchanged): `STRUCTURE...` variadic or `--structures list.txt`,
`--out` a directory when more than one, seeds drawn per structure from `--seed` and the structure's index so that one command over N
backbones equals N commands byte for byte, a structure that does not parse reported and skipped. Not built; a decision for the
interface's owner.

#### GPU idle share (CUDA profiler, kernel + memcpy union against the command's wall, N = 16 of the cycle above)

| | whole command idle | steady state idle (second backbone on) |
|---|---|---|
| 5090, ProteinMPNN sampling | 79.9 % | 40.6 % |
| 5090, LigandMPNN sampling | 79.8 % | 35.5 % |
| 5090, ProteinMPNN scoring | 98.9 % | 89.5 % |
| A5000, ProteinMPNN sampling | 86.9 % | 48.8 % |
| A5000, LigandMPNN sampling | 87.2 % | 52.7 % |
| A5000, ProteinMPNN scoring | 99.1 % | 92.9 % |

One single-structure sampling command (5090, 6MRR, 32 sequences): 97.2 % idle (profiled, so its wall is inflated). **The 5 % target is
not reached and is not reachable by this route at these sizes.** The serial chain of one command is: `import torch` 0.52 s (5090) /
1.3 s (A5000), CUDA context 0.12 / 0.20, engine import 0.06 / 0.38, checkpoint 0.06 / 0.10, then per backbone the read, the
bucketing, the encoder's launches, the graph capture (8 ms) and the decode. For the idle share to be 5 % the GPU must be busy
19 times as long as everything that is not GPU work, so on the 5090 (fixed about 1.2 s) a single command needs about 23 s of kernels,
e.g. 150+ sequences of a 3464-residue backbone (derived, not measured), and a short backbone never gets there. In steady state a
sampling backbone is 53 ms of wall of which 31 ms is a kernel on the 5090 (A5000: 98 ms of which 50 ms): the rest is the per-backbone host work, which a
forked read-ahead of the next structures would shorten by the read only, since the bucketing, the encoder's launches and the capture
need the card's process. Scoring is 10 ms a backbone with 1 ms of kernels: host-bound by construction. Tried and not kept: a
`--pdb_path_multi`-style interface is not built (above); a thread for the launch tables (22 ms at best, earlier note).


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

### Where the command goes (2026-12-14)

Section by section, H100, the PD-L1 binder example, 8 designs, `--no-network-graph` (the default below 64), upstream's own
sections timed around `run_generation`:

| section | upstream (`--engine off`) | engine |
|---|---|---|
| load the checkpoint + configure | 2.73 s (3.5 %) | 16.99 s (4.1 %) |
| build the dataset | 0.003 s | 0.015 s |
| `fm.full_simulation` (the sampler) | 66.52 s (**85.0 %**) | 376.55 s (**90.7 %**) |
| one sampling step, steady | 94.49 ms | **29.28 ms (3.23x)** |
| sample -> AtomArray | 3.66 s (4.7 %) | 3.87 s (0.9 %) |
| before the first batch + between batches | 5.94 s (7.6 %) | 32.45 s (7.8 %) |
| `on_validation_epoch_end` | 0.03 s | 0.05 s |
| **`run_generation`** | **78.25 s** | **415.01 s** |

The engine column is a cold machine: its first batch is 363 s of it, which is the H100 extension builds at their first
call (`rfd4_tok_sm90` alone is 126 s) and `torch.compile`; both are cached on disk, and the steady batch is 1.87 s against
upstream's 6.16 s. Read the steady rows, not the totals.

What the split says is that **there is nothing host-side here to win**. The sampler is 85-91 % of the command and its
wall is its GPU time to within a per cent (CUDA events against `perf_counter`); the three host sections together are
9-15 %, and the largest of them -- the gap around the batches -- is mostly the one-off before the first batch
(the checkpoint load and the compile set-up), not per-batch featurisation. So RFD4 generation was profiled and left alone:
the 3.2x on the sampling step is what moves this command, and it is already there.

Inside FoldJet's own share of that, timed separately (2 designs, warm):

| | |
|---|---|
| `RFD4Trunk(...)` -- builds and **draws** its weights | 2.18 s |
| `load_rfd4_trunk_state_dict` -- which overwrites every one of them | 0.06 s |
| `compile_blocks` | 0.01 s |

The draw is real waste -- the other two connectors build their stacks on the meta device and draw nothing -- and the way
out is neither the meta device (which would need `load_rfd4_trunk_state_dict` to assign rather than copy) nor a change to
anything the run computes. It is to **skip the draws a strict load replaces** (`undrawn_weights`, 2026-12-15).

The licence to do it is in the two loads themselves. Upstream's `Proteina.from_pretrained` ends in
`model.load_state_dict(state, strict=True, assign=True)`: strict makes every parameter and persistent buffer of the model
a key of the checkpoint, and assign replaces each one with the checkpoint's tensor. The engine's
`load_rfd4_trunk_state_dict` is a strict load too (it copies rather than assigns, which changes nothing about coverage).
So every random draw either model makes while it is built is thrown away a line later, and a key the checkpoint does not
hold is still an error from the strict load rather than an undrawn tensor. `DRAWS` therefore does nothing for the
duration of those two constructions -- `kaiming_uniform_`, `kaiming_normal_`, `xavier_uniform_`, `xavier_normal_`,
`normal_`, `uniform_` -- while the deterministic initialisations upstream relies on (`zeros_` on a gate, `ones_` on its
bias, `constant_`) run as they are. Every direct `torch.nn.init` call in the upstream package was read for this: all of
them write into a parameter or a persistent buffer, including `FourierEmbedding`'s `w` and `b`, and the three
non-persistent buffers come from deterministic constructors, which no draw touches. The psk variant keeps its draw,
because its own TriMul weights are the ones no checkpoint holds.

2 designs, H100, three repeats of each arm, interleaved:

| | draws kept | draws skipped | |
|---|---|---|---|
| `RFD4Trunk(...)` | 1.92 s (1.78-1.92) | **1.10 s** (0.88-1.18) | -0.82 |
| `run_generation` | 20.82 s (20.42-20.93) | **18.41 s** (17.83-18.61) | **1.131x** |
| the whole command, shell wall | 41 s (41-42) | **39 s** (39-40) | **1.051x** |

The 2.41 s off `run_generation` is the engine trunk's 0.82 s plus the rest of upstream's own build, which is where the
audit's 2.2 s of `kaiming_uniform_` sat. It cannot change a seeded result either way: `engine_trunk` already forks
torch's CPU generator and restores NumPy's around the construction, for exactly this reason, and what is skipped is
overwritten regardless.

One more one-off was chased and is **not** reproducible warm (2026-12-15). The audit's
RFD4 profile puts 4.6 s in a recursive `glob` under `transformer_engine`'s
`_load_cuda_library_from_system`, which searches `$CUDA_HOME/**/libcudart.so*` -- and
`CUDA_HOME` here is a whole pixi environment, so the walk covers the entire tree over
NFS. `CUDART_HOME` and its siblings are tried before `CUDA_HOME`, and
`$CUDA_HOME/targets/x86_64-linux` holds those libraries directly, so pointing them there
should remove the walk. Two repeats each, 2 designs: 40 and 41 s either way. With the
page cache warm the walk is not 4.6 s, so this is a cold-cache cost on a node that has
not read the environment yet -- worth setting in a launch script, not worth code.

The host section that is left is the export, and a thread does not reach it
(2026-12-15). With the draws skipped, 2 designs split as: `fm.full_simulation` 9.60 s
(53.8 %), **`sample -> AtomArray` 2.69 s (15.1 %, 1.3466 s a sample, and the second
sample is no cheaper than the first)**, the gap around the batches 4.08 s (22.9 %), the
checkpoint load 1.11 s. So the sampler is no longer the whole command and the export is
the next thing in it -- but it cannot simply be put on a thread, because
`format_sample_prots_to_atom_arrays` returns into `validation_step`, which indexes the
list immediately to build each payload and submit it to upstream's own metrics pool. To
overlap batch n's export with batch n+1's simulation, upstream's step would have to
hand the whole post-processing block over, not just the conversion.

The memo the profile seemed to point at is **not there** (measured 2026-12-15). The idea
was that `process_single_sample_to_atom_array` recomputes `C_IDX.mask`, two
`apply_token_wise` passes and the indexed/unindexed split of the **input** atom array
for every sample, and that a run of many designs against one spec hands it the same
array every time. Both halves are false. The identity of every input array a run
converts was recorded: at 4 designs, **4 conversions, 4 distinct `id()`**, three
different lengths (990, 1001, 1035 atoms) -- each item carries its own array, so a memo
keyed on it would never hit. And those helpers are not where the time is: over the same
run they are `C_IDX.mask` 0.8 ms, `apply_token_wise` 0.8 ms, `get_token_starts` 0.0 ms,
`atom_array_from_encoding` 7.6 ms against 0.747 s a conversion. The `_filter` and
`_unique1d` of the earlier audit are inside the rest of the export (the insertion
mapping, the coordinate transfer, the CIF write), not in the input-array work.

### Half the command is `import` (2026-12-15)

The sections above all live inside `run_generation`, and the profile that produced them
started the clock too late. Timed from the shell instead, 4 designs, warm, H100:

| | |
|---|---|
| `import torch` | 1.13 s |
| **`import lightning` + `import rfproteina`** | **16.84 s** |
| `run_generation` (everything above) | 21.45 s |
| the interpreter's own teardown, after the command has returned | 3.3 s |
| **the whole command, shell wall** | **43 s** |

So the host cost that dwarfs every section of the run is the import of upstream's own
package, and `python -X importtime` over the same command says what it is:

| | self | |
|---|---|---|
| `transformer_engine.common` | **6.00 s** | loading TE's shared library |
| `transformers` | 0.95 s | |
| `cuequivariance_ops_torch.gated_gemm_torch` | 0.85 s | |
| `rfproteina.utils.chirals` | 0.74 s | |
| `torchmetrics.functional.text.bert` | 0.65 s | BERT text metrics, in a design command |
| everything, 7854 modules | 18.22 s | |

and, read as a tree, `peft` is **8.24 s cumulative**, reached from
`rfproteina.generate` -> `rfproteina.proteina` -> `rfproteina.utils.lora` -> `peft` ->
`peft.tuners.lora.te` -> `transformer_engine` (7.56 s of the 8.24). A generation run
uses none of it: PEFT is LoRA, LoRA is fine-tuning, and upstream reaches it only when a
run configures an adapter. `deferred_lora` (entered by the driver **before** the
program's package is imported, which is what the `imports` field of a generation spec
is for) puts a stub in its place whose three functions import the real module when they
are called.

4 designs, H100, three repeats an arm, interleaved, the import span timed from the
shell so the node's load cannot hide in it:

| | PEFT imported | deferred | |
|---|---|---|---|
| `import lightning` + `import rfproteina` | 17.04, 17.11 s | **15.14, 15.14, 15.11 s** | **1.13x** |
| the whole command, shell wall | 43, 43 s | **41, 41, 40 s** | **1.049x** |
| `run_generation` | 21.45, 21.27 s | 21.50, 21.29, 21.3 s | same |

**It cannot move a design.** An RFD4 command is not bit-reproducible run to run at the
same seed anyway (two runs of the same arm differ, as this chapter's `--deterministic`
note says), so file identity proves nothing here and the argument has to be about
draws: two seeded processes, one importing PEFT and one not, give the same
`torch.rand`, the same `numpy.random.random` and the same `default_rng(7).random()` to
the last digit. An import that consumes no random number cannot change a seeded run,
and what the stub defers is only that import.

**1.9 s, not the 8.24 s the tree promised, and the difference is the lesson.** What
`transformer_engine.common` spends six seconds on is `dlopen` of its own library and
the CUDA libraries under it -- `libcudart`, `libcublas`, `libcudnn` -- and a run that
does not import TE loads those anyway, a little later, through torch. `-X importtime`
charges a shared cost to whoever reaches it first, so a cumulative time is an upper
bound on what removing an import saves, never the saving itself. The 1.9 s is what is
actually PEFT's and TE's own.

The 2.0 s of `torchmetrics` -> `transformers` is left where it is: that one comes from
`import lightning` itself, which the run genuinely needs.

### A command that stays up: what it would be worth, and why there is not one

What the table above says, read once more, is that a `generate` command spends about
**half its wall on being a process**: 17.0 s of imports, 3.3 s of interpreter teardown
after the last file is written, 1.1 s of checkpoint read and about 2 s of model
construction, against 21.5 s of work. BoltzGen's and PXDesign's commands have the same
shape at a smaller scale -- 5.8 s of imports and 2.6 s of teardown out of 28 s at 16
designs; 3.1 s and 2.7 s out of 20 s. A **resident process** -- one interpreter that
imports, builds and captures once, then takes run after run over a socket or a pipe --
would pay all of that once instead of per command, and on a sweep of many short runs it
is the largest single saving left anywhere in this chapter.

It is not here, and the reason is not that it would be hard. It is that it is a
different interface: a server to start, an address to pass, a protocol to version, a
lifetime to own, and a failure mode (a stale process holding an old checkpoint, or a
GPU) that no `foldjet design generate` today can produce. The shape it would take, if
it is ever wanted:

* **One process per (model, weights, device)**, started on demand, keyed by that
  triple, so that a second command with different weights gets a second process rather
  than a reload;
* **the request is the command line** -- the same argv the CLI builds now, plus the
  output directory -- and the reply is the exit status and what the run moved to the
  engine, so nothing about a run's semantics changes;
* **a fresh seeding per request** (`seeding.seed_everything` and
  `seeded_default_rng` already run per run inside the driver, so the seed contract
  survives a reused process as long as every mutable global the releases keep is
  re-seeded -- which is exactly what would have to be audited before this is believed);
* **an idle timeout and a weights-mtime check**, so a process does not outlive the
  files it loaded;
* and a `--server`/`--no-server` the user asks for, never a default, because a
  background process the user did not start is not something a design command should
  leave behind.

The two things it cannot do by itself are the two that were done instead: a resident
process still pays the imports once (so `deferred_lora` is worth the same seconds to
it), and it still runs the writer in the step (so overlapping that is orthogonal).

### A command that has written its files is finished (2026-12-15)

The teardown in that table -- 3.3 s for RFD4, 2.6 s for BoltzGen, 2.7 s for PXDesign --
is the gap between the command returning and the shell getting its prompt back: freeing
a model, a caching allocator and a CUDA context that the operating system is about to
reclaim anyway. `foldjet.models.design.generation.leave` is the last line of
`foldjet design generate` (and of `design binder`): it flushes the streams, runs the
registered exit handlers (`atexit._run_exitfuncs`, which is what flushes a logger or a
compile cache) and leaves through `os._exit`, so nothing of the interpreter's own
teardown runs. It fires **only when `sys.argv[0]` is FoldJet's console script**, so a
test, a notebook or a pipeline that calls the CLI in process keeps its interpreter and
gets the exit code back instead.

Three repeats an arm, interleaved, whole-command shell wall:

| | with the teardown | through `leave` | |
|---|---|---|---|
| PXDesign, 8 designs | 19, 18, 20 s | **17, 16, 17 s** | **1.12x** |
| RFD4, 4 designs | 39-43 s | 39, 38 s | the teardown itself: 2.0-3.9 s -> **0.6 s** |

**Nothing is lost.** The outputs cannot be compared design by design (neither release is
bit-reproducible run to run: two runs of the *same* arm differ), so completeness is
what was checked instead: the same 13 files either way, and PXDesign's `.pkl.gz` --
written last, and the one file a skipped flush would truncate -- is 34,069 bytes from
the fast exit against 34,068-34,070 from the normal one and passes `gunzip -t` in both
arms.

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
kernels (always on), and the Muon update runs through two fused engine passes
(`design.rfd4.fused_opt = false` or `design.rfd4.fused_opt=0` switches them off; the Newton-Schulz iterations are upstream's code). The released recipe's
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

#### Run-to-run reproducibility of the autoencoder command (2026-12-22)

Two runs of the same 320-step command (`opt.steps_per_epoch=320`, batch 4, 7 workers, the same seed) are not bit-identical: the logged
loss of one row differs by up to 6-9x on a step, from step 155 (in other pairs 268) on, and 594 of 698 weights differ at step 320.
`tools/design_measure/ae_trace.py` (fingerprints per step, nothing waits for the card) and `ae_trace_diff.py` found the first
difference: not the data (a 0-worker run, in the loader's own order, parts at the same step: `charge_embedding` again) and not the
fused optimizer passes (`design.rfd4.fused_opt=0`: the same first difference), but one table, `encoder.init_repr_factory.feat_creators.5.
charge_embedding.weight` (an `nn.Embedding(11, 16)`), whose weights differ in the last bit after the first updates. Its backward
adds the rows in an order that changes between runs (CUDA atomics in PyTorch's `embedding_dense_backward`); `element_embedding` (step 43)
and `init_repr_factory.linear_out` (step 83) follow, and at the step where one of those changes flips a bf16 rounding of the forward
(the 156th in one pair) every weight differs. The module is upstream's (`rfproteina.nn.feature_factory`), the kernel PyTorch's: nothing
of FoldJet's or the engine's is in the chain. Run in `torch.use_deterministic_algorithms(True, warn_only=True)` with
`CUBLAS_WORKSPACE_CONFIG=:4096:8`, two runs are bit-identical over 320 steps (loss, weights, gradients; no op warned that it has no
deterministic version). That is `runtime.deterministic=1` (`runtime.deterministic`) for the RFD4 training commands
(`rfd4.train.deterministic_training`); upstream's own `torch_deterministic` is heavier (it also turns the fused attention backends off).
It costs +4.2 % wall on the 320-step command (23.9 s -> 24.9 s, median of 5 interleaved processes), so by the rule of
`DESIGN_SEED.md` section 7 (at most 3 %) it is **off by default**; the flow command is wired the same way (not measured).

#### Start-up: the strict load of the released bundle (2026-12-22)

After the random weight draws are skipped, the strict full load of the bundle (flow) or the pretrain checkpoint (autoencoder) is
`load_state_dict(assign=True)` (`rfd4.train._assigned_load`): the parameters are the checkpoint's tensors instead of a copy of them.
Same-process alternating A/B of the model build with each load (5 repetitions, cold and second dropped, median; H100,
`tools/design_measure/rfd4_load_ab.py`): load 0.608 s -> 0.019 s and, with the move of the model to the card (0.265 -> 0.431 s, the pages are
read there now), load + move 0.873 -> 0.450 s for the flow model (1.94x); autoencoder 0.317 -> 0.010 s, 0.465 -> 0.198 s (2.35x). Every
parameter and buffer (name, dtype, shape, `requires_grad`, bytes) has the same digest, no parameter is tied, 558 / 698 tensors require
grad in both. It is only used for models of these two classes without tied parameters or buffers (an assigned tensor would break a
tie) and only for a strict load. The 4-5 s reported for this step did not appear here: with the file in the page cache (`prefetch` fills it behind the imports) the copy
took 0.6 s; a cold read of the file from the file system would be added to either variant.

#### Measured and not kept (2026-12-22)

* **Lazy `wandb` import** (1.26 s `wandb.sdk` in `-X importtime`). A stand-in module that answers `wandb.run` (`None` before `wandb.init`, as the
  real module's source defines it) and imports the real one on any other attribute or submodule import was written and tested
  (the AE command only touches `wandb` through `wandb.run`, `wandb.Histogram` inside a `suppress`, and `wandb.Artifact` for a logger it
  does not build when `log.log_wandb=false`). The import block of the autoencoder command, alternating processes, 6 warm repetitions: 5.27 s
  with the import, 5.17 s without (1.02x, ranges overlap): the import runs beside `cuequivariance_torch` (about 5 s) and `lightning` on
  their own threads, so it is not on the critical path. Below the 1.05x bar: not kept, code removed.
* **Asynchronous checkpoint write** (the save of every epoch but the last one on a background thread, tensors copied to pinned host
  memory at the save and serialised by `torch.save`, the file identical: every tensor record has the same CRC, only `data.pkl`
  (`cpu` for `cuda:0`) and `serialization_id` differ; 2 epochs x 160 steps, deterministic mode, 2956 of 2956 zip members). Wall of the autoencoder command with 2 saves (3 GB each): 62.1 / 61.6 / 66.3 s synchronous against
  61.9 / 63.2 / 68.3 s asynchronous (interleaved processes, median 62.1 vs 63.2); with 4 saves 105.2 / 105.5 s against 103.7 / 115.0 s.
  The saves are not the cost of the command (a save is about 2-3 s): hiding one of them is at most 4 % and the copy to pinned memory,
  the thread's Python work (the GIL) and the file system compete with the next epoch for what it gains. Below the 1.05x bar: not kept, code removed.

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

## Generate (Genie 3)

```bash
foldjet design generate genie3 --spec in.yaml --weights /path/to/genie3/v1 --out runs/g3 --num 16
```

Unconditional C-alpha backbones with Genie 3 (`v1`) or Genie 2 (`legacy`, picked from the checkpoint). `in.yaml` is `length: 50-100` (a range, or one number);
`--weights` is a directory holding `step=N.ckpt` (the release's `pretrained/` layout) or the file. Written natively: no upstream package is imported.
The release (Apache-2.0; weights `yeqinglin/genie3`, Apache-2.0) is yours to download; FoldJet prints the terms on every run and ships nothing.
The checkpoint is read by a restricted unpickler (tensors only; the Lightning checkpoint also pickles a data module, which is never imported).

The DDIM sampler is the release's (1000 cosine steps, 100 sampled, eta 1, direction scale 0.8 up to 300 residues, 0 above), one CUDA graph per step,
designs of different lengths in one bucket (64) sharing a batch (masked). The structure net's IPA is the engine's fused H100 `InvariantPointAttention`
(multimer variant, `scalar_bias=True`); the latent triangle multiplications and transitions are the engine's `TriangleMultiplicationAF2` / `TransitionAF2`
(`precision: bf16`, the default on an H100: bf16 operands on the engine's kernels, the pair stream and every other part fp32; see "Pair-stack precision" below); the pair geometry is PyTorch.


**Pair-stack precision** (spec key `precision`: `bf16` default on an H100, `tf32`, `fp32`). The latent stack's triangle multiplications and pair transitions are about three quarters of an fp32
step (fp32 GEMMs 33 % + the reference statements' elementwise glue). `bf16` runs them on the engine's AlphaFold 2 H100 kernels (`TriangleMultiplicationAF2`,
`TransitionAF2`, `cuda`) with bf16 operands and an **fp32 pair stream**: each kernel returns the *update* (`residual=False`, rounded once from its fp32 accumulator),
and the engine's `StreamAddCast` adds it to the fp32 stream and casts the stream for the next operation in one pass (the other parts, the IPAs, the geometry, the
single stream, stay fp32). The batched TriMul kernel needs `L % 16 == 0`, so the latent tokens (10 global + the bucket) get a masked tail (74 -> 80, 138 -> 144),
which changes nothing. `tf32` runs the reference statements with TF32 matmuls in the pair stack only (the IPA point projections stay fp32: the engine's IPA identity is a
cancellation). Measured on one H100, B = 16, L = 100 (bucket 128), 100 DDIM steps, CUDA graph, same process, alternating, 6 warm reps (`tools/design_measure/g3_ab.py`):

| mode | s / 16 designs | vs fp32 | denoiser output vs float64, rms Angstrom, steps 0 / 50 / 99 |
|---|---|---|---|
| fp32 (reference statements) | 7.97 | 1.00x | 1e-7 / 3e-6 / 5e-5 |
| tf32 | 6.15 | 1.30x | 4e-5 / 1.4e-4 / 1.5e-3 |
| bf16, ops + torch glue | 2.38 | 3.36x | 3e-4 / 1.5e-3 / 1.5e-2 |
| bf16 + `StreamAddCast` | 2.02 | 3.94x | same (bit-identical to the line above) |
| bf16 + lean glue (the default before the two fusions below) | 1.89 | 4.22x | same (bit-identical) |

**Pair prologue and pair input on the engine** (the next two groups of the step, 1.9 and 1.5 ms of the 18.4 ms of device kernels at B = 16, L = 100: the broadcast
adds, masks, casts and the pad around the pair stack were separate memory-bound passes over the `[B, N, N, 128]` fp32 stream). `PairPrologueCast` (engine, new family
`pair_prologue`) is `p + (left_i + right_j)` and the bf16 copy the first TriMul reads in one pass (bit-identical to the unfused statements); `TemplatePairInput` (new family
`pair_input`) is the template term (distance-bin row, the quaternion's four columns), the sum with the single stream's projections and the static pair features, the pair
mask and the zero pad of the global tokens / TriMul tail in one pass (it skips the reads where the pair mask is 0; equal to the statements to fp32 rounding, the quaternion
Linear's four products added in order). Same process, alternating, CUDA graph, 6 warm reps (`g3_ab.py 16 100 bf16ip+bf16i+bf16`, suffixes `p` / `i` = that fusion off), H100:

| mode | s / 16 designs | vs unfused | denoiser output vs float64, rms Angstrom, steps 0 / 50 / 99 |
|---|---|---|---|
| bf16, prologue and input unfused | 1.874 | 1.000x | 3.3e-4 / 1.5e-3 / 1.5e-2 |
| + `PairPrologueCast` | 1.759 | 1.065x | same (bit-identical) |
| + `TemplatePairInput` (default) | 1.656 | 1.132x | 2.9e-4 / 1.5e-3 / 1.5e-2 |

(spread of the warm reps <= 2 ms in each row). What is left of the step (eager census, `g3_prof.py census`, `g3_gemm.py`): the engine's own kernels (TriMul 3.4 ms, stream add 2.4,
Transition 2.1, structure IPA 1.9 + 1.7 for its pair kernels), and the **fp32 GEMMs, about 4.2 ms (23 %)**: the structure IPA's projections (`[2048, 2112] x [2112, 384]` x8: 0.66 ms,
`[2048, 384] x [384, 1152]` x8: 0.48), the single-stream Linears (`384 x 384` x44: 1.1), the reduced IPA's read-out (`[2304, 1728] x [1728, 384]` x5: 0.49) and its pair bias /
read-out (`[331776, 128] x [128, 12]` and a `bmm` over `[B*N, 12, 144] x [B*N, 144, 128]`, 0.94 ms together, two reads of the fp32 pair). The big GEMMs run at about 40 of the
H100's 67 fp32 TFLOP/s (SIMT, cuBLAS `sm80_xmma ... ffma`); only a different arithmetic (3xTF32 for the projections, which keeps fp32 accuracy) or a fused reduced-IPA pair kernel
(one read of the pair for the bias and the read-out) would move them. Neither is built.

The sampler amplifies a per-step difference: the finished structures of fp32 and bf16 from the same noise differ by 1.8 A rms (fp32 against float64: 0.35 A; the release's
eigh sign: 1.2 A), with the same statistics (CA-CA 3.851 +- 0.017 A in every mode, radius of gyration 14.05-14.09 A, closest non-bonded CA pair 4.19 A in bf16 against 4.33 A
in fp32 on the mean of 16). `precision: fp32` keeps the previous numerics.
- Not wired: motif scaffolding and binder conditioning (the release's conditioning features); (`--mpnn` is wired since the fourth round: Calpha-only ProteinMPNN, see there).
- The release builds the pair-quaternion feature with `torch.linalg.eigh` of N^2 4x4 matrices, whose eigenvector sign is arbitrary (CPU and GPU agree on
  about half of the pairs, and fp32 and fp64 runs of the release differ by ~1 A rms for that reason). `load_model(..., quaternion_sign="eigh")` (library only) reproduces the release
  (not graph-capturable, ~10 % slower); the default `"canonical"` picks w >= 0 in closed form and gives the same quality statistics with a different sample per noise.


## Design binders (PXDesign)

PXDesign ([bytedance/PXDesign](https://github.com/bytedance/PXDesign), Apache-2.0) designs a binder by diffusion alone: its
release holds no trunk, only a condition embedder (1.2 M parameters, run once a design) and a Protenix diffusion module
(137.8 M) that the sampler runs `N_step` times for every batch of samples. `foldjet.models.design.models.pxdesign.connect` puts all three
of that module's transformers on the engine's stacks, the same blocks the engine runs for Protenix folding, and takes the
samples out of one more piece of upstream's own work:

| part | blocks | the engine's stack |
|---|---|---|
| `token` | 16 | `TokenDiTStack("protenix", ...)`, the pair the sampler broadcasts over the samples taken once |
| `encoder_atom` | 4 | `AtomDiTStack("protenix", ...)` over the trunked atom pair, 32 queries x 128 keys |
| `decoder_atom` | 4 | the same |
| `encoder_pair` | 0 | no stack: upstream's own encoder, over one sample of the trunk (needs the two above) |

```python
from foldjet.models.design import pxdesign

with pxdesign.connect(model) as moved:   # model: upstream's ProtenixDesign
    ...                                  # upstream's sampler, now on the engine
```

or, for a whole run of upstream's CLI (it builds the model itself):

```
foldjet design binder -- infer -i target.yaml -o out --N_sample 16 --dtype bf16
```

That line used to fail with "unknown generation model 'infer'": after a `--` click fills
the command's optional MODEL from the release's own first word. `model_and_arguments`
puts a word that is not one of `generation.MODELS` back at the head of the arguments and
takes the default model; `design generate` is left to refuse an unknown name by name,
because its own default (rfd4) is spelled in FoldJet's options and has nothing to pass
through.

The blocks share upstream's parameter objects, so the release's weights are what run and nothing is copied, and only the
modules' `forward` is replaced: upstream's data pipeline, conditioning, atom pair construction, sampler and output files are
its own. Tokens are padded up to a bucket and the padding masked out of the keys, as the folding path pads its buckets --
the design bucket, 64, with the token path padding to its backend's own tile where that is larger (see "The bucket and the
tile" below); the atoms need no padding (the atom blocks window them themselves).

The atom blocks hoist one pair bias for all the samples of a call. Upstream builds the trunked atom pair from the reference
features, the trunk single and the trunk pair, all of which the sampler expands over the samples, so the pair it writes
repeats over them -- but as a written tensor, not as a broadcast view, so the connector checks the repetition rather than
assuming it. The check is answered **once a shape**, not once a call: it ends in a Python `float`, which is a host read, and
on the per-step path that drained the launch queue twice a step and made a capture impossible. What it guards against is a
release whose encoder writes genuinely different values per sample -- a property of how that pair is built, which does not
change between the steps of a call -- so the first call of each shape answers it for the rest.

`encoder_pair` moves no blocks: it narrows the trunk single and the trunk pair back to one sample before upstream's own
encoder runs, so that pair is built once a call instead of once a sample. What comes out keeps the samples wherever they
differ -- the token representation and the atom single are built from the noisy coordinates, which are per sample -- and the
atom conditioning and the trunked atom pair come back with one sample, which is what the atom blocks take. It refuses an
input the sampler did not broadcast, and it needs `encoder_atom` and `decoder_atom`, the two parts that read what it narrows.

`conditioning` moves no blocks either. Protenix runs `DiffusionConditioning` (AF3 Algorithm 21) inside `f_forward`, so the
sampler pays it once a **step**, and most of it has nothing to do with the step: the whole pair branch is the trunk pair
and the relative position encoding, and the single branch's first projection is the trunk single and the input single.
Only the noise embedding and the two single transitions after it see `t_hat_noise_level`. The part sends upstream's own
submodules through in upstream's order and keeps the result of the branch the noise level cannot reach for as long as the
sampler hands in the same four objects -- identity, with the tensors held and their version counters checked, so an
in-place write or a new call rebuilds it. `use_conditioning=False` is left to upstream, which zeroes the trunk there and
may do it in place. The outputs are bit-equal to upstream's at every noise level (`tests/design/test_pxdesign.py`).

What the noise level does reach is the same for every sample of a step: the sampler builds `t_hat` as one scalar expanded
over the sample axis, so the noise embedding, the two single transitions and the token embedding `linear_no_bias_s(layernorm_s(.))`
(seven exact-fp32 `aten::mm`, 4.7 % of the step at 10 rows, upstream's torch under `highest`) were the same 10 rows (5 samples
plus the `PAD_WIDTH` stand-ins). Inside the sampler's denoiser call (`_same_noise_level()`) the part now runs them on one
sample row and the consumers broadcast it: same precision, same ops, 1.14 / 1.16 / 1.17x of the CUDA-graph step at L 192 / 320 /
448 (alternating A/B, `tools/design_measure/px_cond_ab.py`), accuracy vs fp64 as before (1.7-1.9e-7 relative), the step output at the
noise floor of a 1-ulp input change. `design.pxdesign.one_noise=0` turns it off. TF32 for those GEMMs was measured and not applied
(1.011-1.014x on top, 2.4e-4 error); numbers in the engine's `docs/h100/token_dit_len64_followups.md` section 9.

The token blocks' own conditioning side was checked for the same redundancy and has none left: the engine's blocks take the
broadcast single as one conditioning (`cond.stride(0) == 0`), so their AdaLN / gate GEMMs already run on one row (16 GEMMs of 192
rows, 2.8 % of the step's kernel time at L 192 in the graph-off profile). What a step graph still ran every replay, though not depending on the step at all,
was found with a replay-level kernel profile (`tools/design_measure/px_replay_kernels.py`) and is now hoisted, same arithmetic:

- the engine's weight packs and the trunk pair's bias (`token_pack_vector`, `pair_bias_tc_k`, the atom packs: 17 % of the replay at L 192):
  the capture runs under the engine's `static_weights()` + `static_inputs()` (`_GraphedStep._capture`; the weights and the trunk pair are fixed for
  the life of the graph, a new call re-captures; a tensor made inside the step is never served from an eager entry). 1.19 / 1.16 / 1.16x.
  `design.pxdesign.hoist_static=0` turns it off.
- the atom encoder's atom conditioning `c_l` and trunked atom pair `p_lm` (the reference features, the trunk single and the trunk pair only, no
  noisy coordinate, no noise level; ~17 small kernels, the pair LayerNorm / MLP and, because `p_lm` was a new tensor every step, the atom blocks'
  pair LayerNorm and bias too): built once a call, by upstream's own encoder at the first step; later steps run what is left of it (noisy positions,
  atom transformer, aggregation) on the kept tensors (`_one_sample_encoder`; `c_l` / `p_lm` bit-equal to a whole run,
  `tests/design/test_pxdesign.py`). 1.15 / 1.16x on top. `design.pxdesign.encoder_once=0` turns it off.

Together 1.37 / 1.34 / 1.34x of the CUDA-graph step at L 192 / 320 / 448 (`tools/design_measure/px_hoist_ab.py`, alternating A/B, numbers in the
engine's `docs/h100/token_dit_len64_followups.md` section 10).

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

### The conditioning, and what the command is (2026-12-14)

The conditioning was the one named leftover, so it was split before it was touched: each of its children timed on the GPU
over 200 steps, 64 designs in one call, marked by whether the noise level reaches it.

| | a call | 200 steps | |
|---|---|---|---|
| the pair branch (`relpe`, `layernorm_z`, `linear_no_bias_z`, two pair transitions) | 1.49 ms | 298.1 ms | hoistable |
| the single branch's first projection (`layernorm_s`, `linear_no_bias_s`) | 0.03 ms | 6.3 ms | hoistable |
| the noise embedding and the two single transitions after it | 1.43 ms | 285.1 ms | **per step** |
| the function's own `cat`, `unsqueeze` and adds | 0.23 ms | 45.4 ms | |
| **`diffusion_conditioning`** | **3.17 ms** | 633.0 ms | 0.8 % of upstream's sampler, 6.9 % of the connected one |

So a bit under half of it is hoistable, and the `conditioning` part hoists exactly that: measured with the four other
parts connected, `diffusion_conditioning` goes **3.25 -> 1.87 ms a call** and its pair branch runs once (n=1) instead of
200 times. At the step that is **35.5 -> 34.1 ms, 1.04x**; over the whole 200-step loop, 0.28 s of 7.2 s. It is small and
it is exact, and it is all there is in that path: the remaining 1.43 ms a call is the noise embedding's own transitions,
which cannot be hoisted because they are what the noise level feeds.

Against the command, the loop is no longer the thing. The same run, end to end in one process:

| section | upstream | engine (all five parts) |
|---|---|---|
| build the model | 21.13 s | 21.44 s |
| load the checkpoint | 0.42 s (warm page cache; 13.2 s cold) | 0.39 s |
| connect the engine stacks | -- | 1.43 s |
| the sampling loop | 80.73 s | 6.91 s |
| write the designs | 1.91 s | 1.40 s |
| **the command** | **111.15 s** | **38.44 s (2.89x)** |

and with the draw below as well, **21.07 s (5.28x)**: 22.06 -> 3.50 s on the build, the sampler untouched (6.98 against
6.95 s).

**11.8x on the diffusion loop** (403.1 -> 34.1 ms a step) and 2.89x on the command, and after that the largest single item
in the path is not the sampler: `ProtenixDesign.__init__` draws initial values for 137.8 M parameters that
`load_state_dict` then overwrites, **21.4 s, 56 % of the connected command**.

It is slow for one reason, and the fix is **22.06 -> 3.50 s on that section and 39.60 -> 21.07 s on the command (1.88x)**,
with the sampling loop unchanged (6.98 against 6.95 s) and the 22 s reproduced on a repeat run. Protenix's `Linear`
initialises through OpenFold's `trunc_normal_init_`, which asks **SciPy**
for `truncnorm.rvs` and copies the samples in, one `Linear` at a time. `pxdesign.drawn_by_torch` -- entered by
`connected_models`, so it is on for a whole run through `foldjet design generate pxdesign` -- is the same draw from
`torch.nn.init.trunc_normal_`: the same truncated normal, the same standard deviation (`sqrt(scale/fan) /
truncnorm.std(-2, 2)`, written out with `math.erf` so nothing needs SciPy to say what SciPy's number is) and the same
bounds. Nothing is skipped and nothing is left uninitialised, so a weight the checkpoint happens not to carry still gets
the initialisation Protenix asked for; what changes is which generator is consumed and how long it takes.

**It does not change any design.** Upstream seeds *after* it builds the runner --
`pxdesign.runner.inference.main` calls `seed_everything(seed=...)` per seed in `configs.seeds`, after
`InferenceRunner(configs)` has constructed and loaded the model -- so the sampler starts from the same state either way,
and the designs of a given seed are the same designs. (SciPy's draw consumes NumPy's global generator and torch's
consumes torch's, which is why this has to be said rather than assumed.)

The other two releases were checked for the same waste. **BoltzGen already does this itself**, and better:
`boltzgen.model.layers.initialize.skip_weight_init()` collects `(tensor, scale, fan)` instead of drawing, and
`Boltz.load_from_checkpoint` draws afterwards only the parameters the checkpoint did not carry -- the same SciPy
`truncnorm`, skipped rather than made fast. **RFD4's engine trunk** is FoldJet's own and does draw weights that
`load_rfd4_trunk_state_dict` overwrites a line later (`foldjet.models.design.models.rfd4.engine_trunk`, which is why it fences the CPU
and NumPy generators around the construction) -- but it draws them with the engine's own initialiser, not SciPy's, and it
is **2.18 s** of a run, measured against 0.06 s for the state-dict load and 0.01 s for `compile_blocks`. It is left
alone: taking it to zero means building `RFD4Trunk` on the meta device, and filling a meta module from
`load_rfd4_trunk_state_dict` needs the engine side to assign rather than copy.

### The command around the sampler (2026-12-15)

Timed from the shell, 8 designs, one seed, engine with every part connected, H100:

| | |
|---|---|
| `import torch` | 1.23 s |
| the rest of the imports, to `pxdesign` | 1.81 s |
| the command itself | 14.23 s |
| the interpreter's own teardown, after the command returned | 2.65 s |
| **the whole command, shell wall** | **20 s** |

and inside the command: `init_model` 3.68 s (25.7 %), the engine's own `connect` 1.29 s
(9.0 %), the checkpoint 0.43 s, the dataset and loader 0.01 s, the inference loop 4.71 s
(32.9 %, of which `sample_diffusion` is **2.18 s**) and about 4.2 s in the runner's
other work.

So the sampler this chapter spent its effort on is **11 %** of a small PXDesign command,
and 29 % of the command is the process rather than the run (3.0 s of imports, 2.7 s of
teardown). The import side has nothing like RFD4's accident in it -- 4.17 s of self time
over 4656 modules, the largest single one 0.29 s -- so what is left to take here is the
teardown (`foldjet.models.design.generation.leave`) and upstream's own construction.

The 4.2 s has a name. A `cProfile` of the whole command puts **8.1 M calls of
`biotite.structure.io.pdbx.cif._is_empty` and 7.8 M of `_parse_data_block_name` inside
two `CIFFile.deserialize` calls** -- the input structure, parsed in Python, twice. That
is not the engine's and it is not the sampler's, but it is the next host item in this
command, and the shape of the fix (parse once, hand the second reader the same object)
belongs to whoever owns the input path.

### The step, replayed (2026-12-14)

PXDesign has no CUDA graph of its own: the sampler calls the diffusion module once a step
and `N_step` is 200, so at a few designs the step is launch-bound rather than busy --
the utilisation audit reads 1.45 s of launch-bound host time in a 21 s one-design command
and 3.2 % of the card busy. `_graphed_step` captures that one call, keyed on the noisy
coordinates' shape and the identity of the trunk tensors the whole call shares, and
replays it from the third step of a shape onwards. Every draw of the sampler -- the
centring augmentation, the noise -- stays in upstream's loop, outside the capture, so a
replay is the eager call's own kernels on its own data, which
`test_a_replayed_step_is_the_eager_step` asserts by `torch.equal`.

It needed one thing first: the trunked-pair check ended in a Python `float`, twice a
step, and a capture cannot contain a host read at all. It is now answered once a shape.

The sampler, median of five warm repeats (`--seeds 101 102 103 104 105`, one process a
cell, 200 steps, bf16, H100):

| designs | upstream | connected + graph | connected, no graph | engine / upstream |
|---|---|---|---|---|
| 1 | 4633 ms (4525-4821) | **808** (795-1081) | 3085 (2898-3220) | **5.73x** |
| 4 | 7053 (7025-7189) | **1160** (1127-1391) | 3376 (3270-3618) | **6.08x** |
| 16 | 21640 (21591-21694) | **2148** (2146-2479) | 3417 (3296-3562) | **10.07x** |
| 48 | 60986 (60797-61081) | **4952** (4943-5188) | 5500 (5482-5766) | **12.31x** |

and the whole command, the same five seeds in one process:

| designs | upstream | connected + graph | connected, no graph | engine / upstream |
|---|---|---|---|---|
| 1 | 60.04 s | **21.86** | 34.92 | **2.75x** |
| 4 | 71.07 | **23.80** | 34.75 | **2.99x** |
| 16 | 145.27 | **28.82** | 37.07 | **5.04x** |
| 48 | 344.52 | **42.21** | 53.37 | **8.16x** |

The graph is what makes the small cells: at one design the connected stacks alone are
1.50x on the sampler and the replay takes it to 5.73x, because what is left there is
launches and not arithmetic. The first repeat of each engine cell is the one that is
slower (1081 against 808 ms at one design, 2479 against 2148 at sixteen) and every
repeat after it is flat; that is the kernels' own first use, not the capture. The
capture itself is paid once a *call*, because a call's trunk tensors are new objects
and the key holds the tensors rather than their addresses -- and it costs
`_STEP_WARMUPS + 1` steps and an instantiate, which is why the repeats are flat anyway.

### Steady window 98 -> 98.9 %: the two chunks of a seed in one graph (2026-12-24)

What was left after the fused step (97.95 / 98.54 / 97.97 %) is the card's idle time *between dependent kernels of one replay*: the step graph is 345 nodes, the card idles 0.2-0.3 us between two of them (nvidia-smi counts it; the graph-level nsys trace, which sees a replay as one span, does not -- over the warm seeds it reads 99.5 % busy, of which 0.16 % are the 8 us between two replays and 0.3 % the eager refill of a new seed, which keeps the card busy with small kernels). A node-level trace (`--cuda-graph-trace=node`, one seed) ranks them: 16 conditioning branches already run on side streams; the 128x128 TF32 GEMMs and the TMA attention show 2-10 us of "gap" before them that is the other branch's kernels (not idle); every other node is 0.4 us in the trace (inflated by the tracer), i.e. fusing a node away is worth 0.005 % and the 20 us of the seed boundary are not idle. Fusing and PDL on the engine's own kernels could win ~0.2-0.4 % at the price of new kernel variants, so they were not taken.

`design.pxdesign.pair_graph` (default on): the two chunks of a seed (N = 16 is a chunk of 10 and a chunk of 6 padded to 10) are captured as **two branches of ONE step graph**, the second on a side stream forked from the capture stream and joined before its end, each with its own statics, step program, draws and sample streams (`_GraphedStep._capture(pair=True)`, `pair_chunks` in the sampler). A replay is the step of both chunks; while one branch waits between two dependent kernels the other's run, and the card's idle falls with it. The chunks do not depend on each other, nothing about a sample changes (its stream, its rows, its kernels' shapes), so the designs are the same bits. Needs the fused step and an even number of chunks (an odd count, one chunk, or a capture that does not fit -- `pair_off` -- runs the chunks one after the other as before). The graph is still captured once per command and refilled in place for every later seed.

Same measurement as above (PDL1 quick start, binder 80, five seeds, H100, old/new alternating in one job, three repetitions; `h2pxutil_pxd.py`, old = the unmodified design trees, `--nopair`-equivalent):

| N | | steady, warm seeds | steady, command's window | whole command | warm seed's loop |
|---|---|---|---|---|---|
| 16 | before | 97.94 / 97.97 / 98.53 | 97.77 / 97.81 / 98.54 | 61.4-63.0 | 1.92-1.93 s |
| 16 | **pair_graph** | **98.81 / 98.89 / 98.81** | 98.82 / 98.91 / 98.84 | 60.9-61.8 | 1.77-1.78 s |
| 32 | before | 98.81 / 98.60 / 98.24 | 98.61 / 98.55 / 98.17 | 76.1-76.3 | 3.73-3.83 s |
| 32 | **pair_graph** | **98.96 / 98.93 / 98.93** | 98.95 / 98.84 / 98.93 | 72.5-76.2 | 3.47-3.53 s |

The per-seed plateau of the warm seeds is 98.6-99.0 (before: 97.8-98.7). The step is also ~8 % faster (the gaps were card time). Binder 150, N = 16: 99.0 -> 99.3, the same loop time.

Same seeds, same designs: `--deterministic`, 3 seeds x 16 designs: 48 CIFs byte-identical to the reference of the tree before this change, ten consecutive runs, no NaN; pair against one-after-the-other at N = 32 (four chunks, two graph launches a step), 20, 10, 12, 30 (three chunks, unpaired) and binder 150: 0 differing files. `tools/design_measure/px_fused_check.py` (real PXDesign environment, toy graphed denoiser) also checks 2 / 4 chunks paired and 3 unpaired, bit for bit against the unpaired run, and the second call that refills the graph. The engine is untouched, so no kernel, prebuild or judge case changes.

### Steady window 97 -> 98+ % (2026-12-24)

What was left after the graph reuse (97.1-97.4 % steady over the warm seeds, N = 16, binder 80, PDL1, five seeds) was two things, both found with nsys (graph-level trace) and torch's sync debug mode:

* **Three host waits at every seed's start.** `noise_schedule.cpu()` (a card-to-host copy of the cached schedule), and the three `torch.tensor(list, device=cuda)` of the per-step constants, are copies from/of pageable memory: each returns only when every kernel queued before it has finished, which at a seed's start is the last chunk of the seed before. nsys read a 114-124 ms `cudaStreamSynchronize` there; the card then sat idle through the sampler's set-up (the eager refill pass, ~25 ms of host). The schedule's host copy and the step constants are now made once per command (`_HOST_SCHEDULE`, `_STEP_TABLES`, keyed on the cached schedule tensor).
* **~15 small kernels around every replay.** Centring + rotation, the step's noise, the Euler update, the copies in and out of the graph's statics: 100 us of a 4.8 ms step, in which the card ran no replay. `design.pxdesign.fused_step` (default on) captures them in the step graph with the module call (`_StepProgram`): the state (coordinates, step counter, the block of draws and rotations, a `[steps, 3]` table of `t_hat`, `noise_scale_lambda * delta_noise_level`, `eta * (c_tau - t_hat)`) lives in static buffers, the step reads its row with a device index, and one step is one graph launch (graph to graph gap 8 us). The draws stay one `normal_` per sample per `NOISE_BLOCK`, enqueued between replays on the same stream, so a sample's stream is untouched. The constants are the host loop's expressions on the same host values, kept as float32 on the card: float32 only (`dtype`, schedule), else the old loop runs.
* The CIF writers and the loader worker run at `nice 10`: eight writers and the loader share the job's CPUs with the thread that launches the replays, and a launch thread that lost the CPU for ~10 ms (two replays ahead) left the card idle.

Steady window = `tools/design_measure/window.py` over the warm seeds (seeds 2-5), PDL1 quick start, binder 80, N = 16, five seeds, H100, alternating, three repetitions (kit `h2pxutil_pxd.py`):

| | steady, warm seeds | steady, whole command's window | whole command | warm seed's loop |
|---|---|---|---|---|
| before graph reuse (seed-to-seed pipelining only) | 92.9 / 93.8 / 92.9 | 93.1 / 93.2 / 93.2 | 58.8-62.1 | 2.04-2.06 s |
| graph reuse (the tree before this change) | 96.8 / 97.6 / 96.5 | 96.6 / 97.0 / 96.6 | 62.2-63.4 | 1.96-1.99 s |
| **this change** | **97.95 / 98.54 / 97.97** | 97.96 / 98.56 / 97.98 | 61.9-63.5 | 1.92-1.93 s |

N = 32 (3.8 s a seed): 97.0 / 97.7 / 97.6 before, **98.3 / 98.1 / 98.0** after. One seed (N = 16): the command's window 98.0 / 98.0 / 98.0 before, 98.3 / 98.2 / 97.8 after; whole command 23-27 % (7.2-8.1 s of wall, most of it start-up). The whole command of five seeds is 62-65 % for the same reason (15 s of wall, ~5 s before the first step). The tail of the last seed (its last chunk's files) is outside the steady window by definition.

Same seeds, same designs: `--deterministic`, 3 seeds x 16 designs: all 48 CIFs byte-identical to the tree before this change (graph reuse on, `fused_step` off) and to the reuse-off reference. `tools/design_measure/px_fused_check.py` (the real PXDesign environment, a toy graphed denoiser): fused = eager bit for bit over 40/24/200 steps, N = 14/25/10, including a second call that refills the graph.

The atom pair-bias tables the engine hoists (`(4, 40, 32, 128)` fp32) have no NaN: a measurement of the 8 tables after the capture and after each refill gave 0 NaN and 25,856 `-inf` -- the masked keys (outside `[0, N)` or masked; `h_pair_bias` writes `-inf` there by design) -- so the "NaN rows" of the earlier note were `-inf`, a counting by `isfinite`.

What is left of the 2 % below 100 is inside the graph: ~335 kernel nodes a step, and the card idles ~0.2-0.3 us between dependent nodes. That is the engine's kernel count, not the sampler's.

### The gaps between two seeds (2026-12-23)

The steady window of a multi-seed command (PDL1 quick start, N=16, 200 steps, `--seeds 101..105`; `tools/design_measure/window.py` over the warm seeds) was 84-86 %: inside a seed the card
is busy, and every seed boundary left it idle ~0.4 s of ~2.6 s. Per-phase wall stamps (a trace in the sampler, a `nvidia-smi` 100 ms log) put it as:

| idle at a seed boundary | before | now |
|---|---|---|
| featurizing the next seed (the loader has 0 workers for one target; `Featurizing` -> `N_asym` line) | 135 ms | 10-30 ms |
| forking 8 writer processes before the first chunk | 110 ms | 2 ms |
| two eager steps (3 x 15 ms host) before the capture | 45 ms | 0 |
| the capture itself (warm-up pass 21 ms, graph entry 8, capture 48) | 80 ms | 80 ms |
| the last chunk's files after the card is done | 25-45 ms | 15-35 ms |

* **The next seed is featurized while the card samples this one.** With several seeds and one target `streamed_dump` builds one persistent single-worker loader (forked once, in the cold seed)
  and, the moment the batch of seed *s* has arrived, resets it onto seed *s+1* (`_SeededItems` sets `random`, NumPy and torch to what upstream's `seed_everything(seed)` would have set just
  before featurizing, so the features are bit for bit upstream's). `runtime.off=prefetch` goes back to featurizing in the main process.
* **The writers are forked once per command** (`_WriterPool`): a target is a message (atom array, directory), a design is a message (its coordinates). The files are the same
  `save_atoms_to_cif` calls.
* **`STEP_CAPTURE_AFTER = 0`**: every sampler call is a new trunk (the reference conformer, so the atom pair `c_l`/`p_lm` and the engine's hoisted pair biases the graph reads, differ per seed),
  so a seed always captures; the two eager steps in front of it only added host time.

Same seeds, same designs: `--deterministic` (kit runner `h2pxutil_pxd.py --det`), 3 seeds x 16 designs, old tree against new: all 48 CIFs byte-identical.

What is left per seed is the capture (80 ms of host with the card idle). Reusing the graph from seed to seed was tried (equal-values check on the held trunk): `ref_pos` differs per seed, so the
hoisted atom pair and its pair bias would have to be refreshed in place in the engine, which no hoist API does today.

### Sixteen workers for one JSON entry (2026-12-15)

What is left of a connected command is host-side, and the utilisation audit named it:
`selectors.py:select` is 0.95-1.53 s of every PXDesign command measured, at every design
count. It is the inference dataloader. `pxdesign.configs.configs_infer` asks for
**`num_workers: 16`**, and that dataset holds one item per *target*: the quick-start run
forks sixteen worker processes out of a CUDA-initialised interpreter to read a single
JSON entry, and the main process then waits on their pipes to shut them down.
`chosen_workers` reads the dataset's length and sets the count from `workers_for`, as
the BoltzGen connector does for its own loader, and `workers="upstream"` leaves
`--num_workers` alone.

In-process command time at 48 designs, three repeats, medians (the engine arm
throughout, so this is host waste on top of the 8.16x above):

| | the command | its inference loop |
|---|---|---|
| upstream's 16 workers | 17.60 s (17.41-18.23) | 8.07 s |
| the worker count from the run | **16.22** (16.16-16.27) | 6.80 |

**1.38 s**, with the sampler untouched (5157-5218 ms in both arms).

A writer thread was built next, for the audit's `cif.py:write` (0.66 s) and
`cif.py:as_array` (0.50 s) frames, and then dropped: **on this path nothing calls
`DataDumper.dump` at all**. The `infer` command writes one `.pkl.gz` per target, there is
no `7. dumper.dump` section in its breakdown, and deferring the dump to a thread moved
nothing -- 36.57 and 36.77 s against 36.66 and 36.80 s at 48 designs with five seeds. So
the write this command does is not on the critical path, and whatever wrote those cif
frames in the audit is on a path these runs do not take. The thread is gone rather than
shipped unused; it changed the error path for nothing.

### The bucket and the tile (2026-12-14)

The bucket this connector publishes is the design bucket, `connector.BUCKET` = 64, as every design model in this package.
The token path pads further, to 128, and that is the backend's tile rather than the package's bucket: the fused H100
inference block's gate ends in `single.shape[2] % 128 == 0`
(`foldjet_engine.kernels.integrations.token_dit.serves`), and a call off that tile is not served more slowly, it is
**refused**. Sixteen samples, the release's widths (768 / cond 384 / pair 128 / 16 heads), bf16, the 16 blocks, median of
20 warm calls:

| padded `L` | the block's route | one stack call | a sample-token |
|---|---|---|---|
| 128 | fused | 3.251 ms | 1.5876 us |
| 192 | **`BackendUnsupported`**: "outside the fused H100 inference block's range ... L a multiple of 128" | -- | -- |
| 256 | fused | 3.376 ms | 0.8242 us |
| 320 | **`BackendUnsupported`**, same reason | -- | -- |
| 384 | fused | 3.915 ms | 0.6372 us |

So on this card the tile is a condition of the path existing, not a tuning knob, and there is no torch fallback under it:
192 and 320 are whole design buckets and the `cuda` backend raises on both. `pxdesign.token_tile` therefore reads the tile
off the stack's own backend -- 128 for `cuda`, the bucket itself for `pytorch` and for `triton`, whose token block computes
in torch (`TokenDiTProtenix._forward_triton`) and tiles nothing -- once, when `connect` installs the forward.

Two things follow. At the quick-start target the two rules agree: **196 tokens pad to 256 under either**, which is why the
command matrix below cannot see the bucket at all, and why the change is a correction to what the module publishes rather
than a change to what the H100 runs. And where they disagree -- 140 tokens, say, 192 against 256 -- the tile's extra
padding is nearly free at this scale: 256 costs 3.376 ms against 128's 3.251, 4 % more time for twice the tokens, because
16 samples of 16 blocks at these widths are bound by the weights and the launches and not by the padded rows. On a card
whose blocks compute in torch the bucket is now 64 rather than 128, so a length between the two pads to fewer rows than it
used to; on H100 nothing moves.

On one call of each transformer with the released weights and a real step's inputs, the engine stack on its `pytorch` backend
is upstream's own block to a relative rms of 1e-6 (token), 2e-6 (encoder atom) and 1e-6 (decoder atom). The H100 kernels
(`cuda`, the default on that card) compute in bf16 whatever the input dtype, at a relative rms against upstream of 1.2e-3
(token), 1.6e-4 (encoder atom) and 1.0e-4 (decoder atom) -- so a sampling trajectory from a given seed follows a different
path, as two bf16 implementations of a diffusion sampler do, and the designs of a seed are not upstream's designs.

**Update (2026-12-22): the tile is 64 on an H100.** The engine's fused H100 inference block now serves `L % 64` (bf16 and
fp32/TF32): its cores run 128-query tiles, and a last tile that holds 64 real rows loads zeros or the next sample's rows,
clamps the bias rows it reads and skips the stores past the sample (`attn_fwd.cu` / `attn_tf32.cu`; the SwiGLU GEMM's loads
zero-fill and its TMA stores clip). `pxdesign.token_tile(stack, dtype, device)` therefore asks the engine
(`token_dit.length_tile`) and the H100 pads to the design bucket itself; any other `cuda` card keeps 128. The tile table in "The bucket and the tile" is
the state before. The real command runs the token blocks in **fp32** (TF32 tensor cores: `single`, `cond` and `pair` reach the
stack as fp32), so the fp32 core is the one that matters here. 64 designs, 200 steps, one chunk, `--dtype bf16`, the sampler's
steady window (median of 3 alternating runs, 0.1 s resolution), old rule (pad to 128) against the bucket:

| tokens (padded old -> new) | steady window, old | new | |
|---|---|---|---|
| 186 (256 -> 192) | 10.0 s | 9.6 s | 1.04x |
| 300 (384 -> 320) | 14.5 s | 13.6 s | 1.06x |
| 420 (512 -> 448) | 18.0 s | 17.1 s | 1.05x |
| 196 (256 -> 256, control) | 10.2 s | 10.4 s (reversed order: 10.4 / 10.4) | same code path |

Steady utilisation stays 99.6-100 % in every run. The block alone (CUDA graph, same process, alternating old padded call against
the exact length): fp32 1.04-1.26x, bf16 1.05-1.24x (A = 5 / 16 / 48 samples; `tools/design_measure/token_len_scaling.py`).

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

`foldjet.models.design.hallucination.boltzdesign.connect` puts those stacks on `foldjet_engine.modules.pairformer.Pairformer`:

| part | blocks | where |
|---|---|---|
| `trunk` | 48 | `Boltz1.pairformer_module` |
| `confidence` | 4 | `Boltz1.confidence_module.pairformer_module` |

```python
from foldjet.models.design import boltzdesign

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

**The MSA module is 7 % of the step, and that is why it is still upstream's.** BoltzDesign1's shipped `distogram_only`
default does not go through `get_distogram_confidence` at all -- it calls `Boltz1.get_distogram` (`model.py` l.255), which
is the input embedder, then `recycling_steps + 1` rounds of [MSA module, 48-block Pairformer], then the distogram head,
and `total_loss.backward()`. So the gradient-carrying part of a step is those three modules, and the MSA module is four
`MSALayer` of it. Measured on an H100 at the released widths, forward + backward, median of 5 (the release's schema parser
needs rdkit, which is not in this environment, so the features are built at the released widths rather than read off a
target; `msa_depth` is 1, which is what `boltzdesign_utils` l.794-798 feeds -- the designed sequence as the single row):

| forward + backward, fp32 | L = 100 | share | L = 192 | share |
|---|---|---|---|---|
| MSA module (4 blocks) | 23.4 ms, 2.11 GiB | **7.3 %** | 57.9 ms, 6.48 GiB | **8.7 %** |
| trunk, upstream (48 blocks) | 297.9 ms, 16.40 GiB | 92.6 % | 610.1 ms, 61.81 GiB | 91.3 % |
| distogram head | 0.2 ms, 1.24 GiB | 0.1 % | 0.3 ms, 1.28 GiB | 0.0 % |
| *the gradient path* | *321.6 ms* | | *668.3 ms* | |
| trunk on the engine (`cuda`) | 328.5 ms, 6.35 GiB | 0.91x | 335.5 ms, 20.26 GiB | **1.82x** |
| *the gradient path, engine trunk* | *352.2 ms* | 0.91x | *393.7 ms* | **1.70x** |

An `MSALayer` is a Pairformer pair block plus an MSA track -- `tri_mul_out`, `tri_mul_in`, `tri_att_start`, `tri_att_end`,
`z_transition`, and then `outer_product_mean`, `pair_weighted_averaging`, `msa_transition` -- and at L = 100 those eight
cost 1.09 / 0.91 / 1.29 / 1.38 / 0.68 / 0.80 / 0.97 / 0.44 ms, 7.55 ms a block forward+backward, 30.2 ms over the four
(2.35 / 2.35 / 2.73 / 2.85 / 1.95 / 1.95 / 1.12 / 0.47 ms at L = 192, 63.1 ms over the four).
The engine has every one of them (`foldjet_engine.modules.msa` carries `MSAPairWeightedAveraging` and `OuterProductMean`
beside the AF2 attentions, and Boltz-1's 64 / 128 / 8 x 32 widths are inside their H100 contract), so connecting it is
possible -- but it would buy at most 7 % of a step, and it would buy it in **bf16**, which is the precision this trunk
already refuses (the gradient table above: a relative rms of 1.1 means a different descent direction, not a faster one).
The same backend table says the connected trunk is 0.91x at L = 100 and 0.93x at 128 -- slower, and only ahead from 192
on. Four more bf16 blocks on a step that is 91 % something else is not worth a connector, so the MSA module stays
upstream's and this is the number that says why. (At L = 192 the share is 8.7 %, and against the *connected* trunk it is
14.7 % -- the MSA module is the one part of the gradient path the kernels do not shorten, so it grows as a share of what
is left. That is the number to come back to if bf16 ever becomes acceptable here.)

**The gradient path captures as one CUDA graph.** `torch.cuda.CUDAGraph` around the MSA module and the 48-block trunk,
forward *and* backward, at L = 192 on upstream's own fp32 modules: **captured**, warmed on a side stream first. So
whatever stands between BoltzDesign1 and a graphed step is in upstream's loop -- its per-step `.item()` logging, its two
`px[0].detach().cpu().numpy()` copies of the whole distogram, the featuriser -- and not in the modules the gradient
crosses. Nothing was built on that here: the loop is upstream's file, the capture was run to answer whether the
possibility exists, and it does.

Not checked: BoltzDesign1's loop end to end (this is the modules in isolation, with synthetic activations, not a
featurised target), the confidence stack's own timing, other lengths and cards, and the designs' quality.

### The step through the shared loop, and what a graph is worth (2026-12-14)

The possibility above was then used. Driven through `foldjet.models.design.hallucination` -- the shared loop, the
`boltzdesign1` spec row, `boltzdesign.predictor`'s fold -- the **whole step** captures:
`loop.capture(stage, values)` takes the sequence draw, the fold, the three live terms, the backward into the
parameters, `norm_seq_grad` and the SGD update as one `torch.cuda.CUDAGraph`, and every later step is a replay.
The row is built after the replay from the tensors the capture wrote, which is the one thing that has to stay
outside it. Median of 5 warm steps, spread in brackets, the input embedder stood in for by three frozen
projections (no rdkit here), everything from the MSA module on the release's own weights:

| step, L (binder 60) | eager | captured | | peak |
|---|---|---|---|---|
| 100, upstream fp32 | 251.12 ms (27.53) | **135.30 ms** (0.24) | **1.86x** | 13.57 -> 13.63 GiB |
| 150, upstream fp32 | 325.38 ms (5.04) | **292.11 ms** (0.72) | **1.11x** | 31.39 -> 31.45 GiB |
| 192, upstream fp32 | 515.56 ms (1.45) | **485.05 ms** (5.61) | **1.06x** | 53.39 -> 53.45 GiB |

The loss is the same number to four decimals in both arms at every length, which is the check that the graph is
the step and not a different one. Two things the table says plainly. The win is **launch time** and nothing
else, so it is largest where the device work is smallest -- 116 ms at L = 100, 33 at 150, 31 at 192, which is
about what 52 blocks' worth of kernel launches costs whatever the length. And a captured step is *steady*: the
eager spread at L = 100 is 27.53 ms and the captured spread is 0.24 ms, because a replay issues one thing.

The capture costs 0.06 GiB on top of a step's peak -- the graph's own pool, not a second copy of the
activations.

The same step with the trunk on the engine's H100 kernels, which is where launch count and device work pull hardest in
opposite directions -- bf16, so **this arm is not upstream's descent** (the gradient table above: relative rms 1.1; bf16
is not a precision this trunk tolerates by anyone's kernels) and the two columns are not interchangeable:

| step, L (binder 60) | engine eager, bf16 | engine captured, bf16 | | peak |
|---|---|---|---|---|
| 100 | 297.94 ms (25.23) | **46.15 ms** (0.97) | **6.46x** | 6.72 -> 6.79 GiB |
| 150 | 313.32 ms (45.11) | **116.45 ms** (0.45) | **2.69x** | 21.95 -> 22.02 GiB |
| 192 | 312.38 ms (319.39) | **133.28 ms** (0.54) | **2.34x** | 23.68 -> 23.74 GiB |

Eager, the kernels *lose* at L = 100 (297.94 against upstream's 251.12) exactly as the per-module table says they do
below 192 -- and captured, the same step is 46.15 ms, because what the kernels take off the device the launches were
paying for anyway. The eager spread at L = 192 is 319 ms on a shared node; the captured spread is 0.54 ms. A replay is
the only arm here that measures the same thing twice.

**Before the first step: 13 s drawing weights the checkpoint overwrites.** `Boltz1.load_from_checkpoint` constructs the
model and *then* loads the state dict over it, and the construction runs `boltz.model.layers.initialize` on every matrix
-- `trunc_normal_init_` goes out to `scipy.stats.truncnorm.rvs` **on the host**, once per tensor. The release's own
loader pays it (`boltzdesign_utils.get_boltz_model`), so this is not a harness artefact. Building the two modules a step
crosses -- the 48-block Pairformer and the MSA module -- takes **13.8 s**; inside `boltzdesign.without_random_init`,
which turns the eight initialisers into no-ops for the duration of a load that is about to overwrite all of them,
**0.6 s**. 13.2 s off the start of every design run, and nothing else changes: what the parameters hold until the
checkpoint lands is `torch.nn.Linear`'s own initialisation.

**The bucket: 64 for every stack.** Padding a design's tokens to 64 rather than 128 is the rule the other connectors follow; the engine's row-padded TriMul training route makes it free for the pair track, and since engine `AttentionPairBias` `cuda:h100_sm90` 8 the single track trains a ragged length too (the call pads to the kernel's 128 tile with a differentiable pad / cut instead of being turned away to Triton: at L = 150 and 192 it was refused by name, "L 192: a multiple of 128 only"). `SINGLE_TRACK_BUCKET` is gone; ef2inv's trunk (`d_single = 0`) and the Boltz stacks all take `BUCKET`.

## Design binders (BoltzGen)

BoltzGen ([HannesStark/boltzgen](https://github.com/HannesStark/boltzgen), MIT) designs a binder by running a Boltz-2 trunk
over the design spec (`recycling_steps` times, 4 by default) and then sampling coordinates with a fully fused, CUDA-graphed
diffusion module. Its layers *are* Boltz-2's, which the engine already has, so `foldjet.models.design.models.boltzgen.connect` puts the
trunk's two Pairformer stacks on `foldjet_engine.modules.pairformer` (`Pairformer`, `model="boltz2"`):

| part | upstream's module | blocks | the engine's stack |
|---|---|---|---|
| `trunk` | `pairformer_module` (`PairformerModule`) | 64 | `Pairformer`, `d_pair` 128, single track `d_single` 384, 16 heads |
| `token_distance` | `token_distance_module.pairformer` (`PairformerNoSeqModule`) | 2 | the same, pair only (`d_single = 0`), `d_pair` 64 |

```python
from foldjet.models.design import boltzgen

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

Two things about that capture, both found by measuring a design step rather than a stack:

* **the capture mode, and what it does not fix.** The capture asks for `capture_error_mode="thread_local"`, as every
  other capture in this repository does. Torch's default is `global`, which makes *every* thread of the process fail any
  CUDA call that is not capture-safe for as long as the capture runs -- and upstream's predict dataloader has a
  pin-memory thread doing exactly that (`pin_memory: true` is in BoltzGen's own `design.yaml`). A capture that happened
  to overlap a prefetch killed the run with `operation not permitted when stream is capturing`, from inside the loader,
  intermittently. **`thread_local` is not a cure for that, and it was wrong to record it as one (corrected
  2026-12-15).** It stops the capture from blaming another thread's calls; it cannot make a *pinned host allocation*
  legal, and that allocation is prohibited device-wide for as long as any capture is in flight. The mode is still right
  -- it is what keeps unrelated threads from failing -- but a loader that pins has to stop pinning: see the 100-design
  cell below.
* **when a capture is worth making.** `CAPTURE_AFTER` is 4, not 2, and only the first capture of a stack pays the full
  three warm-up passes (`_WARMUPS_AFTER` is 1 after that). A replay saves about half a call and a capture costs a few, so
  a shape has to come round about four more times before it pays for itself; at 2 a run captured shapes it then used
  twice -- the odd padded length a target's designs happen to fall into -- and paid for them twice over.

  What those two are worth, honestly: the warm-up cut is **about 0.3 s** a run here (two captures a stack, the second now
  costing two eager passes fewer, and only the 64-block stack's passes are worth anything), and the higher threshold
  changed **no** capture on this target -- its designs fall into one or two padded shapes and both recur four times or
  more, so nothing was captured under 4 that was not captured under 2. It is the pathological case it removes, not a cost
  that was being paid here. At the step the pair is inside the noise: 36.32 s against 37.79 and 38.11 s for the two
  before-runs, where repeats of the same arm differ by 1.8 s.

### Checked

H100, released weights (`boltzgen-1`, `boltzgen1_diverse` + `boltzgen1_adherence`), upstream's quick-start target
`example/vanilla_protein/1g13prot.yaml`, `--steps design --diffusion_batch_size 4 --devices 1 --no_subprocess`, upstream's
own defaults otherwise (`triton=on, diffusion_graph=on, pairformer_graphs=2`, cuEq kernels).

Where a whole `design` step goes, as upstream's own `✓ Step design completed successfully in N s` timer measures it. 16
designs at `--diffusion_batch_size 4` is **4 batches**, so `Boltz.forward` is called 4 times, once a batch:

| section of the step | wall | share |
|---|---|---|
| `Boltz.forward` (4 calls, 2.59 s each) | 10.35 s | 57 % |
| waiting on the dataloader (`num_workers 2`; **not** featurisation -- see below) | 3.50 s | 19 % |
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
have nothing to amortise over. (Re-measured on 2026-12-14 with the worker start-up out of the way: **1.18x** at 48
designs and flat at 16 -- see "The step, re-measured" below. The 0.93x was the worker start-up and the moved JIT, not the
captures.)

### What the rest of the step is (2026-12-14)

The step split above named three sections no kernel touches -- the diffusion rollout, "waiting on the dataloader
(featurisation)" and the writer. Measured one level down, on an H100, same target and flags, `num_workers 2` unless a row
says otherwise, two of those three are not what their names say.

**The dataloader wait is worker start-up, not featurisation.** One item of the prediction dataset, featurised in the main
process, is **0.28-0.35 s**, and a 48-design run has 12 of them (a batch of 4 designs is one item). But
`DataLoader.__iter__` -- where a `spawn` worker is started, and upstream's predict dataloader uses `spawn` whenever CUDA is
initialised -- costs **10.0 s once** at `num_workers 2` and **39.1 s** at 8: about 5 s a worker, which is a fresh
interpreter importing torch and `boltzgen`. `transfer_batch_to_device` is 0.002 s a batch and is not in it at all. So the
wait is a fixed start-up cost, and the whole design step moves with it (48 designs, engine, same build):

| `--num_workers` | worker start-up | the whole gap around the batches | the step |
|---|---|---|---|
| 0 | 0.00 s | 6.09 s | **41.73 s** |
| 2 | 10.0 s | 13.7 s | 47.30 s |
| 8 | 39.1 s | 43.0 s | 76.81 s |

`--num_workers 0` is worth **1.13x on the whole design step** against the 2 workers these measurements used (41.73 s
against 47.30 s) and 1.84x against 8. One worker, which is upstream's own default, was not measured, but it is one
start-up rather than two. Upstream already forces 0 when the dataset has four items or fewer, which is why a 16-design run
(4 items) has no start-up at all -- the rule is right and its threshold is far too low.

So the connector picks the count instead of leaving it to a flag (`boltzgen.chosen_workers`, `workers="auto"` by default;
`workers="upstream"` leaves `--num_workers` alone, an integer fixes it). The crossover comes out of the two measured
costs: a worker is a fixed 4.9 s and saves about 0.20 s an item (featurising an item is 0.37 s, and with workers about
0.17 s of it still shows in the step), so one worker pays for itself from **25 items** -- 100 designs at the default
`--diffusion_batch_size 4` -- and a second buys nothing, because the residual already saturates with the first (a batch
is 1.8 s of GPU against 0.37 s of featurisation, so one worker runs ahead) while costing another 4.9 s. `WORKERS_FROM`
and `WORKERS` were those two numbers. **The 4.9 s turned out to be the `spawn`, not the worker** (2026-12-15, below):
forked, a worker is 0.027 s, `WORKERS_FROM` is 2, and the arithmetic in this paragraph is kept only because it is how the
start-up was measured.

Zero workers also means **no pin-memory thread**: the same pinning then happens inline in the main thread, between steps,
where a capture can never overlap it. That is not a second line of defence, it is the only one -- see below, where the
one design count that does take a worker turned out to break the run, and where the pinning is now taken off.

Checked: `--num_workers 2` on the command line, the connector on `auto`, 12 items -- `DataLoader.__iter__` is 0.00 s and
the step is **36.54 s** at 48 designs against the 47.30 s the same command line gave before, and 19.30 s at 16 (where
upstream forces 0 anyway).

Featurising an item, for the record, has no hot spot to attack: 0.37 s spread over upstream's `process_atom_features`
(0.14 s), `process_token_features` (0.12 s), `parse_yaml` (0.07 s) and 553 calls of `center_random_augmentation`
(0.11 s).

**Half of the writer is the GPU, not the writer.** `write_on_batch_end` is the first thing to touch the predictions, so it
is where the stream is waited on. Draining the stream before it (48 designs, engine) moves 3.84 s out of it and leaves
**0.297 s a batch** of host work against 0.60-0.70 s with the wait inside -- so the writer's 14 % share is about 7 % host
and 7 % GPU that was already paid for. Inside the host half, upstream's `res_from_atom14` is two thirds (a `torch.isin`, a
per-atom one-hot loop and a `deepcopy` of the feature dict); that is the whole of what a faster writer could win, and it is
upstream's code.

**The diffusion rollout has no host side left.** Upstream takes its fused CUDA-graph path on every call here
(`_last_sample_fast_path_used` and `_last_sample_used_cuda_graph` both true, 12/12 calls, 500 steps at `multiplicity` 4,
0.98-1.2 s a call). It is 28-46 % of the step and all of it is kernel time inside one replayed graph: nothing host-side
reaches it, and the only way at it is to put its `DiffusionModule` (an atom attention encoder, a token `DiffusionTransformer`
and an atom attention decoder -- the same three shapes the PXDesign connector already moves for Protenix) on the engine.

**What that module would be worth: a roofline.** The shapes map -- the engine has `TokenDiTStack`/`AtomDiTStack` with a
`boltz2` flavour and the PXDesign connector already moves the Protenix equivalents -- so the question is only whether
upstream's 2.79 ms a step is a floor. From BoltzGen's own `score_model_args` (token_s 384 so `tfmr_s` 768, 24 token
blocks at 16 heads; atom_s 128, 3 + 3 atom blocks at 32-query / 128-key windows) and the run's shapes (249 tokens padded
to 256, 14 atoms a token, 4 samples a call):

| | |
|---|---|
| token transformer | 355.6 GFLOP a step |
| atom encoder + decoder | 38.3 GFLOP |
| **a step at A = 4** | **394.0 GFLOP** |
| weights streamed, pair bias, activations | 313.6 + 58.7 + 503.3 MB |
| arithmetic intensity | **450 FLOP/byte** -- compute bound, HBM would take 0.31 ms |

| the time an H100 would take | a step | a design-step |
|---|---|---|
| peak bf16 (990 TFLOP/s) | 0.40 ms | 0.099 ms |
| good for GEMMs this shape (500) | 0.79 ms | 0.197 ms |
| conservative (400) | 0.98 ms | 0.246 ms |
| pessimistic (300) | 1.31 ms | 0.328 ms |
| **upstream, measured** | **2.79 ms** | **0.698 ms** |

So upstream's already-fused rollout sits **2.1x to 3.5x above a realistic achievable rate** and 7.0x above peak: it is
**not** a floor, and the headroom on that module is above 1.3x. What is *not* true is that the engine's existing stacks
would get it. Those hoist one pair bias for all the samples of a call, and that is worth almost nothing at four: on
PXDesign at 64 designs in one call the same three transformers are 0.53 ms a design-step, but at upstream's default of
10 a call the identical loop is **1.69 ms** a design-step -- above upstream's 0.70. The headroom is real and the current
stacks are the wrong instrument for it; what would collect it is a schedule tuned for small sample counts, where the
fixed per-call cost of a block, not the pair bias, is what has to come down. Also unmeasured and cheap: upstream's own
`--diffusion_batch_size`, which amortises its fused rollout too -- but it changes how many designs share a trunk pass,
so it is its own option and not a like-for-like comparison.

### The step, re-measured (2026-12-14)

With the worker start-up out of the way (`--num_workers 0`, both arms, same job, warm kernel caches), the step and the
module line up the way the share arithmetic says they should:

| | upstream | engine | |
|---|---|---|---|
| **the step** | **42.95 s** | **36.32 s** | **1.18x** |
| `Boltz.forward`, wall | 26.02 s | 21.23 s | |
| `Boltz.forward`, GPU | 29.86 s | 24.94 s | |
| `structure_module.sample`, GPU | 17.31 s (1,428.5 ms a call) | 16.77 s (1,395.9) | untouched |
| `pairformer_module`, GPU | 9.17 s (191.1 ms a call) | 4.11 s (78.2) | **2.44x** |
| `token_distance…pairformer`, GPU | 1.62 s (5.55 ms) | 0.62 s (3.35) | |
| `msa_module`, GPU | 0.82 s (16.6 ms steady, first 38.6) | 2.47 s (17.0 steady, first 1,673) | the moved JIT |
| writer, wall | 8.37 s | 6.95 s | |
| gap around the batches, wall | 6.58 s | 5.94 s | |

The two connected stacks give up 6.06 s of GPU time and the step gains 6.63 s: at 0 workers the saving converts about
1:1, because the writer and the gap are partly the GPU draining and shrink with it. `msa_module`'s **steady** per-call
time is the same in both arms (17.0 against 16.6 ms) -- the earlier reading that made it look twice as slow was the
one-off JIT plus run-to-run noise, and all that is left of it is the 1.6 s first call.

### 16 designs sits exactly on a crossover

Five warm repeats a cell, `--num_workers 0`, a warm-up run first, medians with the spread in brackets:

| designs | upstream | engine | engine, `graphs=False` | |
|---|---|---|---|---|
| 16 (4 batches) | **18.61 s** (18.55-18.99) | **19.31 s** (19.01-19.95) | 19.48 s (19.32-22.25) | **0.96x** |
| 48 (12 batches) | **41.58 s** (40.65-47.56) | **38.33 s** (37.76-39.16) | -- | **1.085x** |

The 16-design cell is not noise and it is not the capture -- turning the graphs off makes it worse, so the capture is
earning its keep even there (116.2 ms a replayed call against 156.3 eager against upstream's 190.0). It is a fixed cost
against a per-batch saving, and both numbers are measurable on the same run:

| `Boltz.forward` | upstream | engine |
|---|---|---|
| the first batch | 4,457 ms | **5,905 ms** (+1,448) |
| every batch after | 2,289.6 ms | **1,804.4 ms** (-485) |
| GPU over the whole step | 11.33 s | 11.32 s |

**The engine pays 1.45 s once and saves 485 ms a batch, so it breaks even at 4 batches** -- which is exactly 16 designs at
`--diffusion_batch_size 4`. That is why every measurement of this cell reads as a tie and why its sign flips between
jobs. The arithmetic predicts 11 x 0.485 - 1.45 = 3.9 s at 12 batches against 3.25 s measured, so the model holds, and it
puts the 1.05x line at about **6 batches, 24 designs**.

What the 1.45 s is made of, from the same runs:

| | |
|---|---|
| the two captures | ~370 ms (the graph arm's first batch against the eager arm's: 5,905 against 5,534) |
| `connect` -- two stacks on the meta device, some 1,500 leaves tied | ~320 ms (`predict_step` minus `Boltz.forward`: 1.41 s against upstream's 1.09 s, and the connector's wrapper sits between them) |
| the kernels' first call | the remaining ~760 ms |

Only the first two are ours to cut, and the captures are already earning more than they cost even here. Upstream pays a
first-call cost of its own in the same place and it is not small -- its `token_distance.pairformer` first call is
1,272.6 ms against a 6.07 ms steady -- so what is left to win is the difference between the two, not the whole of it.
Below about 24 designs this connector is a tie by construction, and that is the honest shape of it: a fixed 1.45 s
against 485 ms a batch.

Hiding the one-off work behind the first batch's host work does not close it either, and the ceiling is arithmetic rather
than a measurement: at 16 designs the loader is at zero workers (upstream forces it at four items), so the only host work
to hide under is the first item's featurisation, **0.37 s**. Even a perfect overlap of connect, capture warm-up and
kernel warm-up with that is 0.37 s against the 0.9 s the cell is short, and `connect` is Python, which a thread does not
overlap at all. It is worth doing only once the first two components are smaller than the featurisation they would hide
behind.

Two cautions for anyone repeating this. Repeats of the same arm differ by up to 1.8 s at 48 designs and 1.0 s at 16, and
BoltzGen's `run` takes no seed, so successive runs design different binders; a single run is not a measurement. And the
first run in a fresh process pays the engine's H100 extension builds (97-125 s each, cached afterwards) -- read the steady
per-call columns, not a cold total.

**The cell is no longer a tie, and what closed it was outside the step (2026-12-15).** The two fixed costs this connector
used to pay before the loop -- a Hugging Face request for artifacts the cache already held (`cached_artifacts`, 5.7 s) and
the first step's own imports (`warmed_imports`, 1.5 s) -- are gone, and they were never in the "design step" span the
table above reads. Three repeats a cell, `--num_workers 0`, a warm-up run first, the whole command's shell wall and the
in-process step side by side, medians with the spread in brackets:

| designs | | upstream | engine | |
|---|---|---|---|---|
| 16 | the whole command | 34 s (34-35) | **28 s** (28) | **1.214x** |
| 16 | the design step | 18.84 s (17.48-19.10) | 17.96 s (17.91-18.24) | 1.049x |
| 48 | the whole command | 57 s (56-63) | **47 s** (46-48) | **1.213x** |
| 48 | the design step | 41.99 s (40.42-45.93) | 37.13 s (36.49-38.70) | 1.131x |

The step at 16 designs is still nearly the tie the arithmetic above predicts -- 1.45 s of fixed cost against 485 ms a
batch over four batches -- and that part has not changed. What changed is that the command around it no longer carries
6-7 s the engine arm used to add, so the cell a user sees is 1.21x rather than 0.96x.

| designs | batches | upstream | engine | |
|---|---|---|---|---|
| 16 | 4 | 34 s (34-35) | **28 s** (28) | **1.214x** |
| 24 | 6 | 39 s (39-40) | **34 s** (33-34) | **1.147x** |
| 48 | 12 | 57 s (56-63) | **47 s** (46-48) | **1.213x** |

### The featurisation thread that broke the run (2026-12-15)

At zero workers upstream featurises each item in the main process, 0.24 s of
`process_token_features` an item (0.116-0.120 s a call, twice), and the audit put 3.1 s
of it at 48 designs with the GPU idle for it. A thread was put between the loop and the
loader to pull item n+1 while item n was predicted -- no spawn, so none of the 4.9 s a
worker process costs. It was **removed again**, for two reasons, and the second is the
important one.

It bought nothing. Three repeats a cell, the thread's own counter confirming it was in
the path (one loader wrapped, 12 batches through it at 48 designs, 6 at 24):

| designs | with the thread | without it |
|---|---|---|
| 16 | 28 s (28) | 28 s (27-29) |
| 48 | 47 s (47-57) | 47 s (46-48) |

The work it hides is Python and NumPy under the GIL, next to a design step that is also
Python under the GIL -- the step is launch-bound, not waiting on the device -- so there
is no idle interpreter for it to run in.

### The writer in a process: it deadlocks (2026-12-15)

The obvious answer to "a thread cannot overlap this, the GIL is in the way" is a
process, and the writer is the natural candidate: `write_on_batch_end` is 2.58 s of a
16-design step, half of it the GPU it waits on and the rest `res_from_atom14` and
`to_mmcif`, which are Python over atoms. It was built -- fork at the first write, so the
child inherits the writer, the trainer and the configuration and only the two tensor
dicts (moved to the host) go through a queue; the child leaves through `os._exit`, as a
forked child holding a CUDA context must.

**It hangs.** The run reaches the last batch, the main process puts the sentinel in the
queue and joins, and the child never finishes: 4 files in the output directory against
36 from the same run without it, nothing written at all. A `fork` out of this process
does not come back -- by then the interpreter holds a CUDA context, Lightning's
progress bar and loggers, the engine's captured graphs, torch's own thread pools, and a
child that inherits a lock held by one of those threads at the moment of the fork can
never release it. (PXDesign's loader forks its workers from a CUDA-initialised
interpreter and is fine, which is why this was worth trying; what is different here is
*when* the fork happens -- in the middle of a prediction loop rather than before it.)

So: three attempts at overlapping this step's host work, three failures, and they fail
for two different reasons -- a thread cannot have the GIL the step is already using,
and a process cannot be forked out of the middle of the loop. What is left, and is not
done, is a worker started **before** the loop that takes writes over a queue, which is
the resident-process design in the RFD4 chapter rather than a change to this connector.

### The fourth attempt works: fork the loader's worker (2026-12-15)

A process started before the loop is exactly what a dataloader worker is, and the
reason this connector asked for none below 25 items was never the worker -- it was the
**start method**. Upstream's predict dataloader asks for `spawn` whenever CUDA is
initialised (a fresh interpreter importing torch and `boltzgen`, 4.9 s) and then forces
the count to 0 below five items because that is what the start-up is worth. Started
with `multiprocessing_context="fork"`, `DataLoader.__iter__` is **0.027 s**, and the
run completes: the child featurises on the host and never touches the device, which is
the same thing PXDesign's loader does out of a CUDA-initialised interpreter.

Three repeats an arm, interleaved, `--num_workers 0` on the command line either way:

| designs | no worker | one forked worker | |
|---|---|---|---|
| 48, the whole command | 48, 47, 47 s | **45, 44, 44 s** | **1.068x** |
| 48, the design step | 37.33, 36.71, 36.21 s | **34.97, 34.48, 33.87 s** | **1.065x** |
| 100, the whole command | 78, 76 s | **71, 73, 70 s** | **1.085x** |
| 100, the design step | 68.05, 66.76 s | **61.36, 61.98, 59.70 s** | **1.09x** |
| 16, the whole command | 28 s | 28 s | same |

Repeated against the connector's own code rather than a harness arm (`chosen_workers`
on `auto` against a fixed 0, three repeats, interleaved): 48 designs, the step
**37.29 s** (36.28-37.69) -> **34.76 s** (33.33-35.45), the command 47 s (46-48) -> 45 s
(43-46); 16 designs 28 s either way, the step 18.00/18.53 -> 18.10/17.61. The step is
where the saving is clean; on the whole command the node's own load is the same size as
the effect, which is why both are given.

At 16 designs there are four items and the worker has nothing left to hide by the
second batch, so it is a wash -- and it is not a loss, which is why the threshold can
be the honest one (`WORKERS_FROM` 25 -> 2: a run of one item has nothing to fetch
ahead, a run of two or more has). `WORKERS` stays 1.

Two things are kept from upstream rather than reinvented. The worker runs upstream's
own `worker_init_fn` (`_spawn_rdkit_worker_init`), which sets RDKit's pickle properties
**in the child**, so the molecules it sends back carry what a spawned worker's would --
setting that in the parent instead would change what upstream's writer pickles. And the
pinning stays off (`UNPINNED` above), because a worker that pins in a thread is what
broke the 100-design cell in the first place.

### The 100-design cell, and a bug that was there all along (2026-12-15)

The thread also broke the run at 100 designs -- and **so did the connector without it**:
`cudaErrorStreamCaptureUnsupported`, raised in torch's pin-memory thread, in every
repeat of both arms, part way through the 25 batches. The thread was a second way into a
fault that was already there:

* an item is four designs, so **100 designs is 25 items, the first count that asks for a
  worker** (`WORKERS_FROM`, and upstream's own default is one worker too);
* a worker makes torch pin each fetched batch **in a thread**, where zero workers pins
  inline in the main thread, between steps;
* a pinned host allocation is prohibited device-wide while a graph captures, and this
  connector captures whenever a shape appears for the first time, which is not only the
  first batch;
* so the fetch of the next batch lands on a capture and the pin thread raises. No
  measurement before this had run the cell that asks for a worker -- 16, 24 and 48
  designs are all below it.

The fix is in `chosen_workers`: a loader that ends up with a worker has its pinning
turned off (`UNPINNED` in the docstring). What these batches carry to the device is
small, and a run that finishes is worth more than a pinned copy. The same audit was run
across the other two generation connectors:

| connector | its loader | affected |
|---|---|---|
| BoltzGen | `pin_memory: true` in `design.yaml`, a worker from 25 items | **yes**, fixed here |
| RFD4-Proteina | `pin_memory=True` with `num_workers: 4` from `inference.yaml`, always | **yes, latent**, fixed in `rfd4.unpinned_batches` |
| PXDesign | `get_inference_dataloader` passes no `pin_memory` at all | no, nothing to fix |

RFD4's is latent rather than seen: its runs so far captured inside the first batch, where
the loader's workers had already fetched, so the collision window was never hit -- but it
has four pinning workers and captures at each new padded length, so a spec sweep would
hit it. Both connectors now build their loaders unpinned while the graphs are on.

### The command around the step (2026-12-15)

Every table above measures the design step. Timed from the shell instead, 16 designs,
engine, H100:

| | |
|---|---|
| `import torch` | 1.19 s |
| the rest of the imports, to `boltzgen.cli` | 4.64 s |
| the command itself | 19.56 s |
| the interpreter's own teardown, after the command returned | 2.6 s |
| **the whole command, shell wall** | **28 s** |

and inside the 18.27 s of `Predict.run`:

| | | |
|---|---|---|
| `predict_step` (`Boltz.forward` 8.81 s of it) | 10.03 s | 54.9 % |
| `writer.write_on_batch_end` | 2.58 s | 14.1 % |
| writer end -> next `predict_step` (the loader and Lightning) | 4.59 s | 25.1 % |
| the rest of `Predict.run` | 1.07 s | 5.9 % |

So about **30 % of this command is not the run at all** (5.8 s of imports, 2.6 s of
teardown), and of the run itself the two host sections are 39 %. Half of the writer's
share is the GPU it waits on (above), which leaves roughly 1.2 s of host work there at
this size; the gap is 1.4 s of featurisation (0.34 s an item, four items) and about
3.2 s of Lightning's own per-batch work.

### The diffusion module stays upstream's, now measured under a graph (2026-12-15)

The one part of BoltzGen the connector does not take is the diffusion module, and the
figure that argued against it -- 1.69 ms a design-step -- came from the *eager* PXDesign
connector, so it carried a per-call launch cost upstream's fused Triton rollout does not.
The engine's own Boltz-2 DiT stacks were therefore captured and replayed at BoltzGen's
own widths (24 token blocks at d=768, 3+3 atom blocks at d=128, 256 tokens, 3584 atoms)
and its own `--diffusion_batch_size 4`, random weights, median of 50:

| | eager | captured and replayed |
|---|---|---|
| token transformer (24 blocks) | 7.092 ms | |
| atom encoder (3 blocks) | 1.351 ms | |
| atom decoder (3 blocks) | 1.356 ms | |
| **all three** | **10.314 ms** | **3.524 ms** |

The graph takes 6.79 ms of launch cost out of a step, so host overhead is not what is
wrong -- and the answer is still no: upstream's fused Triton + CUDA-graph rollout is
**2.79 ms** the same step, so the engine replayed is **0.79x**. A roofline puts the same
arithmetic at 0.4 ms (peak) to 1.0 ms (achievable), so both are far from the card and
upstream is the closer of the two. What would change the answer is a faster token-DiT
kernel at d=768 with 24 blocks, which is engine work rather than connector work; until
then `parts` leaves the module alone. (A = 1 and A = 16 were run too, 2.670 and 8.637 ms
replayed, but upstream's 2.79 ms was measured at A = 4 and does not scale as a constant,
so only the A = 4 row is a comparison.)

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

### The command's lead: a Hugging Face request on a node with no route out (2026-12-14)

The GPU-utilisation audit put 13.4 s of a 53 s 48-design command in the lead, before any
kernel runs, and 6.7 s of it in `socket.getaddrinfo` under `huggingface_hub`'s
`http_backoff`. Upstream resolves every checkpoint and the molecule directory through
`hf_hub_download` (`boltzgen.cli.boltzgen.get_artifact_path`), which asks the hub for the
file's ETag **even when the cache already holds the file**; on a compute node with no
route out that is a DNS lookup and a retry schedule, after which the cached file is used
anyway. `boltzgen.cached_artifacts` asks for the cached copy first (`local_files_only`)
and calls upstream's own download only when the cache has not got it -- which is also
what `--force-download` asks for. Three repeats, 16 designs, `--num_workers 0`:

| | the whole command | the design step |
|---|---|---|
| upstream's own `hf_hub_download` | 34, 34, 34 s | 18.41, 18.58, 18.80 s |
| the cache asked first | **28, 29, 28 s** | 18.19, 18.23, 18.60 s |

**5.7 s off the command**, nothing off the step, and the same files from the same cache.

The same command's first step then pays its own one-off work, and most of it is a module
import: `cuequivariance_torch.primitives.triangle`, which upstream imports **inside** the
triangle multiplication it calls with `use_kernels=True`
(`boltzgen.model.layers.triangular`), is 1.28 s the first time. A design command spends
18.8 s building its models and reading their checkpoints before any step runs, so
`warmed_imports` imports it, and the engine's `_launch_config` with it, in a daemon
thread for the duration of that build -- imports only, no CUDA, nothing to collide with a
capture. Three repeats, 16 designs:

| | the whole command | the design step |
|---|---|---|
| the first step imports for itself | 28, 29, 29 s | 18.27, 18.74, 18.75 s |
| the build imports them first | **27, 28, 27 s** | **17.91, 17.84, 18.01 s** |

about **1.5 s off the command and 0.8 s off the step**, both consistent across the three.

What the connector's own first use costs, measured in the same job (the 64-block
`pairformer_module` at the release's widths): the meta build, the tie and `real` are
**0.653 s**, of which 0.525 s is the engine `Pairformer.__init__` itself -- 2304 `Linear`
constructions under the meta device, 0.359 s of them in the engine's own primitives and
0.256 s in torch's `Linear.__init__` -- against **18.788 s** for upstream building the
same 64 blocks. The first call is then 1.104 s against 0.151 s warm, so **0.95 s** is the
kernels' own first use, and a capture is a further 0.62 s (0.773 s against 0.150); after
it a replay is **0.062 s**, which is the 2.4x the graph is worth on this stack.

### The masking the stacks do not reproduce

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
That is `PairformerBlock(use_triangle_attention=False, d_single=0)`, and `foldjet.models.design.hallucination.ef2inv.connect` puts upstream's
stacks on `foldjet_engine.modules.pairformer.Pairformer`:

| part | blocks | where |
|---|---|---|
| `trunk` | 24 (ESMFold2-Fast) / 48 (ESMFold2) | `folding_trunk` |
| `confidence` | 4 | `confidence_head.folding_trunk` |
| `lm_encoder`, `coda` | 4, 2 | the released (non-experimental) model's two extra pair stacks |

```python
from foldjet.models.design import ef2inv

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
is touched here, so both can only lower these ratios. **Both are measured now** (H100, ESM-C 6B in bf16, torch SDPA --
this environment has neither flash-attn nor xformers, which the pinned stack does; the checkpoint's leaf names do not map
onto this `transformers`' `ESMCForMaskedLM`, so the weights are random and the shapes set the time):

| the cookbook's two ESM-C terms, 150-residue target + 60-mer binder | time | peak |
|---|---|---|
| the feature forward (whole complex, 214 LM positions, every hidden state, no grad) | 45.3 ms | 12.2 GiB |
| the pseudo-perplexity pass, forward only | 51.0 ms | 12.0 GiB |
| **the pseudo-perplexity pass, forward + backward** | **116.8 ms** | 13.7 GiB |

So the pPPL term is the larger of the two, 2.6x the feature pass, and together they are 162 ms a step that the trunk
ratio above does not see. It is **not** a length story: the pass runs on the binder alone -- `compute_esmc_pseudoperplexity_nll`
takes `binder_design`, `[B, binder_len, 20]`, and `LM_MASK_PASSES = 4` masked copies of `binder_len + 2` tokens go through
in one chunk (`LM_LOSS_BATCH_SIZE = 128`) -- and at binder 60 / 100 / 150 it is 116.8 / 114.6 / 131.1 ms. 6.35 B
parameters read 80 blocks deep for 248 token-positions is weight- and launch-bound, not compute-bound, which is why the
binder's length barely moves it.

Driving it needed a different door into the model, and the cookbook's own code says which: `ESMCForMaskedLM.forward`
takes `input_ids` only -- no `inputs_embeds` -- but `compute_esmc_pseudoperplexity_nll` never calls it. It calls the inner
stack, `esmc.transformer(chunk @ esmc.embed.weight, sequence_id=None, layers_to_collect=[], output_attentions=False)` and
then `esmc_model.lm_head(hidden)` (binder_design.py l.919-931), which is exactly how a **soft** sequence reaches an
embedding table. That is the entry point; the earlier "could not be driven here" was looking at the wrong method.

Two things about that 116.8 ms were worth checking, and they answer differently. The pass holds **two host
synchronisations** -- `pass_masks.nonzero()` to place the mask token and the boolean gather `nlls[pass_masks]` before the
mean -- which the indices of the draw already give without blocking (the kit's `ef2_loop_pppl` lever is that rewrite,
proven bitwise). Written without them it is **125.1 ms against 123.4**: no difference. 6.35 B parameters is long enough
that two stalls on an otherwise full queue cost nothing measurable, so that lever is not worth taking for its own sake
here. Nor does a graph help: `make_graphed_callables` on the 80-block stack, forward and backward, captures in 0.6 s and
replays at 35.2 ms against 35.2 ms eager -- 1.00x. What is left is that nothing in the pPPL term reads the structure
gradient, so it can run *beside* the trunk's backward instead of after it. **That one was measured and it loses**: the
same step with the pPPL term launched on a side stream right after the fold is **515.3 ms against 496.5**. An H100 that
is already running a 24-block trunk backward has nothing spare for a 6.35 B language model, so the two serialise anyway
and the extra stream only costs memory (16.0 GiB against 15.0).

**A whole-region capture of the same term is a different answer: 3.46x.** `make_graphed_callables` wraps every call in
copies into and out of static buffers, which on an 80-block stack costs what it saves; capturing the term itself --
`softmax`, the straight-through one-hot, the mask draw, the embedding product, the stack, `lm_head`, the gather and the
backward, as one `torch.cuda.CUDAGraph` -- has no copies to pay for. Replayed, the term runs at **36.4 ms against
125.8 ms eager, 3.46x** (3.48x and 3.51x in two further jobs), peak 13.9 GiB, captured in under a second. What is
launch-bound is not the 80 blocks -- those alone replay at 1.00x -- but the dozens of small kernels around them, which is
exactly the shape the whole-step capture above exploits. One line had to go first, and it is the same trap as everywhere
else in this guide: `pass_masks[rows, cols] = True` is an `index_put_` that wraps the Python `True` in a **CPU** tensor,
so the capture refused it by name; `scatter_` from a device source is the same mask with no host write, and
`ef2inv.pseudo_perplexity_gradient` is written that way now. The feature forward does **not** capture: it refuses at
`capture_end` with `cudaErrorStreamCaptureInvalidated` and the cause is not localised, so the 47-54 ms feature pass stays
eager.

A note for anyone who repeats this. The checkpoint's leaf names do not map onto `ESMCForMaskedLM`, so the weights here
are a fresh draw: the shapes set the time, which is what is measured, but 80 residual blocks of untamed draws send the
activations past bf16's range and the gradient comes back non-finite in **eager** as much as in a replay -- rescaled
(matrices to std 0.02, norms to one) both are finite and `make_graphed_callables` reproduces the stack's gradient
**exactly**, rms 0.000e+00. The whole-region arm cannot be compared that way unless the mask is pinned: the draw is a
`torch.rand` on the device and a replay draws a *new* one, which is the intended behaviour of a captured step and not a
numerical disagreement. **Pinned, the replay is bit-identical** -- `rms 0.000e+00, max 0.000e+00` against the eager
gradient, at 36.3 ms against 128.6 ms, 3.54x. Left to draw, the same comparison reads `rms 3.4e-10` on a gradient whose
own rms is `3.0e-10`, which looks like a broken capture and is one fresh mask.

### The whole step, with the pPPL term in it

With both ESM-C terms where the cookbook puts them, the step is no longer 90 % trunk. H100, 210 tokens, median of 5,
`recompute=True`, every measured step starting from the same sequence (the sampler's Kabsch alignment is skipped --
random weights refuse its SVD -- and the feature pass is the separately measured 45-48 ms, not in these totals):

| one ef2inv step, 210 tokens | upstream cueq | engine | share (engine) |
|---|---|---|---|
| the sequence parameterisation | 0.15 | 0.14 | 0.0 % |
| the fold's forward | 150.29 | 139.24 | 28.0 % |
| &nbsp;&nbsp;of which the trunk | 55.67 | 56.23 | 11.3 % |
| the loss terms | 1.58 | 1.49 | 0.3 % |
| the structure backward | 234.22 | 235.22 | 47.4 % |
| &nbsp;&nbsp;of which the trunk | 115.82 | 116.57 | 23.5 % |
| **the pPPL forward** | 69.75 | 68.60 | 13.8 % |
| **the pPPL backward** | 51.23 | 50.73 | 10.2 % |
| `norm_seq_grad` + the update | 0.39 | 0.37 | 0.1 % |
| `record` | 0.09 | 0.08 | 0.0 % |
| **the step** | **509.21** | **496.45 (1.03x)** | peak 15.0 GiB |

So the trunk the connector moves is **35 % of this step**, the ESM-C pseudo-perplexity term is **24 %**, and the
remaining 41 % is the embedder, the sampler, the confidence head and their backward -- none of it the engine's. The
1.00x at 210 tokens from the trunk table carries straight through: at this length the 128-granule makes the engine run
256 tokens' work for 210, and the step is 1.03x. The ratios that matter are at 256 and 384, where the trunk table is
1.19x and 2.59x on the same memory plan.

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

### What stopped the step from being captured: one `torch.equal` in the seam

ef2inv's step refused `torch.cuda.CUDAGraph` with `cudaErrorStreamCaptureInvalidated`
("operation failed due to a previous error during capture"), which names nothing. One
block at a time names it:

| one connected block, 256 tokens | forward only | forward + backward |
|---|---|---|
| `pytorch`, with the pair mask | refused | refused |
| `cuda`, with the pair mask | refused | refused |
| `pytorch`, no pair mask | **captured** 8.136 -> 7.995 ms (1.02x) | **captured** 26.366 -> 25.636 ms (1.03x) |
| `cuda`, no pair mask | **captured** 1.286 -> 0.579 ms (**2.22x**) | **captured** 5.115 -> 2.883 ms (**1.77x**) |

The blocker is neither the kernels nor the backward: it is the same on the reference
composition and on the forward alone, and it goes away when the mask does.
`connector.residue_mask` refuses a pair mask that is not the outer product of a token
mask, and it refuses it with `torch.equal(outer, pair_mask > 0)` -- a device-to-host
read, run on **every trunk call**. A synchronisation during capture is refused, and
that one statement is the whole reason a design step could not be replayed.

`ef2inv._residue_mask` now checks a mask **once per tensor** and remembers it by
identity (address, version, shape). The refusal is the same refusal -- a mask this
process has not seen is checked as before, blocking once -- and after the warm-up the
steady state holds no host read. The same `torch.equal` is in every connector that
calls `connector.residue_mask` (`boltzdesign`, `boltzgen`, `pxdesign`), so the shared
fix belongs there; this one is in ef2inv's own seam because that is the file this work
owns.

With that memo in place the masked rows capture, and the table has no refusals left:

| one connected block, 256 tokens, masked | forward only | forward + backward |
|---|---|---|
| `pytorch` | **captured** 8.417 -> 8.227 ms (1.02x) | **captured** 27.025 -> 26.246 ms (1.03x) |
| `cuda` | **captured** 1.367 -> 0.579 ms (**2.36x**) | **captured** 5.654 -> 2.876 ms (**1.97x**) |

-- the same numbers as the unmasked rows to the third digit, which is the check that
the memo removed a host read and not a mask.

What it is worth: those per-block numbers say the `cuda` trunk's forward+backward would
go from 5.115 to 2.883 ms a block, so 24 blocks fall from ~123 ms to ~69 ms -- about 54
ms of a 496 ms step, before any of the rest of the step is graphed.

**The whole ef2inv step still cannot be one graph, and not for the engine's reasons.**
Upstream's diffusion sampler reads four scalars per sampling step --
`float(sigma_tm.item())`, `float(gamma.item())`, `float(sigma_t.item())`,
`per_sample_rmsd.max().item()` (`modeling_esmfold2_common.py` l.1840-1935) -- and the
sampler is in the step. It is no-grad and its outputs are detached, so what a graphed
ef2inv step would actually hold is the trunk's forward and backward, which is what the
table above measures.

**The whole ef2inv step is one graph now (`foldjet design hallucinate ef2inv`, native ESMFold2).** The paragraph above is about
upstream's sampler, which the distogram-only step does not run. What kept the native step eager was the host: every new argmax
binder went through `foldjet.data.featurise` (about 1 s) and a host-positioned ESM-C pass, with a `.cpu()` read of the argmax, so
the card idled between steps (whole util 34 %, no 1-s window above 58 %). `foldjet.models.design.hallucination.ef2inv_device.DeviceComplex`
builds the same tensors from the device argmax: one table row per amino acid (taken from the featuriser itself, after the family's
conventions: the release's reference conformers, no terminal OXT), the atom-attention gathers (`token_atoms_to_queries`,
`tokens_to_queries`, `queries_to_token_atoms`, the 192-key windows) as scatters by atom rank with the atom count a device scalar and
the padding masked as the featuriser pads it, and the ESM-C input `[BOS] target [EOS BOS] binder [EOS]` at static positions
(`language.pair_components` gives the same tower and shim `pair_representation` runs). `tests/design/test_ef2inv_device.py` compares
every tensor with the featuriser for random binders, every amino acid in the interior and at the C-terminus, and the ESM-C pair bit for
bit; the one other change a capture needed is `targets._ssm_state_in_graph` (the SSM state's truncated normal by inverse CDF:
`trunc_normal_` reads the device in its rejection loop). `design hallucinate ef2inv --no-graph` runs the previous host-featurised
eager step, with the same input conventions. A run with several `--weights` replicates, or without `--esmc`, stays on that path.

`backend="auto"` picks `cuda` on sm_90 and `triton` on sm_120 and raises on anything else; the per-module backend was
printed on every run above and was `cuda` for both triangle multiplications and the transition in all of them.

Not checked: upstream's cookbook end to end (its pinned stack -- torch 2.11, flash-attn, TransformerEngine, the esm
checkout -- is not installed here, and the design snapshot's weights are not on this machine, so this is the fork's model
classes at the released widths driven as the cookbook drives them, not `run.sh design`); the ESM-C terms; the released
48-block trunk (measured at the Fast family's 24, per block); design quality; other cards.

## Training: one shared loop (`foldjet.train.design`)

Every trainer is reached through one command, `foldjet design train --model flow|autoencoder|boltzgen|pxdesign|apnovo|proteinmpnn|ligandmpnn`
(the old `mpnn-train` stays as a hidden alias). `foldjet/design/training/cli.py` holds the one dispatch: each model registers one
function `(Request) -> int` with `@trainer("name")`; `design train` only builds the `Request`. What the trainers share lives once:

| piece | file | used by |
|---|---|---|
| `--set KEY=VALUE` onto the model's config dataclass (typed by the field's default; unknown / reserved names refused) | `config.py` | AP-novo, MPNN, PXDesign (RFD4 / BoltzGen take upstream's OmegaConf dotlist, which is their configuration) |
| one captured CUDA graph per key: side-stream warm-up, one memory pool, capture seconds, `foldjet.models.execution.capture_graph` | `graphs.py` (`GraphCache`) | AP-novo (per self-conditioning case), MPNN (per padded shape), PXDesign (per micro-step shape) |
| log row `step=.. loss=.. ms_per_step=.. data_wait_fraction=..` (stdout + `log.jsonl`), steady-window meter, finite check, summary JSON | `logs.py` | AP-novo, MPNN, PXDesign / BoltzGen summaries |
| `last.pt` write / load / resume | `checkpoint.py` | AP-novo, MPNN |
| EMA (`Ema`) and the optimizer step as one CUDA graph (`OptimizerGraph`) | `optim.py` | PXDesign, AP-novo (EMA); RFD4, PXDesign (graph) |
| run-wide deterministic mode (`runtime.deterministic=1`), entered once by `design train` | `runtime.py` | every trainer |
| launching an upstream `main()` (`DATA_PATH`, W&B off, `sys.argv`) | `upstream.py` | RFD4 flow, autoencoder |
| the loop itself (`Trainer`): process seed, `config.json`, resume, loader, precapture, window, rows, periodic hook, final checkpoint; `make_loader`; the backend line | `loop.py` | AP-novo, MPNN; every trainer's backend line (`<model>: backends: ...`, via `design/report.py`) |

RFD4-Proteina (flow, autoencoder), BoltzGen and PXDesign run *upstream's* training loop (Lightning, or Protenix's step) with the engine's
step plugged in, so they keep that loop and share the dispatch, the backend line, the summary writer and (PXDesign) `--set`.

**Adding a model that owns its loop:** write a config dataclass (`out`, `seed`, `steps`, `log_every`, `graph`, ...), a `Trainer` subclass
supplying `build_loader`, `precapture`, `continues`, `step`, `log_due`, `row`, `save` (and `after_step` / `finish`), capture the step with
`GraphCache.capture`, call `loop.announce(...)` once, and register `@trainer("model")` in `training/cli.py`. The loop, the row format, the
checkpoint and the `--set` parser are then the shared ones. Equality of a refactor is checked with
`tools/design_measure/train_run_compare.py DIR_A DIR_B` (log rows without timing columns, every tensor of `last.pt`).

### Environments and tests that need more than the shared one (2026-12-22)

**BoltzGen training** (`design train --model boltzgen`) runs in an environment that has BoltzGen's own packages and FoldJet's command
line dependencies (`click`, `rich`, `rich-click`, declared in `pyproject.toml`; the old BoltzGen environment was built over an
older base without them, which had been worked around with a `PYTHONPATH` of copies). `tools/design_measure/boltzgen_env.sh
BOLTZGEN_ENV NEW_ENV` makes one: a venv over FoldJet's environment with the existing BoltzGen environment's site-packages added behind
it (a `.pth` with `site.addsitedir`, so BoltzGen's editable install is found); nothing is installed anywhere. Then
`PATH=NEW_ENV/bin:FOLDJET_ENV/bin`, `PYTHONPATH=<FoldJet src>:<engine src>` and `foldjet design train --model boltzgen --boltzgen-config small
--smoke-data --data <train-smoke-data output> --out DIR --steps 12` runs (checked: `foldjet.cli`, `click`, `rich_click` from FoldJet's
environment, `boltzgen` and `numpy` from BoltzGen's). Steady window of that command, H100, 192 micro-batches (`tools/design_measure/window.py`):
99.43 % and 99.97 % in two runs, whole command 22.5 % / 59.4 % (imports, model build and CUDA graph capture come before the window;
the first run started with a cold file cache, 120 s). Real BoltzGen training shards are not on this machine, so there is no real-shard row.

**Tests that skip.** `tests/design/test_rfd4_train.py` has five tests that start the real command on the released weights and a
data directory and skip unless `FOLDJET_RFD4_WEIGHTS` and `FOLDJET_RFD4_DATA` are set (`test_engine_training_follows_upstream`,
`..._optimizer_graph_follows_upstream_with_accumulation`, `..._the_release_recipes_run_and_the_adapters_train`,
`..._lora_finetune_follows_upstream`, `..._graphs_follow_recycling_noise_candidates_and_checkpointing`): they are subprocess runs of
two to three commands each, and they had skipped on every machine without the weights since they were added (2026-12-10 to 12-13),
which hid that three of them failed: the upstream arm (`--engine off`) stopped in the flow matcher's sequence loss with
"where expected condition to be a boolean tensor, but got ... Long". Upstream's `product_space_flow_matcher` imports
`UNIFIED_ATOM37_ENCODING` from `atomworks.ml.encoding_definitions`, which the adapter does not provide; the stub's `token_to_idx["<M>"]`
made `sequence != <M>` a Python bool and the loss mask an integer tensor. `aw_patches.patch_flow_matcher_encoding` points that
module at `rfproteina.encoding.UNIFIED_ATOM37_ENCODING`, the vocabulary packaged with RFD4 that the rest of upstream already uses.
`test_rfd4_train.py` also skips one test without a CUDA device. `tests/design/test_pxdesign_train.py` imports
`protenix.model.loss` first and skips the whole file without it; Protenix is not in the shared environment and is not installed there:
put a directory with symlinks to `protenix`, `ml_collections` and `optree` (from a private PXDesign environment) on `PYTHONPATH`, and,
because the environment's `flash_attn` is FlashAttention 4 (no `bert_padding`, which Protenix imports when it finds a `flash_attn`), a
stand-in package `flash_attn` with `bert_padding.unpad_input` and `flash_attn_interface.flash_attn_unpadded_kvpacked_func` in front of it
(never called by the loss tests). With both, the PXDesign file runs (12 tests). On an H100 with the weights, the data and that site: the RFD4 train and autoencoder-train files 22 passed, 0 skipped, the PXDesign file 12 passed.

## What every design model shares

One shape for all of them, so a reader of one model's code has read the others' (the models added in this round --
AlphaProtein Novo, ESM3-open, ESM-IF1, BindCraft2 -- were all unified onto it):

* **Command line.** The verb is the capability and the first word after it is the model:
  `design generate pxdesign|boltzgen|rfd4|apnovo|esm3`, `design hallucinate bindcraft|bindcraft2|boltzdesign1|ef2inv|colabdesign`,
  `design score|sample proteinmpnn-or-ligandmpnn-checkpoint|esmif1`. A model with its own option set is reached through the
  verb and keeps its own `--help` (`foldjet design generate esm3 --help`). The older top-level spellings (`design esm3`,
  `design esmif1`) still work and are hidden from `--help`.
* **Weights terms.** One registry and one gate, `foldjet.models.design.shared.terms`: the notice of each model's weights is printed on
  every run that loads them, and a model whose weights restrict their use (AlphaProtein Novo; ESM3, whose two licence
  histories are both shown) refuses to start without `--accept-terms` on that very command line. No environment variable,
  file or remembered answer ever accepts, and no weights are shipped, downloaded or copied. ESM-IF1's weights are MIT:
  the notice is printed, nothing has to be accepted. The AlphaFold-Multimer parameters BindCraft / BindCraft2 load are
  CC BY-NC-SA 4.0 (non-commercial): their notice is printed once per process when a parameter file is read
  (`foldjet.models.design.models.af2.model.load_params`); promoting it to a flag is one `accept_required=True` in the registry row.
  The older flags (`--accept-apn-terms`, `--i-have-read-the-esm3-terms`) are aliases of `--accept-terms`.
* **Structures.** Reading is `foldjet.models.design.shared.structure.read_atoms` / `foldjet.data.structure.read_structure_file`, writing is
  `foldjet.data.structure.write_pdb` / `pdb_bytes` / `write_cif` / `cif_bytes` over an `AtomTable` built by the one shared
  helper `foldjet.data.structure.build_atom_table` (coordinates plus chain, residue, atom, element, B-factor, HETATM).
  It lives in `foldjet.data.structure.table` and is numpy-only, so the hallucination writer process -- which is forked before
  CUDA exists and must not import torch -- uses it too (`hallucination/designs.py`, also reached from
  `hallucination/validate.py`). No model formats its own records; no biotite, gemmi or atomworks anywhere.
* **CUDA graphs.** Every capture goes through `foldjet.models.design.shared.graphs.capture_step` (warm-up on a side stream, then
  `foldjet.models.execution.capture_graph`); no model touches `torch.cuda.CUDAGraph` itself. Its keyword arguments cover
  what a loop with several graphs needs: `stream` (capture on the stream the model already owns), `prepare` / `warm`
  (what must be created on that stream before the warm-ups, and a warm-up that is not `body`), `around` (the engine's
  `mutable_weights` for a run that swaps parameter sets), `reset` and `pool`. BindCraft / BindCraft2's `CapturedStep`
  and `CapturedPredict` go through it as the other models' single captures do.
* **Seeds.** Only `foldjet.runtime.utils.seed`: `derive`, `sample_generator` (a `stream` may be several keys, e.g. ESM3's
  `("esm3", track)`), `numpy_rng`, and `default_rng` where a release's own seed value has to be kept (AlphaProtein Novo's
  linker resampling, which its featuriser parity is measured against).
* **Package layout.** Per model: weights/checkpoint reading, features / io, the model glue to `foldjet_engine`, the
  sampler or generator, the runner the CLI calls, and constants.

**What the shared writers changed in the bytes** (the values are the same; checked record by record against the
records these models wrote before, `tests/design/test_apnovo.py`, `tests/design/test_esm3.py`):

* every line is padded to the 80 columns of the PDB format (the models' own writers stopped after the element column);
* AlphaProtein Novo: an atom name of 1-3 characters with a one-character element now starts in column 14, as the format
  says (` CA `), instead of column 13 (`CA  `). ESM3 already wrote it in column 14;
* ESM3: no `TER` records (there was one between chains and one before `END`); chains are told apart by their chain id,
  which is what every reader here uses;
* ESM3 mmCIF: the two header lines `#` and `_entry.id <name>` are gone (the shared writer opens with `data_<name>`); the
  `atom_site` loop and every row are byte-identical, B-factor = pLDDT x 100 included;
* `HETATM` for a fixed ligand, the B-factor convention and the final `END` are unchanged;
* BindCraft / BindCraft2 (`hallucination/designs.py`): the same two differences as AlphaProtein Novo -- the atom name
  moves from column 13 to column 14 and the line is padded to 80 columns. All 60 records of the check case are otherwise
  byte-identical, and the `.npz`, `summary.csv` and `summary.json` the same writer produces are untouched.

**The BindCraft2 length bucket.** `--length-bucket` defaults to 64, the design bucket of every other model here; `0`
runs at the exact length and any other multiple is still selectable. What it costs and what it does not (H100, PD-L1,
5 parameter sets, 2 designs, 5 warm repeats; `docs/design_benchmark_results.md` has the rows and the job numbers):

* binder 60 (175 tokens, padded to 192): 103.3 s against 99.0 s unpadded -- 4.3 % for 9.7 % more tokens -- at the same
  steady utilisation (99.3 % against 99.2 %); neither arm checkpoints, so this pair is the padding alone;
* binder 100 (215 tokens, padded to 256): 124.5 s against 107.9 s unpadded, steady 99.5 % both. The padded arm crosses
  the activation-checkpointing threshold and recomputes the trunk in its backward; the unpadded one does not, so the
  15.4 % is the padding *and* the recomputation together;
* binder 200 (315 tokens, padded to 320): 130.0 / 131.9 s for one design -- the longest length tried, and it runs
  (measured before the `w-bc2k` kernel pass, so its wall is the older path's);
* **the threshold has to see the padding.** `_NO_CHECKPOINT_RESIDUES` (`hallucination/targets.py`) used to be 320 and
  was compared with the *unpadded* length. One lane's un-checkpointed backward lives in the captured step's private
  graph pool, and that pool grows with the padded length: 192 and 215 fit on an 80 GB H100, 256 does not (38.3 GiB of
  pools, `torch.OutOfMemoryError`, with three parameter sets as with five). The constant is now 224 and is compared
  with the padded length, so a bucket never pushes a run over the edge -- and a 256-to-320-residue complex, which the
  old rule also ran un-checkpointed and could not fit, now works unpadded too. The setup prints its decision
  (`note: 256 padded residues: activation checkpointing on (threshold 224)`);
* the private pools are **not** shared between the captured steps: a gradient step with dropout, one without and the
  point-mutation `CapturedPredict` are all live at once and replay interleaved, and a shared pool across live graphs is
  what corrupted gradients in the structure-module captures before (one pool per shape was the fix there);
* the padding does not move the prediction. At binder 70 (185 -> 192) the padded run's CA coordinates sit 3.3 A from the
  unpadded run's at one logits seed -- but at that same seed nudging the *unpadded* logits by 1e-4 moves them 0.7 A and
  by 1e-3 moves them 2.3 A, with pLDDT and ipTM equal to within 0.002 in every case, and at other seeds padded and
  nudged alike stay at 0.2 A. The spread is the prediction's own sensitivity at that sequence and length, not the
  padding's: padding is one more perturbation of the last digits, and the confidences the design loss is built from do
  not move (`$HOME/fj-bc2-flip.py`).

**The validation stage replays, like everything else.** With `--mpnn-weights` and `--validation-weights` the stage that
redesigns the binder and refolds it on the held-out parameter sets used to be the one eager thing left in a campaign:
one forward per held-out set per candidate (two with `Unbound_Binder_pLDDT`), launched from the host, at a shape the
design step's capture does not serve. Measured, it was **24.9 s at 25-27 %** against the design loop's 99 %, and not
one of its 1-second bins reached 50 %, so it did not even enter the command's steady window.

`targets.ValidationFold` captures it: both shapes are fixed within a campaign (the complex is the design's own
features, the binder's length does not change), so each is captured once and replayed, the candidate's one-hot sequence
copied into a static buffer and the held-out set drawn by the same single flat-bank copy the design step uses
(`AF2FlatBank`, under the engine's `mutable_weights`). Every replay's outputs are cloned, because the stage keeps one
`Prediction` per set and compares them after the last one; pTM and i-pTM stay tensors inside the graph and are read as
floats after the replay (reading them inside would be a device-to-host copy, which a capture refuses). A refused
capture falls back to the eager fold for that shape, so the stage always runs.
`tests/design/test_bindcraft2.py` pins the result: graphed and eager agree exactly -- every value the filters judge on,
over two parameter sets, two sequences and both shapes -- and a replay's prediction is not the previous candidate's
buffer.

The captures themselves (6.5-8.1 s for the two shapes, mostly host work) are taken at **setup**, beside the weight
loading and the design step's own capture, so the stage is replays only. What that leaves, on an H100 (PD-L1, binder
60, bucket 64, 3 design sets + 2 held-out, 5 warm repeats):

| | validation stage | its own window's util | whole command | whole command's steady |
|---|---:|---:|---:|---:|
| eager (before, 4 reps) | 24.9 s | 24.9-27.4 % | 83.8-92.8 s | 98.6-99.7 %, design loop only |
| captured, N=1 | **4.60 s** | **97.4 %** (96.1-99.0) | **73.9 s** | **98.8 %** (97.4-99.5) |
| captured, N=2 | **4.32 s** per design | **98.7 %** (93.6-99.6) | **117.5 s** | **99.2 %** (98.9-99.4) |

**Real parameters.** Every BindCraft2 row of the benchmark file ran with the released AlphaFold-Multimer v3 parameters (`params_model_1..5_multimer_v3.npz`, the DeepMind
`alphafold_params_2022-12-06.tar` copy under `~/ext/bc2/weights/alphafold`; the CC BY-NC-SA 4.0 notice is printed at load), none with random ones. Trajectory of two designs on PD-L1
(binder 60, hotspots 54,56,66,115, bucket 64, 3 design sets, seed 0, per-step log of `trajectory.log`, `~/real-w-logs/rw_bc2t_97086.log`): design 1 goes from pLDDT 0.30 / i-pTM 0.13 at the first
screen step to 0.79 / 0.64 at its end, 0.84 / 0.65 after refine, 0.83 / 0.71 after anneal, 0.88 / 0.80 after harden and 0.91 / 0.81 after the mutation stage; design 0 reaches i-pTM 0.70 in the refine stage and
settles at pLDDT 0.80 / i-pTM 0.32. The validation stage with the two held-out sets (models 4, 5) refolds the redesigned candidates (i-pTM 0.23-0.52, pLDDT 0.69-0.80 for design 0, most rejected on
`Unbound_Binder_pLDDT` / `i_pAE`). Timing of this pass (N=2, three repetitions, merged tree + this branch): 77.2-78.4 s of design loop, validation 8.6-9.0 s, whole command 74.0-74.1 % and steady window 98.9-99.2 %,
the same as the rows above (99.2 % / 75.5 %).

Per part, of the 4.60 s: `validate.refold` 4.38 s, `validate.redesign` 0.19 s, `validate.filters` 0.021 s,
`validate.write` 0.002 s (`design.hallucination.timings=1` reports all of them, and `validate.fold.capture` beside them). The
ProteinMPNN redesign was never worth touching at 0.19 s, and on an H100 it runs on the **pytorch reference backend**
anyway (the MPNN family's kernels are Triton-only and are measured on 5090 / A5000).

**The tight extent.** Inside a 64-token bucket a model whose kernels take any row count runs its captured step at the
longest real design of the batch rounded up to the kernels' quantum, not at the bucket (`connector.tight_rows`; the rows
past the longest design are masked in every operation, so the valid positions do not depend on where the extent ends). The
bucket still groups the designs into batches and keys the graph. Connected: Genie 3 (the pair stack, structure module and
graph at `n_global + n` a multiple of 8, the engine's batched AlphaFold 2 TriMul quantum) and ESM3 (the trunk at a multiple
of 8 rows). `tight_extent: false` in the spec (`--no-tight-extent` for ESM3) restores the whole bucket. Models whose
kernels take whole 64-row tiles (the token DiT of PXDesign / RFD4 / AlphaProtein Novo, every gradient step: the training
TriMul / TriangleAttention granule) stay on the bucket.

**The AlphaFold 2 family (ColabDesign, BindCraft, BindCraft2: one trunk) runs a 16-row extent on an H100.** `--length-bucket` still defaults to 64 and
still groups the lengths, but the captured step runs at `connector.af2_extent(64)` = the complex rounded up to 16 rows (`design.tight_extent`, default on; any other card,
`--length-bucket` other than 64, or `design.tight_extent = false` keeps the bucket): the engine's granule-16 triangle attention (`h100_up64.fine_granule`, opt-in
for everyone else, switched on by `af2_fine_kernels` for the length of the connection) and its copy-free row-padded AlphaFold 2 triangle multiplication
(`FJE_TRIMUL_ROWPAD_AF2`) serve the extent, and the activation-checkpointing rule (`targets.checkpoint_blocks`) sees the extent the step really runs at, so a
197-residue complex runs 208 rows without checkpointing instead of 256 with it. The rows past the length are masked in every operation.

**Mosaic (the Boltz-2 distogram design) runs the same 16-row extent on an H100.** `mosaic_setup` featurises the complex at `connector.boltz_extent(64)` (16 rows; `design.tight_extent = false`, any other card, or an eager run keeps the 64 bucket) and its captures run inside `connector.boltz_fine_kernels` (engine granule-16 TriangleAttention + the copy-free D128 row-padded training TriMul, `trimul_h100.rowpad_d128_scope`), both scoped to the capture, no engine default changes. Same-process alternating A/B of the captured step (`tools/design_measure/mosaic_extent_ab.py`, 1BRS chain D + binder): 1.22x (131 tokens), 1.17x (157), 1.11x (195), 1.17x (259), 1.18x (323); a multiple of 64 is a tie (within 0.2 %). **BoltzDesign1 runs it too** (`boltzdesign1_setup(tight=True)`, opt-out `design.tight_extent = false`; a length whose 16-row extent equals the 64 bucket keeps the bucket: nothing to save). The scope also turns on the engine switch `FJE_TRIATTN_KVSPLIT=1` (key-side triangle-attention backward: the last key tile is one masked 128-key task instead of slower 64-key tail tasks, the last partial wave is cut into one-row tasks; dK / dV bit-identical, engine default stays 0): BoltzDesign1 (pdl1 target) 229 tokens, same-process alternating A/B of the captured step: 1.056x (124.70 -> 118.07 ms; the 16-row extent alone is 1.039x), 197 tokens 1.22x, 261 1.061x, 325 1.22x (one arm per process).

## Generative sampling: one base per family (`foldjet.models.design.generation`)

Models of one structure are bundled, never copied. Two bases, each model supplies only its network and what is its own:

**Structure generators by diffusion / flow** (RFD4-Proteina, PXDesign, BoltzGen, AlphaProtein Novo) --
`generation/sampler_base.py`:

| Shared | Where it is used |
|---|---|
| design bucket `BUCKET` / `round_up` (`design.connector`, 64) and `plan_designs` / `group_by_bucket` | native RFD4 plan, AP-novo feature batching |
| `sample_streams(seed, indices, device, stream)`: sample `i` is a function of `(seed, i)` only | AP-novo noise and partial-diffusion keep-mask |
| `StepGraph(body)`: warm-up + capture through `capture_step` (= `foldjet.models.execution.capture_graph`), one replay per step, eager without a card | AP-novo `Run` |
| `timed(model, what)`: `<model>: <what> in <s> s` | AP-novo batches |
| `write_design_cif` / `DesignWriter`: C-alpha mmCIF through `foldjet.data.structure`, two writer threads | native generation (`run_native_generation`) |
| `announce_backends` / `announced`: `<model>: backends: ...; Triton: none`, once per command | PXDesign and BoltzGen (around the connector, when the first model connects), RFD4 (wrapped and native), AP-novo (own `load_model`) |

PXDesign's, BoltzGen's and RFD4's samplers are upstream's programs run on engine blocks (`generation/driver.py` +
`GenerationSpec`), so their step loops are not rewritten here; what is shared is everything around them. A model of this
family adds: its step as a function of device buffers wrapped in `StepGraph`, noise from `sample_streams`, padding with
`round_up`, `announce_backends`, `timed`.

**Sequence designers** (ProteinMPNN, LigandMPNN, ESM-IF1, ESM3) -- `generation/sequence_base.py`: `round_up` (the one
bucket rounding: ESM3 / ESM-IF1 / MPNN bucket and fast-path padding), `require_positive_temperature`, `sample_streams`
(ESM-IF1 and ESM3 per-sample generators), `fasta_text` (the one FASTA byte layout: MPNN `.fa` and ESM3 `designs.fasta`) and
`announce_backend` (the MPNN family's backend line, printed by `mpnn.load_model`; the backend *choice* stays in
`design/mpnn_backend.py`). A model adds: pad with `round_up`, draw from `sample_streams` / `seed.sample_gumbel`, write with
`fasta_text`, say its backend.

Not unified, and why: the three upstream-run samplers' loops (they are patched upstream functions with their own noise
layouts; same seed -> same bytes is the gate); BoltzGen's inference path beyond its backend line (not to be optimised).
## Generate enzymes (AlphaProtein Novo)

AlphaProtein Novo (AP Novo, Google DeepMind, `github.com/google-deepmind/alphaprotein-novo`, Apache-2.0; preprint bioRxiv 10.64898/2026.10.01.756017) co-generates
backbone and sequence for de novo enzymes from a catalytic motif. It is the "AlphaProtein-novo (Codesign / LigandMPNN)" row of the RFD4-Proteina benchmark.

**What is in FoldJet.** The generator is native here, with no JAX, Flax, Haiku or `alphafold3` at run time and no subprocess:

* `foldjet_engine.modules.apnovo`: the denoiser (conditioning embeddings, the 32-block transformer with self- and cross-attention over the unindexed motif, the output heads) in
  PyTorch, parameter names = upstream's Flax scope paths. `B` designs of one padded shape are one batch; padding rows are inert. bf16 queries/keys/values and pair logits with fp32
  softmax as upstream; the generic path (`forward` before `prepare()`) uses TF32 exactly where upstream runs at XLA's default precision and fp32 where it asks for `highest`; the shipped path is described under "Inference path".
* `foldjet.models.design.models.apnovo.checkpoint`: reads `generator.bin.zst` (zstd stream of `(scope, name, dtype, shape, bytes)` records) with `numpy` + `zstandard`. Verified against upstream's own
  encoder and decoder in both directions (1800 tensors, bit-equal).
* `foldjet.models.design.models.apnovo.sampler` / `runner`: the 1000-step joint EDM + masked-discrete sampler, one captured CUDA graph (`foldjet.models.execution.capture_graph`) replayed per step,
  design bucket 64. Random numbers are not JAX's: design `i` draws from generators seeded by `derive(seed, "sample", i)`.
* `foldjet.models.design.models.apnovo.features` / `ligand` / `mmcif` / `postprocess`: manifest, `motif_str`, the input structure (FoldJet's own mmCIF reader), ligand tokens, upstream's centring + rotation, and
  `parse_super_all_atom_prot`; designs are written as PDB + a JSON with the sequence.

```
foldjet design generate apnovo --spec manifest.json --weights DIR_WITH_generator.bin.zst --out OUT --seed 0 --accept-terms [-- --batch 8 --steps 1000 --ccd components.cif.gz]
```

**Weights and terms.** FoldJet never ships, downloads or copies the weights; `--weights` is the user's own copy from Google. Every run prints the terms (non-commercial use by
non-commercial organizations only; no sharing of the parameters; Output must not train design/structure/sequence models; AlphaFold 3 parameters have their own terms) and refuses to
start without `--accept-terms` on that command line; no environment variable or file accepts for the user. `zstandard` is the one extra import (checkpoint reading).

**Ported.** Everything the manifest format offers: indexed protein motifs with full-residue or tip-atom (`motif_atoms`) conditioning, linker ranges, `|` placements, `seq_length`,
several chains in `motif_str` including fixed ligand chains (one token per heavy atom of the component: atom order, element token, formal charge, RDKit hybridisation), the unindexed motif rows
(upstream always passes the fixed residues of the designable chain, then the fixed ligand atoms, as unindexed rows as well; `unindexed_motif_residues` overrides which residues),
`reseq_residues`, partial diffusion (`partial_diffusion_input_file`, `partial_diffusion_num_steps`; Kabsch alignment onto the motif atoms, the structure's own atom mask and residue types,
all atoms kept), `is_author_naming` true / false (author numbering mapped onto the label numbering the model uses), per-design `seeds`. The input structure is read by FoldJet's own mmCIF
reader (`foldjet.models.design.models.apnovo.mmcif`); a ligand's chemical component comes from `--ccd components.cif[.gz]` (the wwPDB file), else FoldJet's CCD database, else the SMILES of the input file's
own `_chem_comp` table (components the wwPDB does not know; atoms named `C1, C2, ... O1` as the featuriser upstream names them); RDKit (already a FoldJet dependency) gives the hybridisation.
Not ported: the downstream stages. LigandMPNN resequencing is FoldJet's own `design sample ligandmpnn` on the written PDBs, folding/evaluation is FoldJet's own AlphaFold 3 architecture
(`foldjet predict`, the user's AlphaFold 3 weights), the enzyme-specific metric suites are not ported. Designs are written as one PDB (protein chains `ATOM`, fixed ligands `HETATM`) plus a JSON.

**Featuriser check.** The native featuriser was compared tensor by tensor with upstream's own (`MotifSpec.parsed(seed).to_diffusion_input` + `preprocess_diffusion_input`) in a private,
offline reference environment: the AlphaFold 3 *code* built from source (CC-BY-NC-SA 4.0, reference use only, by the user, under its own terms; no AlphaFold 3 model parameters and no AP Novo
parameters are involved; nothing of it is imported or copied into FoldJet), driven by `tools/design_measure/apnovo_reference/oracle_features.py`; the native side is
`tools/design_measure/apnovo_features_parity.py`. Both get the same sampled linkers and the same rotation. The seven example manifests of the upstream repository (kemp eliminase with a
ligand and with `unindexed_motif_residues`, DEHP esterase de novo with `reseq_residues` / `motif_atoms` and a SMILES-only ligand, DEHP partial diffusion, nitrene transferase, serine esterase,
carbene transferase with three chains and a ligand RDKit cannot sanitise), 14 designs: the linker sampler reproduces upstream's sampled `motif_str` for every design; aatype, atom masks, chain
and residue indices, ligand mask, charges, hybridisations, fixed atom / sequence masks, the unindexed rows (positions, mask, aatype, aatype mask, residue id, chain id), the super-all-atom mask
and the crop-conditioning aatype are exactly equal (266 of 266 compared index / mask tensors); coordinates agree to 3.8e-6 (as featurised) and 7.6e-6 (centred and rotated) at most.

**Inference path.** `model.prepare()` (what `foldjet design generate apnovo` runs) turns the parameters into inference weights without touching them: the LayerNorm affine folded into the
adaLN GEMMs, q/k/v/gate of an attention as one GEMM, the conditioning modulation of all 32 blocks as one batched GEMM per step, and the motif rows' keys/values of all 32 blocks in one
batched pass (upstream hands the same `keys` to every block, so they do not depend on the activations). Attention is `scaled_dot_product_attention` (cuDNN / mem-efficient flash) over a bf16
logit bias with the key mask folded in (a masked key takes the dtype minimum, as upstream's `where` does). The conditioning embeddings, the transformer body and the heads are three
`torch.compile`d regions, and the TF32 switch is set around the body only (the conditioning embeddings and heads run in strict fp32, closer to fp64 than upstream's TF32 there). The whole
step, sampler glue included, is one CUDA graph.

**Accuracy** (random-initialised parameters, identical inputs and noise; rms / max against OUR fp64 network; `tools/design_measure/apnovo_parity.py`, `apnovo_sampler_parity.py`; the
reference is upstream's JAX code run in a private environment, code only). Denoiser, re-run on the final model code (job 96023):

| quantity | ours generic (TF32 default layers, bf16 attention) | ours prepared (shipped) | JAX fp32 | JAX shipped |
|---|---|---|---|---|
| denoiser coordinates (max abs 15.3) | 8.2e-4 / 5.9e-3 | 6.5e-4 / 4.1e-3 | 5.7e-4 / 4.1e-3 | 8.2e-4 / 6.4e-3 |
| aatype logits (max abs 4.0) | 1.1e-3 / 4.4e-3 | 8.4e-4 / 4.1e-3 | 7.7e-4 / 3.1e-3 | 1.1e-3 / 4.4e-3 |
| motif logits (max abs 3.1) | 1.5e-3 / 4.5e-3 | 9.3e-4 / 3.2e-3 | 8.7e-4 / 2.8e-3 | 1.3e-3 / 3.8e-3 |

The shipped path sits between upstream's own fp32 and bf16 arms. One sampler step from the same state and noise, seven steps across the trajectory (t = 0..999), job 96027:
coordinates rms 2.6e-4 to 1.5e-3 against fp64 for the prepared path (upstream's: 3e-4 to 9e-3), the discrete tokens identical in every case; schedule tables 2.5e-5 (timesteps), 1.3e-7 (alpha).
Design `i` of a batch of 3 against the same design alone: max difference 2.5e-3 (bf16 rounding of attention, order of the GEMM tiles).

**Speed** (H100 node, random-initialised parameters -- timing does not depend on the values; 1000 steps; K = 8 motif rows; `tools/design_measure/apnovo_bench.py`, `apnovo_profile.py`).
*Warm* = in-process time of the sampling loop (CUDA graph replays; 3 repeats after the capture run, spread below 0.5 %), the like-for-like of upstream's warm per-design time (JAX jit
scan, bf16, one design at a time, padded to L = 512 and K = 128 as shipped, 7 warm runs: L = 128 3.565 s, L = 512 5.776 s, spread under 0.1 %). *Command* = whole `python` process start
to end including build, compile and graph capture, 7 repetitions, the first two dropped, median of the other five (range). Upstream's first call alone is 73-90 s (jit).

| case | FoldJet warm / design | upstream warm, same L | warm speedup | FoldJet command wall (designs) | steady-window util | whole-command util |
|---|---|---|---|---|---|---|
| B = 1, L = 128 | 3.301 s | 3.565 s | 1.08x | 12.2 s (11.7-13.8) (1) | 100 % | 24-29 % |
| B = 1, L = 512 | 4.613 s | 5.776 s | 1.25x | 13.3 s (13.2-13.5) (1) | 100 % | 34-36 % |
| B = 8, L = 128 | 0.660 s | 3.565 s | 5.4x | 14.1 s (13.7-14.3) (8) | 100 % | 38 % |
| B = 16, L = 128 | 0.472 s | 3.565 s | 7.6x | 16.0 s (15.9-16.9) (16) | 100 % | 45-49 % |
| B = 8, L = 512 | 2.119 s | 5.776 s | 2.7x | 25.6 s (25.2-26.2) (8) | 100 % | 66-68 % |

Steady util is the steady window of `tools/design_measure/window.py` (>= 99.9 % in every row; its first column reads 83-100 % at B = 1 only because that window is 3-5 s long);
whole-command util is low where the command is short, for the build, `torch.compile` and graph capture are most of it. Against upstream's command (jit 73-90 s plus the run), FoldJet's
command wall is 6x to 7x shorter at B = 1 and more with batching. Where the margin is thin (B = 1, L = 128: 1.08x) the step is bound by about 500 small kernels per step; the attention operands are produced head-major in one fused layout + cast kernel
(moved from 1.07x), an SDPA-with-bias kernel that takes the layout straight from the GEMM would remove that kernel as well (not done).

**Checking with the real weights** (FoldJet ships none; do this in a private environment, the parameter terms forbid sharing them). The JAX side is code only:

1. a private venv with `jax`, `flax`, `tokamax`, `dm-haiku`, `chex`, `pydantic`, `dm-tree`, `zstandard` and a clone of `github.com/google-deepmind/alphaprotein-novo`;
2. `APN_UPSTREAM=<clone> APN_WEIGHTS=<dir with generator.bin.zst> python tools/design_measure/apnovo_reference/gen_denoiser.py REFDIR` and `.../gen_sampler.py REFDIR` (writes the
   parameters, inputs and upstream's outputs to `REFDIR`; without `APN_WEIGHTS` they are random-initialised, which is what the tables above used; `time_upstream.py REFDIR L K` times upstream);
3. on a GPU node, with FoldJet's environment: `python tools/design_measure/apnovo_parity.py REFDIR` and `apnovo_sampler_parity.py REFDIR`, and compare with the tables above;
4. the real run: `foldjet design generate apnovo --spec ... --weights <dir> --accept-terms`.

**Result with the real weights** (official `generator.bin.zst`, 547,140,096 bytes, sha256 `f023bed8...8128928`, from
`storage.googleapis.com/alphaprotein_novo/`; H100, node02, 2026-12-21; logs `~/real-w-logs/rw_apn_fj_97027.log`, `rw_apn_run_97047.log`, `rw_apn_rand_97085.log`):
the strict load and the checkpoint reader are those of the tables above (nothing missing, nothing unexpected). Accuracy against OUR fp64 network, **real parameters**, the
same synthetic inputs as the random-initialised table: denoiser coordinates (max abs 18) ours fp32 0.27 / 5.9, prepared (shipped) path 0.38 / 6.4, JAX fp32 0.25 / 5.4, JAX bf16 0.47 / 12.7;
aatype logits (max abs 78) 1.21 / 12.8, prepared 2.26 / 28.8, JAX fp32 1.05 / 13.3 (rms / max). These are two to three orders of magnitude above the random-initialised numbers for
**both** implementations alike: the inputs are the synthetic random ones, far from anything the trained network saw, the error of upstream's fp32 against our fp64 is as large as
that of ours, and ours lies within 0.16 / 2.3 of upstream's fp32 (closer than either is to fp64); the amplification of rounding by the trained network was not studied further. On the sampler states the amplification disappears as the noise falls:
coordinates rms against fp64 for the prepared path 1.1 (step 1, noise at its largest) 0.75 (step 2), 0.51 (300), 3.4e-3 (700), 6e-4 (998), upstream bf16 0.26-1.1, 6.3e-1, 8.4e-3, 3.6e-4, and the
discrete tokens are identical to fp64 at every step compared (0 differing residues in ours and in upstream).
The real run (`--steps 1000`, batch 4, seed 3) of the kemp manifest without a ligand and of upstream's kemp eliminase example with its ligand: bond lengths N-CA 1.465, CA-C 1.53,
C-O 1.23, C-N 1.33 A, CA-CA 3.80-3.85 A (+- 0.02-0.04), radius of gyration 13-15 A for 124-159 residues, no non-bonded atom pair closer than 2.2 A in 3 of 6 designs; the other three have 5 pairs (closest 1.58 A), 1 pair (2.07 A) and 3 pairs (1.92 A) - the sampler has no relaxation
stage, and a comparison of the clash rate with upstream's at equal noise was not made (the random numbers differ). Timing with the real parameters against the random-initialised ones on the same tree and node (`apnovo_bench.py`, whole command n=7 / warm n=3, steady window by `window.py`):

| case | warm / design real | warm / design random | command wall real | steady util real | whole util real |
|---|---|---|---|---|---|
| B = 1, L = 128 | 2.809 s | 3.104 s | 12.5-14.5 s | 99.9-100 % | 17-25 % (reps 2-7; rep 1: 10 %) |
| B = 8, L = 128 | 0.633 s (5.063 s / 8) | 0.665 s (5.317 s / 8) | 14.6-16.1 s | 100 % | 33-37 % |

The real parameters ran 5-10 % faster than the random-initialised ones on the same tree and node (same kernels; the cause was not isolated), so the random-initialised tables above are not optimistic.

**Bucket.** Designs are padded to a multiple of 64 rows (`foldjet.models.design.models.apnovo.sampler.BUCKET = 64`; `features.batch`), with 8 motif rows; the padding is inert, so the result of a design does not
depend on the bucket, while upstream's fixed 512 / 128 padding is what the L = 512 comparison rows are measured against.

### Training AlphaProtein Novo (`foldjet design train --model apnovo`)

The release is inference code only: no loss, optimiser, noise sampler, data format or training weights are public (checked: the repository's `src/alphaprotein_novo`, the README, the
manifest docs; the bioRxiv preprint could not be fetched from the job's tooling, so none of its training numbers are used). The trainer is therefore built from what the release fixes and
standard EDM / masked-diffusion practice, and **every choice below that is not released is an assumption, a field of `TrainConfig` / `DataConfig`** (`foldjet.models.design.models.apnovo.train`,
`.train_data`):

| | released (read from the code) | assumed here |
|---|---|---|
| structure process | EDM, `sigma_data = 14.4`, denoiser `x0` output, noise embedding on `t` | `x_t = x_0 + t eps` on every atom (the sampler also noises the motif atoms to the current level) |
| time | `log_normal(mean 1.7, std 2.0)` over `[0.01, 100]`, shared by both tracks | the same distribution as the training density, clipped |
| sequence process | masked, `alpha(t)` of `masked_sequence_alpha`, mask token 64 | each free residue masked with probability `1 - alpha(t)`; fixed motif residues keep their type |
| preprocessing | centre on the fixed atoms, uniform random rotation, super-all-atom coordinates | same (`build_example`) |
| structure loss | - | EDM weight `(t^2 + sd^2) / (t sd)^2` x squared error over the free atoms, learned log-variance = the `coords_uncertainty` head: `exp(-u) w mse + u` |
| sequence loss | - | cross-entropy on masked free residues, `exp(-u) ce + u` with the `seq_uncertainty` head |
| motif head | - | 2-class cross-entropy (fixed motif residue or not), weight 0.1 (what the head means is not documented) |
| conditioning | fixed atoms / residues, unindexed motif rows | 0-4 contiguous segments of 1-12 residues (<= 40 %), 10 % none, half of the examples unindexed (rows = 32) |
| self-conditioning | the sampler feeds the previous prediction | stop-gradient previous prediction with probability 0.5, drawn per step (two graphs) |
| data | - | atom37 `.npz` per structure (`foldjet design apnovo-train-data a.cif ... --out DIR`, native mmCIF reader), one contiguous crop of <= 128 residues; none given: a synthetic chain set |
| optimiser | - | AdamW (0.9, 0.99), lr 1e-4 after 100 warm-up steps, clip 1.0, EMA 0.999 with the `(1+n)/(10+n)` ramp, batch 16 |
| initialisation | - | LeCun-normal, zero biases, residual outputs x 0.1, output heads zero (or `--weights DIR --accept-terms`: the user's own `generator.bin.zst`, terms printed) |

Run: `foldjet design train --model apnovo --smoke-data --out DIR --steps 4000 --set batch=16 --set lr=0.0003` (`--data DIR` for shards, `--set KEY=VALUE` for any `TrainConfig`
field, `--init last.pt` / `--weights` to start from a checkpoint). The training bucket is 128 residues x 32 motif rows (one shape: forward + backward + clip + AdamW + EMA is one
CUDA graph per self-conditioning case, captured through `foldjet.models.execution.capture_graph`; the host copies the batch into pinned staging, sets the learning-rate and EMA
scalars and replays). Seeds: batch `k` is a function of `(seed, k)` (`foldjet.runtime.utils.seed`). Checkpoints: `last.pt` (model, EMA, step; the optimiser moments restart on resume);
they are this trainer's own format, not upstream's Flax layout.

**What it costs and what was tried** (H100, node02, B = 16, L = 128, K = 32, 32 blocks = 147.5 M parameters, same-process A/B of the captured step, best of 2 rounds, `apnovo_train_bench.py`,
job 97688):

| step | ms | vs first |
|---|---|---|
| first version: fp32 attention (materialised logits), backward GEMMs on fp32 SIMT (the TF32 flag of the forward does not reach autograd's backward) | 109.0 | 1.00x |
| + TF32 backward GEMMs (`tf32_backward`, default) | 96.3 | 1.13x |
| + `F.layer_norm` under autograd (engine `_ln`, training path only) | **71.6** | **1.52x** |
| + bf16 attention (upstream's inference precision; opt-in `attn_dtype=bf16`) | 75.5 | 1.44x (slower: not the default) |

Pair-bias logits stay fp32 in training (the same rule as the other bias-only token transformers), which is why bf16 is opt-in. Torch SDPA with the key mask folded into the bias was
measured too (`attn` 118.9 ms against 117.7 ms materialised on the first version: no gain) and its gradient is wrong where a design has no motif row (the additive mask lets
gradient reach the invalid keys, which the `where` of upstream stops): dropped, not kept. No custom backward CUDA kernel was written: the step is ~70 ms of 147 M parameters over
2048 rows, GEMM about a third, the rest elementwise autograd ops of the adaptive LayerNorms / gates / residuals - a fused modulation backward (the `apnovo_step` modulation kernels
have no backward) is the next lever and is **not done**.

**Checked** (`tools/design_measure/apnovo_train_equiv.py`, B = 2, 32 blocks, random init with the zero heads re-drawn, self-conditioned loss; reference = the generic network in fp64):
training default loss rel. 1.8e-6, gradient rms 4.0e-4 of the gradient norm, max 1.9e-3 of the largest gradient (no-TF32 float32: 3.9e-4 / 1.9e-3, so the floor is the float32 path,
not TF32; bf16 attention 4.2e-4 / 1.9e-3). Tests: `tests/design/test_apnovo_train.py` (examples are a function of seed and index; masking tracks `1 - alpha(t)`; unindexed motif; every
parameter gets a finite gradient; gradients against fp64; the captured step equals the eager step and the loss falls).

**Smoke run** (`foldjet design train --model apnovo --smoke-data --steps 4000 --set batch=16 --set lr=0.0003`, synthetic chains, random init, job 97696): 73-74 ms per step, steady
util **98.69 %** (`window.py`, 292.9 s window, min 1 s bin 92.2 %), whole command **95.0 %** (305.6 s incl. imports and both graph captures), data wait 3 % of the step. Loss 8208 (steps
1-100, the uncertainty heads still at zero) to 2.47; masked-residue cross-entropy 3.6 to 0.71 (recovery 5 % to 54 %); squared error of the denoised coordinates 816 -> 485 A^2 averaged
over all noise levels (the error of predicting the origin is 2950) and 2.1 A^2 for t < 3. The synthetic set is 32 chains the run can memorise: this shows the loss falls, not that
the recipe reproduces AlphaProtein Novo.

**Real structures** (job 97722): `foldjet design apnovo-train-data` on 11 public PDB mmCIF files (T4 lysozyme and myoglobin entries from the local wwPDB mirror, 20 amino acids,
first model; the native reader of `features.py`, no biotite / gemmi) wrote 11 `.npz` shards, and `design train --model apnovo --data DIR --steps 400 --set batch=16 --set lr=0.0003`
ran at 71-79 ms/step: loss 364 (step 50) -> 1.55, coordinate error 64.7 -> 13.2 A^2 (the origin baseline is 123; 0.73 A^2 for t < 3), sequence cross-entropy 3.9 -> 2.84 (recovery 10 %;
11 structures, 400 steps: it memorises coordinates, the sequence is barely learned yet).

**Starting from the release's weights.** `--weights DIR --accept-terms` loads `generator.bin.zst` through the same `read_checkpoint` + `load_flax_params` the inference path uses
(its upstream-name mapping is what the parity runs of this page checked against the real weights); the trainer's model is that same `APNovoDenoiser` with the default 32 blocks, and
`test_every_trainer_parameter_has_an_upstream_name` checks that every trainer parameter has an upstream scope path, none twice. The start itself was **not run**: the terms gate
(`--accept-terms`, typed by the user on that command line, never implied) was not given to the run that built this, so nothing read the weights.

**Not proven.** That the assumed recipe trains the released model's quality (nothing of the real training run is public: loss weights, motif sampling, crop size, optimiser and data are
guesses); training beyond 11 small structures; the `--weights` start (see above); checkpoints are not exported to upstream's layout; single GPU only; the self-conditioning forward
runs the generic torch ops, not the cuda inference backend.

## Generate by masked decoding (ESM3-open, `foldjet.models.design.models.esm3`)

```bash
foldjet design generate esm3 --weights ~/esm3-weights --structure 1utn.pdb --chain A --generate sequence --num 32 \
    --steps 20 --seed 0 --out out/ --accept-terms
foldjet design generate esm3 --weights ~/esm3-weights --sequence MKT... --generate structure --num 8 --format both --out out/ --accept-terms
foldjet design generate esm3 --weights ~/esm3-weights --structure cplx.pdb --chain A,B --generate sequence --out out/ --accept-terms
foldjet design generate esm3 --weights ~/esm3-weights --length 150 --annotation 10-90=IPR000719 --generate sequence --out out/ --accept-terms
foldjet design generate esm3 --weights ~/esm3-weights --sequence MKT... --generate function --out out/ --accept-terms
```

Open small ESM3 (`esm3-sm-open-v1`, 1.4 B parameters), written for FoldJet: the 48-block trunk (geometric attention in block 0
only), the structure tokenizer (VQ-VAE encoder), the structure decoder (30 blocks, pLDDT / pTM / PAE heads), the function
tokenizer and the function-token decoder. Parameter names and shapes equal the release's, all weight files load with
`strict=True`. **No weights are shipped or redistributed**: download them yourself into a private directory (`--weights`, files
`data/weights/esm3_sm_open_v1.pth`, `esm3_structure_encoder_v0.pth`, `esm3_structure_decoder_v0.pth`, `esm3_function_decoder_v0.pth`)
and put the function tables next to them in `data/`: the four files of `esm/data` of the upstream code repository
(`keyword_vocabulary_safety_filtered_58641.txt`, `keyword_idf_safety_filtered_58641.npy`, `interpro_29026_to_keywords_58641.csv`,
`entry_list_safety_29026.list`) and, from the Hugging Face repository, `hyperplanes_8bit_58641.npz` and
`uniref90_and_mgnify90_residue_annotations_gt_1k_proteins.csv`. They are plain text and `.npy` / `.npz`: nothing is pickled and
no scikit-learn is involved (the release mimics `TfidfVectorizer` with numpy; so does FoldJet). Nothing in `src/`, `tools/` or
`tests/` imports `esm`, `biotite`, `gemmi` or any other structure or sklearn library: structures are read and written by the
repository's own readers.

**Terms.** Every run prints the terms of the weights and refuses to go ahead unless `--accept-terms` is given.
FoldJet accepts nothing for you. The licence history of the weights found while writing this: the Hugging Face repository
`biohub/esm3-sm-open-v1` was gated under the *Cambrian Non-Commercial License Agreement* (non-commercial use, by users at
non-commercial organisations only; outputs not offered as a service; "Built with ESM" attribution) in the revisions of
January 2025 and earlier; the current model card states MIT and the repository is not gated; the upstream code repository is MIT.
Which of them governs the copy you downloaded is for you to check (when in doubt: non-commercial use at a non-commercial
organisation only), plus the licensor's acceptable use policy (no viral / select-agent proteins).

**Modes**

| mode | command | status |
|---|---|---|
| sequence from structure (inverse folding) | `--structure F --generate sequence` | checked, timed |
| structure from sequence (folding) | `--sequence S --generate structure` | checked, timed |
| free generation: sequence, then its structure | `--length N --generate sequence --generate structure` | runs, timed |
| secondary-structure / SASA prompts | `--length N --secondary-structure GHITEBSC.. / --sasa 12.5,_,40 --generate sequence` | checked (logits), timed |
| function of a sequence (InterPro ids and keywords) | `--sequence S --generate function` | checked (tokens, decoder), timed |
| a sequence for a function; residue annotations | `--annotation START-END=LABEL` (InterPro id, keyword or residue annotation; repeatable) | checked (tokens, logits to 1e-6 in fp32) |
| complexes | `--structure F --chain A,B` or `all`; `--sequence "AAA\|BBB"`; any track | checked (encoder, greedy decoding), timed (sequence, 99.6 % steady); chain-B placement of the structure track differs from the release by the release's own chain-break quirk, not by a FoldJet error (below) |
| structure output | `--format pdb\|cif\|both` (pLDDT x 100 as B-factor, one chain id per chain) | tested (round trip through the native reader) |
| iterating residue annotations | refused | the release refuses it as well (`Iterative sampling residue_annotations is not supported`); they can be prompted only |

Reading follows the release's `ProteinChain.from_pdb`: amino-acid residues that are not HETATM, every one kept in file order, an
unresolved N / CA / C as NaN (a residue without CA stays as a row of NaN, as there); the first chain unless `--chain` says
otherwise. A complex is one stream with `|` between the chains (NaN coordinates, sequence token 31, structure token 4100); a
chain break is not decoded (no residue), the release's quirk of re-sampling those positions is not reproduced. Without a
sequence prompt a complex gets masks and breaks. Sampling is the release's masked decoding (steps, cosine/linear schedule,
random/entropy order, annealed temperature, top-p, `condition_on_coordinates_only`), with Gumbel-max draws from per-sample
generators `derive(seed, "sample", index, "esm3", track)`: sample `i` does not depend on the batch it ran in, and no release
RNG stream is mimicked. The function track is decoded as the release does: per depth the argmax of the annealed distribution,
`<none>` where the mean `<none>` probability over the 8 depths is above 5 %, no draw (only the order of unmasking is random,
or by entropy).

**Annotations.** A prompt annotation is a 1-based inclusive range with an InterPro id, a function keyword (the 58,641 of the
vocabulary) or a residue annotation (1,474 labels). Function tokens: the sublinear TF-IDF vector of the keywords (an InterPro id
contributes the keywords of its entry; several labels at a position take the element-wise maximum), hashed by 8 tables of 8
hyperplanes into 8 tokens of 8 bits; no annotation prompted = the track is all pad (not `<none>` everywhere). Function decoding:
the three-block decoder gives InterPro and keyword logits per position, thresholded at 0.1 / 0.5, merged with gap 3 and
minimum length 5, InterPro ids written as `name (IPRxxxxxx)`. The release's own residue-annotation encoder returns all-pad
for the labels it accepts (its tokenizer asks for a `interpro_site_residues` field the SDK path never supplies); FoldJet encodes
what was meant (a bag of label ids, `<none>` elsewhere) and the embedding is checked against the release by feeding the same ids
to both (below).

**Engine path.** bf16 trunk with fp32 rotary, geometry and softmax; residual add with `alpha`; the key mask of the 64-token
bucket (padding changes no logit); sequence-only prompts skip the geometric attention (it is exactly zero without frames);
only the head of the decoded track runs; structure tokenizer and decoder are loaded only when a structure is read or decoded;
all LayerNorms are the engine's (`cuda` backend: 200 trunk, 4 encoder, 124 decoder, no Triton, printed per module at load; the
function decoder's too). One CUDA graph per (batch, bucket, track), captured with `capture_graph`, replayed for the rounds; the
per-round counts are computed on the host and the only device-to-host copy is the final tokens. The function decoder runs only
at positions that carry function tokens, all designs together, with one host read-back of the thresholded predictions per chunk.

### Checked (H100, node02; release = the `esm` package at 3.5.1 run in fp32 from the same bf16 weights, TF32 off)

- weights: trunk 539 keys / 1,401,735,748 parameters, encoder 34, decoder 319, strict load, nothing missing or unexpected.
- tokenizers (sequence, SS8, SASA) and the valid-id sets of the four tracks equal the release.
- encoder tokens of 1utn chain A (223 residues): identical to the release, 100 %; of a two-chain complex (chain A and a displaced
  copy, 447 rows with the break): identical, 100 %.
- logits, rms / max-abs against the release fp32 reference (sequence head, sequence-only prompt): release bf16 0.0338 / 0.101,
  FoldJet bf16 0.0323 / 0.105; coordinates prompt: release 0.0470 / 0.249, FoldJet 0.0536 / 0.264; the structure, SS8 and SASA
  heads lie in the same range (`esm3_check_95849.log`). FoldJet bf16 is as close to fp32 as the release's own bf16.
- **function / residue prompts**: FoldJet's trunk in fp32 against the release's in fp32 (same weights), prompt of InterPro, keyword
  and residue annotations, with and without coordinates: sequence logits rms 2e-6 (max 3e-5), structure 7e-6, function 3-7e-5
  (max 2.5e-4), residue head 5e-6 (`esm3_check2_95990.log`). The bf16 runs of both sides differ from fp32 by the usual bf16
  amount (release 0.05-0.07 on the sequence head, FoldJet 0.05-0.07).
- function tokens: the 1,474 residue labels in the release's order, the InterPro ids and the keyword vocabulary are equal; function
  tokens equal the release's for all five prompt sets tried (one InterPro id; an id and a keyword; overlapping keywords; five ids;
  an id with residue annotations); residue label ids lie in the release's vocabulary.
- **decoders**: the release's structure decoder and function decoder are stored and run in **bf16**; FoldJet's run in fp32. Against
  FoldJet's own decoder in fp64 the structure decoder's `bb_pred` is off by rms 3.1e-6 A (max 1.3e-5) in FoldJet's fp32 and by
  rms 0.0575 A (max 0.271) in the release; that is the whole of the 0.0575 A (pLDDT 5.9e-4, pTM 3.2e-4, PAE 0.026) that was found
  between the two fp32 runs. The function decoder: FoldJet's annotation sets equal those of its fp64 decoder in all three cases, the
  release's differs by one annotation in one case; logits rms 0.03-0.06 between the two (bf16 against fp32). The fp64 comparison
  needed the LayerNorm fallback fixed: the engine's pytorch fallback did not cast the fp32-pinned affine to a fp64 input
  (fixed in `foldjet_engine.modules.norm`, test in `tests/cpu/test_modules_cpu.py`).
- greedy sequence from structure: 97.8 % identical residues to the release (bf16 near-ties); greedy structure from sequence:
  CA RMSD FoldJet-release 0.202 A, FoldJet-experiment 0.563 A, release-experiment 0.576 A; pTM 0.9115 vs release 0.9083; greedy
  structure tokens identical 88.4 % (monomer) and 83.7 % (complex).
- function generation (entropy order, T = 1, 8 steps) for 1utn: tokens identical to the release at 98.2 % of the positions, the same
  221 positions carry a function.
- complexes: greedy sequence design of the two-chain stream 96.6 % identical (447 positions, the break kept); greedy structure of
  the complex: chain A against the release 0.54 A CA RMSD, both chains 4.6 A, the break token kept. **Chain-B placement is not a
  FoldJet error** (real weights, `~/real-w-logs/esm3_cplx_97053.log`, `esm3_cplx2_97072.log`; the synthetic complex and the three
  barnase-barstar complexes of 1BRS, chains A-D, B-E, C-F): (i) the same structure tokens through the release's decoder (bf16) and
  FoldJet's (fp32) differ by 0.07-0.12 A CA RMSD over both chains; the release's bf16 decoder against FoldJet's fp64 one: 0.10-0.21 A over both
  chains (chain B placed after superposing chain A: 0.18-0.41 A), FoldJet's fp32 against its own fp64 4e-5 A at most; (ii) the release's sampler, run on the stream with the `|` row masked, **samples an
  ordinary structure token on the break row** (token 786 / 2517 / 473 / 2517 where the model's break token is 4100; the model
  itself overrides that row with the break token in every forward, but the sampled value is what the release decodes), so the
  decoder sees a residue where the training data has a break; FoldJet keeps the break token (the quirk is listed above). Forcing
  the break token into the release's own tokens moves its decoded complex by 5.3 / 8.2 / 5.5 / 6.9 A over both chains (chain A
  0.2-0.4 A), and the forced-break release structure against FoldJet's greedy structure is then 1.5 / 0.77 / 5.7 / 0.51 A (the
  third pair differs in many tokens, which near-ties of a sequence-only prompt decide); (iii) from the sequence alone the model
  does not place the partner: against the experiment both chains lie 16.5-17.4 A (1BRS) and 22.8-23.2 A (synthetic, chain B displaced
  40 A) away for FoldJet and the release alike, each chain by itself 0.6-1.1 A; the release's own bf16 and fp32 runs differ over both
  chains by 0.26 / 0.75 / 0.66 A on 1BRS and 4.75 A on the synthetic complex.
- the modes through the CLI with the real weights (2026-12-21, `~/real-w-logs/rw_esm3_modes_97054.log`, `rw_esm3_m2_97074.log`): inverse folding of 1utn (4 designs of 223 residues, serine-protease
  sequences), folding of a designed sequence (pLDDT 97.2 / 97.8, pTM 0.919 / 0.930, CA-CA 3.82 A, radius of gyration 15.9 A), a two-chain stream, a 150-residue sequence under an InterPro prompt, a
  secondary-structure prompt (60 residues), the function of a sequence (annotations written). Free generation, FoldJet against the release at equal settings (120 residues, 12 steps each track, entropy
  order, 8 samples, different RNG): T = 0.7 pLDDT 0.77 / pTM 0.42 against 0.70 / 0.43, radius of gyration 28.6 against 21.6 A, most frequent residue 17 % against 18 %; T = 1.0 pLDDT 0.59 / pTM 0.35 against
  0.52 / 0.27 (`rw_esm3_free_97073.log`): the two samplers produce the same kind of low-confidence, low-complexity proteins without a prompt.
- graph against eager: tokens identical (0 differing positions) for sequence and structure; logits replay = eager, max abs
  0.0; sample 0 independent of batch size (`esm3_gcheck_95850.log`).
- a first version used `torch.cdist` for the direct distances of the geometric attention: 87 % of the step. Replaced by three
  coordinate-wise differences (same direct formula, no cancellation): 20 steps for 16 designs 7.7 s -> 1.18 s.

### Start-up of the ESM3 and ESM-IF1 commands, and the steady window (2026-12-22)

**Shared start-up helpers** (`foldjet/design/shared/loading.py`, used by both models; no per-model copy):

* `meta_build()` -- `torch.device("meta")` with the random initialisers switched off. A network that receives every value from a checkpoint
  (`assign=True`) never needed them, and on a meta tensor `nn.init.normal_` (`nn.Embedding`) runs torch's Python reference implementation, which
  imports `torch._dynamo`, `torch._inductor`, `torch.distributed.tensor` and `sympy`: 1.0 s of the first network built in a process. `load_trunk` and
  `functions.load_decoder` use it. The state dict is assigned, so the weights (and the designs) are byte-identical.
* `warm_the_card(device, *loaders)` -- the CUDA context (0.5-0.6 s) and the engine kernels' libraries (`esm3_trunk`, `esm3_fused`, the LayerNorm;
  the four `esm_if1_step` extensions) are created / loaded on a thread while the main thread builds the network and maps the file. Nothing is
  computed; a failure there is met again by the main thread where it first needs the card; a card without a prebuilt kernel image (sm120) loads nothing.

`foldjet design generate esm3` (and the older `design esm3`) now also ends with `os._exit` after flushing, like `design sample / score`
(`cli._EXIT_WITHOUT_FINALISING_COMMANDS`; `design generate` as a whole does not: the other models start workers). Every design file is written and
closed before the command returns; the one thread (the function-table reader) has delivered its result by then. Interpreter + CUDA teardown was
0.6-1.2 s of a 5-7 s command.

`Esm3.prepare(designs, tracks)` captures the step graphs of every track of a multi-track run before the first track decodes (the shapes are those
`_generate_group` asks for; the graphs, hence the designs, are the same). A `--generate sequence --generate structure` run otherwise captured the
structure graph between the two tracks, 0.1-0.2 s of idle card inside the steady window.

Measured (H100, real weights, real command line through the console entry point; outputs sha256-identical before and after for sequence,
sequence + structure with a partial batch, sequence + function, and ESM-IF1's stdout): `design generate esm3 --structure 1utn.pdb --generate sequence --num 16`
wall 8.2 -> 5.8 s, `--length 223 --generate sequence --generate structure --num 16` 8.9 -> 7.0 s (six alternating pairs each, medians; a second run on a loaded node: 8.1 -> 6.3 s and 8.6 -> 7.1 s); `design sample esmif1 ... --num 4`
3.92 -> 3.80 s and `--num 64` 3.80 -> 3.60 s (eight alternating pairs, 3-5 %, inside the run-to-run spread of 0.2 s for N = 4).

What the rest of a 16-design ESM3 command is (seconds since process start, `--generate sequence`): `import torch` 1.2-1.4, foldjet import +0.4, model load 1.3-1.7
(was 2.3-2.7), first prompt 0.2, graph capture 0.2, 16 designs 0.5, write 0.0; the engine package's import (`foldjet_engine.modules`, 0.22 s of the +0.4) is shared by every
command and was left alone. ESM-IF1 (`--num 4`): `import torch` 1.2, foldjet +0.4, CUDA context + checkpoint 1.2, prologue graph 0.43 (the encoder's first run: the card's lazy
kernel loading, not ours), step graphs 0.13, call 0.14. The graph is worth it even at N = 4 (graph 0.57 + 0.14 s against 0.87 s for the eager call).

**Steady window of the real ESM3 command** (`tools/design_measure/window.py`, 100 ms `nvidia-smi` samples, the console entry point): a window of 1.8-2 s is too short to
say anything (a single 0.1 s dip is 5 %), so the honest measurement is `--num 128` (4 s for the sequence track, 8 s with the structure track) and `--num 256` (8 s / 16 s):
sequence 99.40-99.70 % (13 runs, `min1s` >= 98.4), sequence + structure 98.00-99.76 % (11 runs after `prepare`, nine of them >= 99.29; the 98.00 run stalled 0.13 s at the track change while the node's load average was 16-21; 98.32-99.45 % before `prepare`, `min1s` 88.8),
256 designs 99.45-99.66 % (sequence + structure) and 99.58-99.61 % (sequence). Whole-command utilisation with 128 designs: 33-51 % (sequence; the low end on a loaded node, wall 12 s), 55-65 % (sequence + structure), 54-65 % at 256 designs. ESM-IF1 is startup-bound:
whole util 3-7 % for `--num 64` / `256`, 21-23 % for `--num 1024` (wall 4.6-5.0 s, steady 99.3-100 % over a 1 s window).

The upstream reference process is the only place that needs `biotite`: `import esm` pulls it in. It ran with `biotite` and
`biotraj` symlinked from another environment into a private directory used only by the check and the upstream benchmark arm.

## Sequence design by Potts sampling (Caliby, `foldjet.models.design.models.caliby`)

Caliby (Shuai et al., ProteinDesignLab; code Apache-2.0) is not an autoregressive decoder. `CalibyMPNN` (3.9 M parameters: 3 encoder and 3 decoder
layers, 128 channels, 48 neighbours) reads a backbone once and writes a **Potts model** over 22 states (20 amino acids, UNK, gap): a field `h_i(a)`
and couplings `J_ij(a, b)` on the neighbour graph. Sequences are then drawn from `exp(-U/T)`, `U(S) = sum_i h_i(S_i) + 1/2 sum_ij J_ij(S_i, S_j)`,
by 500 sweeps of discrete Langevin (DLMC, sigmoid balancing, dt = 0.1) with a temperature annealed linearly from 1 to `--temperature` (default 0.01)
over the first 80 % of the sweeps and Chroma's low-complexity penalty (`--regularize lcp`, window 30, entropy_min 2.32, coverage 0.9) on the proposals.
It is a model of the MPNN family (its encoder is the engine's MPNN encoder), so it is measured on the RTX 5090 and the A5000 only, and the H100 is
not used for it. Weights: `ProteinDesignLab/caliby-weights` on Hugging Face (a Lightning `.ckpt`; read by a restricted unpickler that executes
nothing); they are not shipped and their licence is for the user to check (`--checkpoint`, the file is named `<variant>.ckpt`).

```
foldjet design sample STRUCTURE... --model caliby --checkpoint caliby.ckpt [--num N] [--sweeps 500] [--temperature 0.01] [--regularize lcp|none]
                                   [--ensemble CONFORMER.pdb ...] [--chains A,B] [--fix ...] [--redesign ...] [--omit X] [--bias ...] [--out F.fa | --out-dir D]
foldjet design generate ... --mpnn --mpnn-model caliby --mpnn-checkpoint caliby.ckpt
```

**What is shared and what is new.** Shared: the engine's `MPNNEncoder` layers (`EncoderLayer`, leaf for leaf), `NodeMessageUpdate`,
`EdgeMessageUpdate` and `ResidualTransition` (the decoder layer is the same three modules with Caliby's wider edge input), the settings table
(`design/mpnn/settings.py`: `--model caliby` plus the rows `sweeps`, `regularize`, `ensemble`), the structure reader and 64-residue bucketing, the
read-ahead, the writer pool and summary table of `design sample`, `fused.SequenceStage` (its pull and push forms, back-pressure and report; a new
`_sample` hook and `fused.stage_class` select `CalibyStage`), `foldjet.runtime.utils.seed` and `foldjet.models.execution.capture_graph`. New: the edge
features (the 23x23 atom-slot RBF block of the released `Linear(8481, 128)` *folds* to 272 columns for backbone-only input), the Potts head
(`J = L R^T` from two `Linear(384, 1024)`, scale `exp(log_scale)`, zero-sum gauge, slice to 22 states, symmetrised over the neighbour graph), the
DLMC sampler (`Q` sequences batched over one model, one Gumbel stream per sample from `sample_generator(seed, index)`, so sample `i` is a function of
(seed, i) only), the **closed-form low-complexity gradient** (entropy updated incrementally per candidate substitution instead of autograd through
a differentiable surrogate: ~22x fewer entropy terms), and ensemble conditioning (`--ensemble`: the Potts models of aligned conformers are averaged;
implemented as the concatenation of the members' coupling lists with weight 1/M, which is the dense mean).

**Checked** (released weights, 7xhz protein chain, 231 residues; upstream arm in its own environment on CPU; `tools/design_measure/caliby_check.py`,
job 100438; relative to the upstream value, rms / max):

| quantity | FoldJet fp64 | FoldJet fp32 |
|---|---|---|
| graph (neighbour indices) | identical | identical |
| field `h` | 1.2e-06 / 2.2e-06 | 1.6e-06 / 3.3e-06 |
| couplings `J` | 1.6e-06 / 1.3e-06 | 2.0e-06 / 1.5e-06 |
| energy function `U` on upstream's own Potts model, 16 sequences | max abs diff 3.6e-05 (U about -608) | |
| low-complexity gradient vs upstream autograd, 8 sequences | 4.0e-06 / 3.4e-06 | |

The sampler cannot be compared sequence for sequence (the random streams differ), so the energy distribution is: FoldJet 16 sequences x 500 sweeps
U mean -605.8 (std 1.6), upstream 8 sequences -607.3 (std 0.96), sequence recovery 0.37. FoldJet's mean is 1.5 above upstream's with 16 vs 8 samples;
whether that is more than sampling noise was **not** established (a longer comparison, or `--regularize none` on both arms, would settle it). Tests:
`tests/design/test_caliby.py` (CPU, random weights: penalty gradient vs an autograd restatement of Chroma's, the folded embedding, the checkpoint
reader including a malicious pickle, Potts symmetry/zero-sum/padding, fixed positions, determinism by (seed, index), ensembles, the fused stage).

**Speed** (random weights, 231 residues, 500 sweeps, whole `generate` call = network + sampling; `tools/design_measure/caliby_bench.py`, alternating
in one process, 7 repeats with the cold and the second dropped, median):

| card | Q | CUDA graph | eager | graph / eager |
|---|---|---|---|---|
| RTX 5090 | 1 | 0.160 s | 0.196 s | 1.23x |
| RTX 5090 | 2 | 0.177 s | 0.200 s | 1.13x |
| RTX 5090 | 8 | 0.225 s | 0.208 s | 0.93x |
| RTX 5090 | 32 | 0.392 s | 0.354 s | 0.90x |
| RTX 5090 | 128 | 2.268 s | 2.082 s | 0.92x |
| A5000 | 1 | 0.255 s | 0.627 s | 2.46x |
| A5000 | 8 | 0.432 s | 0.634 s | 1.47x |
| A5000 | 32 | 1.115 s | 0.981 s | 0.88x |
| A5000 | 128 | 3.997 s | 3.586 s | 0.90x |

(upstream, one H100, 8 sequences: 6.80 s; not the same card, and there is no 5090 / A5000 baseline because upstream's environment is not on those
machines). The graph path draws the same sequences as the eager one (checked at every Q). (Earlier text, superseded by the table below: a graph was kept only where it won by >= 1.05x, so
`generate` replays graphs for up to 2 sequences per call (sm_86: 8) and runs eager above: the capture per call costs more than the launches saved once
the card is busy.) Utilisation of the 100 ms `nvidia-smi` window (`window.py`): RTX 5090 Q = 8 / 32 / 128, 9 repeats: steady 99.27 %, whole 90.8 %;
A5000 Q = 1 ... 128: steady 98.04 % (worst 1 s bin 46 %: the small Q are host bound), whole 45.6 % (a 12 s first capture is inside the command).
**bf16 encoder** (the engine's Triton MPNN kernels, `--precision bf16`): the Potts model is 3.5e-03 (field) and 6.6e-03 (couplings) from float64
on both cards against 3e-07 / 8e-07 for fp32, and the total time does not move (the encoder is a few percent of a run), so fp32 on the engine's
reference ops is the default (the energies are divided by T = 0.01, which amplifies the error).

**Utilisation of the command, final code** (`design sample DIR --model caliby`, real weights, 32 backbones of 68 / 93 / 106 / 354 residues, seed 37, 500 sweeps,
`window.py` over the 100 ms `nvidia-smi` log; the A5000's driver refreshes the counter once a second, so its steady column moves in steps):

| card | Q | steady before | steady now | whole before | whole now | command s before / now |
|---|---|---|---|---|---|---|
| RTX 5090 | 1 | 98.50 | 100.00 | 55.1 | 53.1 | 3.56 / 3.53 |
| RTX 5090 | 2 | 98.29 | 100.00 | 63.7 | 56.7 | 3.54 / 3.52 |
| RTX 5090 | 8 | 98.79 | 100.00 | 63.7 | 70.6 | 4.41 / 4.06 |
| RTX 5090 | 16 | 80.38 | 100.00 | 64.3 | 77.6 | 6.80 / 4.91 |
| RTX 5090 | 32 | 90.50 | 100.00 | 71.9 | 85.3 | 8.23 / 6.79 |
| A5000 | 1 | 92.00 | 100.00 | 42.2 | 44.0 | - / 6.50 |
| A5000 | 2 | 93.00 | 100.00 | 44.2 | 46.0 | - / 6.63 |
| A5000 | 8 | 96.31 | 100.00 | 64.0 | 64.4 | - / 9.97 |
| A5000 | 16 | 54.08 | 100.00 | 47.3 | 77.0 | - / 15.31 |
| A5000 | 32 | 79.86 | 100.00 | 70.8 | 87.3 | - / 25.62 |

Two causes, both on the host side. (1) Above 8 sequences a call ran the sweeps eagerly (about 100 small launches a sweep, host bound on the A5000: Q = 16 took 27 s);
the graphs are kept between calls now, so the limit is 32 on every card (`GRAPH_MAX_DEFAULT`; see the comment at it for the A/B). (2) The backbones ran one after
the other: each call ended with a blocking `.cpu()` and began with pageable uploads, a masked assignment and a `torch.as_tensor` of a constant, every one of which
waits until the card has drained (`tools/design_measure/cal_sync.py` lists them). A call is now `generate.start` (everything enqueued, the result copied to pinned
memory behind the work: `fused.Download`) and `Pending.result()`; `run.Overlap` (used by `design sample` and by `CalibyStage`) enqueues backbone k + 1 before it waits for
k, so the host work of k + 1 and the files of k run beside the sweeps of k (`Plan.overlap=False` is the old order). Same-process alternating A/B over the 32 backbones
(`tools/design_measure/cal_pipe_ab.py`, 7 reps, cold and 2nd dropped; identical FASTA files): A5000 1.036x / 1.030x / 1.018x / 1.013x at Q = 1 / 2 / 8 / 16 (steady 92 / 93 / 96 %
-> 100 %: the idle gaps were the whole gap), RTX 5090 1.01x everywhere (its host is fast enough that the gap was under 2 %). The command stays short (3.5-26 s), so `whole`
is dominated by process start, the model load and the first captures (about 1.6-1.9 s of the 5090's 3.5 s at Q = 1); whole at Q = 1 / 2 on the 5090 read 55.6 / 67.1 in an earlier run of the same code (53.1 / 56.7 above), the spread of a 3.5 s command under a 1 s counter, so no whole-util gain is claimed there.

**Not in the port:** ligand and nucleic-acid tokens in the graph, side-chain conditioning (`fixed_pos_scn`) and the packer, the distilled students,
the chromatic Gibbs proposal, symmetry and `pos_restrict_aatype` constraints, `--probs` and `--argmax` (a Potts model has no per-position
conditional to read out). There is no Triton or CUDA kernel for the Potts head or the sampler: they are cuBLAS GEMMs and torch element-wise ops, which
at Q >= 8 already keep the card at 99 % steady; a fused sweep kernel is the next step if it has to go faster. `design generate` for apnovo builds its
stage directly (`SequenceStage(...)`), so `--mpnn-model caliby` is wired through `fused.stage_class` for the generators that use `from_settings`,
not for apnovo. Weights terms (`foldjet.models.design.shared.terms`) have no Caliby entry yet.

## Looked at and not connected

One model was taken as far as a measurement and then left upstream's (BindCraft only as the JAX bridge; Caliby was here until it was connected natively, see above). The reasons are recorded because they are
properties of the models, not of a day's work, and the measurements are what would have to change for the answer to change.
It has no `foldjet.models.design` module of its own.

**BindCraft (through JAX; superseded: the model is now reimplemented natively, see "Design binders by hallucination (BindCraft, reimplemented)").** 95.6 % of a 211.9 s hallucination trajectory (PD-L1, a 100-residue binder, 215 tokens) is AlphaFold2 under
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
`foldjet.models.design.hallucination` over its `bindcraft` spec row, plus `foldjet.models.design.hallucination.bindcraft` for what is BindCraft's
alone (its `settings_advanced` reader, its four-stage schedule and its end-of-trajectory verdict); the network itself is
`foldjet.models.design.models.af2`.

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

### What the loop itself costs: 2 to 3 ms, whichever model it is

`Hallucination.gradient_step` is six statements and only one of them is the predictor, so the other five can be timed
against a stub whose outputs are the right shapes and whose own cost is one broadcast add. H100, one step, median of 20,
each row at its own design shape and its own loss set:

| ms a step | bindcraft (L 215, 9 terms) | boltzdesign1 (L 214, 3 terms) | ef2inv (L 210, 4 terms) |
|---|---|---|---|
| `soft_sequence` | 0.103 | 0.106 | 0.108 |
| the loss terms, forward | **1.268** | **0.860** | **1.150** |
| `weighted_total` | 0.093 | 0.032 | 0.041 |
| the loss backward into the parameters | 1.005 | 0.550 | 0.861 |
| `record` (the trajectory row) | 0.060 | 0.045 | 0.049 |
| `norm_seq_grad` + the update | 0.071 | 0.072 | 0.072 |
| **the whole step, stub predictor** | **3.17** | **2.10** | **2.74** |

Against the steps those rows actually run -- 1437 ms for bindcraft on the AF2 port, 668 ms for boltzdesign1's gradient
path at L 192, 374 ms for ef2inv's fold -- **the loop is 0.2 % to 0.7 % of a step**. It is not where the time is, and no
amount of work on it would show. Two things were tightened anyway because they were free and because one of them is a
CUDA-graph blocker:

* the distogram bin centres were rebuilt every step, and on the two midpoint rows (Boltz-1, ESMFold2) they were built
  from a Python list -- `torch.tensor([x], device="cuda")`, a host-to-device copy. `DistogramBins.values` now builds them
  once per `(device, dtype)` and with `full`/`linspace`, so a step that wants to be captured no longer holds that copy;
* `record` read the total, every term and the two confidences with a `float()` each -- fourteen synchronisations a step
  on BindCraft's row -- and now reads them in one transfer (`_read_scalars`, which falls back to one at a time for a list
  that cannot be stacked, e.g. the float64 checks). 0.111 -> 0.060 ms on BindCraft's row; the same floats, which
  `tests/design/test_bindcraft.py` asserts term by term.

Both are the kind of saving the table says is invisible. They are recorded here so nobody measures them again.

### All three behind the one loop

`hallucination/spec.py` has had three rows for a while, but only BindCraft's drove the
shared loop: BoltzDesign1 and ef2inv ran their own upstream loops with the trunk
connected underneath. What the other two needed turned out to be one function each and
one thing the loop could not say.

**The one function each** is a predictor: the loop hands `[L, spec.width]` and asks for
a `foldjet.models.design.shared.readout.Prediction`.

* `foldjet.models.design.hallucination.ef2inv.predictor(model)` -- pad the design by `(2, 11)` onto
  ESMFold2's 33-token vocabulary and read `distogram_logits`. The padding is the
  cookbook's own (`binder_design.py` l.676), and it is only a padding because columns
  2..22 of `PROTEIN_RESIDUE_TO_RES_TYPE` are ALA, ARG, ASN, ASP, CYS, GLN, ... --
  alphabetical by three-letter code, which **is** AlphaFold's `restypes` order. So the
  `ef2inv` row's `[L, 20]` over `AA_ALPHABET` is already in the model's own order.
* `foldjet.models.design.hallucination.boltzdesign.predictor(model, binder_rows=...)` -- assign
  `batch['res_type']`, refresh the single MSA row and the binder's profile from it
  (detached, `boltzdesign_utils` l.794-798: a feature of the predictor, not of the
  descent), and call `Boltz1.get_distogram`. No blend and no mask: the `boltzdesign1`
  row already carries Boltz-1's own `alphabet` and `width = 33`, and the loop
  concatenates the target's one-hot itself.

**The thing the loop could not say** is ef2inv's, and it is worth stating precisely
because it is the only one: its step is

```
logits.grad = norm(structure_grad) + 0.15 * norm(plm_grad)
```

-- two gradients, each rescaled by `norm_seq_grad` **on its own**, then summed. That is
not a loss term, and no weighting of one makes it one: `norm(a) + w * norm(b)` is not
`norm(d(total)/d(params))`, because the rescaling is per gradient and happens after the
backward. It is also not a reason for a second loop, since everything around it is the
same procedure -- so `Hallucination` takes `extra_gradients`, a callable returning
`(weight, gradient)` pairs, `None` for the two programs that have none, and
`foldjet.models.design.hallucination.ef2inv.pseudo_perplexity_gradient` for the one that has one.

Two differences that are **not** blockers and are worth recording as such.
BoltzDesign1 zeroes its gradient on the non-binder rows and on the fourteen
non-designable columns before normalising; the shared loop optimises only the binder's
`[binder_len, 33]` and pushes those columns out with `omit_bias = 1e10` instead, which
is the same descent (a column at `-1e10` is at zero probability and takes no gradient
through the softmax). And BoltzDesign1 ramps `num_optimizing_binder_pos` from 1 to 16
across its stages, which is the contact terms' `num_pos`: `Stage` ramps `soft`, `temp`,
`hard` and `step`, not that, so running its schedule term for term wants one more ramp
on `Stage` -- a spec field it does not yet have, not a statement that resists.

Driven for real, that is the same step and not a lookalike: ef2inv's descent through
`Hallucination` -- `ef2inv.predictor` as the model, `pseudo_perplexity_gradient` as the
second gradient -- costs **497.83 ms** a step on the engine and **504.42 ms** on
upstream's cuEquivariance arm at 210 tokens, against the **496.45 / 509.21 ms** of the
hand-driven step the table above profiles. Same four terms (`con`, `epitope`, `i_con`,
`rg`), same two gradients. The loop costs nothing to borrow.

A CLI command says what any row will do without needing its release:

```
foldjet design hallucinate ef2inv
foldjet design hallucinate bindcraft --settings default_4stage_multimer.json --json
```

which prints the stages with the options that ramp over them, the loss terms and their
weights, and the parameterisation. Folding still needs the model's own release and its
own features, so a trajectory is driven from Python, where the predictor is handed in.

### The whole step replays: 1007 -> 388 ms

With the AF2 port's feature path free of host-to-device copies, `Hallucination.gradient_step` over it -- the sequence
parameterisation, the network's forward, BindCraft's nine live terms, the backward, and the `norm_seq_grad` update --
**captures as a single `torch.cuda.CUDAGraph` and replays at 388.09 ms against 1007.07 ms eager, 2.60x**, at L = 215 with
one recycle, one parameter set, every stack on the engine (48 Evoformer + 4 extra-MSA + 2 template + 104 MSA attentions +
IPA). Eager, that step is:

| bindcraft step, L 215, 1 recycle, engine | ms | share |
|---|---|---|
| `soft_sequence` | 0.33 | 0.0 % |
| the predictor's forward | 597.47 | 59.3 % |
| the loss terms, forward | 1.78 | 0.2 % |
| the backward (network and losses) | 414.27 | 41.1 % |
| `record` | 0.34 | 0.0 % |
| `norm_seq_grad` + the update | 0.26 | 0.0 % |
| **the step** | **1007.07** | peak 38.57 GiB |

That capture is not a probe any more: it is `foldjet.models.design.hallucination.graph`, and any of the three rows can ask for
it with `loop.capture(stage, values)` -- one graph per parameter shape, which is one per connector bucket, filed in
`loop.graphs` and replayed by `gradient_step` from then on. Three things had to change in the loop for a whole step to be
capturable at all, and each is the kind of thing that is invisible until a capture refuses:

* **The ramped options became device scalars.** `soft`, `temp`, `hard` and `lr_scale` change every step and a graph
  cannot re-read a Python float, so they are zero-dimensional tensors a replay writes with `fill_` -- a kernel launch
  carrying the value, not a host-to-device copy. `soft_sequence` multiplies by either, so there is no second
  parameterisation.
* **The parameters became one static buffer.** The loop's update rebinds `self.params` to a fresh tensor each step; a
  graph writes the same memory every time, so the capture holds a leaf and subtracts into it under `no_grad`.
* **The row is filed against the parameters its loss came from.** An in-place update means `self.params` already holds
  the *next* step's sequence by the time the row is built, so the capture keeps a copy and `record(..., params=...)`
  logs that one. Without it a graphed trajectory's `best` sequence is off by one step -- a silent, plausible-looking bug.

A capture also freezes every decision a step makes on the **host**, which is why it is opt-in and why
`capture` refuses a run with `sample_models` on: BindCraft draws one of AlphaFold's five parameter sets per step, and a
graph would fold the same one a hundred and fifty times. Device draws are not frozen -- the pseudo-perplexity term's mask
is a `torch.rand` and replays as a fresh draw.

Two things that cost a queue slot each to learn, and are worth writing down. `record` has to stay **outside** the graph:
it reads device scalars, and a synchronisation during capture is refused -- a graphed trajectory reads its log after the
replay, from the device tensors the capture wrote. And the capture must be **warmed on the stream it captures on**:
`torch.cuda.graph(graph, stream=side)` with the warm-up inside `torch.cuda.stream(side)`. Warming on a side stream and
then capturing on the default one is the same trap under a different name -- the autograd nodes hold whichever stream
warmed them.

**Start-up of a BindCraft2 command (H100, `hPDL1` + 397-residue binder, 5 parameter sets, 1 design; 3 alternating pairs, whole
command wall).** The idle GPU before the first replay was 9.0 s of `load_af2` plus about 3.4 s of host-side graph capture
(a stream capture of about 60 000 launches; the first eager step is 3.3 s against 1.2 s for the next ones, of which about 1 s
of host time is module / extension loading) -- not one cuBLASLt heuristic: the profile of the whole `capture()` has no API
call above 21 ms but `cudaGraphInstantiateWithFlags` (0.33 s). What was taken out: `load_af2` built five networks to read four
state dicts (4 x 1.5 s of construction, 2.6 s of them `nn.Linear`'s default draw that the released parameters overwrite), and
read the five `.npz` files one after the other. It now builds one network without the default draw
(`_released_weights_follow`), reads the files on threads while it builds (`read_released_arrays`, `load_params(arrays=...)`)
and reads the other sets into that network. Parameter sets identical (27 780 tensors compared, 0 different), design files
sha-identical, setup 9.0 -> 4.2 s, wall 129.2 / 128.9 / 131.5 s -> 124.7 / 125.0 s (a third run of the new tree took 163.5 s, whole 68 %, cause not
investigated), **1.034x**, whole-command utilisation 85.7-86.1 % -> 88.5-89.3 %, steady 99.95 % both. The 3.4 s of capture (it happens
twice, once per graph of the run) is the host's launch cost and stays.

## ColabDesign (`design hallucinate colabdesign`)

ColabDesign's `af_design` is the code BindCraft is built on, so its binder trajectory was already the `bindcraft` spec
row. The other three protocols, the supervised losses and the stock schedules are options of the same
`foldjet.models.design.hallucination` loop (spec row `colabdesign`, `hallucination/colabdesign.py`, `colabdesign_setup.py`), on
FoldJet's native AlphaFold2-Multimer (`foldjet.models.design.models.af2`); nothing about the network is new.

| ColabDesign | status | where |
|---|---|---|
| `binder` (hotspot, `plddt`/`pae`/`con`/`i_con`/`i_pae`) | covered by BindCraft, reused | `losses.py` |
| `binder` redesign (`--binder-chain`: `rmsd` after aligning the target, `dgram_cce`, `fape`) | added | `supervised.py`, `colabdesign.py` |
| `hallucination` (`--binder-length`, `--copies`, `--homooligomer`, `--repeat`) | added | `colabdesign.py` |
| `fixbb` (`dgram_cce`, `fape`, `rmsd`, `--fix-pos`, templates) | added | `supervised.py` |
| `partial` (`--pos`, `--fix-pos`, `--fix-seq`) | added | `colabdesign.py` |
| schedules `design_logits/soft/hard/3stage/semigreedy/pssm_semigreedy` (ramped recycles, models, tries, PSSM bias) | added | `colabdesign.schedule` |
| optimisers sgd / adam / adagrad / rmsprop (`--optimizer`) | added | `optim.py` |
| monomer `*_ptm` network, `sc_rmsd`/`sc_fape`, `exp_res` with a weight, `mlm`, `recycle_mode != last`, `use_initial_guess`, `design_mcmc`, other optax optimisers | not ported | `colabdesign.NOT_PORTED` |

The ProteinMPNN / ESM-IF wrappers of ColabDesign are the existing `sequence` models. The Kabsch step of `rmsd` is a
differentiable cyclic-Jacobi eigendecomposition in float64 because `torch.linalg.svd` cannot be captured in a CUDA graph.
Multi-model and ramped-recycle stages run eagerly (one graph per stage shape is only possible for a single model).

```
foldjet design hallucinate colabdesign --protocol fixbb --target pdl1.pdb --schedule design_3stage --out runs/fixbb
foldjet design hallucinate colabdesign --protocol hallucination --binder-length 60 --copies 2 --out runs/c2
```

`tests/design/test_colabdesign.py` pins the losses and the schedules against closed forms and the Kabsch against SVD.
Agreement with upstream JAX on real parameters (same schedule, same seed, dropout off, one model, PD-L1): the initial
sequence draw agrees to 1.5e-9, and the first-step loss of every protocol agrees to 0.3 % (e.g. `fixbb` `dgram_cce`
3.464 upstream / 3.472 here; `binder` 4.243 / 4.241; `partial` 7.416 / 7.425). The one-step-later loss agrees to
0.1-2 %. Later steps diverge: a normalised-gradient SGD amplifies the small numeric difference between the two
AlphaFold2 implementations, so the trajectories are statistically alike (both descend) but not step-identical.

Speed and utilisation (H100, PD-L1 + 40-residue binder, `design_3stage` 40/30/10, one model, 155 residues folded, CLI run,
`tools/design_measure/window.py`; shared node, so noisy): FoldJet 14.4 s per design warm (8 designs minus 1, twice), steady
utilisation 99.6-99.8 %, whole-command 90.0-90.6 % (8 designs). Upstream JAX `design_3stage(40, 30, 10)` on the same input:
29.0 s per design (reps 2-6 of 7, cold and 2nd dropped), steady 91.9 %, whole 67.9 %. A stage that ramps the recycle count
or folds several parameter sets is one CUDA graph per (recycle count, number of models) key, all in one memory pool; the
graphs equal the eager steps exactly where the temperature is held constant (a temperature ramp makes the two differ at
the rounding level, which the network amplifies to about 0.1 % of a loss term).



## Design binders by gradient descent on the simplex (Mosaic, over Boltz-2)

`foldjet design hallucinate mosaic --target T.pdb --chain A --binder-length 60 --weights boltz2.miniworld.pt --out DIR`
runs [escalante-bio/mosaic](https://github.com/escalante-bio/mosaic) (MIT) as the fifth row of the hallucination family
(`design/hallucination/spec.py: MOSAIC`). Mosaic is a JAX framework: a zoo of predictors and property models (Boltz-2,
AlphaFold2, ESMFold2, ProteinMPNN, ESM2, a stability model, ...) behind one `LossTerm` interface, a sum of weighted terms as the
objective, and optimisers over a relaxed sequence. What FoldJet takes from it is the part that is the same procedure as
BindCraft / BoltzDesign1 / ef2inv -- gradient descent on a per-position sequence through a differentiable predictor -- with
its three differences as data, not as a second loop:

| | Mosaic | where it is here |
|---|---|---|
| parameter | `x` on the simplex, `[L, 20]`, `softmax(0.5 * Gumbel)` | `spec.init = "softmax_gumbel"`; the loop projects it (`optimiser.project_simplex`) |
| optimiser | `simplex_APGM`: loss read at `v = x + 0.9 (x - x_prev)`, gradient centred over the 20 columns and clipped to `sqrt(L)`, `x <- project(v - 0.1 g)`, best design = the `x` the lowest-loss `v` led to | `spec.optimiser = "simplex_apgm"`, `optimiser.apgm_input / apgm_next`; eager `Hallucination.gradient_step` and the CUDA-graph step run the same function (`graph.py`), `Hallucination.previous` is the extrapolation buffer |
| terms | `BinderTargetContact` (4), `DistogramRadiusOfGyration(target_radius=15)` (1), `WithinBinderContact` (1), `HelixLoss` (0.3) | the shared `con` / `i_con` (`ContactSpec(25, 14 A, seqsep 9)` and `(3, 20 A)`), `rg="distogram_mean"` + `rg_target`, `helix_mode="log_elu"` in `losses.py`; a hotspot restricts the target columns (`epitope_idx`), `hotspot_rows=False` |
| predictor | Boltz-2 on jfold (JAX), binder = first chain, `"X" * L` placeholder, `recycling_steps=1` | FoldJet's native Boltz-2 on the engine (`boltz2.miniworld.pt`), binder = last chain (the family's convention), `G` placeholder, one trunk pass |

The Boltz-2 side is `targets._boltz_distogram_setup`, the same function BoltzDesign1 runs (`boltzdesign1_setup` is now a call to
it): featuriser, loader, engine connection, backend line, `Hallucination`. Mosaic's differences are two arguments. The
designed sequence reaches the family's residue inputs **by value** (`sequence_inputs=True`): the `summed` input embedder's
residue type and MSA profile (`SummedInputEmbedder.foldjet_sequence`) and the MSA query row (`Evoformer.foldjet_msa_rows`)
are replaced for the binder's tokens by the relaxed sequence, which is Mosaic's `set_binder_sequence`; both hooks are
`None` outside a design step. And the complex is padded to the design bucket of **64** tokens (the engine's `AttentionPairBias` trains a ragged length since `cuda:h100_sm90` 8; the TriangleAttention training kernels take the 64-multiples unpadded since `cuda:h100_sm90` 14).

**Not here**, because it is not the same procedure: the terms that read a *sampled structure* (`PLDDTLoss`, the PAE / ipTM /
ipSAE family: they need Boltz-2's diffusion sampler and confidence head differentiated, which FoldJet's dense model does not
expose under autograd), the second (monomer) Boltz-2 fold of the README's objective, and the non-structural models (ESM2,
ProteinMPNN recovery, the stability model, the n-gram). `spec.weights` is therefore the README objective's distogram part only.

### Checked (H100, node02; PD-L1 chain A of Mosaic's own `PDL1.pdb`, 115 residues + a 60-residue binder; upstream = the repository at its HEAD of 2026-12-22, jfold 0.1.0, JAX 0.12.2, fp32, `use_msa=False`, binder `G * 60` so both sides see the same placeholder)

| | upstream (JAX) | here | |
|---|---|---|---|
| distogram logits, rel-rms of ours against upstream | | bf16 4.0e-2, fp32 3.5e-2 | binder-first vs binder-last order compared by permuting |
| `i_con` / `rg` / `con` / `helix`, one fixed sequence | 4.357 / 2.431 / 4.910 / -0.613 | bf16 4.413 / 2.492 / 4.926 / -0.586 | |
| gradient of each term wrt the sequence, cosine / rel-rms | | 0.980 / 0.21, 0.995 / 0.11, 0.996 / 0.09, 0.991 / 0.17 | bf16; fp32: 0.978, 0.995, 0.997, 0.994 |
| the four terms against NumPy float64 transcriptions of Mosaic's code | | rel 1e-9 | `tests/design/test_mosaic.py` |
| `project_simplex` / one APGM step against upstream's NumPy | | 1e-12 (float64) | same file |
| 12-step loop trajectory against the literal Mosaic loop on a stub predictor | | 1e-10 | same file |
| 150 APGM steps from upstream's own `x0`: loss at steps 0, 15, ..., 135 | 25.75, 14.96, 18.82, 12.00, 11.03, 10.17, 9.99, 15.73, 12.35, 12.03 (min 9.91) | 25.93, 14.44, 13.30, 11.34, 10.88, 10.90, 10.69, 10.71, 10.86, 10.95 (min 10.53) | eager and graph identical |
| step, PD-L1 + 60 | 347.9 ms (fp32, p10-p90 347.5-348.8), 254.8 ms (`accelerate()`, bf16) at 175 tokens | **183.0 ms** (bf16 engine, CUDA graph) at 256 tokens | 1.90x / 1.39x |
| the same step eagerly | | 744.9 ms (spread 29.3) -> graph 183.0 (spread 0.1) | 4.07x, same process alternating, 5 warm reps after cold + 2nd |
| `foldjet design hallucinate mosaic`, 4 designs, 150 steps each | | window 109.5 s: **steady 99.95 %**, min 1 s bin 99.8 %, **whole 90.6 %** (121.4 s) | nvidia-smi 100 ms, `tools/design_measure/window.py` |

What the check found that is worth keeping. (1) Mosaic's `"X"` placeholder cannot be copied: FoldJet's featuriser turns it into a
token the trunk answers with one constant distogram -- every binder pair at E[d] = 9.619 A and logits spanning 535 -- so the
contact terms sit at 1e-11 and no sequence changes anything. A real residue (`G`) gives logits of mean |6.5|. (2) The
optimiser is noisy by nature: upstream's own 150 steps end at 12 to 15 on one seed and at 9.8 on another, from the same code.
(3) BoltzDesign1's predictor (`_native_af3_distogram_fold` with `sequence_inputs=False`) writes the relaxed sequence into the
first 20 *channels* of the `summed` embedder's output with a straight-through blend, which is the forward value of the placeholder
and a gradient into hidden channels (read off the code, not run here): it was left as it was, and is the default of that function.
## The network: AlphaFold2-Multimer in PyTorch (`foldjet.models.design.models.af2`)

The section above needs a network. This is it: AlphaFold2-Multimer as a PyTorch module over the released multimer v3
parameters, differentiable with respect to a soft (continuous) sequence, with no JAX anywhere.

```python
from foldjet.models.design.models.af2 import AF2Multimer, binder_features, straight_through_onehot

model = AF2Multimer.from_released_params("params_model_1_multimer_v3.npz").cuda()
feats = binder_features(target_aatype=..., target_all_atom_positions=...,
                        target_all_atom_mask=..., binder_length=100, device="cuda")
soft = torch.full((215, 20), 1 / 20, device="cuda", requires_grad=True)
out = model(feats, soft_sequence=soft, hard_sequence=straight_through_onehot(soft),
            num_recycles=1, dropout=True)
out.plddt.mean().backward()           # the gradient lands on `soft`
```

**The network is OpenFold's**, vendored under `src/foldjet/models/design/models/af2/_openfold/` (Apache-2.0, commit `e938c18`,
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

Every design command reads and writes structures on FoldJet's own C++ core (`foldjet.data.structure`: `libfjstruct_*` for the
readers, writers, CCD and serialisers; `libfjgeom_*` for cell lists, neighbour queries, SASA and hydrogen bonds), not on
gemmi, biotite or atomworks. The packages those names belong to are not imported in the default path: upstream code that
imports them by name (`import biotite...`, `import gemmi`, `atomworks...`) gets FoldJet's stand-in modules, registered
before the first upstream import (`structure.aw_compat` for RFD4, `structure.px_compat` for PXDesign,
`structure.bg_compat` for BoltzGen; BoltzGen's `generation/spec.py` row registers `bg_compat` through its `imports=`
hook). The prediction side uses the same core: `foldjet.data.featurise.cif.parse` / `write` are the native
`structure.cifdict.parse` / `write`, with no opt-in flag; the Python implementations stay as `parse_python` /
`write_python` for tests.

* **There is no silent fall-back.** `io.native=0` is the one switch that leaves the stand-ins and runs upstream's
  own packages (a debugging aid, they must be installed); the token-wise coordinate copy (`aw_copy`) has no whole-run fall-back switch. One input the native copy does not support (`CopyNotSupported`, e.g. a SAM pocket
  whose annotations are partly constant) runs upstream's token loop for that call only and warns once; it is slower
  (about 140 ms per design) and gives the same coordinates.
* **Where the libraries come from.** `bash src/foldjet/data/structure/_native/build.sh` (inside a CPU job) builds, for each CPU
  level (`x86-64`, `x86-64-v3`), the two libraries, `MANIFEST.json` (sha256, size, flags, compiler, source digest) and runs
  `check_portable.sh` (glibc <= 2.28). The loader picks the best level the CPU supports. A platform wheel carries them
  (`hatch_build.py` refuses a wheel whose MANIFEST does not match the files).
* **Checked.** Against the upstream implementations on corpora of real structures: the RFD4 writer on 199 PDB arrays
  (199 equal, 0 mismatches, 5 reference errors), a second corpus (69 equal, 5 mismatches, 20 reference errors), PXDesign
  and BoltzGen CIF text byte-identical to the originals on the runs checked, and the SAM end-to-end run twice with
  byte-identical CIFs and no real `biotite` / `gemmi` / `atomworks` module loaded (a guard in the smoke test).
* **What still imports the foreign packages.** `tests/structure/test_no_foreign_structure_imports.py` fails on any import of
  `gemmi`, `biotite`, `atomworks`, `biomol` or DataCooker outside an explicit list with the reason for each entry. What remains:
  the CCD / template featurisation of the prediction side still uses BioMol containers (`data/ccd/{mol,fragmented_mol,fragment}.py`,
  `data/inputs/template_mol.py`; no native replacement yet), the AF3-format template export of the input builder
  (`Input.af3()`, biotite `CIFFile`), the CCD database build tool, PXDesign's training-shard builder, and the
  `io.native=0` debugging path. The lmdb blob reader (`data/inputs/blob.py`) and BoltzGen's component list no longer
  need BioMol or gemmi.

### A deterministic CIF header

`_entry.date` and `_entry.time` of every CIF FoldJet writes are the constants `1970-01-01` and `00:00:00`
(`ENTRY_DATE` / `ENTRY_TIME` in `structure/cif_out.py`; the prediction writer takes the same). A wall-clock header made
two runs of the same seed differ in one line of every file, which defeats the seed contract below. Nothing reads these
fields as a creation time.

## One seed module, and what sample `i` is a function of

All seed handling in `foldjet.models.design` goes through `foldjet.runtime.utils.seed` (the module the prediction side uses too; there is
no `foldjet.models.design.seeding`). A scan test (`tests/design/test_seed_single_module.py`) fails on a direct `manual_seed`,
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

`design.boltzgen.single_precision=bf16` opts both tracks out (bf16 pair and single). In the config: `[design.boltzgen] single_precision = "bf16"`; every variable named here maps to a config field in `docs/guides/ENV_FLAGS.md`. The part that moves the denoiser step
(`diffusion`) is off by default (`design.boltzgen.opt_in=diffusion` or `parts=[..., "diffusion"]` turn it on): with a bf16 residual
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
* Seeds come from `foldjet.runtime.utils.seed` only.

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

### One step capture, and the engine's static scopes (2026-12-23)

`foldjet.models.design.shared.graphs.capture_step` is the one owner of a design model's step capture (side-stream warm-up, `capture_graph`). It also
applies the engine's capture scopes, `static_weights()` + `static_inputs()` (`foldjet.models.execution._static_inputs`), around the warm-up and
the capture, so a replay re-runs none of the kernels that make a weight pack (`token_pack_vector`) or a per-item table (`pair_bias_tc_k`):
PXDesign's step gained 1.16-1.19x from them, 1.33-1.37x with its per-call encoder constants (section "Design binders (PXDesign)").

* `static="inputs"` (default): the weights AND the conditioning / pair tensors the step reads keep their contents between replays. Valid for a
  step whose varying inputs are only copied into static buffers that no hoisted table reads. A caller that refills those tensors in place for a
  new item (a graph reused over batches) calls `refresh_static(graph)` (`StepGraph.refresh()`) before the next replay; the engine handle lives
  on the graph (`graph.static_tables`). A tensor the step makes itself is never served from an eager entry (the engine keys the entries on the
  storage of their input), which is why a step's own conditioning is safe.
* `static="weights"`: only the weights are fixed (a step whose input buffers are reloaded between replays). `static=None`: neither (weights that
  change between replays: training, BindCraft's swapped parameter sets; `around=` such as `mutable_weights()`, which the engine forbids with
  `static_weights`, switches the scopes off by itself).
* `model="name"` names the model for the switches: `design.static = false` is off everywhere, a `design.static_models` entry `"<model>=0"` off for one model,
  `=weights` demotes `inputs` to `weights` (`graphs.static_mode`).

Every call site names its choice. Measured (replay-level kernel profile `tools/design_measure/replay_kernels.py`, then a same-process alternating
A/B of the same step captured with and without the scopes, `tools/design_measure/static_ab.py`: 11 alternations, 256 MiB L2 flush before every
block, first two dropped, median of 9, H100 node02; the "on" graph is `weights`, the weakest scope that could matter):

| sampler (real command, real weights) | graph (kernels / replay, time) | pack / pair-bias / table kernels in a replay | off / on | scopes |
|---|---|---|---|---|
| AlphaProtein Novo (`StepGraph`, B 4, kemp manifest) | 560, 3.09 ms | 0 | 1.0007 (3091.2 vs 3093.4 us) | off (`StepGraph` default) |
| Genie 3 (`StepGraph`, 16 x 100 residues) | 1264, 80.3 ms | 0 (fp32 GEMM 33 %, LayerNorm 15 %, copies 13 %, `magma_sgemmEx` 7 %) | 1.0001 | off |
| ESM3-open (`_StepGraph`, 8 rows) | 710, 11.9 ms | 0 | 0.9993 | off (`static=None`) |
| ESM-IF1 (decoding step) | 1226, 18.8 ms | 0 | 1.0006 | off |
| RFD4 native trunk graph (`_TrunkGraph`; `design generate rfd4` default) | 261, 2.17 ms | 0 (`cast_k` / pair-bias fold <= 1.7 % of kernel time, an upper bound on any gain) | not run: bound < 1.05x | off |
| RFD4 upstream route (`-- ...`, network graphs) | 2202, 35 ms | same kernels, 0 builders | not run: bound < 1.05x | off |

None of them re-runs a weight pack or a table in a replay (their engine modules pack at the first eager call, and the pair / state tensors are
rewritten at every replay), so the scopes cost nothing and gain nothing there; they stay a per-model opt-in. Per-call constants: the
RFD4 native loop builds the time conditioning (`c`, the pair AdaLN `gamma` / `beta`) and the pair-feature GEMM every step outside the graph;
all the non-graph kernels of a design are < 3 % of its kernel time (`tools/design_measure/cmd_kernels.py`, third design of a command) and
are launched asynchronously ahead of the replays (host-side launch cost was not separated; the GPU share is the bound). The designs of 16 binders (seed 0) are bit-identical before and after the
capture refactor (three runs each, md5 of all CIFs equal). Caliby's sweep body calls no engine module with weights (Potts tensors only) and is
MPNN-family (5090 / A5000 only): not measured on the H100, scopes not applicable.

### On the engine (`foldjet.models.design.models.af2.connect`)

`connect(model)` runs the port's blocks on `foldjet_engine`'s AlphaFold 2 variants for the duration of a context and
puts upstream's `forward` back in a `finally`. The contract is `foldjet.models.design.shared.connector`'s, the same one the four
binder connectors share -- `on_meta`, `tie`, `Leaves(whole, packed, as_parameter=False)`, `real`, `residue_mask`,
`activation_dtype` -- but the parts table is not `connector.Part`: AF2's seam is 54 *blocks* under three stacks and one
attention inside the structure module, not one trunk module per model, so `connect` replaces each block's own `forward`
through the seams in `pair_ops` / `msa_ops` and keeps `{part: blocks moved}` and the `finally` restore.

```python
from foldjet.models.design.models.af2 import AF2Multimer, connect

model = AF2Multimer.from_released_params(npz).cuda()
taken = {}
with connect(model, report=taken) as moved:     # {'evoformer': 48, 'extra_msa': 4,
    out = model(feats, soft_sequence=soft)      #  'template': 2, 'msa': 104, 'ipa': 1}
```

**Nothing is copied.** Every engine leaf is OpenFold's own `Parameter` object; where OpenFold packs the four front
matrices of a triangle multiplication into two fused `Linear(c_z, 2 c_hidden)` (`linear_ab_p`, `linear_ab_g` -- every
AlphaFold-Multimer v3 block is the *fused* form), the halves are tied as contiguous row views of upstream's weight and
its bias, `as_parameter=False`, so the gradient a design step descends lands on upstream's one fused tensor. A leaf
either side has and the other has not raises by name. That is also why `AF2ParamBank.activate` keeps working inside the
context: it writes into the module's own tensors, which are the ones the engine runs.

OpenFold's `a` half is the engine's `to_left` in **both** directions: `_combine_projections` contracts `sum_k a_ik b_jk`
outgoing and `sum_k a_ki b_kj` incoming, which is the engine's einsum as it stands. (The engine's own `load_af2_fused`
swaps the halves for the incoming direction because it reads AlphaFold's *haiku* layout, whose incoming equation
`kjc,kic->ijc` is the other way round; OpenFold's converter has already undone that.)

**Three stacks, one leaf map.** The Evoformer and extra-MSA blocks hold the five pair operations in a `PairStack`, a
template block holds them directly and loops over the templates; both carry the same five names, so one
`connector.Leaves` (42 whole leaves + 8 packed) covers all 54. The five are swapped **together**, because the engine's
modules carry AlphaFold's residual and its row/column dropout themselves: the block's residual chain then stays in the
kernels' dtype and the cast happens once per block instead of once per operation. The two MSA attentions and the IPA
are swapped one at a time, since AlphaFold's `dropout_wrapper` sits between them and their residual -- the wrapper hands
back `engine(m) - m`, which is exact (Sterbenz) at these magnitudes.

**The backend is the call's, not the card's.** The card decides only whether a kernel is reachable
(`backend_for_this_gpu`: AF2's blocks are H100 sm_90a and nothing else -- `triton` is never selected, and another card
raises rather than falling back). Which operation takes it is `PAIR_KERNEL_WIDTHS` for the pair operations and
`msa_ops.msa_backend_for` for the MSA ones. On an H100, for a BindCraft design run:

| operation | Evoformer (c_z 128) | extra-MSA (128) | template (c_z 64) |
|---|---|---|---|
| `tri_mul_out` / `tri_mul_in` | `cuda` | `cuda` | `cuda` |
| `tri_att_start` / `tri_att_end` | `cuda` | `cuda` | `cuda` |
| `pair_transition` | `cuda` | `cuda` | `cuda` |
| `msa_att_row` / `msa_att_col` | `pytorch` | `pytorch` | -- |
| IPA | `cuda` (fp32 geometry) | | |

The template stack's triangle multiplication was the one hole and it was a stale table, not a missing kernel: the engine's H100 bias
kernels serve `d_pair = d_hidden = 64` as well as 128 (`trimul_h100.AF2_WIDTHS`), so `PAIR_KERNEL_WIDTHS["tri_mul_out"]`
is `(64, 128)`. The MSA attentions flip by themselves, from the depth, the day a run has a real MSA.

#### Checked: the seam is exact, the dtype is what moves

Same oracle, same quantities and the same script as the section above
(`af2wire/scripts/41_compare.py` is `22_compare.py` with `--connect`), on PD-L1 chain A + a 100-residue binder,
L = 215, `model_1_multimer_v3`, no recycling. Four runs: the port alone, then connected three ways.

| run | atom37 RMSD | pLDDT rms | pair rms (ref 14.69) | `d(plddt)/d(soft)` vs JAX `highest` | vs the port alone |
|---|---|---|---|---|---|
| the port, no engine | 0.031 A | 9.4e-05 | 1.1e-02 | **0.99788** | -- |
| connected, `backend="pytorch"` | 0.031 A | -- | -- | **0.99788** | cosine 0.999999999999 |
| connected, IPA only (`cuda`) | 0.031 A | -- | -- | **0.99788** | cosine 0.999999999997 |
| connected, the 3 pair stacks only (`auto`) | 0.870 A | 2.1e-03 | 3.4e-01 | 0.8372 | cosine 0.8398 |
| connected, everything (`auto`) | 0.870 A | 2.1e-03 | 3.4e-01 | 0.8374 | cosine 0.8401 |

Read the second and third rows first: **the wiring costs nothing.** With every one of the 54 pair blocks, 104 MSA
attentions and the IPA moved onto the engine's own reference modules, the gradient is the port's to twelve digits
(rms 2.7e-09 on a gradient whose rms is 1.8e-03), and with the IPA on its H100 kernel -- which computes the geometry in
fp32 -- it is the port's to eleven (rms 5.8e-09). The tie, the residual chain, the dropout mirroring, the mask reading,
the fused-projection halves and the `engine(m) - m` the MSA attentions hand back are all exact.

What moves is **bfloat16**. The engine's AF2 pair kernels are bf16-only by design (`trimul_h100`: "no fp32 TriMul, by
policy"), so a connected block casts its pair to bf16, runs the five operations there and casts back -- and the pair is
a *residual stream*: each block's output is rounded to bf16 at a magnitude of |z|, not of the update, so 48 blocks
accumulate about `sqrt(48) * 2^-9 ~ 1.4%` of |z|. The measured 2.3% (0.34 against 14.69) is that, and it is the dtype,
not the kernels: each kernel is at or below its own `pytorch` bf16 reference against fp64.

#### Speed: the kernels are 3-5x, the step is host-bound

Measured on one H100 (node01), L = 215, `model_1_multimer_v3`, no recycling. The JAX baseline is BindCraft's own --
`bc-probe/scripts/probe8.py`, `colabdesign._single`, one jitted `value_and_grad` program -- re-run in the same session:
**134.0 ms forward, 391.7 ms forward+backward.**

Per module, one Evoformer pair block (c_z 128, 4 heads of 32), forward in ms, OpenFold's own module against the
engine's, both tied to the same released weights:

| | OpenFold eager | OpenFold graph | engine eager | engine **graph** |
|---|---|---|---|---|
| `tri_mul_out` | 0.916 | 0.879 | 1.008 | **0.169** |
| `tri_mul_in` | 0.920 | 0.879 | 0.943 | **0.169** |
| `tri_att_start` | 1.222 | 1.167 | 0.512 | **0.221** |
| `tri_att_end` | 1.223 | 1.167 | 0.503 | **0.222** |
| `pair_transition` | 0.511 | 0.490 | 0.120 | **0.064** |
| **the five** | 4.79 | 4.58 | 3.09 | **0.845** |

AF2/XLA at bf16 runs the same five in 2.123 ms, so the engine under graph replay is **2.5x AF2/XLA and 5.4x OpenFold's
own modules** -- and *eager it is only 1.55x*, because at these sizes the triangle multiplication is six times its own
kernel time in launch overhead (1.008 ms eager against 0.169 ms replayed). Forward+backward, eager: the five cost 14.55
ms upstream and 9.63 ms on the engine (1.51x), against AF2/XLA's 5.46 ms -- the engine's own graphed figure for the same
five is 3.20 ms.

Per step, eager, the whole design step:

| | forward | forward+backward | peak (ckpt 1) |
|---|---|---|---|
| JAX AF2 as BindCraft runs it (jit, bf16) | **134.0 ms** | **391.7 ms** | -- |
| the pure-PyTorch port, no engine | 361.3 ms | 1342.6 ms | 4.38 GiB |
| the port with the kernels wired | **229.0 ms** (1.58x) | 1437.0 ms (0.93x) | 3.41 GiB |

Say it plainly: **the forward improves by 1.58x and is still 1.71x slower than JAX, and forward+backward gets slightly
*worse*.** The kernels are not the problem -- 48 Evoformer blocks' pair work is 40.6 ms of replayed kernel time out of a
229 ms step. The problem is that the step runs **eager**: a thousand-odd launches, plus the engine's own per-call
Python (a backend `unsupported()` check, a dropout-flag mirror, a dtype cast) on 54 blocks, run once in the forward and
*again* in the backward because activation checkpointing recomputes it. Against one jitted `value_and_grad` program
that is not a contest the kernels can win.

#### The graph: what captures and what does not

| | result |
|---|---|
| (a) the whole step's forward, one `torch.cuda.CUDAGraph` | **refused**, identically with and without the kernels |
| (b) the whole step's forward+backward | **refused**, same reason |

Both refuse with `RuntimeError: Cannot copy between CPU and CUDA tensors during CUDA graph capture unless the CPU
tensor is pinned`. It is **the port's**, not the seam's: the no-kernel run refuses at the same point, so some tensor in
the feature / indexing path is still built on the host inside `forward`. That is a bounded fix in
`foldjet.models.design.models.af2` (find the copy, build it once on the device) and it is the single thing standing between this
model and a graphed design step -- the kernel wins above only reach a step that replays.

The arithmetic says how much is on the table. Eager, the 48 Evoformer blocks' five pair operations cost
`48 x 3.09 = 148 ms` of the 229 ms step; replayed they would cost `48 x 0.845 = 41 ms`. Add the extra-MSA stack's four
blocks (12.4 ms eager, 3.4 ms replayed) and a graphed step lands near **120 ms -- at or below JAX's 134 ms**, on the
same kernels, with nothing else changed. That is the whole case for getting this model off the eager path, and it is
why the CPU-side copy above is worth finding.

**The grad path does replay.** `torch.cuda.make_graphed_callables` on one connected Evoformer pair block (forward and
backward together) captures in 0.94 s and gives back, against eager, `rms 0.0, max 0.0` on **both** the output and the
gradient into the pair -- bit for bit. The first attempt said otherwise and was a harness fault: an eager `backward()`
before the capture leaves `AccumulateGrad` holding the default stream from warm-up, and PyTorch refuses by name
("run warmup on the same stream, or delete references to the loss / autograd graph"). Graph the callable first. That
matters beyond this model -- the same claim was used to skip graphs in ef2inv and it does not hold.

What it does *not* buy is time at this grain: eager 3.10 ms, graphed 3.09 ms for one block's forward+backward. The
block's **forward** is launch-bound (3.09 ms eager against 0.845 ms replayed) and its **backward** is not -- there is
real GPU work there and little overhead to remove. So per-block grad graphs are not the lever; the whole step is,
because the 1437 ms step holds only ~150 ms of pair-block work and the rest is hundreds of small eager operations
elsewhere (104 MSA attentions on the reference, the outer-product means, the structure module, and the checkpoint's
second forward). The `(d)` memory question -- how many per-block grad graphs fit in 80 GiB -- was not answered: the
harness registered block 0's parameters on every block, and since per-block graphs are not the lever it was not worth
another run.

#### The host copies, found and removed

The capture refusal above was not one copy but five, and a `TorchDispatchMode` could not
see any of them: `torch.tensor(<python list>, device="cuda")` builds the CPU tensor and
copies it *below* the dispatcher. A `TorchFunctionMode` sees the `torch.tensor` call
itself, and with one the forward's host traffic is:

| where | what ran per forward | now |
|---|---|---|
| `make_atom14_masks`, per `aatype_features` call | 3 list->CUDA builds + a `[21, 37]` mask filled **one scalar at a time** (~160 copies) | `features.restype_atom_tables`, cached per device |
| `model.py` | `torch.tensor(num_recycles, device=cuda)` | `torch.full` |
| `embedders.py`, `template.py`, `feats.py` | two `new_tensor([inf])` bin edges, the `new_tensor(i)` template index | `new_full` |
| `all_atom_multimer.py` | `get_chi_atom_indices` and the chi-angle mask, rebuilt per call | `lru_cache` per device, as `rigid_utils._get_quat` already was |
| `tensor_utils.batched_gather` | `torch.arange(s)` with **no device** -- a CPU index into a CUDA tensor, on every gather | `torch.arange(s, device=data.device)` |

The detector now reports **0**, and none of it changed a number: the port's gradient
after all five is `cosine 1.0000000000000002` against the gradient taken before them,
and `0.99788` against JAX at `highest` -- the same figure as the top of this section.
They are edits 8-10 in `_openfold/NOTICE.md`.

It also bought speed, because ~165 host round-trips a step is not free: the forward with
kernels went **229.0 -> 215 ms** and forward+backward **1437 -> 1206 ms**, which is now
*faster* than the no-kernel port's 1280 ms rather than slower.

**The step still does not capture**, and what is left is not the seam and not the trunk:
every remaining refusal traces into `loss.py`'s `compute_tm`, the ptm/iptm head. Two of
its constructs are fixed (Python `max()` on a CUDA tensor -> `clamp`; `nonzero()[0]`,
whose output shape is data-dependent and can *never* be captured -> `argmax`) and a
third still surfaces there. That head is a handful of scalars and no measurable part of
a step, so the sensible shape of the answer is to capture the trunk and leave the head
outside -- which is what the next round should do rather than chasing it further.

#### The residual switch, and why it is off

`connect(..., residual=...)` (:data:`RESIDUAL_MODES`) chooses where AlphaFold's residual
between the five pair operations is added. `"engine"`, the default, lets each engine
module add its own, so the block runs end to end in bf16. `"fp32"` keeps the chain in
float32 and adds each operation's **update** into it -- which is the shape of the fix,
because it is the residual stream's rounding at `|z|` that costs the gradient.

`_update` is the one function the engine's opt-in lands in. `TransitionAF2` takes
`residual=False` today (all three backends); the two triangle modules will use the same
spelling. Measured end to end, L = 215, against JAX at `highest`:

| | gradient cosine |
|---|---|
| `residual="engine"` (bf16 chain) | 0.8374 |
| `residual="fp32"`, transition on its update-only call | **0.6538** |
| `residual="fp32"`, every operation's update by subtraction | **0.3843** |
| *control*: JAX against JAX | 0.98820 |

Both fp32-stream rows are **worse**, and the third one is instructive. Recovering an
update as `engine(x) - x` is exact in the forward (Sterbenz), but in the backward the
gradient reaching `x` is `J_out^T g - g`: two bfloat16 terms the size of `g` differencing
to the much smaller `J_update^T g`. That cancellation injects about `2^-8` of `|g|` per
operation, and 5 x 48 of them destroy the descent direction. So a module that cannot
return its update **must keep the engine's residual** -- which is what `_run` now does,
and why the second row (0.654, transition only) is the honest reading of the switch
today rather than the third.

That the transition alone does not help either is the measurement the switch was built
to make: with the chain re-rounded to bf16 by the very next operation, one exact update
out of five buys nothing. The mode is worth re-measuring when the two triangle modules
land -- and not before. **It stays off by default.**

*Re-measured on the real command (all three update-only modules now take `residual=False`; `residual="fp32"` runs
`StreamAddCast` x54 for the fp32 add + the next cast).* `foldjet design hallucinate bindcraft2`, hPDL1 + binder 141
(L = 256), five parameter sets, the same ten design seeds (`--num-designs 10 --seed 0`) in both arms, final loss and
pLDDT of each design (BindCraft2 has no further success metric in this port: the summary carries `loss` and `plddt`):

| | mean loss (sd) | mean pLDDT (sd) | design seconds |
|---|---|---|---|
| `residual="engine"` (default) | 4.11 (0.96) | 0.817 (0.07) | 34.7 |
| `residual="fp32"` | 4.03 (1.80) | 0.752 (0.19) | 39.1 (+12.6 %) |

The difference of the means (loss -0.08, pLDDT -0.065) is at most one standard error (Welch t 0.1 and 1.0), and
the fp32 arm's spread is twice as large: ten seeds cannot tell the two apart, and the fp32 stream costs 12.6 % of the
step. So the default stays `"engine"`; flipping it is a decision for the user, not for a measurement this size.

#### Frozen model weights: no `dW`, in the model and in every engine op

A design run descends the sequence only. `AF2Multimer.__init__` therefore ends with `self.requires_grad_(False)`: no
parameter of the folded model is a leaf that needs a gradient, and `test_a_design_model_takes_no_weight_gradient` pins
it (every `p.grad` stays `None`, the sequence gradient is still there). That is not cosmetic. An engine module decides
whether to compute a weight gradient from `ctx.needs_input_grad`, and a weight that requires grad makes every connected
op pay for it -- the weight-gradient GEMMs and reductions of the triangle attention, the MSA pair bias (`dgamma` / `dW`), the
transitions and the outer product mean (`dW_out`). With the weights frozen those passes are never launched, and the engine's
H100 triangle-attention and transition backwards additionally skip their parameter-gradient work when no parameter requires grad
(`TriangleAttentionAF2` / `TransitionAF2` `backend_versions` 12 / 3), so a pair gradient is all that is left to compute.

Measured on the captured step (BindCraft2, hPDL1 + binder, five parameter sets, H100, process-alternating, median of the
warm replays): L = 256 263.6 ms with the weights frozen against 308.4 ms with `requires_grad_(True)` (1.17x); L = 384
500.5 ms against 585-600 ms (1.17-1.20x). The sequence gradient is unchanged (the weight-gradient passes are separate
launches, the pair/MSA gradient chain does not read them). Only a *training* run of the AF2 model (none exists here) would
need the weights unfrozen; `AF2_WGRAD=1` in `tools/design_measure/af2_profile.py` restores the old behaviour for an A/B.

#### Shallow-MSA attention cores: measured, and not kept

With one or two MSA rows the attention *core* of the two MSA attentions is a small part of the step, which bounds what a
fused kernel can give (H100, CUDA-graph replay of the captured step, both graphs captured in one process and replayed
alternately, the first two reps dropped, spread in brackets; `tools/design_measure/af2_profile.py` with `AF2_INPROC=col`; the row micro-benchmark is in the history of `w-r4af2`, commit 45527b59):

| candidate | L = 256 | L = 384 / 512 | verdict |
|---|---|---|---|
| row attention: fused flash-style SIMT core with the bias gradient summed once (engine branch `e-r4af2-rowattempt`) | OFF/ON 0.992 (264.8 vs 267.0 ms) | 0.971 at L = 512 (838 vs 863 ms) | slower: per call fwd+bwd 142 vs 95 us (L 256), 540 vs 213 us (L 512) -- the module's own fp32 einsum/softmax statements already run on tensor cores, and the whole core is 2.7 % (L 256) / 1.9 % (L 512) of the step, so even a free core would give at most 1.027x / 1.019x |
| column attention: fused warp-per-(column, head) core (engine branch `e-kaf3-column`, commit 389ed2d8f) | 1.033 (256.2 vs 264.6 ms) | 1.019 at L = 384 (492.1 vs 501.2 ms) | below the 1.05x bar; its trajectories differ from the base's, so the 20-seed distribution test was not needed |

The remaining elementwise glue of the AF2 step is spread over hundreds of sites: the attributed audit at L = 256 puts the
largest single site (`tensor_utils.add` in the OPM block) at 1.3 %, the pair-stream casts in the connector at about 2.8 %
together, and the elementwise-class kernels inside `_attend` (the q/k/v fp32 casts, the scale, the gate) at 3.7 % of the
step, which as a whole could give at most 1.038x.

#### The step captures, and the kernels reach it

With the host copies gone and `compute_tm`'s two syncs replaced, **a whole AF2 design
step captures in one `torch.cuda.CUDAGraph`** -- forward and forward+backward, with and
without the engine's kernels. The section above predicted a graphed forward near 120 ms
from the per-block arithmetic; measured it is better:

| one design step, L = 215 | eager | **graph replay** | capture cost |
|---|---|---|---|
| JAX as BindCraft runs it (jit, bf16) | -- | 134.0 ms fwd / 391.7 ms fwd+bwd | -- |
| the port, no engine, forward | 354.8 ms | 312.1 ms | 2.8 s |
| the port, no engine, forward+backward | 1277.8 ms | 1148.2 ms | 4.3 s |
| **the port with the kernels, forward** | 211.6 ms | **90.7 ms** | 5.7 s |

**90.7 ms against JAX's 134.0 ms: 1.48x, on one captured graph.** Note what the
no-kernel rows say -- replay alone buys the pure port only 12 % (354.8 -> 312.1), because
without the kernels the GPU work *is* the cost. It is the two together that win: the
kernels take the work out and the graph takes the launches out, and neither does it
alone. Peak memory under capture is 1.35 GiB for the forward and 3.97 GiB for
forward+backward with `blocks_per_ckpt=1`, so the checkpointing and the graph coexist
without a memory argument.

The forward+backward row with the kernels is not here: that run died in the engine's
TriMul training kernel with `nvcc failed on trimul_h100/output/save_k3.cu`, from another
agent's uncommitted edits in the live engine tree, not from anything in this package.

#### Both halves of the step replay, on the committed engine

Everything above was taken against the live engine working tree, which at the time held
two other agents' uncommitted kernel edits (and one of them, a half-finished TriMul
update-only mode, is what killed the first forward+backward run with
`nvcc: static assertion failed ... BF16 fused training epilogue only`). These are the
numbers from a clean detached worktree at engine `b5686cb13`, which is the committed
state and carries `TransitionAF2(residual=False)` and `TriangleAttentionAF2(residual=False)`
and none of those edits.

| one design step, L = 215 | eager | **graph replay** | capture | vs JAX |
|---|---|---|---|---|
| JAX as BindCraft runs it (jit, bf16) | -- | 134.0 / 391.7 ms | -- | -- |
| forward, no engine | 357.0 ms | 311.8 ms | 2.8 s | 2.33x slower |
| **forward, with the kernels** | 212.0 ms | **89.7 ms** | 5.5 s | **1.49x faster** |
| forward+backward, no engine | 1295.6 ms | 1154.0 ms | 1.4 s | 2.95x slower |
| **forward+backward, with the kernels** | 1169.1 ms | **396.3 ms** | 1.6 s | **parity (1.01x)** |

The graphed backward is the same computation: its gradient norm is 0.15566 with the
kernels and 0.12034 without, the numbers the eager runs give. Peak memory under capture
is 2.84 GiB with the kernels (3.85 without), with `blocks_per_ckpt=1` -- so the graph and
the activation checkpointing coexist, and there was never a memory argument against
capturing.

**The forward+backward refusal was mine, and worth knowing.** It was
`autograd node 'SliceBackward0' has a stale reference to the default stream (stream 0)`,
and the node is the connector's: `connector.tie` hangs the engine's `to_left` / `to_right`
on contiguous row *views* of OpenFold's fused projection, and those slices are made once,
at connect time, on whatever stream is current. So **enter `connect` inside the side
stream the capture will use** and capture on that stream
(`torch.cuda.graph(g, stream=side)`); then there is no foreign stream for
`cudaStreamWaitEvent` to pull in. Any connector in this package that ties `packed` leaves
and wants a graph over its backward needs the same, which is a second thing the
ef2inv and BoltzDesign1 connectors should know.

Read the two tables together and the shape of the answer is clear: **the kernels take the
GPU work out and the graph takes the launches out, and neither wins alone.** Replay alone
buys the pure port 13 % of its forward; the kernels alone buy 1.7x; together they are
1.49x faster than JAX on the forward and level with it on forward+backward.

#### The update-only modules, and the carrier the design path lives at

`TransitionAF2` and `TriangleAttentionAF2` both take `residual=False` now (engine
`8dd5eca50`, `b5686cb13`), and `_takes_residual_flag` reads the keyword off the class's
`_forward_pytorch` signature rather than a hard-coded list, so a module that grows it is
picked up with no change here. On the clean tree, with the fp32 stream, gradient cosine
against JAX at `highest`:

| | vs JAX `highest` | vs JAX default | 1 - cosine |
|---|---|---|---|
| all `pytorch` (the seam alone) | **0.99788** | 0.98633 | 0.0021 |
| `residual="engine"`, bf16 stream throughout | 0.8374 | 0.8004 | 0.163 |
| `residual="fp32"`, transition + triangle attention on the update path | **0.9120** | 0.8709 | **0.088** |
| *control*: JAX against JAX, two matmul precisions | 0.98820 | -- | 0.0118 |

Two of the five pair operations on the update path cut the error nearly in half. The
remaining gap is the triangle multiplication, which has no update-only mode committed
yet, and whose two calls a block carry the largest updates of the five.

**The carrier.** The engine's own sweeps quote the update-only gain against the
carrier `rms(pair) / rms(update)` -- 1.00 / 1.02 / 1.51 / 5.86 for triangle attention at
carriers 1 / 8 / 40 / 200. Measured per call on the real design path (54 blocks, one
forward, L = 215):

| operation | c_z | n | carrier min / median / max |
|---|---|---|---|
| `TransitionAF2` | 128 | 52 | 0.36 / **11.4** / 17.2 |
| `TriangleAttentionAF2` start / end | 128 | 52 each | 15.2 / **22.5** / 48.2 and 18.8 / **28.8** / 60.2 |
| `TriangleMultiplicationAF2` out / in | 128 | 52 each | 12.3 / **~19** / 33.7 and 8.2 / **17.7** / 33.7 |
| the same five | 64 (template) | 2 each | 0.06 / 0.4-7.3 / 11.2 |

So the design path sits at a carrier of roughly **10-30**, p90 about 45 -- the part of
the table where the per-block gain is only 1.0-1.5x. Yet end to end the two modules
recovered 46 % of the error. **The per-block ratio does not predict the accumulated
effect**, because what compounds over 54 blocks is not one block's rounding but its
injection into a stream that 250-odd further operations read; the end-to-end cosine is
the number to trust, and it is the one to re-measure when the TriMul mode lands.

One row of the carrier table reads 1.19e21 and is not a bug:
`MSARowAttentionWithPairBias` and `MSAColumnGlobalAttention` at c_z 64 are the
**extra-MSA** stack, whose design-run input is a single masked-out row -- that *MSA*
update is zero to the precision the ratio is read at, so the ratio is a division by
nothing. Those two are off the pair path and run on `pytorch` regardless.

**What this does NOT say** (an earlier draft of this section did, and it was wrong):
the extra-MSA stack's four blocks are not idle, and they must not be skipped. Even with
`extra_msa_mask` summing to zero, the stack's *pair* output differs from its input by
max 245 against a max |z| of 39.6, because the outer product mean's projections carry
biases and its division is by `n + eps`: at `n = 0` every pair position gets the same
non-zero constant, which the 4 blocks then propagate through the full pair stack. The
masked row makes the MSA path dead, not the block.

#### The trade: all three update-only modules, accuracy against speed

All three are committed now -- `TransitionAF2` (engine `8dd5eca50`),
`TriangleAttentionAF2` (`b5686cb13`), `TriangleMultiplicationAF2` (`c34da5cbc`) -- and
`_takes_residual_flag` reads the keyword off each class's `_forward_pytorch` signature,
so no code here changed as they landed. The run log records the form each operation ran
in (`cuda/update` vs `cuda/residual`, 48 + 4 + 2 blocks), because a silent failure to ask
would look exactly like an accuracy ceiling. Measured against a clean detached engine
worktree at `c34da5cbc`, one design step, L = 215, graph replay, JAX = 134.0 / 391.7 ms:

| configuration | cosine vs JAX `highest` | forward | forward+backward |
|---|---|---|---|
| no engine (the port alone) | **0.99788** | 311.1 ms | 1153.5 ms |
| `residual="engine"`, bf16 stream | 0.8374 | **86.6 ms** | **396.7 ms** |
| `residual="fp32"`, transition only | 0.9120 | -- | -- |
| `residual="fp32"`, all three modules | **0.9216** | 96.9 ms | 423.4 ms |
| *control*: JAX against JAX | 0.98820 | -- | -- |

**The fp32 stream costs 12 % of the forward and 7 % of forward+backward** -- 86.6 -> 96.9
and 396.7 -> 423.4 ms -- for `1 - cosine` from 0.163 to 0.078. That is the design trade,
and at those prices the fp32 stream is worth taking: still 1.38x faster than JAX on the
forward and 1.08x its cost on forward+backward. The 10 ms is the standalone
`pair_f32 += update.float()`, an extra read and write of a `[215, 215, 128]` fp32 tensor
54 times a forward; fusing it into the next operation's input cast would recover most of
it and has not been tried.

**But 0.9216 is not 0.998, and the residual stream is no longer the explanation.** The
third module moved `1 - cosine` only from 0.088 to 0.078, although the TriMul's own
per-block gain from the update path is 12.8-14.6x at this path's carriers -- by far the
largest of the three. So most of what is left is **not** the residual rounding: it is
either the kernels' own bf16 inputs, or something outside the pair stream (the MSA
attentions, the IPA, the structure module). `connect(..., reference=(...))` holds one
pair-operation family on the reference while the rest stay on their kernels, which
bisects that without guessing; the port alone is 0.998, so whatever the gap is, holding
the responsible family back must show it.

One reference is still missing and it is the one that says whether 0.922 is a defect at
all: **JAX's own bf16 gradient**, which is what BindCraft runs. The 0.98820 control is
JAX fp32 against JAX fp32 at two matmul precisions, not JAX's bf16 noise. Four attempts:
templates off, `use_remat=False` and `bfloat16_output=True` each only moved ColabDesign's
`hk.scan` carry-dtype clash from the template stack to the extra-MSA stack
(`carry[0].x[0][0] bfloat16[215,215,64] vs float32`); replacing `_LayerStack.__call__`
with a Python loop -- af2port's own rewrite -- **cleared the dtype problem** and then ran
out of memory (58.8 GB, because the unrolled 48 blocks keep every activation). Remat
inside the loop and a larger XLA memory fraction are the obvious next step and are not
yet run.

#### Bisecting the remaining 0.078

`connect(..., reference=("tri_mul_out",))` holds one pair-operation family on the
`pytorch` reference while every other operation keeps its kernel, which answers "what
does this family cost" without guessing. With the fp32 stream and all three update-only
modes, against JAX at `highest`:

| held on the reference | cosine | vs all-kernels (0.9216) |
|---|---|---|
| nothing (all three modules, all five ops on kernels) | **0.9216** | -- |
| `tri_mul_out` | 0.8988 | **worse** |
| `tri_mul_in` | 0.8851 | **worse** |
| `pair_transition` | 0.8879 | **worse** |
| MSA attentions and IPA left upstream (`parts` = the three pair stacks) | 0.9217 | unchanged |

Two things fall out, and neither is what a naive reading would expect.

**No single pair family carries the error.** Holding any one of them back makes the
gradient *worse*, not better -- the kernel on its update path is closer to fp32 than the
`pytorch` reference re-rounded into a bf16 block is, so removing it loses ground. There
is no "bad kernel" to find here; the residue is spread across the whole bf16 pair
computation, which is what the kernels take as input and cannot improve on.

**The MSA attentions and the IPA cost exactly nothing**: moving them back upstream
changes the cosine by 1e-4 (0.9217 against 0.9216), which is the same answer the IPA-only
control gave at the top of this section (0.99788, the port's own figure). So the whole
remaining gap lives in the pair stacks' bf16 arithmetic, and the next thing that could
move it is not a wiring change but a kernel that takes a wider input.

The two triangle-attention cells of that table are missing, and the reason is an engine
gap this bisection found. Holding `tri_att_start` or `tri_att_end` on `pytorch` inside a
block whose other operations are on kernels means a **bf16 pair meeting fp32 master
parameters**, and
`_TriangleAttentionBase._forward_pytorch` is the only one of that class's backends that
does **not** wrap its statements in `master_autocast` -- `_forward_cueq`,
`_forward_triton`, `_forward_anthropic` and the fp32-softmax variants all do. So the call
raises `expected mat1 and mat2 to have the same dtype, but got: c10::BFloat16 != float`.
`TriangleMultiplicationAF2._forward_pytorch` does wrap, which is why the template stack
already runs its 64-wide triangle multiplications on the reference inside a bf16 block
without trouble, and why holding the TriMul families back above worked. It is a one-line
engine fix (`with master_autocast(pair, self):` around `_residual`) and it is not this
package's to make.

#### The fused stream add and the outer product mean: 1134 -> 348 ms, cosine 0.934

Two things moved after the bisection, both of them measured end to end through
`connect` itself rather than through a harness monkeypatch (engine `c80f96586` = the
`StreamAddCast` commit `0872fe4a6` cherry-picked onto `df3230d44`, plus its registry rows;
L = 215, `model_1_multimer_v3`, 0 recycles, `blocks_per_ckpt=1`, graph replay, 7 warm
repeats, JAX = 134.0 / 391.7 ms):

**The fp32 stream's add is one kernel now.** Between two operations a block that keeps
its chain in fp32 and computes in bf16 was doing three or four passes over
`[B, L, L, c_z]`: the update's cast up, the pair transition's row mask, the add, and the
cast back down. The engine's `StreamAddCast` is all of them in one, with the sum in fp32
and `cast` the single rounding of it -- bit-identical to the chain it replaces, which the
cosine confirms exactly (0.9216 before, 0.9216 after, to all 16 digits).

**The outer product mean moved too**, all 52 of them, tied to upstream's own parameters
like everything else. Its backend is `pytorch` and `opm_backend_for` says why: AlphaFold 2
carries a bias on both projections, which the engine's H100 route refuses at `d_msa` 256,
so what is bought here is not a kernel but the layout -- fp32 masters under a bf16
activation, which takes the two 256x32 projections and the 1024x128 out-projection to
bf16 GEMMs while their gradients come back fp32 onto the tensors a design loop descends.

| configuration | cosine vs JAX `highest` | forward (min-max) | forward+backward (min-max) | peak |
|---|---|---|---|---|
| no engine (the port alone) | **0.99788** | 305.2 ms (305.18-305.31) | 1134.1 ms (1132.2-1135.2) | 3.82 GiB |
| `residual="engine"`, bf16 stream | **-0.121** | **75.1 ms** (75.02-75.13) | **317.4 ms** (317.3-317.5) | 2.79 GiB |
| `residual="fp32"`, fused add + engine OPM | **0.93420** | 80.0 ms (79.90-80.01) | 348.3 ms (348.2-348.5) | 2.83 GiB |

So the step is **3.26x the port** and **1.13x JAX** on forward+backward, 3.82x the port
and 1.68x JAX on the forward, in 0.74x the port's memory.

**`residual="engine"` is now unusable, and that is a change.** It read 0.8374 before the
outer product moved; with a bf16 OPM feeding a bf16 pair stream it reads **-0.121** -- the
gradient points the other way. The reason is the same one the whole residual switch is
about: the outer product's update is small against the pair it is added into, and a bf16
stream rounds the sum at the stream's magnitude. `residual="fp32"` is the configuration to
run, and the all-bf16 one is kept only because it is the control that measures what the
stream costs.

#### The areas, and one that is slower than upstream

A per-module inclusive device profile of one eager forward (the whole step, profiler
hooks on each class), port against the connected run:

| area | calls | port | connected | ratio |
|---|---|---|---|---|
| `PairStack` (the five pair ops) | 104 | 532.4 ms | 162.8 ms | **3.27x** |
| `OuterProductMean` | 104 | 64.5 ms | 56.3 ms | **1.15x** |
| `InvariantPointAttentionMultimer` | 16 | 22.3 ms | 15.6 ms | **1.43x** |
| `TemplateEmbedderMultimer` | 2 | 16.9 ms | 15.3 ms | **1.11x** |
| `MSARowAttentionWithPairBias` | 104 | 22.6 ms | 48.4 ms | **0.47x** |
| `MSAColumnAttention` | 96 | 10.4 ms | 34.0 ms | **0.31x** |
| `MSAColumnGlobalAttention` | 8 | 0.8 ms | 3.1 ms | **0.25x** |

Read the last three plainly: **the MSA attentions are slower on the engine than
upstream's own**, and they always were. At a design run's two rows `msa_backend_for`
answers `pytorch`, so no kernel is reached; what is left is the engine's reference doing
the same arithmetic with a wrapper and an `out - m` around it. The numbers above are an
eager forward, where a host-bound step smears device time across module windows, so they
overstate the effect -- but the sign is not in doubt and the gain is zero by construction.
Nothing in the pair stacks or the structure module depends on them moving.

**So `connect` no longer moves them.** `_move_msa` asks `_msa_op_backend` first and leaves
an attention no kernel serves where it is, reporting it as `upstream`; an explicit
`backend="pytorch"` connect still moves everything, because that is the verification mode.
The accuracy is unaffected -- the bisection above already measured the MSA attentions and
the IPA left upstream at 0.9217 against 0.9216 with them moved.

The forward-only profile also *understates* the outer product, whose gain is mostly in
the backward: 1.15x here against the 422 -> 348 ms the whole step moved when it landed.

On the bucket: an AF2 design trajectory runs one length for all of its steps and the step
is graph-captured once, so there is nothing for a 64-bucket to protect here -- the pair
kernels take L = 215 as it is and the engine pads rows to its own TriMul granule inside.

#### The reference the 0.934 is read against: JAX at bf16 manages 0.515

Every cosine above is against JAX at `jax_default_matmul_precision="highest"`, which is
true fp32 and is **not what BindCraft runs** -- BindCraft sets
`global_config.bfloat16=True`. So the question the whole residual story turns on is what
a bf16 *JAX* run itself scores against that fp32 reference, and nobody had the number,
because a hand-built `hk.transform` at bf16 dies in a `hk.scan` whose carry goes in
bfloat16 and comes back float32. Four attempts argued with the scan and lost; the fifth
removed it, replacing `_LayerStack.__call__` by a Python loop over the same parameter
slices (the rewrite `af2port/scripts/21_oracle.py` already checks against ColabDesign's
jitted call: 3.3e-04 on pLDDT, 0.020 A on the coordinates), with remat inside the loop and
the template embedder -- whose `hk.scan` is its own -- off on both sides. The 48 unrolled
blocks need about 20 minutes of XLA compile each, so the two arms ran as two jobs.

Both arms, same seed, same inputs, templates off, L = 215, 0 recycles:

| | loss | gradient norm |
|---|---|---|
| JAX `bfloat16` (what BindCraft runs) | 0.280759 | 0.33759 |
| JAX `highest` (true fp32) | 0.281184 | 0.28975 |

| comparison | cosine | rms | max |
|---|---|---|---|
| **JAX bf16 vs JAX fp32** | **0.5153** | 4.75e-03 | 3.09e-02 |
| the engine's `residual="fp32"` vs JAX fp32 (templates on) | **0.9342** | -- | -- |
| the port alone vs JAX fp32 | 0.99788 | -- | -- |
| *control*: JAX fp32 vs JAX fp32 at two matmul precisions | 0.98820 | -- | -- |

**A bf16 JAX run agrees with fp32 JAX to cosine 0.515.** The loss is the same to three
decimals and the gradient norm is 17 % too large: bf16 does not break the forward, it
turns the descent direction. So the connected design step at 0.934 is not merely "inside
the reference's own spread" -- it is **much closer to the fp32 gradient than the run
BindCraft itself performs**, and the remaining `1 - 0.934` is not a defect to chase. The
one thing that *would* be a defect is `residual="engine"`, which at -0.121 is worse than
anything here.

**The rewrite is not what produced 0.515.** The loop that replaces `hk.scan` had to be
checked against the scan it replaces, at fp32, where both run: `highest` (loop) against
`highest_scan` (ColabDesign's own scan) gives cosine **0.9999867**, rms 2.34e-05, max
2.75e-04, with the loss identical to all 17 digits (0.28118428587913513 both). So the
baseline the bf16 arm is read against is ColabDesign's own, and the 0.515 is a property
of bfloat16.

#### The matched run, and an anomaly it found

The two JAX arms have templates **off**, because the template embedder's `hk.scan` is its
own and is the one a bf16 JAX run cannot get past. So the engine was run in the same
configuration -- built with the template embedder (the weight importer and
`_enable_activation_checkpointing` both walk it) and the config flag flipped after the
weights load, which makes `AlphaFold.forward` skip the stack at call time. Against the
same two JAX gradients, and against the port's own fp32 gradient in the same harness
(norm 0.27896, cosine 0.99749 vs JAX fp32):

| run, templates off | gradient norm | vs JAX fp32 | vs JAX bf16 |
|---|---|---|---|
| the port alone (fp32) | 0.2790 | **0.99749** | 0.5138 |
| `residual="engine"` (bf16 stream) | 0.3162 | **0.9554** | 0.6654 |
| `residual="fp32"` (the fused add) | **2.7889** | 0.2789 | -0.3978 |
| *reference*: JAX bf16 | 0.3376 | 0.5153 | -- |

**This inverts the templates-on result and must not be swept up.** With templates on,
`fp32` reads 0.9342 and `engine` reads -0.121; with templates off, `engine` reads 0.9554
and `fp32` reads 0.279 -- and the fp32-stream gradient's **norm is ten times** the port's
own, while its loss is right (0.28190 against 0.28118). It compounds across the pair
stacks rather than sitting in one of them (one part moved at a time, `residual="fp32"`,
templates off):

| parts moved | gradient norm | cosine vs JAX fp32 |
|---|---|---|
| `ipa` | 0.2790 | 0.99749 |
| `outer_product_mean` (52) | 0.2422 | 0.9293 |
| `evoformer` (48 blocks) | 0.4796 | 0.5784 |
| `extra_msa` (4 blocks) | 0.5147 | 0.6221 |
| `evoformer` + `extra_msa` | 1.4895 | -0.0680 |
| all of them | 2.7889 | 0.2789 |

So each pair stack inflates by about 1.8x on its own, the two together by 5.3x, all of
them by 10x, and `outer_product_mean` and `ipa` are clean on their own.

**What this does and does not settle.** It settles that cosine-to-fp32 in the 0.9s is not
a defect by the standard of the run BindCraft performs: that run is at 0.515. It does not
settle which residual mode is right -- the only configuration in which both the engine and
a bf16 JAX arm can be measured is the one where the two modes trade places.

#### Where the 10x actually is: not the fused add, and not the fp32 stream

Three things were suspected -- `StreamAddCast`'s backward, the transition's row mask, and
the update-only (`residual=False`) path. All three are **cleared by direct measurement**,
and the measurements are internal consistency checks (a gradient against the same gradient
computed another way), not another cosine against JAX.

**The op, alone, at the real shape.** `StreamAddCast` on `cuda` against its own `pytorch`
reference, under autograd, `[1, 215, 215, 128]`, with a loss that reaches *both* outputs
(which is what a block does -- `new` goes on down the chain, `cast` is the next operation's
input, so the backward has to sum two incoming gradients):

| mask / cast | `g_chain` ratio | `g_update` ratio | forward max diff |
|---|---|---|---|
| no mask, cast | 1.0 | 1.0 | 0.0 |
| no mask, no cast | 1.0 | 1.0 | 0.0 |
| mask, cast | 1.0 | 1.0 | 0.0 |
| mask, no cast | 1.0 | 1.0 | 0.0 |

**One real pair block**, `d(loss)/d(pair)` four ways on the same weights and input: the
fused chain with the `cuda` stream, with the `pytorch` stream, the unfused `chain + step`
loop that commit `7a2c34a` ran, and `residual="engine"`:

| comparison | ratio | cosine |
|---|---|---|
| cuda stream vs reference stream | **1.0** | **1.0** |
| fused vs unfused chain | **1.0** | **1.0** |
| fp32 stream vs engine residual | 1.0012 | 0.9915 |

**And in the model, forcing every block's stream op onto the reference changes the
gradient by nothing** -- 2.78893 either way, to all six digits, templates off. So the
fused add is not involved at all.

What the same harness does show, reading **norms** instead of cosines (which are
scale-blind, and are the reason this was never seen: every figure after `StreamAddCast`
landed was a cosine):

| | templates ON (port 0.12034) | templates OFF (port 0.27896) |
|---|---|---|
| `residual="engine"` | 0.84979 = **7.06x** | 0.31624 = 1.13x |
| `residual="fp32"` | 0.15523 = **1.29x** | 2.78893 = **10.0x** |
| `fp32`, stream forced to the reference | 0.15523 = 1.29x | 2.78893 = 10.0x |
| `fp32`, without `outer_product_mean` | 0.12147 = **1.009x** | 1.48706 = 5.33x |
| `fp32`, the three pair stacks only | 0.12133 = 1.008x | 1.48951 = 5.34x |

Three things fall out.

**It is not a property of the fp32 stream.** `residual="engine"` inflates **7.06x with
templates on** -- a figure nobody had, because that mode was only ever read as a cosine
(-0.121, which is what a 7x misdirected gradient looks like). Both modes inflate; which
one inflates more is what changes between the two configurations.

**The norm and the cosine are the same phenomenon, not two.** Across all four cells the
two track each other exactly -- 1.009x goes with the port's own 0.998, 1.29x with 0.934,
7.06x with -0.121, 10.0x with 0.279. An error vector added to the true gradient both adds
norm and turns the direction; there is no separate "scale bug" to find.

**The multiplier is the outer product mean, and only in company.** Dropping it takes the
fp32 stream from 1.290x to **1.009x** with templates on and from 9.998x to 5.331x without,
while the IPA and the MSA attentions contribute nothing (`fp32_no_opm` and
`fp32_pair_only` agree to three digits). Yet the outer product **alone** measures 0.242 --
*below* the port's 0.279. So it is not itself wrong: its bf16 output perturbs `z`, and the
48 + 4 bf16 pair blocks downstream amplify that perturbation. A 5.3x over 52 blocks is
1.032 a block; that is error amplification through an iterated Jacobian, which is what a
deep residual stack does to any perturbation whose direction the Jacobian favours, and not
a discrete defect in one operation.

**So there is nothing in the wiring to fix**, and the regression this section leaves
behind is the one that would catch it if there ever were: `_run`'s fused chain and the
unfused chain must agree on `d(loss)/d(pair)`, not only on the output
(`test_the_fp32_streams_add_is_the_unfused_chain`). The engine-side equivalent -- the
`cuda` kernel against its reference in the backward, all four mask / cast combinations --
belongs in the engine's own GPU tests and is noted on the patch rather than made here.

The real trade the table exposes is the outer product's: it buys about 74 ms of the step
and it improves the *direction* (0.9216 to 0.9342), while it is also the whole of the
norm inflation in the configuration that matters (1.009x to 1.290x). It stays in `PARTS`
and on by default, because after ColabDesign's `_norm_seq_grad` the direction is what a
step is made of -- but anyone reading a gradient magnitude off this path should know the
number is 1.29x, not 1.00x.

#### 100 steps of the real loop: the single point was not representative

Every cosine above is read at **one** sequence -- the oracle's, a uniform soft sequence,
which is where a trajectory starts and not where it spends its time. So the same objective
(`-mean(pLDDT)`) was descended for 100 steps on both sides under **literally the same
update rule**: ColabDesign's own `_norm_seq_grad` followed by its step, written once in
the harness and handed both arms, same seed, same start, templates off on both (the
configuration a bf16 JAX arm can run in at all).

| | step 0 | step 50 | step 99 | s/step |
|---|---|---|---|---|
| JAX bf16 (what BindCraft runs) | -0.28076 | -0.63865 | **-0.73703** | 0.56 |
| the port + engine, `residual="fp32"` | -0.28190 | -0.81775 | **-0.66895** | 1.38 (eager) |

Both descend, at comparable rates, and both oscillate (JAX: -0.528 at step 30, -0.483 at
40; ours: -0.818 at 50, -0.745 at 80). The two trajectories separate as any chaotic
descent does -- final sequences agree on 66.0 % of positions by argmax, an L2 gap of 28.99
against JAX's own total move of 19.30 -- so a closed loop cannot by itself say whose
gradient is right.

The **replay** arm can: the port's gradient evaluated at JAX's *own* 100 iterates, so
nothing has drifted.

| replay vs JAX bf16's gradient | value |
|---|---|
| cosine, median over 100 steps | **0.971** |
| cosine, first step (the oracle's own sequence) | **-0.398** |
| cosine, minimum | -0.793 |
| `|loss - loss_jax|`, maximum over 100 steps | 1.03e-02 |

**The first step is the oracle point, and it is the worst one in the trajectory.** Once
the sequence is anywhere a real run spends its time, our gradient and the bf16 JAX
gradient agree at a median cosine of 0.971, with a minority of steps where one of them
flips. That is the number a design loop lives on, and the single-point figures -- 0.9342
with templates, 0.2789 without -- are measured at a degenerate input that no step after
the first visits.

It also puts the 10x norm in its place: the optimiser normalises a global scale away every
step (`_norm_seq_grad`), the direction is what survives, and the direction along a real
trajectory agrees at 0.971. The section above shows the norm and the direction are one
phenomenon -- bf16 error amplified through 52 pair blocks -- not a separate defect.

## Sequence design (ESM-IF1)

`foldjet design sample esmif1 STRUCTURE --checkpoint esm_if1_gvp4_t16_142M_UR50.pt --chain A [--num N --temperature T --seed S --precision bf16|fp32]`
samples sequences for the backbone (N, CA, C) of one chain; `foldjet design score esmif1 ... --sequence ...` scores given sequences
(`ll_fullseq`, `ll_withcoord` of the original's `score_sequence`). ESM-IF1 is sequence design on a fixed backbone, so it lives under the
same two verbs as ProteinMPNN / LigandMPNN, with the model as the first word; `foldjet design esmif1 ...` is the older spelling and
still works (it scores when `--sequence` is given). The other chains of the file are encoded as context, the target chain first and
10 NaN rows between chains, as `esm.inverse_folding.multichain_util` does. Python: `foldjet.models.design.models.esmif1` (`load_model`, `read_chains`,
`backbone_of`, `Sampler.sample`, `score`).

**The model** is `foldjet_engine.modules.esm_if1` (GVP-GNN encoder with the graph in dense `[B, L, 30]` layout, 16+16 layer Transformer,
the released parameter names, so the released state dict loads after the same renaming `esm.pretrained` does). Only the `pytorch` backend
exists: GEMMs are cuBLAS (bf16 under autocast, the GVP stack kept fp32), attention is `scaled_dot_product_attention`; there is no custom
kernel, no `requirements_*.csv` row and no registry entry for it. This is not the MPNN family (no Triton-only / 5090+A5000 rule: it is a
142M Transformer, ProteinMPNN's 1.7M message-passing net is another thing), so the first card is the H100; other cards are not measured.

**Weights** are Meta's (`facebookresearch/esm`, MIT licence; <https://dl.fbaipublicfiles.com/fair-esm/models/esm_if1_gvp4_t16_142M_UR50.pt>),
not redistributed: the user downloads the file and gives its path. The notice (licence, source, citation: Hsu et al., ICML 2022) comes
from the shared registry `foldjet.models.design.shared.terms` and is printed on the first load; MIT weights need no `--accept-terms`. The file is read with `weights_only=True` (its argparse namespace is the only non-tensor allowed).

**Sampling** is the original's autoregressive decode, batched: the encoder runs once per backbone, the `R` samples of a backbone are the
queries of one cross-attention (no copy of the encoder keys), the decoding step runs on a preallocated key/value cache and is one CUDA graph
(`foldjet.models.execution.capture_graph`) replayed per position; the draw is `argmax(logits / T + gumbel)` on the card, the Gumbel noise
from one CUDA generator per sample (`foldjet.runtime.utils.seed.sample_generator`), so sample `i` is a function of `(seed, i)` and not of the batch.
The original's RNG stream is not reproduced. A complex decodes the target chain only (the original also runs the decoder over the other
chains' padding tokens and discards it). Encoder rows are rounded up to the design bucket (64) with NaN rows, masked out of every key.
Differences of the structure reader (the project's native one, not biotite): a residue without a CA atom is not a residue.

Not supported: tied positions / symmetry, ligand context (the model has none), training, batches of backbones through the CLI (the
Python `Sampler.sample` takes a list).

### Checked (H100, released weights, reference scripts outside the repository, upstream imported unmodified; logs `$HOME/esmif1-logs/`)

Only the upstream reference process uses biotite 1.0.1 and torch_geometric 2.8.1 (upstream `esm.inverse_folding` imports both; the renamed `filter_backbone` is aliased in the reference script); no foldjet code imports them. The coordinate comparison against biotite was a one-time check in that private reference environment. Chain A of 4UV3
(248 residues) alone, and with chain B as context (`4uv3_AB.pdb`, 496 residues).

| teacher-forced log-probabilities `[L, 35]` vs upstream fp64 on CPU | alone: rms / max | with chain B: rms / max |
|---|---|---|
| upstream fp32 (CPU) | 3.6e-5 / 3.4e-4 | 5.4e-5 / 4.4e-4 |
| this port, fp64 (equivalence of the port) | 2.4e-6 / 1.2e-5 | 2.8e-6 / 1.1e-5 |
| this port, fp32 (H100, TF32 off) | 3.1e-5 / 2.5e-4 | 5.0e-5 / 4.3e-4 |
| this port, bf16 (GVP stack fp32, all other Linears bf16) | 4.2e-2 / 0.26 | 3.8e-2 / 0.21 |

The coordinates read by the project's reader equal biotite's (max |diff| 0, same NaN pattern, same native sequence). With the same logits the
same sequence: argmax decode instead of the draw, fp32, graph and eager: 248 / 248 positions identical (alone and with chain B). bf16
agrees at 86 % (alone, first difference at position 5) / 96 % (with B): an argmax cascade, not a per-step error.

Sampled sequences, 4UV3 A, upstream 64 draws, port 512 draws (mean, sd; recovery = fraction of the native residues; NLL = mean `-log p`
of the sequence, both sets scored by this port's `score`):

| T | recovery upstream | recovery port | NLL upstream | NLL port |
|---|---|---|---|---|
| 0.1 | 0.392 (sd 0.010) | 0.391 (sd 0.012) | 0.810 (0.010) | 0.813 (0.011) |
| 1.0 | 0.319 (sd 0.024) | 0.320 (sd 0.022) | 1.594 (0.080) | 1.592 (0.075) |

The log-probability the sampler reports for its own draw equals the rescored one (max difference 5e-7). No non-amino-acid token was drawn.

## A generator and MPNN in one process (`--mpnn`, `foldjet.models.design.shared.fused`)

`foldjet design generate apnovo ... --mpnn` (LigandMPNN by default; `--mpnn-model proteinmpnn`, `--mpnn-checkpoint CK`, the settings below) runs ProteinMPNN / LigandMPNN on every design **in the generator's process, on its
card**, from the coordinates the generator holds, and writes what `foldjet design sample` writes (`OUT/sequences/<name>.fa`, `summary.tsv`). The
two-command route (generate, then `design sample --list OUT/*.pdb`) stays as it is and gives the same files.

**What is shared (one implementation for every generator).** `foldjet.models.design.shared.fused`: `structure_from_backbone` / `structure_from_atom37` /
`structure_from_design` build the stage's input (`Structure`, the object `mpnn.batch.sample_many` already consumes); `SequenceStage` loads the
checkpoint once, prints the MPNN backend line (`ligandmpnn: backends: ...`) and runs the *unchanged* batched sampler over the designs it is given --
pulled from the generator's Python generator (`stage.run(designs())`: the generator's next batch is computed while the card still decodes the
previous group) or pushed (`start` / `offer` / `finish`, a bounded queue, for a generator loop we do not own); `BoundedWriter` writes the generator's
files and the stage's FASTA / tables on threads, waiting when `pending` jobs are queued (memory stays flat). The files of the stage are
`mpnn.run.SampleSink`'s -- the very code `design sample --out-dir` uses -- so the bytes are the same for the same name and structure.

**What is generator-specific.** Only how a generator's own arrays become `structure_from_*` arguments. Wired: **apnovo** (atom37 on the host after its
postprocessing; chains, residue numbers, fixed ligand atoms as LigandMPNN context; the manifest's motif residues are kept, as upstream's
`run_ligandmpnn.py` does, `--no-mpnn-fix-motif` redesigns them) and the generic **native loop** (`run_native_generation(..., stage=)`, any
`DesignBackend` that returns `coords_atom37` + `atom37_mask`; RFD4's native path returns a C-alpha trace only and is refused). **Not wired:** PXDesign,
BoltzGen and RFD4-Proteina through their upstream programs (they write their own files inside upstream code that is not in this environment;
`--mpnn` says so and `design sample` on their files is the route); BindCraft/BindCraft2/BoltzDesign1 (hallucination loops, a different shape);
ESM-IF1 is itself the sequence model (use `design sample esmif1`). Defaults follow each generator's own pipeline (`fused.UPSTREAM_DEFAULTS`: apnovo
LigandMPNN, T 0.1, 1 sequence, omit X; PXDesign T 1e-4, omit C; BoltzGen T 0.1; RFD4 has no upstream MPNN stage: ProteinMPNN defaults are ours).
Options: one table of settings, below.

### The MPNN settings (one table for `design sample` and `--mpnn`)

`foldjet.models.design.models.mpnn.settings.SETTINGS` is the one table of what can be told to the MPNN stage. `design sample` declares each row as `--num`, `--temperature`,
...; `design generate MODEL --mpnn` declares the *same rows* with the prefix (`--mpnn-num`, `--mpnn-temperature`, ...), so a name means one thing in both
commands (the tests compare the two commands' parameter lists against the table). A value is layered
**built-in default < the generator's upstream pipeline (`--mpnn` only) < settings file < command line**; the result is validated as a whole (every error is
listed in one message, an unknown key is refused), the effective settings are printed once on stderr (`mpnn settings: {...}`, with the checkpoint resolved and
where every value came from), written to `OUT/sequences/mpnn_settings.json` (next to `summary.tsv`, whose bytes are unchanged) and returned in the stage report.

| setting (settings-file key) | `design sample` | `--mpnn` | default | meaning |
|---|---|---|---|---|
| `model` | `--model` | `--mpnn-model` | generator's upstream (apnovo `ligandmpnn`, PXDesign / RFD4 `proteinmpnn`); `design sample`: what the checkpoint is | `proteinmpnn` or `ligandmpnn` |
| `variant` | `--variant` | `--mpnn-variant` | generator's upstream (apnovo `v_32_030_25`, PXDesign / RFD4 `v_48_020`); else `v_48_020` / `v_32_010_25` | released variant; resolved to `<checkpoints>/<model>/<file>` (`ligandmpnn_v_32_010_25.pt`, `v_48_020.pt`, `solublempnn_v_48_020.pt`) through `foldjet.models.checkpoints.resolve`: `paths.checkpoint_dir` or `$FOLDJET_HOME/checkpoints`, then the `registry.yaml` path; a miss lists every place searched |
| `checkpoint` | `--checkpoint` | `--mpnn-checkpoint` | none (then `model` / `variant`) | an explicit released `.pt`; its contents say which model it is, an explicit `model` must agree |
| `num` | `--num` | `--mpnn-num` (`--mpnn-samples`) | 1 | sequences per design |
| `temperature` | `--temperature` | `--mpnn-temperature` | 0.1 (PXDesign 0.0001) | > 0 |
| `chains` | `--chain` (repeat) | `--mpnn-chain` | all (PXDesign: the binder chain, set by the generator) | chains to design; the others keep their sequence |
| `fix` | `--fix CHAIN:1,5-9` | `--mpnn-fix` | none | residues kept |
| `redesign` | `--redesign CHAIN:1,5-9` | `--mpnn-redesign` | none | design *only* these residues (LigandMPNN `redesigned_residues`) |
| `fix_interface` | `--fix-interface A` | `--mpnn-fix-interface A` | 0 (off) | keep the designed residues whose C-beta is within A angstrom of another chain's C-beta or a ligand atom (BindCraft / PXDesignBench `fix_interface`) |
| `omit` | `--omit` | `--mpnn-omit` | `X` (PXDesign `XC`) | amino acids no sample may use |
| `bias` | `--bias A=-0.5` (repeat) | `--mpnn-bias` | none | logit bias; a mapping in a file |
| `ligand` | `--ligand/--no-ligand` | `--mpnn-ligand/--no-mpnn-ligand` | on | LigandMPNN ligand atom context |
| `seed` | `--seed` | `--mpnn-seed` | 0 / **the generator's `--seed`** | see the seed rule |
| `batch` | `--batch` | `--mpnn-batch` | 0 (all) | sequences decoded at once |
| `items` | `--batch-size` | `--mpnn-batch-size` | 0 (about 256 sequences) | backbones of one 64-residue bucket run together |
| `argmax` | `--argmax/--sample` | `--mpnn-argmax/--mpnn-sample` | sample | most probable amino acid instead of a draw |
| `graph` | `--graph/--no-graph` | `--mpnn-graph/--no-mpnn-graph` | on | CUDA graph for the decoding step |
| `backend` | `--backend` | `--mpnn-backend` | `triton` / `auto` | `auto|triton|cuda|pytorch`. `--mpnn` auto: Triton on the H100 and the family's cards (`fused.stage_backend`); `design sample` auto: the family's policy (`mpnn_backend`) |
| `precision` | `--precision` | `--mpnn-precision` | `bf16` | `bf16|fp32` |
| `device` | `--device` | `--mpnn-device` | `cuda` | |
| `out` | `--out-dir` | `--mpnn-out-dir` (`--mpnn-out`) | none / `OUT/sequences` | where `<name>.fa` and `summary.tsv` go |
| `tables` | `--tables-dir` | `--mpnn-tables-dir` | none | also write each design's per-position `.npz` |
| `summary` | `--summary` | `--mpnn-summary` | `OUT/summary.tsv` | |
| `fix_motif` | - | `--mpnn-fix-motif/--no-mpnn-fix-motif` | on | apnovo: keep the manifest's motif residues |
| `writer_threads` | - | `--mpnn-writer-threads` | generator's (apnovo 2, others 1) | writer pool size |
| `queue` | - | `--mpnn-queue` | generator's (apnovo 32 writer jobs / 64 designs) | bound of the writer and stage queues |

File formats: the stage writes FASTA, `summary.tsv` and (with `tables`) `.npz`, exactly what `design sample` writes; the structure files are the generator's own
(apnovo PDB, PXDesign / RFD4 CIF) and are not the MPNN stage's to choose. Not available (and why): tied positions / symmetry (`design sample` refuses
`tied` in a manifest too: the sampler decodes residues independently), LigandMPNN's atom-context cutoff and side-chain context (the context size is the
checkpoint's `atom_context_num`; the side-chain context needs side-chain atoms the batched featuriser does not carry). A generator-supplied per-design value
(PXDesign's binder chain) wins over `chains`; `fix`, `fix_interface` and `redesign` add to the generator's own.

**Seed rule.** The MPNN seed is `--mpnn-seed` / `seed:` if given, else the generator's own `--seed` (`design sample`: `--seed`, default 0). Either way each design
draws from `backbone_seed(seed, name)` through `foldjet.runtime.utils.seed` (the sampler's, unchanged), so its sequences are a function of (seed, design name) only,
the same on both routes.

A settings file (`--mpnn-config FILE` / `design sample --config FILE`; `.yaml`, `.toml` or `.json`; keys as in the first column, `-` or `_`):

```yaml
# mpnn.yaml
model: proteinmpnn
variant: v_48_020        # or: checkpoint: /path/to/v_48_020.pt
num: 8
temperature: 0.1
omit: XC
bias: {A: -0.5, W: 0.3}
chains: [B]
fix_interface: 8.0       # keep binder residues within 8 A of the target
ligand: true
backend: auto
graph: true
writer_threads: 2        # --mpnn only
queue: 32                # --mpnn only
```

```bash
foldjet design generate pxdesign --mpnn --mpnn-config mpnn.yaml --mpnn-num 2 -- infer -i target.yaml -o out ...   # the command line wins: 2 sequences
foldjet design sample --list out.txt --out-dir seqs --config mpnn.yaml                                            # the same file, the file route
```

Python: `SequenceStage.from_settings({...} | "mpnn.yaml" | StageSettings, generator="apnovo", out_dir=..., seed=...)`; invalid settings raise
`SettingsError` whose `.errors` lists every problem.

**The card never waits for the host between two batches (apnovo).** The generator's loop is three threads and one CUDA graph. The main thread only
replays the captured step and enqueues the batch's results' copy (`fused.Download`: pinned, non-blocking, an event); `fused.Ahead` builds the next
batch on a thread of its own while this one replays (features, pinned uploads, the model's motif binding, the noise draw); a finishing thread
(`BoundedWriter(1, ...)`, in order) waits for the event, does the postprocessing, queues the files and `offer`s the designs to the stage, which runs on
its own thread (push form), so a group's featurisation in the stage never delays the sampler. The captured graph is reused for every batch of the same
shape (`Run(..., reuse=previous)`): the new batch's inputs and its bound motif side are copied into the graph's memory in place, so there is no capture
(0.05-0.12 s of idle card per batch) between batches. The model's process-wide switches (TF32 flags, the engine LayerNorm switch) are not thread-safe,
so everything that runs the model outside the replays (the motif binding, the warm-up and capture, the final denoise) holds `runner.MODEL`; the bound
motif side lives in a slot of the model that the next batch's binding overwrites, so each `Run` puts its own back before it runs the model. Same
bytes as before (PDB, JSON, FASTA, `summary.tsv`); steady-window util of the whole fused command 93.2 % -> 99.7 %.

**Contract of the hand-off: bit-identical to the file route.** The file holds each coordinate at 3 decimals, so the stage gets the coordinate
*as the file would give it back*: `fused.as_written` (round half to even on the exact binary value, as `printf("%.3f")`, then float32 -- negative zero
kept). Every field of the `Structure` equals `read_structure(file)` of the file written by FoldJet's PDB / mmCIF writer (`tests/design/test_fused.py`:
`array_equal` per field, insertion codes, two chains, a ligand, a residue without O masked and one without CA dropped; `as_written` against
`printf` for 300 000 float32). Handing over the unrounded float32 (`decimals=None`) is available but not the default: the sequences would not be a
function of the file on disk. The tensors are ~12 L floats per design, so the stage does not keep them on the card; a device-side featuriser would
move kilobytes -- the encoder's inputs are those four tensors, everything else of the featuriser (decoding orders, noise, ligand atoms) is the
seeded host work the file route does too.

**Measured** (`tools/design_measure/fused_bench.py`; apnovo-generated backbones, 48 designs x 16 names = 768 backbones, 8 sequences each, same-process
alternation, 5 warm reps, first dropped; `foldjet.models.design.shared.mpnn_backend` policy: Triton on the A5000 and 5090). Wall = checkpoint + (read) + sample + FASTA.

| card, model | in-process, from files | in-process, fused | the real second command (fresh interpreter) |
|---|---|---|---|
| A5000, LigandMPNN, 48 backbones | 0.76 s | 0.68 s | 3.55 s |
| 5090, LigandMPNN, 48 backbones | 0.26 s | 0.24 s | 1.55 s |
| A5000, LigandMPNN, 768 | 4.30 s (steady 96 %, whole 70 %) | 3.22 s (steady 100 %, whole 68 %) | 3.59 s |
| A5000, ProteinMPNN, 768 | 4.05 s | 4.06 s (min 2.83) | 3.39 s |
| 5090, LigandMPNN, 768 | 1.53 s (whole 92 %) | 1.41 s (whole 96 %) | 14.0 s median, 1.60 s min (140 s outlier: loaded host) |
| 5090, ProteinMPNN, 768 | 1.45 s | 1.27 s (whole 100 %) | 2.21 s median, 1.56 s min |

The second command's 3.4-3.6 s on the A5000 (14 s median on the 5090 box, one 140 s outlier: contended host) is imports, the CUDA context, the Triton
launch tables and the file route; the fused stage pays none of it. The CIF/PDB read is a further ~25 % of the LigandMPNN stage on the A5000 (4.30 -> 3.22 s
for 768 backbones, same bytes out); on ProteinMPNN it is inside the noise (4.05 vs 4.06 s). Writer overlap (the generator's own all-atom PDB writes, 768
files, 2 threads): A5000/LigandMPNN 6.38 s serial vs 5.20 s overlapped (the pool, not the card, is the limit: Python writer threads share the GIL);
the 5090's stage is so short that the writes (0.1 s) are invisible.

**H100 end to end** (apnovo, real weights, 48 designs, 500 steps, batch 8, MPNN LigandMPNN `ligandmpnn_v_32_010_25.pt` x 8 sequences; MPNN runs the
engine's pytorch backend there -- the Triton policy covers sm_86 / sm_120 only -- and without CUDA graphs: see below). Three reps, medians of reps 2-3:

| route | wall | steady util | whole util |
|---|---|---|---|
| generate, then `design sample` (two commands) | 24.9 + 3.55 = 28.5 s | generator window 97 % (the second command has none) | 71 % (time-weighted) |
| `generate --mpnn` (one command) | 25.95 s | 95 % | 78.5 % |
| `generate` alone (reference) | 24.9 s | 97 % | 79 % |

Same PDBs and same FASTA bytes in all three reps (`cmp`). **Found, not fixed (not this task's):** on the H100, `design sample` with the pytorch
backend, `--num 8` and CUDA graphs (the default) dies with an illegal memory access after ~40 of 48 backbones (also in the standalone command;
`--no-graph`, `--num 2` and `--precision fp32` run); the end-to-end rows use `--no-graph` for both routes.

The one-command route costs the generator ~1.0 s of wall for 48 designs x 8 sequences (the stage overlaps the generator's next batch) against 3.55 s for the
second command, -2.5 s of 28.5 s (-9 %); the generator's own steady util is unchanged (95-97 %), whole util is 78.5 % against 71 % for the pair.

**Second round: PXDesign and RFD4-Proteina wired, BoltzGen refused with a reason, device-resident hand-off.**
`GenerationSpec.handoff` (a context manager entered by `generation.generate(..., stage=)` after the program's package is importable) is the one
hook point per program; `generate pxdesign|rfd4 ... --mpnn --mpnn-checkpoint CK` builds the stage and the driver offers each design to it.
* **PXDesign** (`pxdesign/handoff.py`): wraps `DataDumper._save_structure`; the sampled `pred_coordinates` and the dumper's atom array become the stage's
  input through `fused.structure_from_columns` (the file route's own `structure_from_atoms` on the table the CIF would hold). The designed chain is the
  generated binder (last chain), T 1e-4, omit `XC`, 1 sequence. PXDesign's CIF holds every float32 as its shortest round-trip decimal (e.g. `0.030294571`),
  *not* 6 decimals: `decimals=None`. Real-data check (PDL1 quick start, 4 samples, H100): every field of the 4 hand-off structures `array_equal` to
  `read_structure(cif)`. Sequences equal the two-command route's; the scores differ in the 3rd decimal because the stage runs Triton on the H100 and
  `design sample` its default backend.
* **RFD4-Proteina** (`rfd4/handoff.py`): wraps `metrics_utils._stage_generated_structure` and takes, through a keyed spy on `to_cif_file`, the very array the CIF is
  written from; atomworks writes `np.round(coord, 3)` in float32, which the hook repeats (the exact-value rounding of `as_written` differs on a few
  ties -- found by the first real-data run, 2 of 4 designs). Real-data check (binder.yaml, 4 designs): 4/4 `array_equal`. No upstream MPNN stage exists:
  ProteinMPNN defaults are ours. The native path (`rfd4_native.py:427-450`) returns only a C-alpha trace and cannot feed MPNN.
* **BoltzGen: not wired.** Its pipeline already runs SolubleMPNN inverse folding in-process on the engine's MPNN (`boltzgen/core.py:2971`, features by
  `boltzgen/handoff.py`), and the design step's coordinates exist only in forked writer processes (`core.py:2494` `_subset_writer`, `core.py:2644`
  `background_writers`, `core.py:2702` `write_on_batch_end`): a FoldJet stage would duplicate a step no later BoltzGen step reads and would touch the
  frozen inference path. `--mpnn` prints this.
* **Device-resident hand-off** (`resident=True`): `Structure.device_backbone` holds the rounded coordinates on the card (`fused.as_written_device`: float64
  `torch.round`, half to even, equal to `as_written` byte for byte on 50 000 values + every half-way case of 3 decimals + signed zeros, CPU and CUDA),
  `Structure.backbone` is `None`, `bucketed` pads on the card and `mpnn.batch._encode_group` stacks the card tensors; `structure.host_backbone` copies back
  on demand (LigandMPNN's ligand-atom selection needs it). Output bytes identical in all runs. Gain, apnovo backbones, 8 sequences, medians of 5 warm
  reps, `fused` (host coordinates) -> `card`: H100 ProteinMPNN 48: 0.648 -> 0.721 s, 768: 4.02 -> 4.07 s; LigandMPNN 48: 0.714 -> 0.726, 768: 4.145 -> 4.185;
  A5000 ProteinMPNN 48: 0.509 -> 0.491, 768: 3.23 -> 2.84 (min 2.86 -> 2.80); LigandMPNN 48: 0.606 -> 0.604, 768: 3.304 -> 3.307; 5090 ProteinMPNN 48:
  0.202 -> 0.199, 768: 1.273 -> 1.277; LigandMPNN 48: 0.242 -> 0.239, 768: 1.432 -> 1.444. I.e. no measurable gain outside noise (the A5000 ProteinMPNN
  768 row is a noisy-median effect: min to min is 0.06 s): the upload is ~12 L floats per design. It is kept as an opt-in because it removes the host copy
  where a generator's tensors never need the host.
**Not done / to do.** (1) (done above for PXDesign and RFD4; BoltzGen refused) each needed a hook at the point where the program has
the sampled coordinates (`structure_from_atom37` / `structure_from_backbone` take them as they are; the stage's push form needs one `offer` call);
RFD4's own pipeline has no MPNN stage upstream, so for it `--mpnn` would be our addition. (2) The hand-off copies ~12 L floats to the host; keeping
them on the card needs `Structure.backbone` to be a tensor through `bucketed` and the stacking in `mpnn.batch._encode_group` -- microseconds of
gain, not done. (3) An H100 run with CUDA graphs once the pytorch-backend illegal memory access above is understood (no MPNN tuning was done on the H100,
no `h100_sm90.json` table was touched).

**Third round (2026-12-22): the upstream RFD4 and native paths on a card, the engine hand-over, the noise memory.** (H100; the MPNN stage ran Triton, no
`h100_sm90.json` entry, no MPNN pretune.)
* **RFD4 upstream path** (`generate rfd4 --mpnn --mpnn-model proteinmpnn --mpnn-variant v_48_020 ...`, real weights, 4 designs, PD-L1 example): the hand-off
  structures equal `read_structure(cif)` in every field (4 / 4). The FASTA of the fused run differs from `design sample` on the CIFs it wrote **because of the
  process, not the input**: RFD4's pipeline sets `torch.set_float32_matmul_precision("medium")` (TF32 matmuls) while the stage thread decodes, and the
  stage inherits that global switch; a fresh `design sample` runs at `highest`. The same `design sample` with TF32 matmuls on gives the fused FASTA byte for byte
  (`fused vs sample: DIFF`, `fused vs sample with TF32: same`; the file route is deterministic run to run, `same` twice). Scores differ in the 3rd decimal and a
  few residues at T 0.2 otherwise; with a generator that leaves the switch alone (apnovo, PXDesign) the two routes are identical. The stage cannot pin the switch
  (it is process-wide and RFD4 needs its own value at the same time).
* **Native loop** (`generation/native.py`) with the settings table (`model`, `variant`, `redesign`, `fix_interface`, `ligand: false`, `bias`, `backend: triton`):
  no native backend returns atom37 yet, so `tools/design_measure/native_stage_check.py` runs the real loop, writer and stage with a replay backend: fused == `design sample --config` on the CIFs, 8 / 8.
  `write_design_cif` now writes N, CA, C, O of a design that carries atom37 (the C-alpha trace otherwise), so the file holds what the stage was handed (before: CA only, the file route could not match).
* **apnovo default variant** `ligandmpnn_v_32_030_25.pt` (found at `cssb:~/mpnn_cards/lig_shared/ligand_params`, copied to the private checkpoint directory): `--mpnn` alone resolves it,
  and equals `design sample --model ligandmpnn --variant v_32_030_25` (48 / 48).
* **Engine hand-over**: the graph reuse no longer touches `model._static`: the engine's `APNovoDenoiser.bind_static` returns the motif side, `use_static` makes it the slot
  of the forward, `rebind_static(bound, source, x)` overwrites it in place and re-signs it. 48 designs, bytes (PDB, JSON, FASTA, summary) identical to the previous commit; steady util (window.py) 99.64 / 99.91 / 99.61 %, whole 70 / 76 / 77 %.
* **Noise memory** (`-- --noise auto|ahead|single`): `auto` stages the next batch's noise beside the replays while `runner.RESERVE` (3 GiB) stays free, else draws into the run's own buffers
  once the previous batch is enqueued. Same bytes in all modes (48 designs; 16 designs of L 264-280). Peak allocated is **not** set by the noise (5.74 GiB both ways at B 8, L 320; 4.2 GiB at the default
  manifest); reserved memory falls 8.53 -> 7.21 GiB. A ballast leaving 6.5 GiB switched the run to `single` for 3 of 6 batches. The apnovo step kernels do not build on an A5000 (sm86, `nvcc` on that node refuses torch's headers), so no A5000 / 5090 peak was measured.
* **PXDesign at N 128, 200 steps, bf16** (chunk 4): generation window steady 99.99 % (fused) / 99.92 % (plain), whole 66 / 73 %, wall 29.3 / 26.8 s warm; the stage costs 2.5 s after the dumper. Nothing to change in PXDesign's loop.

**Fourth round (2026-12-22): every generator that has an MPNN stage upstream, on one hand-off.** (H100, MPNN stage Triton.)
* **Hallucination runner** (`generate bindcraft|bindcraft2 --mpnn`): `hallucination/handoff.py` offers each accepted trajectory (no `failures`) to the shared `SequenceStage`
  as a `Structure` built from the same `atom_table` that writes the PDB (3 decimals), designed chain `B`, target `A`; `design.sequence` is a phase of `run_designs`. The stage thread starts at the first offer so its capture never overlaps the loop's.
  Upstream rows in `fused.UPSTREAM_DEFAULTS`: BindCraft v1 = SolubleMPNN `v_48_020`, T 0.1, 20 samples, omit `XC`, binder interface fixed at 4 Å heavy-atom; BindCraft2 = Haiku `negative` weights (`.npz`, read by `mpnn/haiku.py`), T 0.1, 10 samples, omit `X`, 4 Å.
* **Atom interface rule** (`--mpnn-interface atoms`): any heavy atom within the cutoff of another chain's heavy atom or ligand (BindCraft `hotspot_residues`); the default stays `cbeta`.
* **Cα-only ProteinMPNN** (engine `CABackboneFeatures`, `ProteinMPNNConfig.ca_only`, detected from `W_v.weight`): Genie 3 (`ca_v_48_020`, T 0.1, 8 samples, omit `X`) and the native RFD4 path with a `ca_*` checkpoint are connected. A Cα trace (no N/C/O) is a `Structure` with `is_trace`; a full-backbone model refuses it with a message naming the Cα checkpoint.
* **Not connected, with the reason**: BoltzDesign1 (FoldJet optimises on the distogram only, no coordinates exist; upstream folds each design with Boltz first, which is a separate stage, not an MPNN hand-off); ef2inv (no MPNN upstream, the sequence is the argmax of the soft logits); ESM3 (no MPNN upstream); ESM-IF1 and Caliby are sequence designers themselves;
  BoltzGen (its in-process SolubleMPNN uses its own Gumbel seeding, symmetry ties, per-position constraints and design mask, and its coordinates exist only in forked writer processes; swapping in the shared stage would change sequences and touch the frozen inference path).
* **Plug-in rows for ports**: `mosaic` (SolubleMPNN, T 0.1, 1 sample, omit `XC`) and `colabdesign` (`v_48_020`, T 0.1, 8 samples, omit `X`) exist in `UPSTREAM_DEFAULTS`; a port calls `fused.structure_from_*` and `run_designs(..., sequence=handoff.sequence_handoff(stage, out))`.
