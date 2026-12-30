# One seed contract for `foldjet design`

Status: proposal plus measurements (2026-12-14). Code: `src/foldjet/runtime/utils/seed.py` (the one seed module, prediction and design; tested in
`tests/design/test_seeding.py`) and `src/foldjet/models/design/cli/__init__.py` (the `foldjet design` group of the console). Nothing in an
existing design file has been changed; section 8 lists the patches, one per owner file, that apply it.

The folding side already has the shape this document asks for: one `DenseSpec`, models as data, `foldjet fold <model>`,
seeds unified across models and no mimicry of a release's random-number stream. Design has the same models-as-data
structure (`GenerationSpec`, `HallucinationSpec`) but its command line is named after mechanisms and its seeds are
whatever each release does. This document fixes both.

## 1. What `--seed` promises

For every `foldjet design` command that draws a random number:

> The same `--seed`, the same settings, the same inputs, the same GPU model and driver stack and the same FoldJet
> version (engine kernels included) give the same output.

There are three grades, and every model/command is in exactly one of them (section 7 gives the measured grade):

| grade | meaning | what it needs |
|---|---|---|
| **B** (bitwise) | output files are byte-identical, and the tensors behind them are bit-identical | every random draw comes from the seeded streams; every kernel on the path is deterministic |
| **T** (tolerance) | identical random draws; outputs agree to a stated tolerance, not bitwise | a kernel reduces with `atomicAdd` or picks an algorithm at run time; the tolerance is measured and written next to the model |
| **N** (none) | not reproducible | a defect; it is named with its cause in section 7 and has a patch or an owner |

`--seed` has a default (0), so a command run twice with nothing else changed is reproducible without the user asking.
"Time-based seed when none is given" is not offered: an unseeded run would be a run nobody can repeat.

### What it does not promise

* **Matching a release's trajectory.** FoldJet does not reproduce upstream's random-number sequence (the standing rule
  from the folding side). PXDesign seed 101 here is not PXDesign seed 101 upstream, even before bf16 kernels enter.
  Where a model was validated against upstream with the same seed (BindCraft's initial sequence and model-sampling
  order against the recorded JAX trajectory), that stays a *test mode* of the Python API (`Hallucination(seed=...)`), not
  something the command line promises.
* **Matching across GPU architectures** (H100 vs 5090 vs A5000) or across CUDA, driver, torch or Triton versions: kernels
  select different tiles and different instruction sequences.
* **Matching across precisions** (bf16 vs fp32) or across backends (`cuda`, `triton`, `pytorch`).
* **Matching across batch composition** at the level of bits. What *is* promised is that sample `i`'s random inputs do
  not depend on how many samples the run asked for (section 3); whether the batched kernel then returns the same bits for
  a batch of 1 and a batch of 16 is a property of that kernel, stated per model.

## 2. The streams

A design run reads from several independent random-number families. The contract names each one and says who sets it.

| family | who reads it | set by |
|---|---|---|
| Python `random` | releases' own data code, shuffles | `seed_all` |
| NumPy global (legacy) generator | BindCraft's initial sequence and model sampling, RFD4 / PXDesign data code | `seed_all` (and only if NumPy is imported) |
| torch CPU generator | noise drawn on host, `torch.randn` | `seed_all` |
| torch CUDA generator, per device | `torch.multinomial`, dropout, `rand` on device | `seed_all` (`manual_seed_all`) |
| Philox state of a captured CUDA graph | every random op inside a graph | the same CUDA generator, **read again at each replay** |
| DataLoader workers | augmentation, cropping | `derive(seed, "worker", rank, id)` through `worker_init_fn` / `generator=` |
| the release's own seeding (`seed_all` of Lightning, Hydra `seed=`, PXDesign `--seeds`) | upstream code after the model is built | translated from `--seed` by the command (section 5) |

`seed_all(seed)` sets the first four from one integer. The fifth is not a separate state: a captured graph reads the
CUDA generator's seed and offset when it is replayed, and advances the offset by what it drew. Two consequences, both
tested (`test_a_captured_graphs_random_stream_advances_per_replay_and_reseeding_restarts_it`):

1. every replay draws different numbers, so **the k-th replay of a run is a function of the seed and of k**: a graph that
   is replayed a different number of times by a different batch size gives different draws to the samples after it;
2. calling `seed_all` after the capture restarts the stream, so seeding **between replays** makes a replay a
   function of the sample alone. That costs microseconds and is how a graphed sampler becomes batch-independent.

## 3. Per-sample seeds

A run has one seed; every sample, trajectory or sequence has its own, derived from it:

```
run seed s
├── derive(s, "process")             the process-wide families, set once before the command runs
├── derive(s, "sample", i)           sample i of a diffusion or sequence run
│   ├── derive(s, "sample", i, "noise")   its initial noise and per-step noise
│   ├── derive(s, "sample", i, "order")   its decoding order (MPNN)
│   └── derive(s, "sample", i, "draw")    its amino-acid draws (MPNN)
├── derive(s, "trajectory", i)       hallucination trajectory i (initial sequence, model sampling)
└── derive(s, "worker", rank, id)    a data worker
```

`derive` is a SHA-256 of the typed key path, so it is the same in every process and on every machine (it is not Python's
salted `hash`). `sample_noise(seed, indices, shape)` draws row `i` from its own generator, so the noise of sample 0 is the
same bits whether the run asked for 1 sample or 16. Where a model draws one `[N, ...]` block from one generator, that is
a defect against this section (section 7 names them).

**PXDesign** meets this section in `foldjet.models.design.models.pxdesign.unblocked_sampler`. Sample `i` of a run owns the generator
`sample_generator(seed, i, "cuda", "noise")` (`seed` is the one upstream passes to `seed_everything`, a value of
`--seeds`); one draw per sample per block of `NOISE_BLOCK = 16` steps hands out, for each step, a quaternion (the
rotation of the augmentation: a normalised Gaussian quaternion is uniform on SO(3), so SciPy's host draw is gone), a
translation and the step's noise, all on the card with no host read. A sample's coordinates are then a function of
`(seed, i)`: not of N, and not of how the run is cut into chunks. Bit-equal *outputs* also need the denoiser to round a
row the same way in every call, which cuBLAS and the engine's tiles do not do for a different number of rows
(measured: the first difference is the `[4, 384]` versus `[1, 384]` fp32 Linear of the conditioning, 2e-6, and bf16
amplifies it to 0.03 A). So every denoiser call has the same constant width (`PAD_WIDTH = 10`, whatever N and
`--sample_diffusion_chunk_size` are): a short last call, or N below the width, runs stand-in samples (indices
below 0) whose rows are dropped. `--sample_diffusion_chunk_size` no longer sets the call size under the
default; sample `i` is a function of `(seed, i)`. `design.pxdesign.pad_chunks=0` runs the exact count (N-dependent bits);
`runtime.off=sampler` is upstream's loop (one `[N, ...]` block).

## 4. Construction never consumes the seeded stream

Building a model draws random numbers (weight initialisation that is then overwritten by a checkpoint: PXDesign's
throw-away 137.8 M initial draws are the extreme case). If construction ran on the seeded stream, the first design would
depend on how the model was built: on how many parameters, which backend, whether a kernel was prepared eagerly.

Rule: anything that builds, connects, warms up or captures runs inside `seed_context(None, isolate=True)`, which saves every family's state and
restores it on exit; the command then calls `seed_all` once, **after** construction, immediately before the first
draw that belongs to the run. RFD4's `engine_trunk` already does this for torch's CPU generator and NumPy; the contract
makes it the rule for every row, and `seed_context` covers Python, NumPy, CPU and every CUDA device. (Seeding after
construction is also what upstream does for PXDesign, which is why skipping the throw-away draws changed no seeded design.)

## 5. The command line

```
foldjet design generate    pxdesign | boltzgen | rfd4          diffusion over coordinates
foldjet design hallucinate bindcraft | boltzdesign1 | ef2inv   gradient design through a predictor
foldjet design sequence    score | sample  [proteinmpnn | ligandmpnn]
foldjet design train       ...
```

All of them take `--seed N` (default 0), with the one meaning above. A command forwards it the way its release allows:

* PXDesign: `--seeds N` is appended unless the command line already has `--seeds` (the explicit upstream flag wins and a
  note is printed).
* BoltzGen: the release's `run` has no seed. The command wraps it in `seed_all(derive(s, "process"))`; whether that
  is enough is the measurement in section 7.
* RFD4: the typed `--seed` (Hydra `seed=`), plus the process seed.
* MPNN: `--seed` is the run seed from which each sample's order and draws are derived (patch 6).
* Hallucination: trajectory `i` gets `derive(s, "trajectory", i)`.

### Alias table: every name that works today keeps working

| today | target spelling | note |
|---|---|---|
| `design score` | `design sequence score [MODEL]` | the checkpoint still decides ProteinMPNN or LigandMPNN; `MODEL` is optional and is checked against it when the owner adds the check |
| `design sample` | `design sequence sample [MODEL]` | same; keeps its console-entry fast exit |
| `design generate [MODEL]` | `design generate MODEL` | unchanged; `--seed` now reaches PXDesign and BoltzGen |
| `design binder [MODEL]` | `design generate MODEL -- ...` | hidden alias, passthrough of the release's own arguments |
| `design train` | `design train` | unchanged; `--seed` seeds the process (the trainer's own key is the owner's) |
| `design mpnn-train` | `design train --model proteinmpnn\|ligandmpnn` (proposal) | old name stays |
| `design mpnn-prepare` | `design sequence prepare` (proposal) | deterministic data preparation: no `--seed` |
| *(none)* | `design hallucinate MODEL` | new; a skeleton whose body is the model owner's `run_from_cli` |

`cli.py` builds this group from the commands of `cli.py` as they are, so it cannot drift from them; `foldjet.cli` adds it
(`app.add_command(design_group)`) as the `foldjet design` of the console, and the old command names stay as hidden aliases.

## 6. What the code did before the contract (measured 2026-12-14/15)

Method: the real command, same seed and settings, twice in one process and again in a second process; outputs compared
byte for byte (`~/design-seed/repro/{cmd_run,compare}.py`; the FASTA/`.npz` of `design sample`, the structure files of the
generators). "Same hardware" throughout.

ProteinMPNN, `design sample` on 6MRR, 8 sequences, `--seed 0`, Triton backend, bf16, default CUDA-graph decode; and LigandMPNN
on 1BC8. RTX 5090 (cssb-rtx) and RTX A5000 (cssb gpu02) gave the same pattern:

| arm | same process | two processes |
|---|---|---|
| as shipped (code at 25f5205) | **differs**: 8 of 8 designs and the probabilities | **differs**: 8 of 8 designs |
| as shipped, `--no-graph` | **differs** | not run |
| as shipped, `--argmax` (no amino-acid draw) | bit-identical | bit-identical |
| as shipped, torch seeded by the harness before each run | bit-identical | bit-identical |
| with patches 06 + 07 | **bit-identical** (graph, `--no-graph`, `--argmax`, harness-seeded) | **bit-identical** |
| same, LigandMPNN 1BC8 | bit-identical | bit-identical |
| first design of `--num 1` vs `--num 8`, seed 0 | different (as shipped) | **identical** (with the patches, A5000 and 5090) |

Cause: `--seed` drew only the decoding orders. The amino acids came from `torch.multinomial` on torch's global CUDA
generator, which `--seed` never set, so the k-th run of a process was a function of how many draws had come before it, and a
second process started from a stream that was not the seed's (the harness-seeded arm shows nothing else is wrong: the Triton
kernels, the orders and the decode graph are deterministic, `--argmax` is bit-identical across processes). The fix is that a
sample's draws are its own: `argmax(logits + Gumbel)` with the noise handed in as a `[B, L, 21]` buffer drawn per sample from
`derive(seed, "sample", i, "draw")` (the same distribution as `multinomial`), so the decode graph reads a buffer instead of
the generator's moving Philox offset; the decoding order of sample `i` is drawn from `derive(seed, "sample", i, "order")`.

## 7. Where each command stands

Measured on H100 (node01) unless noted; two runs with the same seed, same process and two processes.
MPNN on the RTX 5090 and the A5000 (section 6).

| Model | Same process | Two processes | Cause when it differs |
|---|---|---|---|
| RFD4 (engine, `--num 2 --seed 0`) | identical (coordinates) | identical | only `_entry.time` and absolute paths differ |
| BoltzGen (shipped, no seed) | differs | differs | upstream featurisers call `np.random.default_rng(None)` (OS entropy) |
| BoltzGen (patched, `--seed 3`) | identical | identical | only `design.yaml` (output path) differs |
| PXDesign (engine, per-sample streams, `--deterministic`; constant call width) | identical (sample `i` of N=2 equals sample `i` of N=4, N=6, N=1) | identical | (the one run-to-run flake was the host `torch.cdist` of the conditional template, CPU matmul path with a thread-order-dependent sum; fixed under `--deterministic`: 64 of 64 runs identical) |
| PXDesign (upstream, no `--deterministic`) | differs (1-5 A) | differs | not isolated; upstream is also not reproducible (`seed_everything(deterministic=False)`, Python `random` in `make_random_mask`); the patch alone does not fix it |
| BoltzDesign1 step (fwd+bwd) | identical | identical | none |
| ef2inv step (plain and engine) | differs (distogram rel ~1e-2) | differs | the plain arm differs too, even for a gradient taken twice from one set of logits: a non-deterministic kernel, not seeding |
| AF2 design step | not measured | not measured | environment lacked `ml_collections` |
| MPNN sample (shipped) | differs | differs | `--seed` drew only the decoding orders; `torch.multinomial` used the unseeded CUDA stream |
| MPNN sample (patched 06+07) | identical | identical | none |


### 7.1 `--deterministic` (opt-in per model; every default is currently off)

Without it, a same-seed run in bf16 is not bit-reproducible on a GPU, upstream included:
PXDesign's `seed_everything(seed, deterministic=False)` seeds every stream, and the
remaining difference is GPU arithmetic (scheduling-dependent reductions) that the 50-step
diffusion amplifies. Measured on H100 (PDL1 quick start, 4 samples, same process, twice):
with torch's deterministic algorithms the structures are bit-identical for upstream bf16,
upstream fp32 and engine bf16; without them upstream fp32 differs by 5e-4 A and bf16 by
1-5 A.

`foldjet design generate <model> --deterministic` (driver keyword `deterministic=True`)
turns on `torch.use_deterministic_algorithms(True, warn_only=True)` and
`CUBLAS_WORKSPACE_CONFIG=:4096:8` for the run and restores both afterwards. It is off by
default, so the default speed and the release's own default behaviour stay. It does not
change the engine's own CUDA kernels: an atomicAdd reduction there stays non-deterministic
until its owner gives it a fixed-order path.


Measured with the flag's settings on H100 (job 81052): one ef2inv step (random-weight
ESMFold2, plain and engine) is bit-identical in the same process and in two processes
(distogram, loss, gradient, gradient again) once `use_deterministic_algorithms(True)` and
`CUBLAS_WORKSPACE_CONFIG=:4096:8` are on; without them both arms differ (gradient relative
0.04-0.26, even for two gradients from the same logits). No op warned under `warn_only`, so
the difference is cuBLAS's own scheduling, not an engine kernel. The AF2 design step
(port arm) is bit-identical without the flag, same process and two processes.

#### Default decision (measured 2026-12-15, H100, `seed-unify2`)

`--deterministic/--no-deterministic` (and `runtime.deterministic=0|1`) is on `design generate` and
`design hallucinate`; the default per model is the table `_DETERMINISTIC_BY_DEFAULT` in `design/commands.py`. The rule: on only
if the cost is at most 3 % and it makes a same-seed rerun identical where it was not. Whole-command wall time,
5 interleaved off/on repeats each, same seed; "identical" = the 4 reruns are byte-identical to the first (structure files,
`.npz`; `_entry.time`/paths/`seconds` ignored).

| command | off: median s (spread) | on: median s (spread) | cost | identical off | identical on | default |
|---|---|---|---|---|---|---|
| pxdesign, N=64, 200 steps | 17.55 (14 %) | 20.48 (3 %) | +16.7 % | 0 of 4 | 4 of 4 | off |
| rfd4, `--num 8` | 51.65 (3.5 %) | 56.89 (18 %) | +10 % | 4 of 4 | 4 of 4 | off |
| rfd4 autoencoder training, 320 steps, batch 4 (`design train --model autoencoder`) | 23.9 (wall, 5 interleaved reps; one 39.9 outlier) | 24.9 (24.8-25.5) | +4.2 % (min to min +5 %) | 0 of 1 pair (weights differ in the last bit from step 1-3; the loss from step 155 / 268, up to 6-9x on a step) | 1 of 1 pair (320 steps: loss, every weight, every gradient bit-identical) | off (cost above 3 %) |
| boltzgen, design step, 4 designs | 18.38 (6 %) | 18.26 (7 %) | -0.7 % | 4 of 4 | 4 of 4 | off (no gain) |
| bindcraft, N=1 | 32.87 (5 %) | 37.45 (1 %) | +13.9 % | 4 of 4 | 4 of 4 | off |
| boltzdesign1, N=1 | 152 (2 %) | 180 (2 %) | +17 % (4 + 3 runs; job hit its time limit) | 3 of 3 | 3 of 3 | off |
| ef2inv, N=1 | 113.4 (11 %) | 119.1 (13 %) | +5.0 % (min to min +9 %) | 0 of 4 | 4 of 4 | off (borderline) |
| MPNN sample / score | not measured: ProteinMPNN/LigandMPNN run on the 5090/A5000 only; already bit-identical without the flag (section 6), and `design sample`/`score` have no such flag | | | | | n/a |

Notes: PXDesign's flag also fixes the order of the host `torch.cdist` (the cause of its run-to-run flake); one early rfd4
first run lost CIFs to a serialization warning, the reruns did not. ef2inv is the one command that gains reproducibility at a
cost near the limit (+5 % with 11-13 % spread, so 3 % cannot be resolved); flipping any default is one entry in the table.
BoltzGen was run through `generation.generate` (the driver `design generate boltzgen` calls) because the boltzgen env has no `click`.

## 8. Patches that apply the contract

`~/design-seed/patches/` (against `design` at 4d42a33): 01 `generation/spec.py` (`seed_flag`), 02 `generation/driver.py`
(`seed=`: the program's flag, `seed_all` after the engine is connected, `default_rng(None)` made a function of the seed),
03 `cli.py` (`--seed` reaches PXDesign and BoltzGen through the driver; `binder` gains `--seed`), 04
`hallucination/loop.py` (one private NumPy stream per trajectory: the same Mersenne-Twister numbers as before, no longer
disturbed by anything else that draws from NumPy's global generator), 05 its test, 06 `mpnn_generate.py`, 07
`sequence/core.py`, 08 `tests/design/test_seed_contract.py` (new file, goes with them). Applying them is the owners' (or the
user's) step: none of the owner files has been edited.

## 9. BoltzGen: sample i versus the number of designs (the only exception)

BoltzGen's design step draws sample `i` from `(--seed, i)` only: the sampler noise
(`sample_generator` per row), the featuriser's `default_rng` and the numpy/torch streams per dataset
item (`rng_scope`, per-item reseed) and the inverse-folding Gumbel draws (`sample_gumbel`, per design
position) do not depend on the number of designs. The one exception is upstream's own meaning of the
design config: `step_scale_schedule`, `noise_scale_schedule` and the checkpoint split are fractions of
the item count (`Boltz.total_samples`), so item `i` of a 20-design run meets a different step scale than
item `i` of a 30-design run. This is kept as upstream defines it. With one checkpoint and
`--step_scale` / `--noise_scale` fixed the schedules are constant and design `i` is byte-identical for
any number of designs (20 vs 30: 0 of 20 CIFs differ, job 89083).
