# Design models x engine kernels: the connection matrix

Cross-model audit (2026-12-21, branch `w-kaud` on FoldJet `design`, `e-kaud` on engine `design`): for every design model that runs on an
H100, which op group runs on an engine `cuda` kernel, which on an engine module's `pytorch` backend, which on upstream code, which on
Triton, which on eager glue; and, for every cell that is not an engine `cuda` kernel although the engine has one, why it is not connected.

How it was made, so every cell can be weighed by its source:

* **code** -- read from the connectors (`design/*/core.py`, `connect*.py`, `targets.py`, `connector.py`), the engine module list
  (`docs/module_reference.md`, `src/foldjet_engine/modules`) and `requirements_module.csv`;
* **probe** -- `tools/design_audit/refusal_probe.py` (job 98294, H100 node02, engine `e-kaud`): for every requirements row of the
  design-relevant classes, the module's own `unsupported(...)` of its `cuda` backend at the 64-token design bucket multiples (64, 192, 320,
  448), BindCraft's 215 and the folding lengths as control, in eval and train mode. Nothing is run: `unsupported` is the call a connector
  hits before it falls back. Raw: `~/kw-aud/logs/probe_98294.jsonl`;
* **run** -- the backend line / refusal warnings of a real H100 command (`tools/design_audit/hall_census.sbatch`, section "Real
  commands");
* **doc** -- an earlier measured statement in `docs/design_benchmark_results.md` / `docs/guides/DESIGN.md`.

Nothing in this file is a profile: the *share* of a cell in a step is quoted only where an earlier measurement says it; the per-family
agents own the profiles.

## Legend

| code | meaning |
|---|---|
| **E/cuda** | an engine `BackendModule` on its `cuda` backend (H100 sm90 kernel) |
| **E/pt** | an engine module (or kernel package) on its `pytorch` backend / torch ops with engine autograd helpers |
| **UP** | upstream code (OpenFold, Boltz, Protenix, RFD4, ...) runs as released |
| **TR** | a Triton kernel runs (a **bug** on an H100 engine run; listed in "Triton on an H100") |
| **EG** | eager torch glue inside the graph / step (no engine module) |
| **n/a** | the model has no such op group |
| (r) | an engine module with a `cuda` backend exists for this cell and is **not connected** (see "Cells with an engine kernel that is not connected") |

## Matrix (H100)

Op groups: **PAIR** triangle multiplication / triangle attention / pair transition; **SGL** single-track attention + transition (pair-bias
attention, token / single transitions); **MSA** outer product mean, pair-weighted averaging, MSA attentions; **DIT** token diffusion transformer
blocks; **ATOM** atom encoder / decoder blocks (window attention); **NORM** LayerNorm and residual glue; **SAMP** sampler glue (noise,
Kabsch align, Euler, atom pooling); **HEAD** embedders, output heads, losses; **STR** structure module (IPA); **SEQ** sequence side.

| model / mode | PAIR | SGL | MSA | DIT | ATOM | NORM | SAMP | HEAD | STR | SEQ |
|---|---|---|---|---|---|---|---|---|---|---|
| **AP-novo** infer | -- (one fused denoiser) | E/cuda `apnovo_step` (tensor-core attention `attn_tc_k`, L 128-512) | n/a | E/cuda (same step kernels, cuBLASLt GEMMs) | n/a | E/cuda (row LN, folded adaLN) | EG (sampler in the graph) | E/cuda embed (pair streams); EG featurise / postprocess (host) | n/a | EG (sequence logits) |
| **AP-novo** train | -- | E/pt + engine autograd kernels (`apnovo_step/train.cu`: Dense colsum, folded adaLN modulation) | n/a | same | n/a | same | EG | EG | n/a | EG |
| **BindCraft** (AF2-Multimer v3) | E/cuda tri-mul / tri-att / pair transition (d 128 and 64) | -- | **OPM E/pt** (fp32 masters under bf16, (r) cuda refuses the biased projections); **MSA attentions UP** (2 rows: engine kernels measure no faster) | n/a | n/a | UP (OpenFold LN / embedders / template, inside the CUDA graph) | n/a | UP (heads, losses: EG) | E/cuda IPA | pytorch MPNN on H100 by rule (MPNN family is 5090 + A5000 only) |
| **BindCraft2** (AF2-Multimer) | same as BindCraft | -- | same | n/a | n/a | same | n/a | same | E/cuda IPA | same |
| **BoltzDesign1** (native FoldJet Boltz, trunk + distogram, grad) | E/cuda trimul x156, triangle_attention x156, transition x158 (run) | E/cuda single_attention x72 (run; probe: grad calls refuse L % 128, none refused in the run) | E/cuda OPM + PWA (MSA depth 1) | E/cuda x24 connected, idle (distogram only) | E/cuda atom x9 connected, idle | E/cuda LayerNorm x15 (plan `miniworld`) | n/a | EG (distogram head, loss) | n/a | n/a |
| **BoltzGen** infer | E/cuda `trunk`, `token_distance` Pairformers; `confidence` Pairformer opt-in (accuracy), **the 4 pair blocks of the MSA module UP -> TR (cuEq / Triton) (r)** | E/cuda in the Pairformer parts | PWA + OPM E/cuda **only for L % 128 == 0 and even depth, <= 1024 (see `connect_msa` twice)** else UP | `diffusion` part opt-in; default **UP -> TR** (`kernels.dit`) | default **UP -> TR** (`kernels.atom`) | pytorch (not connected in inference (r)) | **TR** `kernels.kabsch._kabsch3` (r) | UP | n/a | `engine_mpnn` pytorch on H100 by rule |
| **BoltzGen** train | E/cuda (`trunk`; Miniformer pair blocks E/cuda via `connect_miniformer`) | E/cuda | E/cuda `opm_train` / `pwa_train` (L % 128) | E/cuda (`connect_training`) | E/cuda | E/cuda `connect_layernorms` (fp32 LN) | UP | E/cuda `SmoothLddtLoss`, distance encoder, hoisted recycles | n/a | n/a |
| **ef2inv** (ESMFold2, distogram) | E/cuda trimul x68 | E/cuda single attention x4, transition x42 | n/a | E/cuda dit x12 | E/cuda atom x9 | E/cuda LayerNorm x180 | n/a | EG (distogram, losses); **ESM-C pseudo-perplexity LM UP/pytorch with backward** (engine ESM ops are eval only) | n/a | n/a |
| **ESM3** (7 modes) | n/a | E/cuda trunk x345 (`QKNormRotary`, `AddLayerNorm`, `RotaryQK`, `SwiGLUGate`) + engine LayerNorm | n/a | n/a | n/a | E/cuda | n/a | encoder x8, function decoder x214 E/cuda; GEMMs cuBLAS (64 % of the step, doc); GELU MLP, argmin / kNN, output heads EG | n/a | EG (sampling) |
| **ESM-IF1** | n/a | decoding step E/cuda `esm_if1_step`; **encoder (GVP features + 8 layers) E/pt** | n/a | n/a | n/a | in the step | n/a | EG (GVP features) | n/a | EG (sampling) |
| **PXDesign** infer | n/a (no trunk) | n/a | n/a | E/cuda (16 token blocks, **padded to 128**) | E/cuda (3 + 3 atom blocks) | UP (conditioning LN / Transition: hoisted, not engine (r)) | UP (own sampler noise; engine `AugmentNoise` / `AlignEuler` not connected (r)) | UP | n/a | n/a |
| **PXDesign** train | n/a | n/a | n/a | E/cuda (`connect_training`) | E/cuda | UP | UP (augment glue) | **UP smooth LDDT (`_chunk_forward`) while `SmoothLddtLoss` exists (r)** | n/a | n/a |
| **RFD4** infer | E/cuda `RFD4PairUpdate` (tri-mult H100 cuda) | E/cuda `RFD4AttentionBlock` | n/a | -- | n/a | E/cuda (row norm + GEMM `rfd4_heads`) | EG (Euler / SDE update) | E/cuda `rfd4_embed`, `rfd4_heads`, `rfd4_ae`, `rfd4_seqfeat` (each refuses to upstream; now said on a backend line) | n/a | UP (seq head) |
| **RFD4** train | E/cuda | E/cuda | n/a | -- | n/a | E/cuda | EG | E/cuda `rfd4_ae` (trainable), losses, optimiser (`rfd4_optim`) | n/a | UP |

Cells that say "(r)" are the subject of the next sections; the other cells are as the connectors declare them (code) and, where the
number is quoted, as `docs/design_benchmark_results.md` measured them.

## What the probe found (engine `cuda` backend against design lengths)

`tools/design_audit/refusal_probe.py`, jobs 98294 (token / pair classes: 4542 cases) and 98355 (atom classes, sampler glue, ESM3 ops, pair
embeds: 1530 cases), H100 node02, every row of each class in eval and train mode. `fallback` is where FoldJet's `guard` sends a refused call
(`foldjet.models.modules.engine.policy.fallback_backend`: **`cuda` -> `triton` -> `pytorch`**, so a refusal in a FoldJet-native run is served by
Triton wherever the class has it).

| class | refused on `cuda` | where | fallback | who is exposed |
|---|---|---|---|---|
| `TokenDiTBoltz2`, `TokenDiTProtenix`, `TokenDiTChai1`, `TokenDiTMiniWorldBiasOnly` | **eval: L % 128 != 0** (64, 192, 215, 320, 448); `MiniWorldBiasOnly` in train too | the fused H100 inference block | triton | PXDesign / BoltzGen sample (they pad to 128 instead: `pxdesign._TOKEN_TILES = {"cuda": 128}`), so the cost is padding, not a Triton call |
| `AttentionPairBias` | **grad mode (train): L % 128 != 0** ("inference pads it") | `_forward_cuda` | triton | any grad call: BoltzDesign1 / BoltzGen train / `PairformerBlock` in train (5 variants) |
| `MSAPairWeightedAveraging` | N % 128 != 0 or S odd | the PWA kernel | triton | BoltzGen `connect_msa` (see "`connect_msa` twice") |
| `TriangleAttention` | L = 215 (L % 8, and d_pair 64 heads 16) | H100 kernels | triton | none of the design models runs the Boltz-form triangle attention at 215 (BindCraft uses `TriangleAttentionAF2`, which serves 215) |
| `OuterProductMean` (Chai-1 grouped) | N = 215 | Chai kernels | triton | none |
| `MSAColumnGlobalAttention` | no `cuda` backend at all | -- | pytorch | BindCraft extra-MSA stack (depth 1; `upstream` there) |
| everything else probed | served at every length | `LayerNorm`, `Transition`, `OuterProductMean`, `MSAPairWeightedAveraging` (N % 128), `TriangleMultiplication(AF2)`, `TriangleAttentionAF2`, `TransitionAF2`, `MSARow/ColumnAttention`, `InvariantPointAttention`, `PairformerBlock` (eval), `AtomDiTProtenix/Boltz2/ESMFold2(Pair)/Chai1` at 1024-3072 atoms **including 1250**, `SWAAtomTransformer`, `AugmentNoise`, `AlignEuler`, `PoolAtoms`, `SmoothLddtLoss`, `InputFeatureEmbedder`, `PairEmbed*`, `TokenPairInit`, `ParallelResidual`, `StreamAddCast`, ESM3 ops (`RotaryQK`, `QKNormRotary`, `AddLayerNorm`, `SwiGLUGate`, `GeometricAttentionCore`) | -- | -- |

Not probed (no requirements row of their own, or connected by a bespoke path): `apnovo_step`, `esm_if1_step`, the RFD4 family
(`RFD4Trunk`, `rfd4_embed/heads/ae/seqfeat`), the MPNN family.

## Real commands (backend line and `refuses a call` warnings)

`tools/design_audit/hall_census.sbatch`, H100 node02, FoldJet `w-kaud` 7e0c9f0 + audit changes, engine `e-kaud` 375b29882, one design each, killed
after the first steps (the lines are printed before anything is timed):

```
ef2inv: backends: atom_blocks=cuda x9, dit_blocks=cuda x12, layernorm=cuda x180, single_attention=cuda x4, transition=cuda x42, trimul=cuda x68 (...; Triton: none)
boltzdesign1: backends: atom_blocks=cuda x9, dit_blocks=cuda x24, layernorm=cuda x15, msa_pwa=cuda x4, opm=cuda x4, single_attention=cuda x72, transition=cuda x158, triangle_attention=cuda x156, trimul=cuda x156 (...; Triton: none)
```

No `refuses a call` warning in either log, i.e. no cuda refusal -> Triton fall-through at those shapes (ef2inv L = 5o45 chain A + 60, BoltzDesign1
pdl1 + 100). BindCraft / BindCraft2 / AP-novo / ESM3 / ESM-IF1 / PXDesign / RFD4 were not re-run (their lines are in
`docs/design_benchmark_results.md`, section "Design models: backend lines"); BoltzGen is covered by the Triton table below, measured by `w-bgi15`.

**The backend line cannot see a fall-through.** `report.say_backends` printed `Triton: none` unconditionally on the FoldJet-native paths
(`targets._say_engine_backends`, ESM3, BindCraft), and the module it names is the *selected* backend (`cuda`), while a refused call runs the
ladder's next rung. Fixed here in two parts: the line now never says `Triton: none` over a module reporting `triton` (`report.backends_line`,
test `test_backends_line_never_says_no_triton_over_a_triton_module`); the per-call fall-through is still only in the one-per-class
`refuses a call` warning and `report_observations` -- a census must read both (done above: none).

## Cells with an engine kernel that is not connected

| # | model / cell | what exists in the engine | why it is not connected | status |
|---|---|---|---|---|
| 1 | BoltzGen **inference**: the 4 pair blocks of the MSA module (`msa_module.layers[i].pairformer_layer`) | `Pairformer` pair-only block on `cuda` (the `trunk` / `token_distance` parts use it) | `connect_msa` leaves "the pair block" upstream; on an H100 it runs cuEq `layer_norm_transpose` + `fused_sigmoid_gated_dual_gemm` and Triton `_flash_triattn_fwd` (table below) | **handed over** (BoltzGen inference is under the user's keep-as-is instruction) |
| 2 | BoltzGen **inference**: the connectors training already has -- `connect_miniformer`, `connect_transitions`, `connect_distance_encoder`, `connect_layernorms`, `connect_embedder` (atom encoder blocks of the input embedder), hoisted recycles | all of them engine `cuda`, same leaves | `connect()` has only `trunk`, `token_distance`, `confidence` (opt-in), `msa`, `diffusion` (opt-in); the rest is `fast`-training only | **handed over**, same instruction |
| 3 | BoltzGen inference sampler: `kernels.kabsch._kabsch3` Triton (weighted rigid align in the sampler graph), `AugmentNoise` / `AlignEuler` | engine `AlignEuler` (cuda Kabsch), `AugmentNoise`, `PoolAtoms`; all served at 1024-3072 atoms | upstream's sampler is not routed to them | **handed over** |
| 4 | PXDesign **training**: smooth LDDT is Protenix's `SmoothLDDTLoss._chunk_forward` (`pxdesign/train.py`, `lddt` term) | `SmoothLddtLoss` cuda (BoltzGen train connects it via `connect_losses`) | not wired; the dense `[N, N]` pair matrices of 8 samples are pytorch | **handed over** (PXDesign agent; share unmeasured here) |
| 5 | PXDesign inference / training: conditioning (`DiffusionConditioning`: LayerNorm + SwiGLU `Transition`) and the atom encoder's non-block ops | `Transition`, `LayerNorm` cuda (`connect_transitions` / `connect_layernorms` of BoltzGen are the pattern), `PoolAtoms` | conditioning is hoisted and bit-equal to upstream (3.25 -> 1.87 ms a call, 3 % of the 58 ms call): below the 1.05x A/B bar on its own | **not connected** (kept as a list item) |
| 6 | PXDesign inference sampler (`unblocked_sampler`) | `AugmentNoise`, `AlignEuler` | own noise rows / upstream align | **handed over** |
| 7 | BindCraft / BindCraft2: `OuterProductMean` | engine OPM `cuda` (served for the Boltz / AF3 / Chai widths) | AF2's OPM has biased left / right projections, divides after the projection by `n + 1e-3`, d_msa 256 (Evoformer) / 64 (extra), d_pair 128, **with backward**: the `cuda` route has no such form (`opm_train` is the no-bias, d_hidden 32 form of its `SHAPES`; the biased form is RoseTTAFold3's inference-only `composed.biased_wide`, d_msa 64 / 128) and the requirements csv has **no row** for it. So `opm_backend_for` returns `pytorch` (fp32 masters under bf16, 52 calls, 107 ms before the bf16 route). A requirements row alone would be RED (no backend serves it) | **new kernel** -> list below |
| 8 | BindCraft / BindCraft2: `MSARowAttentionWithPairBias` / `MSAColumnAttention` (+ `MSAColumnGlobalAttention`, no cuda backend) | engine `cuda` exists | the design run has **2** rows (1 + 1 template) and the Column kernel's query tile is the MSA depth (>= 128); at 2 rows the engine reference is slower than OpenFold's (22.6 -> 48.4 ms row, 10.4 -> 34.0 ms column per step) | **new kernel** (small-depth fused MSA attention) -> list below |
| 9 | RFD4 inference: `rfd4_embed`, `rfd4_heads`, `rfd4_ae` connect with `except Exception: pass` and no line | all three on `cuda`, each falls back to upstream on a refusal | the connection result was dropped, so "Triton / upstream not connected" could not be told from "connected" | **fixed**: `rfd4.core._connect_infer_kernels` records each result and prints `rfd4: backends: pair_embed=cuda, output_heads=cuda, ae_encoder=cuda, ae_decoder=cuda (...)`, a refusal as `upstream (<reason>)` |
| 10 | ESM-IF1 encoder (GVP featurisation + 8 transformer layers), once per structure | engine `LayerNorm`, `AttentionPairBias`-like blocks | only the decoding step has a kernel; the encoder is one call per structure (5-10 s commands: start-up dominates) | **handed over**, low |
| 11 | ef2inv: the pseudo-perplexity ESM-C LM (second copy, with backward) | ESM3 ops (`QKNormRotary`, `AddLayerNorm`, `SwiGLUGate`) on `cuda` | the ops are **eval only** (requirements rows `eval`): the LM needs a gradient w.r.t. the soft sequence, so it runs upstream's transformer in pytorch | **new kernel** (backward of the ESM ops) -> list below |

## Triton on an H100 (bug list, nothing changed)

* **BoltzGen inference** (measured by `w-bgi15`, `docs/design_benchmark_results.md`, "BoltzGen Infer: which Triton kernels a real H100 design run launches"): `kernels.dit`
  (`_gate_res_adaln`, `_flash_bias`, `_swiglu_ab`, `_ln`, `_adaln`) and `kernels.atom` (`_k_adaln_qkvg`, `_k_win_attn`, `_k_out_transition`, `_k_segmean`) in
  upstream's fused diffusion step (the engine `diffusion` part is opt-in), `kernels.pair_bias._pb_kernel` + cuEq / `_flash_triattn_fwd` in the confidence head's
  Pairformer (opt-in `confidence`) and in the 4 MSA-module pair blocks (cell 1), `kernels.atom._k_gather_keys` (atom encoders), `kernels.kabsch._kabsch3` (cell 3).
  Their backend line says `Triton: none` for the parts that connected; it is the upstream half that launches them. Cost measured: < 0.2 s per process.
* **FoldJet-native commands** (BoltzDesign1, ef2inv, ESM3 ops, any `apply_plan` model): a call the `cuda` backend refuses is served by Triton wherever
  the class has it (`fallback_backend`). On the shapes of the two commands run here nothing was refused; at 64-bucket lengths the classes in the probe table
  would be (`AttentionPairBias` in grad mode, `PairformerBlock` in train, `TokenDiT*` in eval).
* Everything else on H100: AP-novo, ESM3, ESM-IF1, RFD4, PXDesign, BindCraft(2) lines say `Triton: none`, and no Triton connector exists on those paths
  (`design/mpnn_backend.py`: MPNN is Triton only on sm86 / sm120, pytorch on H100 by rule; `cli.py --backend triton` defaults belong to the MPNN commands).
* Not checked: Triton launches inside upstream code that no backend line names (BindCraft's OpenFold has none; RFD4 / PXDesign upstream packages were not
  profiled for it); `torch.compile` is not on any H100 production path (AP-novo `compile_` is an opt-in experiment, the line names it).

## `connect_msa` is defined twice in `boltzgen/core.py`

`def connect_msa` at line 612 and again at line 1549 (and `_OPM` / `_PWA` Leaves at 575 / 588 and 1206 / 1221). Python binds the **later** one, so
`connect()` (inference), `train.py` and every caller use the second:

| | first (612, shadowed) | second (1549, effective) |
|---|---|---|
| token count | any (padded to whole tiles by the engine), <= `MSA_TOKENS` = 2048 in inference | **`n_tok % 128 == 0`, `n_tok <= 1024`** |
| MSA depth | any (odd padded) | **even** |
| refusal | `BackendUnsupported` -> upstream | an explicit gate -> upstream |
| `stats` | `engine`, `upstream`, `layers` | `engine`, `upstream` |

So an inference design at a 64-multiple that is not a 128-multiple (192, 320, 448) or with a depth-1 MSA is **always** upstream's `MSALayer.forward`
(`MSA_STATS` counts it). Not changed (the user's instruction: BoltzGen inference semantics stay); the one-line fix is deleting the second definition's
gate in favour of the first. `MSA_TOKENS` and `MSA_STATS` are only read by the dead definition's docstring and `connect`.

## New kernels needed (ranked; other agents own the kernels)

By evidence available without a new profile; the owner confirms the share before writing.

1. **(done 2026-12-22: the engine block serves L % 64 and `pxdesign.token_tile` reads it; see DESIGN.md "The bucket and the tile")** **`TokenDiT*` H100 fused inference block at L % 64** (`TokenDiTProtenix`, `TokenDiTBoltz2`, `TokenDiTChai1`; `TokenDiTMiniWorldBiasOnly` also in train).
   Owner: RFD4 / PXDesign (and BoltzGen-train for the Boltz2 block). Token blocks are 48 % of a PXDesign call (28.0 of 58.1 ms); PXDesign pads 130-192 -> 256,
   258-320 -> 384, 386-448 -> 512 (`_TOKEN_TILES`), i.e. 33 % / 20 % / 14 % more token work than the 64 bucket. The **train** blocks of Boltz2 / Protenix already serve L % 64.
2. **AF2 outer product mean, biased projections, d_msa 256 / 64, d_pair 128, divide-after-projection with `n + 1e-3`, forward + backward** (cell 7). Owner: AF2 / BindCraft.
   52 calls, 107 ms of a 0.27 s step before the bf16 route (the route is most of it); a kernel gains only what the bf16 GEMM route leaves.
3. **AF2 MSA attentions at 2 rows** (row with pair bias + column, + the extra-MSA global column attention, cell 8). Owner: AF2 / BindCraft. 33 ms (22.6 + 10.4) of a 0.27 s step
   on upstream's OpenFold: launch-bound, so a fused small-depth kernel or a graph-level fusion; the engine's own backends are slower than upstream there.
4. **Backward of the ESM3 ops** (`QKNormRotary`, `AddLayerNorm`, `SwiGLUGate`, `RotaryQK`) for ef2inv's ESM-C pseudo-perplexity LM (cell 11). Owner: ESM3 / ef2inv.
5. **`AttentionPairBias` in grad mode at L % 64** (the `cuda` route pads only without grad). Owner: BoltzDesign1 / BoltzGen-train. Not exercised by the two commands run here.
6. BoltzGen inference: no new kernel, connections 1-3 above (owner BoltzGen, on the user's go).

## Fixes in this audit

| change | file | A/B | accuracy |
|---|---|---|---|
| `Triton:` field of every backend line derives from the module list (`design/report.py`), test added | `src/foldjet/models/design/shared/report.py`, `tests/design/test_report.py` | none: a log line, no measured path | n/a |
| RFD4 inference: each engine connection (`rfd4_embed`, `rfd4_heads`, `rfd4_ae` encoder / decoder) is recorded and printed on one backend line, a refusal with its reason | `src/foldjet/models/design/models/rfd4/core.py` | none: the same connections run, in the same order; only the swallowed result is reported | n/a |
| refusal probe, census sbatch jobs | `tools/design_audit/` | -- | -- |

No requirements row, prebuild plan, `backend_versions` or module `version` was changed (engine `e-kaud` has no commit): every cell that needs a row needs a
kernel first (a row no backend serves is RED), and the connection cells are in files other agents own or the user froze.

## Not done / unproven

* No profile was taken: shares are those of earlier measurements, quoted with their source; the matrix's `HEAD` / `SAMP` / `NORM` cells of AP-novo, ESM3, ESM-IF1, RFD4,
  PXDesign are code reading (their agents profile them).
* Probe = the module's own range check at the shapes of its requirements rows with design lengths; a connector that pads before calling (PXDesign, BoltzGen
  diffusion) never reaches the refusal.
* BoltzDesign1's `refuses` check was one design on one target (L ~ 214), ef2inv one design on 5o45: other shapes can differ.
* BindCraft(2), AP-novo, ESM3, ESM-IF1, PXDesign, RFD4 backend lines were not regenerated on this tree.

### ef2inv re-audit (2026-12-22, H100, `w-kef3`; one CUDA-graph step, same process, alternating, cold + 2nd dropped)

* ESM-C pseudo-perplexity LM (cell 11 / item 4 above): 28.9 ms of the 194 ms step (15.8 %: the step with the term removed 163.5 ms, 7 reps; the
  term alone in a graph 28.85 ms). Its device time: the 7 weight-bound GEMM shapes 14.6 ms (12 GB of weights read twice at M = 248: about 1.8x
  the bandwidth floor), glue 13 ms (casts / copies 5.8 ms, fp32 LayerNorm forward + backward 3.8 ms, adds / scalar multiplies 1.5 ms, rotary + SwiGLU 2.5 ms). A
  backward of the glue ops removes at most the casts / copies and half of the rest (~6-8 ms = 3-4 % of the step) and does not reach 1.05x; not written.
* ESM-C rotary on the engine launch: 1.042x (neither 202.75 ms, rotary 194.62 ms; 9 reps) kept. The engine's SwiGLU launch on top: 0.994x
  (194.20 vs 193.03 ms, 7 reps) -> disconnected, ESM-C runs `silu(x1) * x2` in torch (`design_glue.swiglu` stays in the engine, unconnected).
* TriMul row-padded pad / cut copies (624 `[1,192,192,256]` copies, 7.8 %): strided views in and out of `update_rowpadded` (bit-equal, call-level
  ideal without any copy 13 % of the call, strided 4.3 %) measured 1.054x (7 reps) and 1.022x (9 reps) on the step: not reproducibly >= 1.05x, not kept.

### ef2inv round 4 (2026-12-22, H100, `w-r4ef2` / engine `e-r4ef2`; one CUDA-graph step, same process, alternating, cold + 2nd dropped)

- **ESM-C masked-LM block glue (kept).** New engine extension `design_glue_esmc_v1` (`design_glue/esmc_block.cu`):
  add+LN, LN backward (+residual), QK-LN + rotary (+v copy), vectorised SwiGLU, forward and backward, one CTA per row
  (`D % 256 == 0`, `D <= 4096`). `esmc/modeling.py` uses it when the input is bf16 with grad, no parameter needs grad
  and no TE / flash rotary (`runtime.off=esmcblock` switches it off). Accuracy vs fp64 on the first 6 real blocks:
  out rms 5.91e-3 (torch 5.95e-3), dx rms 1.232e-2 (torch 1.224e-2). LM term in a graph 30.31 -> 20.24 ms (1.497x);
  step 191.5 -> 179.97 ms, per-rep 1.063x (1.056-1.075, 6 reps) before the vectorised SwiGLU.
- **GEMM lever closed.** With the glue, the LM term is 21.0 ms device: GEMMs 14.4 ms, SDPA 3 ms, glue 3.7 ms.
  The GEMM bandwidth floor is about 7.6 ms, so perfect GEMMs would save at most about 6.8 ms (3.5 % of the step),
  below the 1.05x bar on their own. No custom GEMM and no FP8/FP16 weight copies.
- **Overlap of the extra gradient on a side stream (dropped).** 9 reps, 180.31 vs 177.49 ms, 1.023x (1.013-1.041).
  `graph.py` is unchanged.
- **Rope fused launch (kept).** `design_glue.esmc_rope` is bit-equal to the torch statements (forward and gradient);
  both are at rms 2.1-2.3e-3 relative / max 2.2-3.0e-2 absolute vs fp64 (reference max about 5). Step 1.042x.
- **TriMul masked tail (not built).** The ceiling is real: removing all four pad/cut copies (cached buffers,
  timing only) gives 175.89 -> 158.24 ms, 1.113x (min 1.065, 9 reps; 1.117x with random data, n=5).
  A real implementation needs a new K3 file (3D TMA maps), new unpadded `gate_bwd`/`lnin_bwd` kernels,
  host plumbing in `_run_forward`/`backward` and new prebuild loaders, with every existing `.cu` left
  untouched (prebuild keys). It was not written in this round: each debug cycle of a new sm90a kernel costs
  one H100 queue wait (2-3 h this day).

#### Round 4: ESM-C real weights vs random-masked-LM, four targets x 8 designs (seed 0, binder 60, 150 steps)

mean ± sd over 8 designs (`~/r4ef2/score.py`; `runtime.off=esmcshare` and N(0, 0.02) LM matrices for the random arm).
The fifth target (5o45 A) was measured earlier (real 3.22 / ppl 8.5 / binder PAE 9.8 vs random 4.30 / 22.3 / 15.6).

| target | arm | loss | ESM-C ppl | binder PAE | interface PAE | TM-adj PAE global | TM-adj PAE interface |
|---|---|---|---|---|---|---|---|
| 1BP3 A | real | 3.57±0.43 | 10.1±4.7 | 7.5±2.5 | 16.7±4.4 | 0.37±0.08 | 0.23±0.06 |
| 1BP3 A | random | 3.23±0.30 | 15.2±2.0 | 9.5±3.3 | 16.5±3.9 | 0.30±0.12 | 0.17±0.09 |
| 3SGB E | real | 3.07±0.27 | 10.2±5.0 | 10.6±1.9 | 13.5±3.1 | 0.26±0.06 | 0.14±0.04 |
| 3SGB E | random | 2.94±0.25 | 16.1±2.7 | 8.7±2.4 | 12.3±3.4 | 0.30±0.09 | 0.17±0.07 |
| 3N0P A | real | 3.10±0.24 | 7.8±2.3 | 7.0±2.9 | 11.7±1.7 | 0.39±0.11 | 0.25±0.10 |
| 3N0P A | random | 3.08±0.29 | 16.6±1.0 | 7.2±2.2 | 12.7±5.0 | 0.37±0.08 | 0.22±0.06 |
| 1YQV Y | real | 2.96±0.28 | 7.4±1.8 | 9.3±2.7 | 15.9±3.8 | 0.40±0.10 | 0.26±0.08 |
| 1YQV Y | random | 3.09±0.17 | 14.4±2.1 | 11.6±1.0 | 20.4±1.0 | 0.31±0.05 | 0.19±0.04 |

The ESM-C pseudo-perplexity drops 1.5-2.1x on every target (the term works as designed); the structure metrics improve
on 1YQV and 5o45, are flat on 3N0P and 1BP3 interface, and are worse on 3SGB: the benefit is target dependent, not universal.

#### Low-complexity sequences (report only, no default changed)

Composition of the same designs (fractions are of 60 residues; run = longest single-residue run; minH = lowest 15-residue
window Shannon entropy in bits; uniq = distinct amino acids):

| target | arm | A+N+L+G | longest run | min window H | distinct aa |
|---|---|---|---|---|---|
| 1BP3 A | real / random | 0.64±0.19 / 0.41±0.05 | 4.6 / 2.5 | 1.69 / 2.44 | 11.4 / 14.8 |
| 3SGB E | real / random | 0.71±0.13 / 0.38±0.05 | 5.4 / 2.6 | 1.65 / 2.36 | 11.6 / 15.3 |
| 3N0P A | real / random | 0.77±0.06 / 0.38±0.06 | 5.3 / 2.8 | 1.45 / 2.41 | 9.3 / 15.8 |
| 1YQV Y | real / random | 0.75±0.07 / 0.44±0.07 | 6.5 / 3.3 | 1.36 / 2.35 | 9.9 / 14.1 |

The real masked LM makes the designs low-complexity on all four targets (A/N/L/G 64-77 % vs 38-44 %, repeats such as
`AALAALAALAAL`), as in 5o45. The weight is the only knob in the loss: the upstream cookbook (`binder_design.py`) uses
PLM weight 0.15 (0.05 for antibodies), no entropy/complexity/composition term, cysteine avoided by logit init -1e6
and zeroed gradients, selection by ipTM and a pI > 6 filter for minibinders. The bioRxiv appendix (2026.06.03.729735)
lists four losses (binder-internal and binder-target contact entropy, radius penalty, ESM-C pseudo-perplexity) and
no repeat or composition term. Not verified: whether upstream produces the same repeats, because the upstream
ESMFold2-Experimental-Fast weights are not available here and the docs state there is no like-for-like baseline.
No standard fix was found for this pipeline. Options that exist elsewhere and are NOT applied: a lower PLM weight
(0.05 is upstream's own value for antibodies), an `omit_AAs`-style bias against A/N/L/G (ColabDesign/BindCraft
mechanism for cysteine), a windowed-entropy penalty. These are untested here.
