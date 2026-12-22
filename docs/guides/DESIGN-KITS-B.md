# Design kits, part B: ProteinMPNN, Caliby, ESM-IF1, ESM-C against the Anthropic optimisation kits

This is the part of the design-kit comparison (the repository `uplifting-biomolecular-modeling`, pinned `f4f62fa6`; kit modes
`off` = stock, `exact` = identical outputs, `fast` = small documented differences) that covers the MPNN family, Caliby, ESM-IF1 and ESM-C.
The generator kits (BoltzGen, PXDesign, EF2-inv, ...) are part A. **This is a setup**: every comparison runs end to end on a small
input and the rows below are **SMOKE, not final numbers** (3 repeats, one process each; final rows need >= 5 repeats, cold + 2nd dropped).

Common to all four runners (`tools/design_measure/kits/{proteinmpnn,caliby,esm_if1,esmc}.py`, shared loop `_arms.py`, shared plumbing
`common.py` of part A):

* one process per repeat, each under a 100 ms `nvidia-smi` sampler; the row's `wall_s` is the **median wall of the warm repeats** of the whole
  command (interpreter, imports, weights, work: both arms pay their own start-up, nothing is subtracted), `steady` / `whole` come from
  `tools/design_measure/window.py` (never edited) on the repeat nearest that median. `steady` is `null` when no 0.5 s busy run exists
  (a command of a few seconds on a small input, honestly not measurable).
* one JSON line per arm and mode in `$HOME/kit-results/<kit>.jsonl` with the schema of `common.py` (`kit, arm, mode, model, input, n, wall_s,
  per_design_s, steady, whole, backend_line, env, notes`); `backend_line` is the kit's `ACTIVE` / `NOT ACTIVE` line or FoldJet's backend line.
  A kit that refuses a mode (exit 3) or fails writes a row with the log tail, never a silent skip. A FoldJet arm that cannot be built yet is a
  `PENDING` row with the reason.
* `--dry-run` prints the exact command lines; `--modes`, `--arms`, `--reps`, `--n`, `--tag` (`smoke` rows say SMOKE in the notes).
* kit weights come from each kit's own downloader (`run.sh install --weights DIR`) into the private `~/kitenv/weights` (mode 700, outside git,
  never copied or committed); non-commercial / licence terms of the weights stay with their providers (ESM-IF1 and ESM C: MIT + the provider's
  acceptable-use policy; ProteinMPNN: MIT; Caliby: the kit's `THIRD_PARTY_NOTICES.md`).
* private installs live in `~/kitenv/<kit>-venv` (never the shared pixi env); the kit trees are copied to `~/kitenv/anthropic` because
  `run.sh install` installs editable.

## ProteinMPNN (`proteinmpnn.py`) — RTX 5090 (cssb-rtx) and A5000 (cssb)

Input: a directory of PDB files (`--input-dir`, default `~/kitenv/inputs/mpnn_set` = 1BC8, 4GYT, 5L33, 6MRR; `mpnn_big` holds 2GFB, 3464 residues),
`--n` sequences per backbone (default 8) at `--temperature` 0.1, seed 37 (never 0: upstream reads 0 as "random").

| arm | command |
|---|---|
| kit `off` / `exact` | `run.sh design --config a100 --mode M --input DIR --out OUT --seed 37 --num_seq_per_target N --batch_size N --sampling_temp 0.1` |
| kit `exact_nohybrid` | the same with `--hybrid_gemm 0` (see below) |
| FoldJet | `foldjet design sample --input DIR --out-dir OUT --checkpoint v_48_020.pt --num N --temperature 0.1 --seed 37 --backend triton` |

Both read the same `v_48_020.pt` (the kit's clone of dauparas/ProteinMPNN at `8907e667`; FoldJet is pointed at it with `--checkpoint`).
Setup: `run.sh install --weights ~/kitenv/ProteinMPNN` (clone + digest check), then the runner.

Known incomparabilities:

* **The kit has no 5090 / A5000 config** (`configs/` ships h100, a100, h200): `--config a100` is used and the `ACTIVE` line says `match=no`
  (reported by the kit, never a refusal).
* **Torch on the 5090.** The kit pins torch 2.5.1+cu124 / triton 3.1.0; an RTX 5090 (sm_120) needs a CUDA >= 12.8 build, so the 5090 venv has
  torch 2.13.0+cu129 / triton 3.7.1 (the other pins as locked). The A5000 venv is the lock as pinned (cu124).
* **`exact` is refused on the 5090**: the start-up probe `hybrid_gemm` finds the batched GEMM not bit-identical to stock there
  (max|d| 1.37e-6) and exits 3 (`NOT ACTIVE ... hybrid_gemm: PROBE FAIL`). That is a result. The kit's own documented way round is
  `--hybrid_gemm 0` (the line without that one optimisation, named `opted_out=hybrid_gemm`); it is the separate mode `exact_nohybrid`
  and is not the kit's `exact`.
* **Numerics and RNG.** The kit `exact` reproduces stock's `.fa` byte for byte (fp32); FoldJet's decoder runs bf16 autocast with its own RNG stream
  (decoding orders from `--seed`, draws on the card), so sequences differ by design; compare speed, not sequences.
* **Batching.** The kit designs 16 backbones per forward pass (`--bb_batch`); FoldJet batches the backbones of one 64-residue bucket
  (`--batch-size 0` = about 256 sequences). Neither is forced to the other's value.
* **Small input.** The whole 4-backbone command is a few seconds and is dominated by start-up (the kit documents about 3.5 s); the speed gain
  shows over many backbones per call, so final rows use a directory of dozens of backbones.

## Caliby (`caliby.py`) — RTX 5090 and A5000

The FoldJet arm is `foldjet design sample STRUCTURE --model caliby --checkpoint caliby.ckpt --num N --seed S --out-dir OUT` (the native port merged in
`design`: 500 sweeps, temperature 0.01, low-complexity penalty, the defaults of both sides) on the same input and seed, with the kit's own
`caliby.ckpt`. `ensemble32` has no FoldJet counterpart (the 32 Protpardelle-1c conformers): that row is `PENDING` with the reason; compare `single`.
`--n` sequences per backbone, same seed).

Input: the PDB entry the kit ships (`opt/forward/xattempt_addon/tests/public_inputs/7xhz.cif`, `--input` for another), `--n` sequences,
`--variant single` (kit modes `off`, `fast`) or `ensemble32` (modes `off`, `exact`). Kit line: `run.sh design --config a100 --mode M --variant V
--input X --out_dir OUT --num_seqs_per_pdb N --batch_size 16 --seed 37`. The kit writes `timing.json` (`clean_s`, `model_load_s`, `design_call_s`,
`total_s`); the row quotes it in the notes, because a single small input is mostly upstream's cleaning and model load in every mode: the
comparison that matters is `design_call_s`, and final rows use a directory of many backbones.

Known incomparabilities: the 5090 venv has torch 2.13.0+cu129 / triton 3.7.1 instead of the lock's 2.6.0+cu124 / 3.2.0 (sm_120); no 5090 / A5000
config (`--config a100`, `MISMATCH` printed by the kit); `fast` has small documented numeric differences from stock.

## ESM-IF1 (`esm_if1.py`) — H100

Input: upstream's example `5YH2.pdb` chain C (extracted from the kit's own `stock/fair-esm-2b369911.tar.gz`), `--n` samples (default 64) at
temperature 1.0, one process per repeat.

| arm | command |
|---|---|
| kit `off` | `run.sh design --mode off 5YH2.pdb --chain C --temperature 1.0 --num-samples N --outpath OUT` (stock `sample_sequences.py`, unseeded) |
| kit `fast` | the same with `--seed 37 --batch_size 64` (one process, model loaded once, batched seeded sampling) |
| FoldJet | `foldjet design sample esmif1 5YH2.pdb --checkpoint esm_if1_gvp4_t16_142M_UR50.pt --chain C --num N --temperature 1.0 --seed 37 --precision fp32` |

Both arms use the same checkpoint file (the kit's `install --weights` download, digest-checked against `stock/PINS.json`). Precision is fp32 with
TF32 off on all three (the kit's stated numerics; FoldJet `--precision fp32`). Known incomparabilities: the three RNG streams differ (stock
unseeded one-sequence-per-forward; kit `fast` same distribution, other draws; FoldJet its own Gumbel stream) so sequences differ and only speed is
compared; torch 2.4.0+cu121 in the kit venv, the FoldJet pixi env elsewhere.

## ESM-C (`esmc.py`, `esmc_driver.py`) — H100

ESM-C has no inference command; the comparable op is **one masked-LM forward of a batch** (`--batch` 8 x `--length` 256 + cls/eos tokens, the
same random amino-acid ids on both arms from `--seed`), bf16, `inference_mode`, warm, `--fwd-reps` calls in one process; the row's
`per_design_s` is the warm median forward / batch, `wall_s` the whole process (import, weights, loop), the notes carry cold / min / max / tok/s / peak.

* kit `off` = `ESMC_OPT` unset (stock `ESMC.from_pretrained(esmc_<v>)`, `client.model(...)` under bf16 autocast); kit `exact` = `ESMC_OPT=exact`.
  The kit's stack is CUDA 13 (torch 2.11.0+cu130); the cluster driver is 575 (CUDA <= 12.9), so the kit arm runs inside the existing Ubuntu 22.04
  container with CUDA 13 forward-compat libcuda (`~/kitenv/cu130run.sh`, a copy of the folding side's wrapper that also passes `ESMC_*` and `KIT_*`).
* FoldJet = `foldjet.modules.language_model.load_esmc_masked_lm(path, cuda, bf16)`, the vendored Biohub ESMC that ef2inv's pseudo-perplexity
  term drives. Its weights are the user's own HF-layout copy of the same release (`~/esmc-6b`); the kit arm reads its private downloaded snapshot.
  The smoke variant is `600m` (kit downloader; FoldJet loads the same snapshot with `--fj-weights`), the real one `6b`.
* Incomparability: the kit's `exact` replaces the residual + LayerNorm and attention glue (`levers_applied=pipe,fused` on the `APPLIED` line);
  FoldJet's op is the vendored model with its own backends; only the forward is compared, not the pseudo-perplexity loss or the backward.

## Cards, drivers and shared-GPU caveats

* RTX 5090 box (`cssb-rtx`, driver 595, shared, no Slurm): every command through `~/mwe/gpu.sh` (16 GB RAM cap, lock). Other users' processes
  can run on the same card; `whole` / `steady` there include whatever else the card did, which is why final 5090 rows are repeated and
  the `nvidia-smi` memory / util at start are recorded.
* A5000 (`cssb`, Slurm `-p gpu --gres=gpu:A5000:1`, one job at a time).
* H100 (`-p h100 --qos=normal_h100`, driver 575).

## SMOKE results (setup run, 2026-12-22; **not final numbers**)

Three repeats per row (cold run dropped, median of the two warm ones), whole-command wall incl. start-up, one process per repeat. `n` = designs of the
row (ESM-C: sequences of the batch). Rows are the JSON lines in `$HOME/kit-results/{,5090/,a5000/}<kit>.jsonl`. `steady` is `-` when the command
has no 0.5 s busy run (it is too short on these inputs); the 5090 `whole` column is **not usable**: that card is shared and was at 50-70 % from other
users' work before any run started.

**ProteinMPNN, sample** (4 backbones 68-354 residues x 8 sequences, T 0.1, `--backend triton` for FoldJet)

| card | arm / mode | wall s | s per design | steady % | note |
|---|---|---|---|---|---|
| 5090 | kit `off` | 3.57 | 0.112 | 91 | `NOT ACTIVE: mode off (stock route)` (by design) |
| 5090 | kit `exact` | - | - | - | **exit 3**: `hybrid_gemm: PROBE FAIL (max|d| 1.37e-06)`, refused by name |
| 5090 | kit `exact_nohybrid` | 2.34 | 0.073 | 95 | `ACTIVE mode=exact ... opted_out=hybrid_gemm`; torch 2.13+cu129 |
| 5090 | FoldJet | 1.69 | 0.053 | - | `ProteinMPNN=triton` |
| A5000 | kit `off` | 6.56 | 0.205 | - | |
| A5000 | kit `exact` | - | - | - | **exit 3**: same probe, max|d| 1.07e-06 (torch 2.5.1+cu124 as pinned) |
| A5000 | kit `exact_nohybrid` | 5.05 | 0.158 | - | `ACTIVE ... opted_out=hybrid_gemm` |
| A5000 | FoldJet | 3.40 | 0.106 | - | |

**ProteinMPNN, score** (`--task score`, 16 decoding orders of the native sequences; 5090 only): kit `off` (stock `--score_only 1`) 2.70 s,
kit `exact` exit 3 (the kit does not implement `--score_only`: "run those with --mode off"), FoldJet `design score` 1.54 s.

**Caliby** (7xhz.cif, `single`, 8 sequences; the kit wall includes upstream's structure cleaning and model load, FoldJet's includes its own start-up)

| card | mode | wall s | `design_call_s` (kit timing.json) | `clean_s` | steady % |
|---|---|---|---|---|---|
| 5090 | kit `off` | 16.7 | 6.83 | 4.46 | 84 |
| 5090 | kit `fast` | 11.9 | 1.59 | 4.56 | - |
| A5000 | kit `off` | 37.5 | 14.76 | 10.51 | - |
| A5000 | kit `fast` | 25.8 | 3.76 | 10.53 | 97 |
| 5090 | FoldJet | 1.49 | (whole command) | - | - |
| A5000 | FoldJet | 3.10 | (whole command) | - | - |

**ESM-IF1** (H100, 5YH2 chain C, 64 samples, T 1.0, fp32)

| arm / mode | wall s | s per design | steady % | note |
|---|---|---|---|---|
| kit `off` | 132.9 | 2.08 | - | stock: one sequence per forward, unseeded |
| kit `fast` | 10.8 | 0.169 | 99.4 | `ACTIVE mode=fast route=kit levers_applied=batched_sampling batch_size=64 seed=37` |
| FoldJet | 4.60 | 0.072 | 100 | `esmif1: backends: decoding step=cuda (engine esm_if1_step kernels; Triton: none)`; the cold repeat (199 s) JIT-builds the engine's four ESM-IF1 CUDA extensions (no prebuilt cache in this environment) and is dropped |

**ESM-C** (H100, 600M, B 8 x L 256 + 2 tokens, bf16; `per_design_s` = warm forward / batch; kit weights = the pinned snapshot `a7e82012`, digest-checked)

| arm / mode | warm forward ms (median, min-max) | cold ms | tok/s | peak GiB | note |
|---|---|---|---|---|---|
| kit `off` | 24.70 (24.53-24.94) | 7434 | 83 546 | 2.2 | `ESMC_OPT` unset |
| kit `exact` | 9.01 (8.83-9.56) | 28 | 228 998 | 1.4 | `[esmc-opt] APPLIED model#1 variant=600m regime=b1 levers_applied=pipe,fused levers_fallback=none` |
| FoldJet | 9.87 (9.83-10.01) | cold 201 121 (JIT build of the engine's ESM-C glue extension) | 209 057 | 1.2 | `attn=sdpa`; bf16 weights from the same pinned snapshot; one repeat only (cold in-process, 20 forwards) |

Setup facts worth keeping (all of them are results, none was worked around silently):

* **Pinned ESM-C weights are no longer the default revision.** `biohub/ESMC-600M` was re-published upstream: the kit's own `install --weights`
  fetches the default revision (`45ba85f9`), compares it with the pin (`a7e82012`) and fails with exit 1 (`upstream re-published the repository`).
  The pinned revisions of 600M and 6B were fetched through the kit's own `weights.fetch` with only the hub call changed to `revision=<pinned commit>`
  (`~/kitenv/esmc_fetch_pinned.py`), and the kit's sha256 check passed for both (6B: 6/6 files). Run any ESM-C comparison with `HF_HUB_OFFLINE=1`.
* The kit's CUDA extension for ESM-C is built once for sm80 + sm90 into a private `HOME` (`~/kitenv/home/.cache/esmc_sdkfused`; the kit hard-codes
  `~/.cache`), under the CUDA-13 container; the Apptainer image cannot override `HOME`, so the runner exports it inside the command.
* The container needs a libstdc++ with `CXXABI_1.3.15` (`CU130_EXTRA_LD=~/foldforge-scratch/anthropic-kits/libstdcxx:...`), as for ESMFold2.
* Hugging Face's `hf_xet` downloader fails inside the container (no CA bundle): `HF_HUB_DISABLE_XET=1`.
* ESM-IF1 stock `off` costs 2 s per sample (one forward per sequence): final ESM-IF1 rows should use `--n 16` for `off` or accept the 2 min per repeat.

Not smoked, on purpose: ESM-C 6B (the weights are fetched and digest-checked, 25.4 GB in `~/kitenv/weights/esmc`; the runner takes `--variant 6b`, and a 6B
run needs its own 25-minute H100 job: three arms each load 25 GB), the kit `exact` of ProteinMPNN on either card (refused, above), Caliby `ensemble32`
(no FoldJet counterpart), `design score` on the A5000, and every row with >= 5 repeats (final numbers).
