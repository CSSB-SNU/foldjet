# Design kits: FoldJet against Anthropic's optimization kits

Setup of the speed comparison between `foldjet design ...` and the Anthropic kits
(`github.com/anthropics/uplifting-biomolecular-modeling`, pinned `f4f62fa6`; tree at `~/foldforge-scratch/anthropic-upm`, README there explains
the modes `off` = stock, `exact` = identical outputs, `fast` = small numeric differences, `big` = lowest memory). This page covers the kits
`boltzgen`, `pxdesign` and `ef2inv`; the runners live in `tools/design_measure/kits/<kit>.py` and share `tools/design_measure/kits/common.py`.
Numbers in this file are **SMOKE** runs (setup checks, one repeat, small input), never final numbers.

## Machinery

* Every runner is **stdlib only**, started inside ONE `sbatch` H100 job (`-p h100 --qos=normal_h100 --gres=gpu:h100:1 --time=00:25:00
  --cpus-per-task=6 --mem=64G`); it starts the kit and the FoldJet command as subprocesses, each under an `nvidia-smi` 100 ms sampler, and
  reads the steady window with `tools/design_measure/window.py` (never edited): `steady` = mean over the first-to-last busy-run window,
  `whole` = command start to end.
* `common.py` API: `run_kit_command`, `run_foldjet_command`, `measure_window`, `write_row`, `results_path` (+ `row_from_run`, `warm_median`).
  One JSON line per run goes to `$HOME/kit-results/<kit>.jsonl` with the keys `kit, arm, mode, model, input, n, wall_s, per_design_s, steady,
  whole, backend_line, env, notes` (`arm` = `kit` or `foldjet`; the FoldJet arm has `mode = "foldjet"`; `backend_line` = the kit's `ACTIVE`
  line / FoldJet's backend line; extra keys `rc, rep, tag, log, window_s`).
* Final numbers: >= 5 repeats per arm in separate processes, drop cold + 2nd, median and spread (`common.warm_median`). A shared node is noisy:
  alternate arms, repeat on a quiet moment.
* Private installs under `~/kitenv/<kit>` (chmod 700, outside git): `build_kit.sh KIT` builds the venv from the kit's own `requirements.lock` and
  fetches the weights with the kit's own downloader (`run.sh install --weights`); caches are under the same directory, nothing is written to
  `~/.cache`. Weights are never copied into a repository or redistributed; use is non-commercial research only (BoltzGen: MIT code, weights
  as upstream licenses them; PXDesign: Apache-2.0 code, weights per release; ESMFold2 / ESM-C: the Biohub / EvolutionaryScale licences, see the
  kit's `STOCK.md`).
* The cluster driver is 575 (CUDA <= 12.9). The cu130 kits (BoltzGen) run inside the forward-compat container wrapper that the folding side
  built (`~/foldforge-scratch/anthropic-kits/cu130run.sh`: Ubuntu 22.04 + CUDA 13.0 compat libcuda), which keeps the kit's pinned wheels
  unchanged. Compute nodes have internet (checked with a 5 minute job); the PXDesign checkpoint host (`pxdesign.tos-cn-beijing.volces.com`)
  served ~50 KB/s, so its files were copied from the existing private download and **verified against the kit's sha256 pins** by
  `run.sh install` (7/7 digests match).

## BoltzGen (`kits/boltzgen.py`)

```bash
sbatch -J kitA_bg --export=ALL run_kit.sbatch   # with KIT=boltzgen ARGS="--modes off,exact,fast --arms kit,foldjet --n 8 --reps 5 --tag final"
python tools/design_measure/kits/boltzgen.py --modes off,exact,fast,big --arms kit,foldjet --n 8 --reps 5 --tag final   # inside the job
```

* **Kit:** `~/kitenv/upm/boltzgen` + `~/kitenv/boltzgen/venv` (boltzgen 0.3.2 wheel, torch 2.13.0+cu130, cuEquivariance 0.11.1, python 3.11.5, the
  lock verbatim, no deviation), run under the cu130 forward-compat container; weights `~/kitenv/boltzgen/weights` (6/6 sha256 pins OK,
  fetched by the kit's downloader). `run.sh design --config h100 --mode M <spec> --output DIR --seed S --num_designs N
  --diffusion_batch_size N --budget N --steps design inverse_folding folding design_folding`.
* **FoldJet:** `fj_generate.py boltzgen S -- run <spec> ...` = `foldjet design generate boltzgen --seed S -- run ...` in upstream's env
  (`~/boltzgen-env`, boltzgen 0.3.2) with the same options and the same weights directory.
* **Same input:** spec `pdl1_ref.yaml` (PD-L1 IgV, binder `60..80`), N designs with diffusion batch N (the kit's `exact`/`fast` need >= 2),
  `--budget N`, the four GPU steps (`analysis` and `filtering` are CPU steps; the pinned 0.3.2 has no `esmfold2_metrics` option, so the
  analysis step is not part of either arm), one seed.
* **Incomparabilities:** the kit's `off` runs one clean subprocess per pipeline step with seed `S + i` per step, FoldJet one process with one
  seed; `fast` uses TF32/bf16 levers where FoldJet's trunk keeps its own precision rules (fp32 pair-bias logits); the kit pins CUDA 13 / torch
  2.13, the FoldJet arm runs upstream's older env on the CUDA 12 engine kernels; `--budget` and `filtering` do not decide GPU work here.
  FoldJet's BoltzGen inference util work is frozen (glue only).

## PXDesign (`kits/pxdesign.py`)

* **Kit:** `~/kitenv/pxdesign/venv` (route C; torch 2.3.1+cu121, protenix v0.5.0+pxd `d18aa1da`, pxdesign `f7884413`, the lock verbatim),
  `run.sh design --config h100 --mode M -i <yaml> -o DIR --seeds S --N_sample N --N_step 200 --dtype bf16 ...`. The LayerNorm CUDA extension
  is built at first use with the cluster's nvcc 12.9 (**deviation**, pin 12.1; same CUDA major). Weights: `~/kitenv/pxdesign/weights`
  (the kit's downloader ran at ~50 KB/s from the checkpoint host, so the files were copied from the earlier private download and
  `run.sh install` hash-checked 7/7 against the kit pins).
* **FoldJet:** `fj_generate.py pxdesign S -- infer ...` = `foldjet design generate pxdesign --seed S -- infer ...` in `~/pxdesign-env`.
* **Same input:** `examples/PDL1_quick_start.yaml` of the upstream checkout (cwd, relative paths in the yaml), `--dtype bf16 --N_sample N
  --N_step 200 --sample_diffusion_chunk_size N --seeds 101`, the kit's checkpoint and CCD cache for both arms.
* **Incomparabilities:** kit `fast` turns TF32 matmuls on (FoldJet runs bf16 blocks of the engine; stock `--dtype bf16` in both); the kit's
  `big` splits the pair plane for memory, not speed; each call pays checkpoint load + featurisation in every mode, so short runs (small N)
  are dominated by it - use the diffusion-loop time or N >= 16 for the speed statement.

## ef2inv (`kits/ef2inv.py`)

* **Kit:** `~/kitenv/ef2inv/venv` (python 3.12.14, torch 2.11.0+cu128, esm 3.4.0 `d0207ea3` editable, Biohub transformers fork `ef32577f`,
  flash-attn 2.8.3 and transformer-engine 2.15.0+42b8400 built from source with nvcc 12.9 (**deviation**, pin 12.8.1, `build_wheels.sh --jobs 6`).
  `run.sh design --config h100 --mode M --target-name pd-l1 --binder-len 80 --seed S --out DIR`.
* **FoldJet:** `foldjet design hallucinate ef2inv --target PDL1_IgV_Q9NZQ7_18-132.pdb --chain A --binder-length 80 --weights
  esmfold2_fast.miniworld.pt --esmc ~/esmc-6b --ccd ccd.pkl --out DIR --num-designs 1 --seed S`.
* **Same input:** target PD-L1 IgV (115 aa; the kit's preset `pd-l1` is the sequence of the pdb FoldJet reads), binder length 80, 150 design
  steps (the cookbook's `STEPS`; FoldJet's ef2inv schedule), one design, seed 0.
* **Incomparabilities (large):** (1) the checkpoints differ: the kit folds with the cookbook's inversion models (Biohub ESMFold2 releases,
  48-block trunk, ~28 GB) and runs hero critics (iPTM folds) at the end; FoldJet runs the converted `esmfold2-fast` weights (24-block family)
  and a distogram-only loop, no critic folds, no ptm/iptm columns. (2) therefore wall rows are not like for like: the comparable number is the
  design **loop time per step** (`loop_per_step_s`: kit `steps.jsonl`, FoldJet `summary.csv`), reported next to the wall. (3) kit `fast` runs a
  bf16 confidence head. FoldJet itself states no upstream-vs-FoldJet baseline for ef2inv for the same reason.


## SMOKE status (2026-12-22/23, one repeat, small input; NOT final numbers)

| kit | arm | result |
|---|---|---|
| boltzgen | kit off / fast (N=4, 4 steps) | ran rc=0: wall 315 s (cold) / 124 s; fast ACTIVE line in `~/kit-results/boltzgen.jsonl` |
| boltzgen | FoldJet | FAILS rc=1: circular import in boltzgen 0.3.2 `data.write.mmcif` (`is_fake_or_mask_atom_name`) when the pinned 0.3.2 package is put first on PYTHONPATH (FoldJet's patched modules expect the newer upstream main in `~/boltzgen-env`, which in turn cannot parse the PDB spec: `KeyError 'Axp'`). Open: use a CIF spec (e.g. upstream `1g13prot.yaml`) for both arms. |
| pxdesign | kit off / fast (N=4) | ran rc=0: wall 424 s (cold, LayerNorm ext build) / 50 s; whole util 1-4 % (load dominated; use N >= 16 for final) |
| pxdesign | FoldJet | ran rc=0: wall 12.0 s, steady 100 %, backends all cuda |
| ef2inv | kit off | ran rc=0: wall 353 s, steady 55.8 %, whole 21 %; `loop_s` not parsed (steps.jsonl absent: parse run.json/trajectory) |
| ef2inv | kit fast | FAILS rc=245: process died with signal 11 (EXIT rc=-11, evidence=partial) in a fused kernel on this stack (nvcc 12.9 builds, driver 575) - not investigated |
| ef2inv | FoldJet | ran rc=0: wall 58 s, steady 99.9 %, loop 33.0 s |
