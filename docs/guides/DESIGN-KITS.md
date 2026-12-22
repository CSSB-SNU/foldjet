# Design models against Anthropic's optimization kits

Setup for the design side of the comparison the folding side already has (`BENCHMARK-5I28.md`): FoldJet's design models against the
inference-optimization kits of [`uplifting-biomolecular-modeling`](https://github.com/anthropics/uplifting-biomolecular-modeling)
(pinned `f4f62fa6`, 36 kits, modes `off` = stock, `exact` = identical outputs faster, `fast` = small documented differences faster, `big` = lowest memory;
tree at `~/foldforge-scratch/anthropic-upm`, README there). This page is the **map** (which FoldJet design model has which kit) and the
**per-kit how-to-run** for the kits set up by `tools/design_measure/kits/<kit>.py`. Numbers on this page are SMOKE runs of the setup, not the
benchmark campaign.

## FoldJet design model -> kit

All 16 in-scope design models. "Kit" is the directory in the kit tree; the runner column says where the comparison is set up.

| # | FoldJet design model | Kit | Runner | Comparable? |
|---|---|---|---|---|
| 1 | rfd4 / Proteina | none. `rfdiffusion3` is RFdiffusion**3** (foundry), not RFD4; `complexa` is Proteina-**Complexa** binder generation, not Proteina. Both kits exist, are out of the design scope list and are not set up. | - | no |
| 2 | ProteinMPNN | `proteinmpnn` (stock `8907e667`, weight sets `vanilla`, `soluble`) | agent B (`proteinmpnn.py`; RTX 5090 / A5000) | yes |
| 3 | LigandMPNN | none (the `proteinmpnn` kit ships the vanilla and soluble ProteinMPNN weights only, no ligand context model) | - | no |
| 4 | BindCraft | `colabdesign` (BindCraft has no kit of its own; ColabDesign 1.1.3 `e31a56fe` is its engine, the kit times BindCraft's `binder_hallucination` at `efb5bfeb`) | `colabdesign.py` (this page) | yes, same loop (see incomparabilities) |
| 5 | BindCraft2 | none (BindCraft2 is not in the kit tree; the `colabdesign` kit is BindCraft v1's step: different losses and settings) | - | no |
| 6 | BoltzGen | `boltzgen` (stock 0.3.2, `boltzgen run`) | agent A (`boltzgen.py`) | yes |
| 7 | PXDesign | `pxdesign` (commit `f7884413`, `pxdesign infer`) | agent A (`pxdesign.py`) | yes |
| 8 | BoltzDesign1 | none. `boltz2` is the Boltz-2 *predictor* kit; BoltzDesign1 hallucinates through Boltz-1 and the loop is its own, so a predictor kit is not a fair comparison. The Boltz-2 hallucination loop that does have a kit is `mosaic` (row 13). | - | no |
| 9 | AlphaProtein-novo | none | - | no |
| 10 | ESM-IF1 | `esm_if1` (fair-esm 2.0.1 `2b369911`, `sample_sequences.py`) | agent B (`esm_if1.py`) | yes |
| 11 | ESM3 | none. `esmc` is ESM C (embedding model), not ESM3 generation | - | no |
| 12 | ef2inv | `ef2inv` (ESM cookbook `binder_design.py`, ESMFold2 + ESM-C, esm 3.4.0) | agent A (`ef2inv.py`) | yes |
| 13 | Mosaic | `mosaic` (escalante-bio `70fec525`, Boltz-2 through `joltz`) | `mosaic.py` (this page); FoldJet side pending kw-mos | kit side ready |
| 14 | ColabDesign | `colabdesign` (as row 4: the same kit serves both) | `colabdesign.py` | yes |
| 15 | Caliby | `caliby` (stock 0.1, `sample` / `ensemble_sample`) | agent B (`caliby.py`; RTX 5090 / A5000) | yes |
| 16 | Genie3 | `genie3` (commit `d77ae5ac`, `genie3 generate`) | `genie3.py` (this page); FoldJet side pending kw-gen3 merge | kit side ready |

Kits that exist in the tree for models outside the in-scope list (`rfdiffusion1`, `rfdiffusion3`, `complexa`, `af2ig`) are **not set up** (user scope).
Other kits that serve a design-adjacent *predictor* (`boltz2`, `esmfold2`, `esmc`) are not used as stand-ins, because the design model's own loop is what the
comparison is about.

## Common machinery

* Install: private, `chmod 700`, outside git, under `~/kitenv/<kit>/` (a copy of the kit and `common/`, its venv/conda env, caches, weights). Script:
  `tools/design_measure/kits/install_kit.sh <kit>` (run through sbatch, CPU only; route C of the kit's `STOCK.md`). Weights come from the kit's own
  downloader (`run.sh install --weights DIR`, digest-checked) and are never copied into git or redistributed.
* All three kits of this page pin CUDA-12 stacks (`colabdesign`: jax 0.6.0 + CUDA 12.9 libraries from the conda lock, `mosaic`: jax 0.10.2 + CUDA 12.8/12.9 wheels,
  `genie3`: torch 2.7.1+cu126), so this cluster's driver 575 (CUDA <= 12.9) runs them **without any substitution of the pins**.
* One runner per kit: `tools/design_measure/kits/<kit>.py`, driven by `job.sbatch` (one H100, <= 25 min). It runs the kit's documented command per mode
  and the FoldJet command on the same input, measures with `tools/design_measure/window.py` (steady window and whole command, 100 ms `nvidia-smi`),
  and appends one JSON line per run to `~/kitcmp/<kit>.jsonl`:
  `{"kit","mode","model","input","n","wall_s","per_design_s","steady","whole","backend_line","env","notes"}`.
* Warm timing: the first design of a process / mode (compile) is dropped, and the second too when at least 3 repetitions exist. A smoke run uses 2-3
  repetitions and says SMOKE in `notes`.
* The kit's `ACTIVE` line is stored as `backend_line` for the kit rows; the FoldJet rows store FoldJet's own backend line.
* Non-commercial terms are printed at the start of every runner (AlphaFold parameters CC BY 4.0, etc.).

## colabdesign (BindCraft and ColabDesign rows)

**Kit.** `~/kitenv/colabdesign` (conda env from the kit's `conda-linux-64.lock`, micromamba 2.1.1 sha-checked; ColabDesign 1.1.3 `e31a56fe`,
jax 0.6.0 + jax-cuda12 plugin, Python 3.10; AlphaFold-Multimer v3 parameters fetched by the kit's installer into `~/kitenv/colabdesign/weights`, sha256 =
`PINS.json`; BindCraft's `dssp` fetched and checked). No pin deviates (CUDA 12.9 libraries, driver 575 is enough).

**Run.**

```bash
sbatch -J kitC_cd --export=ALL,KIT=colabdesign,ARGS="--modes off,exact,fast --n 5 --foldjet" tools/design_measure/kits/job.sbatch   # one H100, <= 25 min: split modes over jobs when n is large
```

`off` compiles ~2 min in *every* process, so a job holds about two `off` trajectories; put `exact` / `fast` in their own job.

**Input (both arms).** BindCraft's bundled `PDL1.pdb` (chain A, no hotspot), a 65-residue binder, seed `s`, `default_4stage_multimer.json` (140 steps in four
stages), the five multimer-v3 parameter sets, one design per trajectory, no redesign / relax / filter stages (the kit times `binder_hallucination`; FoldJet's
`design hallucinate bindcraft` has the same scope).

**What is timed.** Kit arm: `run.sh design --mode M`, one fresh process per design (the kit's documented call), the trajectory seconds the kit prints
(`[run] ... total`), its steady s/step and its whole-command wall. FoldJet arm: one `foldjet design hallucinate bindcraft --num-designs n` process (`design seconds`).
Because one kit process holds one trajectory, the kit's gain on a single trajectory is mostly the removed compile and trace (README "Cold start"); the s/step column is
the like-for-like number, the whole-command wall is the like-for-like number for "one design per process".

**Known incomparabilities.**

* JAX/Haiku (kit) against PyTorch + engine kernels (FoldJet) on the same parameters: float32 round-off on every loss (docs/guides/DESIGN.md "Checked"), not bit identity.
* Trajectories can end early at BindCraft's pLDDT gates (`terminate=terminated:<gate>`), and the two stacks can take different branches at a gate: compare s/step and
  steps, not only seconds per design. `notes` carries both.
* `fast` is bf16 re-associated and its documented differences can flip an acceptance filter; compare acceptance rates over several seeds for quality, not a single run.
* The hotspot is left off on both arms (FoldJet's `bindcraft` row takes none on the command line).
* BindCraft's `optimise_beta` DSSP branch is not reproduced by FoldJet (docs/guides/DESIGN.md), so a trajectory that enters it differs in work.

## mosaic

**Kit.** `~/kitenv/mosaic` (uv Python 3.12.1 venv from the kit's lock, jax 0.10.2 + CUDA 12 plugin, torch 2.7.1+cpu; `mosaic` `70fec525`, `joltz` `ed0f0425`,
`boltz` fork `1acc397b`; Boltz-2 weights + CCD through the kit's downloader into `~/kitenv/mosaic/weights`, sha-checked). No pin deviates.

**Run.**

```bash
sbatch -J kitC_mos --export=ALL,KIT=mosaic,ARGS="--modes off,fast --n 3" tools/design_measure/kits/job.sbatch
sbatch -J kitC_mosx --export=ALL,KIT=mosaic,ARGS="--modes exact --warm-exact --n 3" tools/design_measure/kits/job.sbatch   # exact needs `run.sh warm` once per shape (~8 min)
```

**Input.** The kit's public example: barstar (1BRS chain D, 89-aa SEQRES), an 80-residue binder, single-sequence, seed `s`, the notebook recipe (75 + 50 simplex-APGM
steps, `2 BinderTargetContact + WithinBinderContact + 5 ProteinMPNN-recovery`, Boltz-2 with 1 recycle and 25 sampling steps). The same 1BRS.pdb (sha256 pinned by the
kit) is the FoldJet target (chain D has 87 resolved residues in the file).

**FoldJet side: pending.** `foldjet design hallucinate mosaic` is being ported (agent kw-mos). `mosaic.py --foldjet` writes a `mode=foldjet` row with
`notes.status = pending` until `SETUPS` has a `mosaic` row in the tree, then runs `design hallucinate mosaic --target 1BRS.pdb --chain D --binder-length 80 --recycles 1`
with the converted Boltz-2 weights (`FJ_BOLTZ2_WEIGHTS`, default `~/kitenv/mosaic/fj_weights/boltz2.miniworld.pt`, made privately with `foldjet weights download boltz2; convert boltz2`).

**Known incomparabilities.** JAX (kit) against PyTorch (FoldJet) Boltz-2; the kit's ProteinMPNN term runs in JAX; the 2-residue difference between SEQRES and the PDB
chain; the recipe's loss and optimiser are re-implemented on the FoldJet side (check `docs/guides/DESIGN.md` of the kw-mos branch once merged for the exact scope);
`fast` is TF32/bf16 re-associated, `exact` is stock arithmetic after a warm-up.

## genie3

**Kit.** `~/kitenv/genie3` (uv Python 3.10 venv from the kit's lock, torch 2.7.1+cu126, triton 3.3.1, stock Genie 3 `d77ae5ac` as the editable checkout `src/genie3`;
weights `yeqinglin/genie3` v1 via the kit's downloader into `~/kitenv/genie3/weights/pretrained/v1`, sha256 pinned). No pin deviates (CUDA 12.6 wheels run on driver 575).

**Run.**

```bash
sbatch -J kitC_g3 --export=ALL,KIT=genie3,ARGS="--modes off,exact,fast --n 16 --reps 3 --length 100 --foldjet" tools/design_measure/kits/job.sbatch
# FoldJet's genie3 CLI is on agent kw-gen3's branch until merged: FJ_WT=<that worktree> points the runner at it (smoke only)
```

**Input.** Unconditional generation (`examples/unconditional/experiment.yaml` with one length, default 100, and `n_sample = n`): `n` designs in one batch (kit
`--batch_size n`, FoldJet `--num n`), seed 0, DDIM sampler at the release's settings (100 sampled steps, eta 1, direction scale 0.8). The kit's own conditional
examples (binder design, motif scaffolding) have no FoldJet counterpart: FoldJet's Genie 3 is unconditional only.

**What is timed.** Kit arm: `run.sh design --mode M` per pass, `sampling_loop_s / n_designs` from the kit's `timings.json` (`off` writes none: its figure is
`ready t / n` and the row says so); the `fast` kit compiles per new length and batch size (first pass dropped). FoldJet arm: `design seconds` / n.

**Known incomparabilities.** The release builds the pair-quaternion feature with `torch.linalg.eigh`, whose eigenvector sign is arbitrary; FoldJet's default is a
canonical-sign closed form (same quality statistics, different samples; `quaternion_sign="eigh"` reproduces the release, library only). Kit `exact` is byte-identical to
`off` at equal batch size; FoldJet is compared by distribution, not by file. TF32/bf16 in kit `fast`; FoldJet's TriMul is its fp32 reference backend for this model.

## Smoke results (SETUP CHECK, not benchmark numbers)

H100 80 GB (driver 575.51.03), 2 repetitions (3 for genie3), cold repetition first. `steady` / `whole` = `window.py` on a 100 ms `nvidia-smi` log of the whole
command. Rows: `~/kit-results/<kit>.jsonl`; logs `~/kitcmp/work_<kit>/`. Kit `ACTIVE` lines are in the rows' `backend_line`.

**colabdesign** (PD-L1 chain A, binder 65, 125 graded steps per kit trajectory, `terminate=complete` on both kit seeds):

| arm / mode | steady s/step | first calls (compile + trace) s | trajectory s (rep 0 / rep 1) | command wall s | steady util % | whole util % |
|---|---|---|---|---|---|---|
| kit `off` | 0.330 / 0.328 | 130.0 / 116.5 | 208.2 / 182.5 | 260.7 / 187.1 | 88.9 / 89.5 | 15.0 / 20.9 |
| kit `exact` | 0.309 / 0.306 | 114.8 / 12.1 | 174.2 / 69.3 | 181.1 / 73.9 | 94.3 / 95.0 | 21.5 / 52.5 |
| kit `fast` | 0.207 / 0.203 | 128.3 / 23.1 | 172.6 / 66.8 | 177.9 / 72.1 | 87.9 / 91.1 | 13.6 / 33.7 |
| FoldJet `bindcraft` (one process, 2 designs) | not comparable, see below | - | 12.2 / 12.1 | 45.4 (both) | 99.6 | 54.5 |

FoldJet's two trajectories ended at BindCraft's first pLDDT gate (50 steps, `Trajectory_logits_pLDDT`, pLDDT 0.26 / 0.52), the kit's two seeds passed it (125 steps):
the work is **not equal** in this smoke. The runner records steps, termination and s/step of the FoldJet arm in `notes`, and the final comparison has to use equal-work
designs (more seeds, s/step) - open item. The kit's `off` row has `per_design_s: null` (the `[run]` line parser was fixed after that job; the values above are read from its logs).

**mosaic** (barstar, binder 80, 75 + 50 steps + refold; one process per design):

| arm / mode | design + refold s (rep 0 / rep 1) | steady s/step | command wall s | steady util % | whole util % |
|---|---|---|---|---|---|
| kit `off` | 309.8 / 310.1 (compiles in every process) | 0.603 / 0.607 | 493.8 / 365.7 | 67.8 / 66.6 | 15.4 / 20.9 |
| kit `exact` (after `warm`, 714 s once) | 136.2 / 84.0 | 0.605 / 0.603 | 168.9 / 110.3 | 97.3 / 97.5 | 44.1 / 67.4 |
| kit `fast` | 76.8 / 50.9 | 0.304 / 0.302 | 108.0 / 80.7 | 95.7 / 95.6 | 34.0 / 45.5 |
| FoldJet `mosaic` | pending (kw-mos) | | | | |

**genie3** (unconditional, L = 100, 16 designs per batch; `per_design_s` = wall / 16 on both arms):

| arm / mode | command wall s (3 reps) | wall / design s | kit-internal sampling s / design | steady util % | whole util % |
|---|---|---|---|---|---|
| kit `off` | 51.3 / 48.6 / 48.8 | 3.0 | 2.9 - 3.1 (`ready t / n`) | n/a (never 5 samples >= 90 %) | 33 - 35 |
| kit `exact` | 28.7 / 29.1 / 29.2 | 1.8 | 0.995 | 100.0 | 50 - 51 |
| kit `fast` | 26.8 / 24.1 / 24.3 | 1.5 | 0.757 / 0.624 / 0.634 | 98.9 | 7.4 - 8.6 |
| FoldJet `design generate genie3` | 13.1 / 12.9 / 12.8 | 0.81 | not printed by the CLI | 99.8 - 100.0 | 61.8 - 63.8 |

(The kit rows' whole util is low because the kit's own start-up and model set-up are in the window; FoldJet's command has a short start-up.)

## Engine / FoldJet gaps found

* `foldjet design generate ...` prints no per-design seconds or timing marks (`design hallucinate` has `FOLDJET_DESIGN_TIMINGS`), so a generate row can only be timed by command wall.
* FoldJet BindCraft can only be run with the `bc-probe` environment (`ml_collections` is missing from `~/foldjet/.pixi/envs/default`); the runner uses the one `meas2/bc2.sbatch` used.
* No FoldJet BindCraft option makes both arms do equal work (no `--no-gate` / fixed step count).
