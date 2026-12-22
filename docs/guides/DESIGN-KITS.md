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

SECTIONS_PLACEHOLDER
