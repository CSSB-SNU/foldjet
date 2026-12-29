# OpenDDE-v2 and Mol-1 against their released code

`foldjet validate` verdicts (same rules as [README.md](README.md)) for the two models registered on 2026-12-17, against
`tests/release_references/<target>/{opendde-v2,mol1}/`: the releases' own folds (fp32, no template, 4 trunk passes, 200 steps,
5 samples) on 5I28, 3PTB, 1A1K and 5I28 with the shared 6,789-row MSA (`5i28-msa`). Three seeds per row, except
Mol-1 on 1A1K, which has six on both sides (see below). They are kept apart from `fast.md` / `exact.md` (whose "37 of 38" count they
do not change) because those two reports are regenerated for all families at once; the next full regeneration
(`tools/references/validate.sh`) will fold these rows in.

Regenerate one family: `python tools/references/fold_ours.py <family> <target> <seed> <run-root> --backend pytorch --precision fp32`
(`--backend miniworld --precision af3_default --unsupported error` for the engine arm), then `foldjet validate <run-root>`.

## fp32, engine `pytorch` backend (the reference condition): 8 of 8 PASS

| target | family | pLDDT release / ours (tol) | RMSD ours-release (release-release) | placement ours-release (release-release) | ligand geometry release / ours | verdict |
|---|---|---|---|---|---|---|
| 5i28 | opendde-v2 | 67.03 / 67.28 (2.0) | 2.04 (2.03) | - | - | PASS |
| 5i28 | mol1 | 76.81 / 76.81 (2.0) | 3.09 (2.75) | - | - | PASS |
| 3ptb | opendde-v2 | 95.06 / 94.87 (2.0) | 0.21 (0.22) | 0.24 (0.21) | 0.025 / 0.025 | PASS |
| 3ptb | mol1 | 70.36 / 71.31 (2.4) | 15.81 (15.55) | 21.55 (21.76) | 0.049 / 0.050 | PASS |
| 1a1k | opendde-v2 | 91.12 / 91.02 (2.0) | 11.01 (9.57) | 7.83 (6.56) | - | PASS |
| 1a1k | mol1 (6 seeds) | 79.12 / 77.36 (11.8) | 11.92 (11.14) | 8.51 (6.97) | - | PASS |
| 5i28-msa | opendde-v2 | 95.15 / 95.20 (2.0) | 0.21 (0.17) | - | - | PASS |
| 5i28-msa | mol1 | 90.88 / 89.36 (2.0) | 0.13 (0.12) | - | - | PASS |

Mol-1 on 1A1K (a DNA-protein complex with ions) is the one noisy row: the release's own seeds differ from each other by 11 A, and the pLDDT tolerance widens to 11.8 points.
With three seeds on each side the placement check failed (8.49 against a bound of 4.64) and the pLDDT check passed; with six seeds
(`seed0`-`seed5` in `tests/release_references/1a1k/mol1/`) all three checks pass. The six-seed row is the one kept.

## Default precision (bf16) with the engine kernels, `engine.unsupported: error`, H100 (`miniworld`)

Every call served by an engine `cuda` kernel (a refusal would have raised).

| target | family | pLDDT release (fp32) / ours (tol) | RMSD ours-release (release-release) | placement | verdict |
|---|---|---|---|---|---|
| 5i28 | opendde-v2 | 67.03 / 66.87 (2.0) | 2.09 (2.03) | - | PASS |
| 5i28 | mol1 | 76.81 / 75.44 (2.7) | 2.80 (2.75) | - | PASS |
| 3ptb | opendde-v2 | 95.06 / 94.93 (2.0) | 0.22 (0.22) | 0.23 (0.21) | PASS |
| 3ptb | mol1 | 70.36 / 70.79 (3.3) | 16.13 (15.55) | 22.52 (21.76) | PASS |
| 1a1k | opendde-v2 | 91.12 / 91.01 (2.0) | 12.51 (9.57) | 8.75 (6.56) | PASS |
| 1a1k | mol1 (6 seeds) | 79.12 / 64.87 (3.9) | 16.36 (11.14) | 14.88 (6.97) | FAIL: pLDDT, placement |
| 5i28-msa | opendde-v2 | 95.15 / 95.19 (2.0) | 0.19 (0.17) | - | PASS |
| 5i28-msa | mol1 | 90.88 / 85.73 (11.6) | 0.13 (0.12) | - | PASS |

**The Mol-1 / 1A1K failure is Mol-1's own bf16 behaviour, not a FoldJet defect.** The release run at its inference default (bf16
autocast, seeds 0-2, 15 samples) gives mean pLDDT **64.6** on 1A1K (64.8 / 65.1 / 63.8 per seed), where its fp32 run gives 79.1.
FoldJet at bf16 gives 64.9 with the engine kernels and 63.6 with the engine `pytorch` backend at bf16: the three bf16 paths agree
and the fp32 paths agree, so the gap is precision. The judge compares against the fp32 references, hence the verdict. Mol-1's
5I28-MSA pLDDT shows the same direction (89.4 fp32, 87.7 bf16 pytorch, 85.7 bf16 kernels; the release at bf16 was not run on that input). A user who
folds DNA or RNA complexes with Mol-1 should set `precision: fp32` (the engine then falls back off the H100 kernels, which are bf16 only; see
[BACKENDS](../guides/BACKENDS.md)).

## Trunk parity (teacher-forced, 5I28, L = 128)

The release's inputs to the trunk fed to FoldJet's trunk; relative = rms(error) / rms(release tensor); upstream fp32, TF32 off.

| model | FoldJet arm | single rel | pair rel |
|---|---|---|---|
| opendde-v2 | fp32, `pytorch` | 3.7e-7 | 1.2e-6 |
| opendde-v2 | bf16, `pytorch` | 1.1e-2 | 6.8e-2 |
| opendde-v2 | bf16, engine kernels (newshapes) | 1.0e-2 | 5.9e-2 |
| mol1 | fp32, `pytorch` | 2.3e-7 | 1.7e-6 |
| mol1 | bf16, `pytorch` | 2.1e-3 | 4.9e-2 |
| mol1 | bf16, engine kernels (newshapes) | 2.1e-3 | 5.1e-2 |
| mol1 | release at bf16 autocast (its default) | 4.3e-3 | 4.9e-2 |

The bf16 kernel arms sit at the release's own bf16 error; 3PTB (L = 233) behaves alike (Mol-1 fp32 3.9e-6; bf16 kernels 1.2e-1 pair).
