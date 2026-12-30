# Design kits: FINAL comparison (round 5, 2026-12-23)

This section replaces the SMOKE numbers below for every pair that works. All rows: >= 5 repeats per arm (separate processes; the first = cold and the 2nd are dropped, the
median of the rest is shown; `off` of Mosaic/ColabDesign compiles in every process, so all its repeats are equally "cold" and the same rule is applied), `steady` / `whole` =
`tools/design_measure/window.py` on a 100 ms `nvidia-smi` log of the whole command. H100 (driver 575) via sbatch, RTX 5090 (`cssb-rtx`, driver 595, shared card: its `whole` is
not usable) and A5000 (`cssb`, Slurm). Table produced by `tools/design_measure/kits/aggregate.py` from the `final` rows of `~/kit-results/**/*.jsonl` (kept in `~/kit-results/FINAL_TABLE.md`).
"speedup" = kit time / FoldJet time of the same column (> 1: FoldJet faster); the **comparable time** column is wall / designs (start-up included on both arms) except where noted:
ColabDesign / Mosaic / ef2inv compare **s per step** (ColabDesign / BindCraft trajectories end at different gates, ef2inv's kit runs critic folds FoldJet does not), ESM-C is one
warm forward / batch of 8 x 256 tokens (s per sequence).
Inputs: BoltzGen = upstream `example/vanilla_protein/1g13prot.yaml` (CIF target, binder length fixed to 100), N=8, steps `design inverse_folding folding design_folding`; PXDesign = PDL1 quick start, N=16, 200 steps, bf16;
ef2inv = PD-L1 IgV, binder 80, 150 steps (kit `fast`/`big` inside the cu130 forward-compat container, see below); ColabDesign/BindCraft = PDL1 chain A, binder 65, 4-stage multimer; Mosaic = barstar, binder 80, 75+50 steps;
Genie3 = unconditional L=100, 16 designs; ESM-IF1 = 5YH2 chain C, 16 samples, fp32; ESM-C = 600M and 6B, B=8, L=256, bf16; ProteinMPNN = 32 backbones x 8 sequences (4 PDBs copied 8 times), T 0.1; Caliby = 7xhz, 16 sequences.

## What changed this round

* **BoltzGen FoldJet arm fixed.** Both arms now read the same CIF-based spec (`1g13prot.yaml` with a fixed binder length `100`, made by `kits/boltzgen.py` under `~/kit-runs/boltzgen_spec`). The FoldJet arm runs in `~/boltzgen-env` (newer upstream) with no kit package on `PYTHONPATH` (the pinned 0.3.2 package gave the circular import in `boltzgen.data.write.mmcif`, the old PDB spec gave `KeyError 'Axp'`). BoltzGen inference code and timing were not touched (FoldJet row: steady/whole are what the frozen inference path gives).
* **ef2inv kit `fast` (and `big`) segfault: cause found.** `run.sh check` passes (ACTIVE) and the crash comes right after `[opt_core] t16 loader: ... cubin ... built with nvrtc 13.0`: the kit's shipped `sm_90a` transition cubin was built with **NVRTC 13.0** and `cuModuleLoadData` of it **segfaults on this cluster's driver 575 (CUDA 12.9)**. Reproduced stand-alone, without any kit code: `kits/diag_ef2inv_t16.sh` (load of the cubin through `cuda.bindings` 12.9.7 -> `Fatal Python error: Segmentation fault`; the kit's own `test_ef2_t16_transition` crashes at the same call, job 101557). It is not the nvcc 12.9 vs 12.8 build of flash-attn / TE (kit `exact` and `off` with the same build run fine; `exact` does not use the t16 cubin). The kit pins CUDA 12.8 + driver >= 570, but ships that CUDA-13 cubin, which needs a driver that loads CUDA 13 binaries. **Fix used here (no kit change):** run kit modes `fast` and `big` inside the cu130 forward-compat container (`kits/cu130run_cuda12.sh`, the folding side's wrapper plus the cluster CUDA 12.9 toolkit libs for TransformerEngine and a gcc for Triton); then they run (rc=0). `exact` and `off` run natively.
* **ef2inv loop time parsed.** `steps.jsonl` rows with `kind=design` (`wall_s`) and the kit's `[run] ... steady X s/step` line; the row carries `loop_s, loop_steps, loop_per_step_s` (median design call after the first two), `kit_steady_s_per_step`, `kit_first_calls_s`, `kit_total_s`. The table uses the kit's own steady s/step; FoldJet's value is `summary.csv seconds / 150` (includes its graph capture, so it overstates FoldJet's steady step).
* **Missing modes smoked:** BoltzGen `big` (rc=0, 131 s N=4), PXDesign `exact` and `big` (rc=0), ef2inv `exact`, `big` (rc=0 after the container fix; native `big` segfaults like `fast`), Mosaic `big` (rc=0, first process 818 s compiling). Kit `big` is not offered by Genie3, ColabDesign, ESM-IF1, ESM-C, ProteinMPNN, Caliby.

## Final table (one merged table)

| kit / model | card | arm / mode | reps | wall s | per design s (comparable time) | s per step | steady util % | whole util % | speedup FoldJet vs this | backend / ACTIVE line |
|---|---|---|---|---|---|---|---|---|---|---|
| boltzgen | H100 | kit off | 5 | 259.0 | 32.375 | - | 49.3 | 43.2 | 5.74x | [boltzgen-opt] NOT ACTIVE: mode off: stock — upstream alone in a pristine process |
| boltzgen | H100 | kit exact | 5 | 188.5 | 23.558 | - | 67.8 | 53.7 | 4.18x | [boltzgen-opt] ACTIVE mode=exact form=process switches=BG_GRAPH=graph,XA_FAST_INIT=1,XA_HOIST=1,HL_ASYNC_WRITER=1 boltzgen=0.3.2 gpu=NVIDIA H100 80GB  |
| boltzgen | H100 | kit fast | 5 | 183.7 | 22.964 | - | 67.1 | 48.8 | 4.07x | [boltzgen-opt] ACTIVE mode=fast form=process switches=BG_GRAPH=graph,XA_FAST_INIT=1,XA_HOIST=1,HL_ASYNC_WRITER=1,FL_COND_DEDUP=1,FL_ATTN_BF16=1,FL_ATT |
| boltzgen | H100 | kit big | 5 | 172.0 | 21.505 | - | 74.3 | 64.2 | 3.81x | [boltzgen-opt] ACTIVE mode=big form=process switches=BG_GRAPH=off,XA_FAST_INIT=1,XA_HOIST=0,SZ_TD_CHUNK=64,PYTORCH_CUDA_ALLOC_CONF=expandable_segments |
| boltzgen | H100 | FoldJet | 5 | 45.1 | 5.638 | - | 84.0 | 41.1 | - | boltzgen: backends: token_distance=cuda, trunk=cuda, msa=cuda (engine Pairformer blocks; Triton: none) |
| caliby | A5000 | kit off | 5 | 45.4 | 2.836 | - | n/a | 17.0 | 13.83x | [caliby-opt] STOCK mode=off variant=single tree=stock digest=f59cfc9bc9293c09 switches=none |
| caliby | A5000 | kit fast | 5 | 26.7 | 1.667 | - | 97.0 | 4.1 | 8.13x | [caliby-opt] ACTIVE mode=fast variant=single tier=2 row=X source=modes.py:single/serial tree=exact gpu=NVIDIA RTX A5000 sm=8.6 stack=torch2.6.0-cu124- |
| caliby | A5000 | FoldJet | 5 | 3.3 | 0.205 | - | n/a | 1.5 | - | caliby: backends: CalibyEncoder=pytorch (engine MPNN encoder layers; decoder, Potts head and sampler: torch ops (cuBLAS GEMMs, one CUDA graph per 50 s |
| caliby | RTX 5090 | kit off | 5 | 16.1 | 1.005 | - | n/a | 20.4 | 12.22x | [caliby-opt] STOCK mode=off variant=single tree=stock digest=f59cfc9bc9293c09 switches=none |
| caliby | RTX 5090 | kit fast | 5 | 10.3 | 0.646 | - | n/a | 0.5 | 7.84x | [caliby-opt] ACTIVE mode=fast variant=single tier=2 row=X source=modes.py:single/serial tree=exact gpu=NVIDIA GeForce RTX 5090 sm=12.0 stack=torch2.13 |
| caliby | RTX 5090 | FoldJet | 5 | 1.3 | 0.082 | - | n/a | 6.0 | - | caliby: backends: CalibyEncoder=pytorch (engine MPNN encoder layers; decoder, Potts head and sampler: torch ops (cuBLAS GEMMs, one CUDA graph per 50 s |
| colabdesign | H100 | kit off | 5 | 175.4 | 171.500 | 0.3240 | 91.1 | 22.4 | 18.01x (s/step 1.70x) | [colabdesign-opt] ACTIVE mode=off route=subprocess tier=none class=stock colabdesign=1.1.3@e31a56fe jax=0.6.0 haiku=0.0.17 gpu=NVIDIA-H100-80GB-HBM3(s |
| colabdesign | H100 | kit exact | 5 | 70.6 | 66.500 | 0.3040 | 95.9 | 55.1 | 6.98x (s/step 1.60x) | [colabdesign-opt] ACTIVE mode=exact route=subprocess tier=1 class=exact colabdesign=1.1.3@e31a56fe jax=0.6.0 haiku=0.0.17 gpu=NVIDIA-H100-80GB-HBM3(sm |
| colabdesign | H100 | kit fast | 5 | 43.4 | 38.900 | 0.2030 | 90.8 | 21.4 | 4.08x (s/step 1.07x) | [colabdesign-opt] ACTIVE mode=fast route=subprocess tier=2 class=precision colabdesign=1.1.3@e31a56fe jax=0.6.0 haiku=0.0.17 gpu=NVIDIA-H100-80GB-HBM3 |
| colabdesign | H100 | FoldJet | 8 | 263.1 | 9.524 | 0.1905 | 99.4 | 35.1 | - | bindcraft: backends: TriangleMultiplicationAF2=cuda x108, TriangleAttentionAF2=cuda x108, TransitionAF2=cuda x54, OuterProductMean=cuda x52, MSARowAtt |
| ef2inv | H100 | kit off | 5 | 154.8 | 154.830 | 0.5810 | 59.4 | 46.1 | 3.20x (s/step 2.76x) | [ef2inv-opt] ACTIVE mode=off route=subprocess tier=stock esm=3.4.0@d0207ea3 torch=2.11.0+cu128 gpu=NVIDIA H100 80GB HBM3 kit_switch=none cache=per-box |
| ef2inv | H100 | kit exact | 5 | 79.4 | 79.430 | 0.1870 | 89.5 | 47.2 | 1.64x (s/step 0.89x) | [ef2inv-opt] ACTIVE mode=exact route=subprocess tier=exact / 2 esm=3.4.0@d0207ea3 torch=2.11.0+cu128 gpu=NVIDIA H100 80GB HBM3 kit_switch=EF2_FAST_KIT |
| ef2inv | H100 | kit fast | 5 | 72.3 | 72.280 | 0.1350 | 83.5 | 40.6 | 1.49x (s/step 0.64x) | [ef2inv-opt] ACTIVE mode=fast route=subprocess tier=2 esm=3.4.0@d0207ea3 torch=2.11.0+cu128 gpu=NVIDIA H100 80GB HBM3 kit_switch=EF2_FAST_KIT=agk3 cac |
| ef2inv | H100 | kit big | 5 | 117.4 | 117.400 | 0.3520 | n/a | 30.6 | 2.43x (s/step 1.67x) | [ef2inv-opt] ACTIVE mode=big route=subprocess tier=2 esm=3.4.0@d0207ea3 torch=2.11.0+cu128 gpu=NVIDIA H100 80GB HBM3 kit_switch=EF2_FAST_KIT=big cache |
| ef2inv | H100 | FoldJet | 5 | 48.4 | 48.400 | 0.2107 | 100.0 | 66.7 | - | ef2inv: backends: atom_blocks=cuda x9, dit_blocks=cuda x12, layernorm=cuda x180, single_attention=cuda x4, transition=cuda x42, trimul=cuda x68 (ESMFo |
| esm_if1 | H100 | kit off | 5 | 40.7 | 2.545 | - | n/a | 19.6 | 9.31x | [esm_if1-opt] NOT ACTIVE: mode off (stock route) (mode=off) |
| esm_if1 | H100 | kit fast | 5 | 8.3 | 0.521 | - | n/a | 12.0 | 1.90x | [esm_if1-opt] ACTIVE mode=fast route=kit levers_requested=batched_sampling levers_applied=batched_sampling batch_size=64 seed=37 det=0 multichain=0 no |
| esm_if1 | H100 | FoldJet | 5 | 4.4 | 0.273 | - | 100.0 | 24.2 | - | esmif1: backends: decoding step=cuda (engine esm_if1_step kernels; Triton: none) |
| esmc 600m | H100 | kit off | 5 | 8.1 | 0.00300 | - | n/a | 4.9 | 2.44x |  |
| esmc 600m | H100 | kit exact | 5 | 10.3 | 0.00106 | - | n/a | 3.0 | 0.86x | [esmc-opt] APPLIED model#1 variant=600m regime=b1 levers_applied=pipe,fused levers_fallback=none t_apply=0.63 |
| esmc 600m | H100 | FoldJet | 5 | 5.6 | 0.00123 | - | n/a | 6.7 | - | DRV_SUMMARY {"arm": "foldjet", "variant": "600m", "B": 8, "L": 256, "torch": "2.13.0+cu129", "attn": "sdpa", "cold_ms": 203.2278012484312, "warm_media |
| esmc 6b | H100 | kit off | 5 | 15.7 | 0.00875 | - | n/a | 16.0 | 1.16x |  |
| esmc 6b | H100 | kit exact | 5 | 12.3 | 0.00645 | - | 99.3 | 17.1 | 0.85x | [esmc-opt] APPLIED model#1 variant=6b regime=b1 levers_applied=pipe,fused levers_fallback=none t_apply=0.72 |
| esmc 6b | H100 | FoldJet | 5 | 11.5 | 0.00755 | - | 99.1 | 17.9 | - | DRV_SUMMARY {"arm": "foldjet", "variant": "6b", "B": 8, "L": 256, "torch": "2.13.0+cu129", "attn": "sdpa", "cold_ms": 236.45288217812777, "warm_median |
| genie3 | H100 | kit off | 5 | 47.4 | 2.966 | - | n/a | 35.8 | 3.91x | [genie3-opt] ACTIVE mode=off attach=stock-cli tier=None genie3=0.0.1 torch=2.7.1 lightning=2.6.5 triton=3.3.1 pinned=True gpu=NVIDIA H100 80GB HBM3(sm |
| genie3 | H100 | kit exact | 5 | 27.4 | 1.712 | - | 100.0 | 52.8 | 2.26x | [genie3-opt] ACTIVE mode=exact attach=driver tier=1 genie3=0.0.1 torch=2.7.1 lightning=2.6.5 triton=3.3.1 pinned=True gpu=NVIDIA H100 80GB HBM3(sm90,9 |
| genie3 | H100 | kit fast | 5 | 22.4 | 1.400 | - | 99.0 | 8.7 | 1.85x | [genie3-opt] ACTIVE mode=fast attach=driver tier=2 genie3=0.0.1 torch=2.7.1 lightning=2.6.5 triton=3.3.1 pinned=True gpu=NVIDIA H100 80GB HBM3(sm90,9. |
| genie3 | H100 | FoldJet | 5 | 12.1 | 0.758 | - | 100.0 | 67.9 | - | genie3: backends: InvariantPointAttention=cuda, TriangleMultiplicationAF2=pytorch, TransitionAF2=pytorch, LayerNorm=cuda (v1: engine IPA fused kernels |
| mosaic | H100 | kit off | 5 | 442.3 | 390.489 | 0.6088 | 63.9 | 17.4 | 7.55x | [mosaic-opt] NOT ACTIVE: mode off: stock mosaic (the kit driver with every lever off in a clean subprocess; no environment set, no lever applied) (mod |
| mosaic | H100 | kit exact | 5 | 108.7 | 84.209 | 0.6061 | 98.0 | 69.1 | 1.63x | [mosaic-opt] ACTIVE mode=exact route=driver row=C_p1warm_p2[P1,P2,P3] levers=P1,P2,P3 unavailable=none p1=load:/home/psk6950/kitenv/mosaic/jit/jax0.10 |
| mosaic | H100 | kit fast | 5 | 78.4 | 51.541 | 0.3146 | 96.2 | 49.0 | 1.00x | [mosaic-opt] ACTIVE mode=fast route=driver row=T_fast[P1,P2,E1,P6,K1,E10,F6,F8,F9,P7] levers=P1,P2,E1,P6,K1,E10,F6,F8,F9,P7 unavailable=none p1=off:/h |
| mosaic | H100 | kit big | 5 | 85.9 | 58.441 | 0.3632 | 96.5 | 51.8 | 1.13x | [mosaic-opt] ACTIVE mode=big route=driver row=U_big[P1,P2,E1,P6,K1,E10,F6,F8,F9,P5,P7] levers=P1,P2,E1,P6,K1,E10,F6,F8,F9,P5,P7 unavailable=none p1=of |
| mosaic | H100 | FoldJet | 1 | 327.1 | 51.745 | - | 100.0 | 95.8 | - | mosaic: backends: atom_blocks=cuda x9, dit_blocks=cuda x24, layernorm=cuda x15, msa_pwa=cuda x4, opm=cuda x4, single_attention=cuda x72, transition=cu |
| proteinmpnn | A5000 | kit off | 5 | 63.0 | 0.246 | - | n/a | 8.4 | 3.22x | [proteinmpnn-opt] NOT ACTIVE: mode off (stock route) (mode=off variant=vanilla) stock_args=--seed 37 --num_seq_per_target 8 --batch_size 8 --sampling_ |
| proteinmpnn | A5000 | kit exact_nohybrid | 5 | 10.2 | 0.03980 | - | 100.0 | 30.8 | 0.52x | [proteinmpnn-opt] ACTIVE mode=exact variant=vanilla proteinmpnn=8907e667 gpu=NVIDIA RTX A5000(sm_86) target=A100/81920MiB match=no levers=stream,sort_ |
| proteinmpnn | A5000 | FoldJet | 5 | 19.6 | 0.076 | - | n/a | 1.5 | - | proteinmpnn: backends: ProteinMPNN=triton (engine MPNN kernels; Triton: the family's own engine kernels (RTX 5090 / A5000; Triton by design)) |
| proteinmpnn | RTX 5090 | kit off | 5 | 11.1 | 0.04330 | - | n/a | 23.7 | 7.60x | [proteinmpnn-opt] NOT ACTIVE: mode off (stock route) (mode=off variant=vanilla) stock_args=--seed 37 --num_seq_per_target 8 --batch_size 8 --sampling_ |
| proteinmpnn | RTX 5090 | kit exact | 0 | unmeasured | unmeasured | | | | | FINAL FAILED rc=3 after 1 rep(s); log /home/psk6950/kit-runs/proteinmpnn/proteinmpnn_exact_r0/run.log; tail: {"t_model_load_s": 0.09531116485595703, "fused_draw |
| proteinmpnn | RTX 5090 | kit exact_nohybrid | 5 | 3.2 | 0.01260 | - | 100.0 | 45.5 | 2.21x | [proteinmpnn-opt] ACTIVE mode=exact variant=vanilla proteinmpnn=8907e667 gpu=NVIDIA GeForce RTX 5090(sm_120) target=A100/81920MiB match=no levers=stre |
| proteinmpnn | RTX 5090 | FoldJet | 5 | 1.5 | 0.00570 | - | n/a | 4.4 | - | proteinmpnn: backends: ProteinMPNN=triton (engine MPNN kernels; Triton: the family's own engine kernels (RTX 5090 / A5000; Triton by design)) |
| pxdesign | H100 | kit off | 5 | 54.2 | 3.391 | - | 99.1 | 25.3 | 6.80x | [pxdesign-opt] STOCK mode=off stock pxdesign=0.1.0 protenix=0.5.0+pxd pxdbench=0.1.2 gpu=NVIDIA H100 80GB HBM3(sm90) levers=none env=none |
| pxdesign | H100 | kit exact | 5 | 49.2 | 3.074 | - | 89.9 | 18.4 | 6.16x | [pxdesign-opt] ACTIVE mode=exact pxdesign=0.1.0 protenix=0.5.0+pxd pxdbench=0.1.2 gpu=NVIDIA H100 80GB HBM3(sm90) levers=h1,h2,h3,h4,h5 env=PXD_HOIST= |
| pxdesign | H100 | kit fast | 5 | 45.6 | 2.853 | - | n/a | 9.7 | 5.72x | [pxdesign-opt] ACTIVE mode=fast pxdesign=0.1.0 protenix=0.5.0+pxd pxdbench=0.1.2 gpu=NVIDIA H100 80GB HBM3(sm90) levers=h1,h2,h3,h4,h5 env=PXD_HOIST=1 |
| pxdesign | H100 | kit big | 5 | 44.5 | 2.781 | - | n/a | 10.0 | 5.57x | [pxdesign-opt] ACTIVE mode=big pxdesign=0.1.0 protenix=0.5.0+pxd pxdbench=0.1.2 gpu=NVIDIA H100 80GB HBM3(sm90) levers=h1,h2,h3,h4,h5 env=PXD_HOIST=1, |
| pxdesign | H100 | FoldJet | 5 | 8.0 | 0.499 | - | 100.0 | 38.0 | - | pxdesign: backends: token=cuda, encoder_atom=cuda, decoder_atom=cuda, encoder_pair=cuda, conditioning=cuda, graph=cuda (engine diffusion-transformer b |

Rows with no result (never invented): ProteinMPNN RTX 5090 kit `exact` (refused by the kit: `hybrid_gemm` probe fails, max|d| 1.4e-6; the same probe refuses `exact` on the A5000, not re-run in the final job: unmeasured, `exact_nohybrid` = `--hybrid_gemm 0` is shown instead and is not the kit's `exact`); Caliby `ensemble32` (no FoldJet counterpart); kit `big` of Genie3 / ColabDesign / ESM-IF1 / ESM-C / ProteinMPNN / Caliby (mode does not exist); LigandMPNN, RFD4/Proteina, BindCraft2, BoltzDesign1, AlphaProtein-novo, ESM3 (no kit, see the map below); ESM-IF1 / ProteinMPNN / Caliby / ESM-C on the card the MPNN rule forbids.

Caveats that decide how to read the table:

* **Not like-for-like by design** (see each kit's section): different RNG streams and sequences (MPNN/Caliby/ESM-IF1), JAX vs PyTorch (ColabDesign, Mosaic), the kit's critic folds in ef2inv wall, bf16/TF32 levers in the kit `fast` modes.
* **Start-up is in the wall** on both arms; BoltzGen/PXDesign kit rows include the kit's per-step subprocesses and model loads, so the speedup for small inputs is mostly start-up. The FoldJet BoltzGen row has steady 84 % / whole 41 % (the frozen inference path, not touched here).
* **ColabDesign / BindCraft:** FoldJet trajectories can stop at BindCraft's pLDDT gate (see `notes.steps` in `~/kit-results/colabdesign.jsonl`), so compare **s/step**; the per-design column is not equal work.
* **Mosaic:** FoldJet's row is ONE process with 6 designs (`design hallucinate mosaic`, weights `~/mosaic-weights/boltz2/boltz2.miniworld.pt`): `reps` = 1 process, the per-design time is the warm median of the designs after the first; kit `fast` and FoldJet are equal (1.00x); the kit's `exact` `run.sh warm` returned rc=2 in this job (cache already warm from the earlier run: its timings equal the smoke ones); the first `off` job was killed by Slurm preemption (not by this work) and was re-run.
* **ef2inv:** FoldJet 0.21 s/step (includes graph capture/warm-up of its 150-step run) vs kit `fast` 0.135 s/step: on the loop alone the kit `fast`/`exact` are faster per step than the FoldJet run measured this way, while FoldJet's whole command (48 s, steady 100 %) is shorter than any kit mode because the kit also runs critic folds and a weight check. Both statements are in the table; checkpoints differ (kit: Biohub ESMFold2 releases, FoldJet: converted esmfold2-fast).
* **A5000 walls are noisy** (shared, NFS-cold start-up: FoldJet ProteinMPNN reps 9-40 s); RTX 5090 `whole` includes other users' work. Treat both as indicative; the H100 rows are the clean ones.
* BoltzGen kit `exact` had 4 finished repeats when its first job was preempted; one more repeat was run in a separate job (5 rows).

---

# Setup and SMOKE notes (earlier rounds; superseded by the final table above)

# Setup: BoltzGen, PXDesign, ef2inv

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
| boltzgen | FoldJet | fixed in round 5 (CIF-based spec for both arms, no kit package on PYTHONPATH); see the final table |
| pxdesign | kit off / fast (N=4) | ran rc=0: wall 424 s (cold, LayerNorm ext build) / 50 s; whole util 1-4 % (load dominated; use N >= 16 for final) |
| pxdesign | FoldJet | ran rc=0: wall 12.0 s, steady 100 %, backends all cuda |
| ef2inv | kit off | ran rc=0: wall 353 s, steady 55.8 %, whole 21 %; `loop_s` not parsed (steps.jsonl absent: parse run.json/trajectory) |
| ef2inv | kit fast | segfault diagnosed in round 5: NVRTC-13.0 cubin vs driver 575, fixed by the forward-compat container; see above |
| ef2inv | FoldJet | ran rc=0: wall 58 s, steady 99.9 %, loop 33.0 s |

---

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
| 16 | Genie3 | `genie3` (commit `d77ae5ac`, `genie3 generate`) | `genie3.py` (this page) | yes (unconditional only) |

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
# FoldJet side: `design generate genie3` (merged into `design`); FJ_WT points the runner at another tree
```

**Input.** Unconditional generation (`examples/unconditional/experiment.yaml` with one length, default 100, and `n_sample = n`): `n` designs in one batch (kit
`--batch_size n`, FoldJet `--num n`), seed 0, DDIM sampler at the release's settings (100 sampled steps, eta 1, direction scale 0.8). The kit's own conditional
examples (binder design, motif scaffolding) have no FoldJet counterpart: FoldJet's Genie 3 is unconditional only.

**What is timed.** Both arms: fresh processes, `per_design_s` = command wall / n (start-up included, because `design generate` prints no timing); the kit's own `sampling_loop_s / n_designs` (`timings.json`; `off`: `ready t / n`) is in `notes`. The first process is cold and is dropped.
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

* `foldjet design generate ...` prints no per-design seconds or timing marks (`design hallucinate` has `design.hallucination.timings`), so a generate row can only be timed by command wall.
* FoldJet BindCraft can only be run with the `bc-probe` environment (`ml_collections` is missing from `~/foldjet/.pixi/envs/default`); the runner uses the one `meas2/bc2.sbatch` used.
* No FoldJet BindCraft option makes both arms do equal work (no `--no-gate` / fixed step count).


---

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
* FoldJet = `foldjet.models.modules.language_model.load_esmc_masked_lm(path, cuda, bf16)`, the vendored Biohub ESMC that ef2inv's pseudo-perplexity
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
