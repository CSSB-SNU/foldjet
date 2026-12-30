# Documentation

Start with the [root README](../README.md) (install, predictors, quick start). Every file under `docs/` is listed below.
Pages marked *dated* record a measurement or decision of their date and are not re-checked against the current code.

## Using FoldJet

| page | what |
|---|---|
| [guides/INPUTS-AND-OUTPUTS.md](guides/INPUTS-AND-OUTPUTS.md) | **start here**: the CCD database, the input YAML and FASTA types, MSAs, every output file |
| [guides/DESIGN-QUICKSTART.md](guides/DESIGN-QUICKSTART.md) | **design quickstart**: `foldjet design models`, copy-paste CLI & Python examples, weights overview |
| [guides/DESIGN.md](guides/DESIGN.md) | design models (`foldjet design generate, sequence, hallucinate, train`): RFD4-Proteina, PXDesign, BoltzGen, AlphaProtein Novo, ESM3, BindCraft / BindCraft2, BoltzDesign1, ef2inv, ProteinMPNN / LigandMPNN, ESM-IF1; what is not connected |
| [guides/DESIGN_SEED.md](guides/DESIGN_SEED.md) | the one seed contract of the design commands (`--seed`, `foldjet.utils.seed`) |
| [guides/ENV_FLAGS.md](guides/ENV_FLAGS.md) | the `FOLDJET_*` environment switches and the config keys they became |
| [design_benchmark_results.md](design_benchmark_results.md) | design models: one unified table (upstream vs FoldJet, steady and whole GPU utilisation) and the sections behind each row |
| [guides/WEIGHTS.md](guides/WEIGHTS.md) | downloading, converting and verifying weights for every model; language models; offline import |
| [guides/LICENSES.md](guides/LICENSES.md) | licences and terms of use: MIT own code + Apache-2.0 derived files, model weights (some non-commercial), CCD data |
| [guides/CLUSTER.md](guides/CLUSTER.md) | a Slurm cluster: install on a compute node, `tools/activate_env.sh` in a job, host compiler, a fold as a batch job |
| [guides/CHECKPOINT-FORMAT.md](guides/CHECKPOINT-FORMAT.md) | the miniworld checkpoint format (fp32 engine-key `state_dict`), where the default file is found, the one-time `foldjet weights convert` |
| [guides/CHECKPOINTS.md](guides/CHECKPOINTS.md) | from a release file to a blob pinned in `checkpoints.lock`; which conversions reproduce the lock bit for bit |
| [guides/CHECKPOINT-VARIANTS.md](guides/CHECKPOINT-VARIANTS.md) | checkpoint variants per family |
| [guides/PYTHON-API.md](guides/PYTHON-API.md) | `load_model()` / `load_inputs()`, reusable models, trunk / diffusion test-time scaling, results, the CLI over the same API |
| [guides/BATCH.md](guides/BATCH.md) | many inputs on one or more GPUs: `foldjet fold-batch` / `fj.predict_batch`, outputs, seeds, speed, failures and resuming |
| [guides/CONFIG.md](guides/CONFIG.md) | every `Config` key (`mode`, `precision`, `engine.*`, compile / graph), environment variables that became config |
| [guides/MINIWORLD-FORMAT.md](guides/MINIWORLD-FORMAT.md) | input YAML, CCD / MSA-LMDB / template-LMDB formats, the shared MSA policy |
| [examples/inference/](examples/inference/) | example inputs (`1ubq.yaml`: one protein; `5i28-msa/`: with an MSA; `3ptb/`: protein + ion + ligand; `1a1k/`: protein + DNA + ions) and runtime configs (`native-bf16`, `graph-bf16`, `graph-buckets-bf16`, `operational-1ubq`) |
| [guides/BACKENDS.md](guides/BACKENDS.md) | `pytorch / cuda / triton / anthropic / cueq` and the `miniworld` default, `fallback / error`, precision `master / fp32`, comparing backends |
| [guides/EXECUTION-SCOPES.md](guides/EXECUTION-SCOPES.md) | what `compile` and `cuda_graph` wrap (`denoiser`, `trunk`) and the rules for captured code |
| [guides/TRAINING.md](guides/TRAINING.md) | Protenix v1 fine-tuning on the FoldJet graph: recipe, batch-source plug-in, what is implemented; driver in [`scripts/`](../scripts/README.md) |

## Accuracy and validation

| page | what |
|---|---|
| [validation/README.md](validation/README.md) | how FoldJet is judged against each release's own code (`foldjet validate`), per-check rules |
| [validation/fast.md](validation/fast.md), [validation/exact.md](validation/exact.md) (+ `.json`) | current validation verdicts for `fast` and `exact` modes |
| [guides/MODEL-INTEGRATION.md](guides/MODEL-INTEGRATION.md) | per-family checkpoint evidence, release environments, and validation scope |
| [findings/reference-conformer-pose-sensitivity.md](findings/reference-conformer-pose-sensitivity.md) | reference conformer and pose sensitivity findings |

## Benchmarks

| page | what |
|---|---|
| [guides/BENCHMARK-5I28.md](guides/BENCHMARK-5I28.md) | 5I28 speed protocol (FoldJet vs Anthropic kits, n = 1..16 azurin chains, warm median) |
| [guides/DESIGN-KITS.md](guides/DESIGN-KITS.md) | design-model comparison against the Anthropic optimization kits (final table + part B setup) |
| [../benchmarks/](../benchmarks/README.md) | benchmark harnesses: paper F1–F11, 5I28, and FoldBench end-to-end |

## Developing FoldJet

| page | what |
|---|---|
| [guides/CODE-STRUCTURE.md](guides/CODE-STRUCTURE.md) | directory guide: ownership boundaries (FoldJet vs foldjet-engine) |
| [guides/DATA-AND-EVALUATION.md](guides/DATA-AND-EVALUATION.md) | modules owning constants, CCD, featurization, inputs, judging, and confidence |
| [guides/CODE-QUALITY.md](guides/CODE-QUALITY.md) | Ruff / Pyright scope, numerical-code exceptions, compute-node checks |
| [guides/DESIGN-TEST-ENV.md](guides/DESIGN-TEST-ENV.md) | environment recipe for the AF2 (`ml_collections`) and PXDesign (`protenix`) design tests |
| [../tools/README.md](../tools/README.md), [../tests/README.md](../tests/README.md) | developer utilities and test layout |

<details>
<summary>Dated benchmarks, internal logs &amp; archive</summary>

- **Dated 5I28 & FoldBench records**: [records/](records/) (2026-11-11 .. 12-09), [benchmark_results.md](benchmark_results.md) (2026-09 A100/A6000 benchmark; notes in [benchmark_notes.md](benchmark_notes.md), figures in [assets/](assets/)).
- **Upstream bug notes**: [bug-reports/](bug-reports/README.md).
- **Dated engine notes**: [ENGINE-UNSUPPORTED.md](ENGINE-UNSUPPORTED.md) (2.5.x compatibility, cited by source comments), [ENGINE-REQUESTS.md](ENGINE-REQUESTS.md) (2.5.0–2.5.6), [assets/model_code_branches.dot](assets/model_code_branches.dot).
- **Historical archive**: [archive/](archive/README.md) (2026-09 .. 2026-10 integration, audit, and pre-2.5.0 backend records).

</details>
