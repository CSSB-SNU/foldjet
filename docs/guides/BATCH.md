# Many inputs: `foldjet fold-batch` / `fj.predict_batch`

`foldjet fold` loads the model, folds one input and exits. For a set of inputs (a directory, a list, a screen) use the batch runner: it
loads the model once per GPU, keeps the GPUs busy and writes, for every input and seed, exactly the files `foldjet fold` writes. It is the
pipeline of the FoldBench end-to-end runs ([benchmarks/foldbench](../../benchmarks/foldbench/README.md)), for any inputs.

```bash
# every FASTA / *.yaml / *.json in inputs/, trunk seeds 1, 2, 3, on GPUs 0 and 1
foldjet fold-batch af3 inputs/ --out screen-1 --seeds 1,2,3 --gpus 0,1 \
    --config docs/examples/inference/graph-buckets-bf16.yaml
```

```python
import foldjet as fj

result = fj.predict_batch("inputs/", "results/screen-1", model="af3", seeds=[1, 2, 3], gpus=[0, 1],
                          config="docs/examples/inference/graph-buckets-bf16.yaml")
print(result.done, result.failed)            # target names
print(result.target_dir("5i28") / "ranking.csv")
```

`predict_batch` blocks until every input is done or failed and returns a `BatchResult` (`out`, `done`, `failed`, `skipped`, `summary`).
It needs no GPU in the calling process: the model runs in one worker process per GPU.

## Inputs

`INPUTS` / `inputs` are any mix of: a directory (its `*.fasta` / `*.fa` / `*.faa` / `*.fas`, `*.yaml`, `*.yml` and `*.json` files), a `.txt` list (one
path per line, relative to the list; `#` comments), single input files. Every input is a FASTA file, a MiniWorld YAML spec or an AlphaFold 3
JSON input, the same files `foldjet fold` takes ([INPUTS-AND-OUTPUTS.md](INPUTS-AND-OUTPUTS.md), [README](../../README.md#inputs)); a FASTA is
named by its file name. All of them are loaded and validated before any GPU work starts, so a broken input
fails the call at once. A target is named by its input's `name` (else the file name); two inputs with one name are an error.

### MSAs from the server: `--msa-server`

`foldjet fold-batch MODEL inputs/ --out runs --msa-server` (Python: `predict_batch(..., msa_server=True)`) does what `foldjet fold --msa-server`
does for every FASTA / AF3 JSON input whose protein chains have no MSA, before any GPU work: the sequences go to the public ColabFold MMseqs2
server (api.colabfold.com, or config `runtime.msa_server`). The inputs are searched one after the other, each search prints its progress and
elapsed time, A3M files are cached by sequence in `<out>/msa/` (a repeated sequence is not searched again), and the inputs with their
alignments are written to `<out>/inputs_msa/<target>.json` (what the batch folds). Targets already finished in `<out>` are not searched
again. A rate limit (HTTP 429), an outage or a search over 600 s (config `runtime.msa_timeout`) stops the batch with the reason and no GPU work
started; there are no automatic retries. It is meant for a handful of inputs: for a large screen run your own ColabFold server or
bring A3M files (`>A|protein|file.a3m`). YAML specs are refused (they name their MSA files themselves).

## Outputs

```
<out>/
  <target>/
    seed-<s>/            the files of `foldjet fold MODEL INPUT --seed s --out ...` (CIFs, tensors, confidences, report, inputs)
    ranking.csv          every sample of every seed, best first (AF3 ranking score, pTM, ipTM, disorder, clash, mean pLDDT, CIF)
    batch.json           seeds, best sample, timings, the worker and its GPU
    done
  batch_index.tsv        every target: done / failed / pending, best seed, sample, score, CIF
  failures.tsv           targets that failed (kind, message)
  multi_events.log, multi_summary.json, multi_targets.tsv, workers/   scheduler log, per-GPU summary, per-target rows, worker logs
```

`--out` (CLI) and `out` (Python) are any directory.

**Seeds.** A batch folds every input at the seeds of `--seeds` (else the configuration's own trunk and diffusion seed), and names
each run's directory `seed-<s>` after them. An AF3 JSON input's own `modelSeeds` is therefore not read here, where `foldjet fold`
would fold it: the CLI names the inputs whose seeds it drops in one warning, and `predict_batch` in Python folds the `seeds=` it is
given without a word. Pass the seeds you mean to `--seeds`.

**Same predictions as `foldjet fold`.** With the same configuration, seed (`--seeds s` here against `fold --seed s`; an AF3 JSON
input's `modelSeeds` overrides neither) and sample count, every structure and tensor file of
`<target>/seed-<s>/` is byte-identical to `foldjet fold MODEL INPUT --seed s --samples N --out ...` (CIFs, `.prediction.pt`, `.pt`,
`.npz`, the prepared inputs; checked for AF3 and Boltz-2 on protein, multi-chain, ligand by CCD and SMILES, DNA / RNA with modified
residues, MSA + templates). The JSON run records differ only in run metadata: the report records the staged run (`stage`,
`trunk_execution`, the engine modules observed during the diffusion stage), the absolute CIF paths and memory peaks, and
`model.config.json` records the resolved MSA depth and `execution.deferred_finish: true`.

## Seeds and samples

- `--seeds 1,2,3` / `seeds=[1, 2, 3]`: one run per seed, each as `foldjet fold --seed s` (trunk seed = diffusion seed). `1-4` is the
  range 1, 2, 3, 4, as in `foldjet scaling --seeds` (a bare number here is that one seed, where `scaling` reads it as a count). `1:7` (CLI) or
  `(1, 7)` (Python) sets the two seeds apart; that run's directory is `seed-1_7`. Default: the configuration's two seeds, once
  (`trunk_seed`, `diffusion_seed`, both 0 by default), as `foldjet fold` without `--seed`.
- `--samples N`: diffusion samples per seed for every input, as `foldjet fold --samples`; default a YAML spec's own count, and five
  for a FASTA or AF3 JSON input (the default of `foldjet fold`).
- `--group-seeds K` (default 1): the trunk seeds of a target up to `--group-max-tokens` (512) tokens are sampled K at a time in one sampler
  run: faster on small targets, but the samples are other (equally valid) draws than one by one, so the byte equality above holds only for
  the default 1.

### One input at many seeds: `foldjet scaling`

Inference scaling on one target (AlphaFold 3's `modelSeeds`: N trunk seeds x K samples, every sample ranked) is `fold-batch` reduced to one
input on one GPU, without the parent / worker split, the scheduler, resume markers or per-seed input records:

```bash
foldjet scaling openfold3 input.yaml --seeds 100 --samples 5 --out runs/5i28-scaling     # seeds 1..100; also "1-100" or "7,42,99"
```

`--samples` is the count of `foldjet fold --samples`: without it a spec keeps its own `n_diffusion_samples`.

- The input is read, validated and MSA-capped once; forked feature processes featurise the next seeds (only the reference conformers and
  the seed differ) while the GPU folds. Each seed runs its own trunk (its MSA rows drawn by that seed); diffusion seed = trunk seed.
- A decode thread ranks and writes a seed while the GPU runs the next one; the samples' mmCIF text and ranking terms are computed on a
  forked pool, so the decode never holds the GIL the GPU thread needs to launch the trunk.
- A seed's samples are byte-identical to `fold-batch --seeds s` / `foldjet fold --seed s` with the same configuration.
- Outputs: `ranking_scores.csv` (seed, sample, ranking score, pTM, ipTM, disorder, clash, mean pLDDT), `best.json`, `timings.json`
  (per seed: featurisation, wait, host and GPU time of trunk and sampler), and the structures of the best seed (`--save best`, default),
  every seed (`all`) or none. `--config` takes a model config as `foldjet fold`; without one, the FoldBench runner's (bf16, CUDA graphs,
  size buckets, no compile). Measured in `records/5i28_seed_scaling_h100_20261209.md` (git history).

## Speed

The configuration is the one of `foldjet fold` (`--config`, `--backend`, `--precision`, `--mode`, `--ref-conformers`, `--recycles`,
`--steps`, `--msa-depth`, `--compile/--no-compile`, `--cuda-graph/--no-cuda-graph`, `--execution-scope`, `--max-graphs`), and so are
`--ccd-db` (the database the AF3 JSON inputs are folded against) and `--download/--no-download`. CUDA graphs and size buckets are on by
default (`docs/examples/inference/graph-buckets-bf16.yaml` spells them out): a target's graphs are captured for its size bucket and
replayed for every other target of that bucket, and the scheduler runs the targets bucket by bucket. `execution.scope: model` is not
available (the batch runs the trunk and the sampler as separate stages), and `execution.benchmark_repeats` is set to 0 (timing repeats
would re-run every forward).

What the runner does around the model:

- **Order.** Every input is sized (tokens, atoms) and put in its bucket; a worker keeps taking targets of its bucket (warm graphs), and
  claims the bucket with the largest remaining work when its own is empty: big work first, small targets at the end. An idle GPU takes
  queued work from a busy one. The cost of a target is estimated from its tokens.
- **Overlap.** While the GPU runs one target, the next targets' inputs are loaded and featurised in forked CPU processes (YAML inputs;
  AF3 JSON inputs are featurised on the GPU thread), and each seed's decoding and file writing run on a finishing thread
  (`execution.deferred_finish`; `--no-overlap` turns it off, same outputs).
- **Small targets** (`--small-concurrency K`): K workers per GPU for targets up to `--small-max-tokens` (512) tokens, under one CUDA MPS
  daemon for the job (`--mps auto|on|off`). Each worker holds its own copy of the weights, so K is limited by GPU memory.

## Failures and resuming

A target that fails is retried once (`max_fails=2`), except an input the model rejects (an `InputError`, e.g. templates for
ESMFold2, which has no template path): that one fails at once with the reason. Out of memory with CUDA graphs is retried without graphs
(and its bucket runs without graphs from then on). A target failing twice gets `<target>/failed/marker` and a `failures.tsv` line;
the others go on. A worker that dies or hangs is killed and restarted, and its targets go back to the queue. Running the same command
again skips every target with `done` or `failed/marker` (delete `failed/` to retry it) and runs the rest.

## Custom output layouts

The worker writes through a layout object (`python -m foldjet.runtime.batch.worker --layout module:Class`; default
`foldjet.runtime.batch.layout:StandardLayout`). The FoldBench runner uses its own (`benchmarks/foldbench/fb_layout.py`: FoldBench chain ids,
its `ranking.csv` and `run.json`), through `foldjet.runtime.batch.runner.run` directly. Modules: `foldjet.runtime.batch` (inputs, sizes, `predict_batch`),
`.runner` (parent process: scheduling, workers, failures), `.worker` (one GPU), `.schedule` (scheduler, cost model, dry-run simulation),
`.sizes` (token / atom estimate), `.layout` (outputs), `.cli`.
