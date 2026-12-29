# Python API

Load a model and its inputs independently. Inference requires CUDA, the model's
checkpoint and the [CCD database](INPUTS-AND-OUTPUTS.md#before-the-first-fold). `load_model`, `predict` and `predict_batch`
download whichever is missing on first use, as the CLI does; pass `download=False` (or an explicit `checkpoint`)
to turn that off (`predict_batch` fetches them in the calling process, because its workers load with the
download off: without that a first batch died with every worker's reason in its own log). They never run an MSA or template search.

```python
import foldjet as ff

inputs = ff.load_inputs("input.yaml")
with ff.load_model("boltz2", config="config.yaml", device="cuda:0") as boltz:
    result = boltz(inputs)

coords = result.coords       # CPU [samples, atoms, 3], angstroms
plddt = result.plddt         # CPU token confidence [0, 1], or None
cif = result.cifs[0]         # mmCIF text
saved = result.save("./results/boltz2")
```

`ff.load_inputs(path)` takes a FASTA file (the same `>A|protein` / RCSB headers, inline `(SEP)` modified residues, `>B|smiles` ligands and
`>C|ccd` ligands as the CLI; see the [README](../../README.md#inputs)), an AlphaFold 3 JSON file or a YAML spec, and also a dict in AF3
JSON form or an `Inputs`. `ff.protein(sequence)` builds a single protein. `ff.__version__` is the installed version.
Malformed input raises `ff.InputError` (a `ValueError`) naming the record or chain. `ff.predict_batch` takes the same files, FASTA included
([BATCH.md](BATCH.md)).

The predictor loads its structure weights and execution wrappers once. The same
predictor accepts different targets; the same `Inputs` may be passed to different
predictors. Conditioning must be supported by each selected checkpoint. Features
are prepared separately per model without modifying the caller's inputs.

## Trunk reuse and test-time scaling

`run_trunk()` prepares the input, runs the requested total number of trunk passes,
and returns a `TrunkState` holding residue representations and prepared diffusion
inputs on the model's GPU. `sample_diffusion()` runs diffusion and confidence/output
heads from that state; it performs no input featurization, language-model forward
or trunk rerun.

```python
import foldjet as ff

inputs = ff.load_inputs("input.yaml")
with ff.load_model("boltz2", config="config.yaml", device="cuda:0") as boltz:
    with boltz.run_trunk(inputs, recycles=10, seed=0) as trunk:
        for seed in range(10):
            result = boltz.sample_diffusion(
                trunk,
                samples=5,
                steps=200,
                seed=seed,
            )
            result.save(f"./results/seed-{seed}")
```

This produces 50 diffusion samples from one trunk. Small sampling batches keep GPU
memory bounded while the returned CPU results can be saved, scored or retained.
The loop uses independent diffusion seeds. Repeating the same seed requests the
same random stream. `recycles` always means total trunk passes, including the first.

For multiple trunk candidates, call `run_trunk()` again with another seed or pass
count, then sample each state. Retaining multiple states consumes GPU memory; close
states when their candidates are no longer needed. Neither a later trunk run nor a
sampling override changes the predictor's loaded `config`.

```python
import foldjet as ff

inputs = ff.load_inputs("input.yaml")
with ff.load_model("opendde", config="config.yaml") as model:
    for trunk_seed in range(3):
        with model.run_trunk(inputs, seed=trunk_seed, recycles=10) as trunk:
            result = model.sample_diffusion(trunk, seed=0, samples=5)
            result.save(f"./results/trunk-{trunk_seed}")
```

Each state belongs to the exact predictor that created it, including its checkpoint,
mode, precision and CUDA device. Passing it to another predictor raises
`ff.TrunkStateError`. A closed state cannot be sampled. Closing the predictor also
closes its surviving states. CPU results remain valid after either is closed.
`trunk.embeddings` exposes a read-only mapping of residue tensors for inspection;
the tensors themselves are borrowed and must not be mutated. `trunk.report` records
the trunk seed, pass count and execution observations. Sampling reports include
`trunk_reused`, `trunk_execution`, actual sample/step counts and the diffusion seed.
Timings exclude idle time between trunk preparation and a later sampling request.

The basic `model(inputs)` call and the staged API use the same network stage
implementations, including OpenDDE structural-token expansion/restoration. Staged
inference supports `execution.scope: denoiser` and `trunk`. The experimental whole
model compile scope is available through `model(inputs)` and cannot be split.
The [measured compiled-repeat limit](EXECUTION-SCOPES.md#repeated-compiled-predictions)
remains applicable when compilation is explicitly enabled; eager and graph-only
long repeats passed the recorded reproducibility checks.

## Inputs and configuration

`load_inputs(source, *, base_dir=None)` accepts a MiniWorld YAML path, AF3 JSON
path, AF3 mapping, an existing `Inputs`, or a lower-level resolved `Input`. JSON
chains and referenced MSA/template resources are validated using the AF3 parser.
Relative paths refer to the input file's directory, or `base_dir` for a mapping.
Resources read at input load time are retained for reuse. Missing protein
conditioning fields mean empty conditioning, with no search.

For a protein without conditioning:

```python
import foldjet as ff

inputs = ff.load_inputs(ff.protein("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ", name="example"))
config = ff.Config.model_validate({
    "precision": "bf16",
    "trunk": {"recycles": 10},
    "diffusion": {"steps": 200},
})
with ff.load_model("boltz2", config=config) as model:
    result = model(inputs, samples=5)
```

`config` accepts `ff.Config`, a mapping, a YAML path or `None` for defaults. It
contains execution policy; the model name stays an explicit `load_model()` argument.
Omitted call options preserve their defaults. YAML sample counts come from the
input spec unless `samples=` overrides them; a FASTA path and a JSON / mapping input
(including what `ff.protein(...)` builds) have no such field and sample five, as
`foldjet fold` does (`foldjet.api.DEFAULT_SAMPLES`) -- `predict`, `Predictor.__call__`
and `sample_diffusion` with no count alike, so a staged caller that wants one structure
passes `samples=1`. A bare sequence is a CLI input only: in Python write
`ff.protein("MQIF...")`.
All counts must be positive integers. Unknown config fields are rejected.

An AF3 JSON input's `modelSeeds` is the seed the fold runs when the caller sets none
(`[0]`, which the format requires of a file that cares nothing for seeds, asks for
nothing; several seeds raise `InputError`). A seed passed in code wins: a `config`
whose `trunk_seed` or `diffusion_seed` is not 0, `run_trunk(seed=...)`, which is also
how `predict_batch` folds one seed per run, or `seed_given=True` on `predict` /
`Predictor.__call__`, which is how to fold seed 0 against a file that names another
(a `config` seed of 0 is indistinguishable from the default). `predict_batch(seeds=[...])`
folds exactly the seeds it is given and does not read `modelSeeds` at all; where a seed
is chosen that way, a file naming several seeds is ignored rather than refused.

| Operation | Options |
| --- | --- |
| `ff.load_model(name, config=None)` | `checkpoint` (default: `<name>.miniworld.pt` in the checkpoint directory; a missing file is downloaded first (`download=False` raises with `foldjet weights download <name>` instead), see [CHECKPOINT-FORMAT.md](CHECKPOINT-FORMAT.md)), `device`, `engine_cache_dir` (deprecated, ignored: the engine has no autotune cache) |
| `model(inputs)` | `samples`, `out`, `ccd_db`, `base_dir`, `verbose` |
| `model.run_trunk(inputs)` | `recycles`, `seed`, `ccd_db`, `base_dir`, `verbose` |
| `model.sample_diffusion(trunk)` | `samples`, `steps`, `seed`, `out` |

`model.config` returns a detached copy of the loaded policy. The structure network
is eager-loaded; auxiliary ESM2/ESM-C towers and per-release shims load on first use
and stay with the predictor until `close()`. There is no global model pool.

## Device, lifetime and concurrency

`device="cuda:1"` pins a predictor to that device for loading, featurization,
inference and sampling. Omitting the index selects the current CUDA device once
at load time. Later changes to the caller's device context cannot redirect it;
that context is restored after every operation. CPU inference is unsupported.

Use context managers or explicit `model.close()` / `trunk.close()`. Closing releases
owned references; normal Torch/engine caches can still retain reserved GPU memory.
The objects are process-bound and are not portable serialized inference jobs.

Overlapping operations on the same predictor or state raise
`ff.ConcurrentCallError` before preparation. Different predictors may be called
from threads, but their operations serialize because engine policy, chemistry
scopes, matmul precision and RNGs are process-global. Use worker processes for
parallel predictions across GPUs; `ff.predict_batch(inputs, out, model=...)` does that
for a set of inputs (one worker process per GPU, outputs as `out=` writes them;
[BATCH.md](BATCH.md)). Caller settings and RNGs restore on failures too.
Library calls raise Python exceptions instead of exiting the process. Lifecycle and
input errors have public `ff.FoldJetError` subclasses; missing resources retain
standard filesystem exceptions and invalid configurations use Pydantic validation.

## Saving and the CLI

Model calls and staged calls return CPU results without prediction artifacts by
default. Compilation may still write its normal caches (the engine itself keeps no autotune cache).
`result.save(path)` and the library's `out=path` accept a caller-owned directory,
including an absolute path outside FoldJet's cache. Relative paths are relative
to the working directory. `save()` returns a new result with an output manifest;
it leaves the original result unchanged. `out=` additionally saves resolved input
and configuration artifacts during the inference request.

`ff.predict(inputs, config, model="boltz2", device="cuda:0")` is the one-shot
convenience function: it opens a predictor, runs the same pipeline and closes it.
For raw tensor batches, the lower-level `ff.load()` network loader remains available.

The CLI writes to `--out` (any path; default `./foldjet_out/<input name>`).
Explicit CLI flags override config values; omitted flags preserve YAML/defaults.

```bash
foldjet models
foldjet fold --help
foldjet fold boltz2 input.yaml --config config.yaml --device cuda:1 --out my-run
foldjet fold boltz2 input.yaml --config config.yaml --no-compile --recycles 10
```

`models --json` and `models --plain` are available for scripts. An AlphaFold 3 JSON file
is given the same way as a YAML file (`foldjet fold boltz2 input.json --checkpoint weights.pt`,
five samples by default); `--checkpoint` is only needed for a weights file of your own.
The hidden `--spec` and `--input` options are the old spelling of the positional INPUT.
