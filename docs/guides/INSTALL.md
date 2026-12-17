# Installing FoldJet

Linux, Python 3.12, an NVIDIA GPU with a driver for CUDA 12.9.

```bash
pip install foldjet --extra-index-url https://download.pytorch.org/whl/cu129
```

The extra index gives the CUDA 12.9 build of torch, which matches the engine's prebuilt kernels. Without it you get PyPI's CUDA 13
torch, which a CUDA 12 driver cannot run. Plan for about 11 GB of disk for the install itself (CUDA torch and the prebuilt kernels),
plus the weights of each model you use ([sizes](WEIGHTS.md#where-each-model-is-installed)).

Check the machine:

```
$ foldjet gpu
torch CUDA build: 12.9
NVIDIA driver:    575.51.03 (runs CUDA up to 12.9)
cuda:0  NVIDIA H100 80GB HBM3 (sm90), 84 of 85 GB free: prebuilt CUDA kernels
Ready.
```

FoldJet is developed and tested on H100, A100, B200 and RTX 5090; on any other GPU it prints a warning and runs untested (the
engine's Triton kernels where it has no CUDA kernels). When something is wrong, `foldjet gpu` (and `foldjet fold`, before downloading
anything) says what and how to fix it.

From source, with [pixi](https://pixi.sh): `git clone https://github.com/CSSB-SNU/foldjet.git && cd foldjet && pixi install`
([DEVELOPING.md](DEVELOPING.md); on a Slurm cluster: [CLUSTER.md](CLUSTER.md)).

## First fold

```bash
foldjet fold boltz2 MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG
```

The first run downloads the model's weights (Boltz-2: about 2 GB) and the chemical component database (about 90 MB), once, into
`~/.cache/foldjet`; no `foldjet weights convert` or `foldjet ccd download` is needed first. Output:

```
Wrote 5 structure(s) to foldjet_out/query
Best: query-seed0-3.cif (ranking_score 0.913, ptm 0.913)
Mean pLDDT: 93.5
Full report (confidences, settings): foldjet_out/query/query-seed0.json
```

The `Best:` line names the top-ranked sample; the same structure is also written as `best.cif` in the output directory.
With an MSA from the public ColabFold server (sends your sequences to api.colabfold.com): `foldjet fold openfold3 complex.fasta --msa-server`.

## Common options

| option | meaning |
|---|---|
| `--out DIR` | output directory (default `./foldjet_out/<input name>`) |
| `--msa-server` | fetch MSAs from the ColabFold MMseqs2 server for chains without one |
| `--samples N` | structures to sample (default 5) |
| `--seed N` | random seed (default 0) |
| `--device cuda:1` | which GPU |
| `--no-cuda-graph` | sample without CUDA graphs (on by default: faster, same structures) |
| `--config FILE` | settings file ([CONFIG.md](CONFIG.md)) |
| `--no-download` | fail instead of downloading missing weights |

`foldjet fold --help` lists the rest. Precision, backends and every config key: [CONFIG.md](CONFIG.md), [BACKENDS.md](BACKENDS.md).

## Python

```python
import foldjet

inputs = foldjet.protein("MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG", name="ubiquitin")
with foldjet.load_model("boltz2", device="cuda:0") as model:
    model(inputs).save("results/ubiquitin")
    # sample more structures from one trunk pass
    with model.run_trunk(inputs, seed=0) as trunk:
        for seed in range(10):
            model.sample_diffusion(trunk, samples=5, seed=seed).save(f"results/ubiquitin-seed{seed}")
```

As with the CLI, the weights of the automatic models and the CCD database are downloaded on first use (`download=False` turns this
off); the other models need a one-time `foldjet weights register` first ([WEIGHTS.md](WEIGHTS.md)). `foldjet.load_inputs("complex.fasta")`
reads a FASTA (same headers as the CLI), AF3 JSON or YAML file; `foldjet.__version__` is the installed version. A model whose weights are missing raises `foldjet.WeightsNotFoundError` (a `FileNotFoundError`; it says what to run). More:
[PYTHON-API.md](PYTHON-API.md).

## Many inputs

A directory or list of inputs (FASTA, JSON, YAML) on one or more GPUs, the model loaded once per GPU, resumable
([BATCH.md](BATCH.md)); `--msa-server` works here too:

```bash
foldjet fold-batch boltz2 inputs/ --out results --seeds 1,2 --gpus 0,1   # inputs/: a directory of FASTA files; BATCH.md makes two
```

Formerly **FoldForge**: `import foldforge`, the `foldforge` command and `FOLDFORGE_*` variables still work.
