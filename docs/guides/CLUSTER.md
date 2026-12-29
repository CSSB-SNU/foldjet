# Running FoldJet on a Slurm cluster

The [README](../../README.md) install is the same everywhere; this page adds what a shared Slurm cluster needs. The examples use
the CSSB H100 cluster's account and partitions (`-A cssb`, `-p h100`); substitute your own.

## Install on a compute node

Run nothing heavier than `git` on a login node. The install needs a CPU allocation, not a GPU:

```bash
srun -p h100 -A cssb --qos=normal_h100 --gres=none -c 8 --mem=32G pixi install
```

`tools/setup_env.sbatch` does the same as a batch job and, with `FOLDJET_FLASH2=1`, also builds FlashAttention-2 for Ampere / Ada
cards (A100, A5000, A6000; about 40 minutes): `FOLDJET_FLASH2=1 sbatch tools/setup_env.sbatch` from the repository root. Edit its
`#SBATCH` lines for your partition.

## The environment in a job

`source tools/activate_env.sh` at the top of every job script. It

- puts the pixi environment (`.pixi/envs/${FOLDJET_ENV:-default}`) first on `PATH` and its `lib/` first on `LD_LIBRARY_PATH`
  (conda-forge's `libstdc++` must win for kernels the engine compiles at run time),
- sets `FOLDJET_HOME` (default `~/.cache/foldjet`; weights, the CCD database, runs),
- on the CSSB cluster, picks GCC 12.4 (`/opt/ohpc/pub/compiler/gcc/12.4.0`) as the host compiler for those builds; elsewhere set
  `CC` / `CXX` to a GCC that your CUDA toolkit accepts,
- unsets `PYTHONPATH`.

Do not use `pixi run` on an environment other jobs are using at the same time: it re-syncs the environment.

## A fold as a batch job

```bash
#!/bin/bash
#SBATCH -p h100 -A cssb --gres=gpu:h100:1 -c 8 --mem=64G -t 01:00:00 -J fold
source tools/activate_env.sh
foldjet fold boltz2 docs/examples/inference/1ubq.yaml --out boltz2-1ubq
```

Outputs go to `--out` (default `./foldjet_out/<input name>`, or under `paths.runs` / `$FOLDJET_RUNS` when set). Put `FOLDJET_HOME` on a shared file system when jobs run on
several nodes; the engine's JIT cache (`$XDG_CACHE_HOME/foldjet_engine_jit`, default `~/.cache`) is only used where a card has
no prebuilt kernels. The prebuilt kernels themselves are unpacked into `$FOLDJET_ENGINE_KERNEL_CACHE`
(default `$XDG_CACHE_HOME/foldjet_engine_kernels/<engine version>/<arch>`) the first time a fold needs them, unless they were
installed with the package (`pip install "foldjet-engine[h100]==1.0.5"` and friends, or `[all]` for every architecture): put that
directory on the shared file system, or every node downloads its own copy (36 to 109 MB, by architecture).
