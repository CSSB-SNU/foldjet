#!/usr/bin/env bash
# Lint, format and type checks over the project environment. Run from any directory, on a machine where Python may run
# (on a Slurm cluster: inside a job). Uses the environment's tools directly: `pixi run` would re-sync an environment that
# other jobs may be using.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source tools/activate_env.sh
ruff check src tests tools scripts
ruff format --check src tests tools scripts
# pyright is not in the locked environment: `pip install pyright` into it, or set PYRIGHT to another command
${PYRIGHT:-pyright}
