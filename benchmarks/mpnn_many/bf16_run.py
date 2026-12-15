"""Run an upstream script unchanged under torch.autocast(bfloat16): ``python bf16_run.py SCRIPT ARGS...``.

The harness-side way to ask "the original at the precision this package uses": the upstream
source is not touched, only the context its main runs in.
"""

import os
import runpy
import sys

import torch

script = os.path.abspath(sys.argv[1])
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(script))
with torch.autocast("cuda", dtype=torch.bfloat16):
    runpy.run_path(script, run_name="__main__")
