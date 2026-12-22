"""Dump every parameter gradient at the first optimiser steps of a BoltzGen training run
(host sync, diagnosis only):
`python graddump.py run_train.py ...`, env GD_OUT = directory, GD_STEPS = how many
optimiser steps to dump (default 2).
The packed halves of the engine's DiT blocks are folded into their fused weights by then
(sync_packed_gradients)."""

import os
import runpy
import sys

import torch
from boltzgen.model.models import boltz as B

out = os.environ.get("GD_OUT", ".")
steps = int(os.environ.get("GD_STEPS", "2"))
n = [0]


def before(self, optimizer):
    n[0] += 1
    if n[0] > steps:
        return
    d, none = {}, []
    for k, p in self.named_parameters():
        if p.grad is None:
            none.append(k)
        else:
            d[k] = p.grad.detach().float().cpu()
    print(
        f"GD step {n[0]} params_with_grad {len(d)} params_without_grad {len(none)} "
        f"nonfinite {sum(int(not bool(torch.isfinite(g).all())) for g in d.values())}",
        flush=True,
    )
    torch.save(d, f"{out}/grads_step{n[0]}.pt")


B.Boltz.on_before_optimizer_step = before
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
