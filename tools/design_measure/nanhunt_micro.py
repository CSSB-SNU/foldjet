"""nanhunt for the micro-batch graph: only the per-micro-batch gradient check after
Lightning's backward (training_step is the graph; no host read inside it).
python nanhunt_micro.py run_train.py ...   env NH_OUT = where the first bad state is
noted."""

import runpy
import sys

import torch
from boltzgen.model.models import boltz as B

cnt = [0]


def after(self):
    cnt[0] += 1
    grads = [(n, p.grad) for n, p in self.named_parameters() if p.grad is not None]
    flags = torch.stack([torch.isfinite(g).all() for _, g in grads])
    nbad = int((~flags).sum())
    l = getattr(self, "_fj_last_loss", None)
    lv = float(l) if l is not None else float("nan")
    print(
        f"NH mb {cnt[0]} loss {lv:.5f} bad_params {nbad} grads {len(grads)}",
        [grads[i][0] for i in (~flags).nonzero().flatten().tolist()[:6]],
        flush=True,
    )


B.Boltz.on_after_backward = after
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
