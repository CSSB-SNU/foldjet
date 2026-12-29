"""Per-micro-batch check of every parameter gradient of a BoltzGen training run (host
sync each micro-batch, diagnosis only): `python nanhunt.py run_train.py ...`, env NH_OUT
= where the first bad batch is saved."""

import os
import runpy
import sys

import torch
from boltzgen.model.models import boltz as B

out = os.environ.get("NH_OUT", ".")
cnt = [0]
orig_step = B.Boltz.training_step


def step(self, batch, batch_idx):
    cnt[0] += 1
    self._nh_batch = batch
    bad_in = [
        k
        for k, v in batch.items()
        if torch.is_tensor(v)
        and v.is_floating_point()
        and not bool(torch.isfinite(v).all())
    ]
    if bad_in:
        print("NH mb", cnt[0], "non-finite INPUT feats:", bad_in, flush=True)
    res = orig_step(self, batch, batch_idx)
    l = res if torch.is_tensor(res) else res.get("loss")
    self._nh_loss = l
    return res


B.Boltz.training_step = step
seen = [False]


def after(self):
    grads = [(n, p.grad) for n, p in self.named_parameters() if p.grad is not None]
    flags = torch.stack([torch.isfinite(g).all() for _, g in grads])
    nbad = int((~flags).sum())
    lv = float(self._nh_loss) if self._nh_loss is not None else float("nan")
    print(
        f"NH mb {cnt[0]} loss {lv:.5f} bad_params {nbad}",
        [grads[i][0] for i in (~flags).nonzero().flatten().tolist()[:6]],
        flush=True,
    )
    if nbad and not seen[0]:
        seen[0] = True
        torch.save(
            {
                k: v.detach().cpu()
                for k, v in self._nh_batch.items()
                if torch.is_tensor(v)
            },
            f"{out}/badbatch_mb{cnt[0]}.pt",
        )


B.Boltz.on_after_backward = after
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
