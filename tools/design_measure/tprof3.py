"""torch.profiler over 5 warm micro-batches of a BoltzGen training run: per-op kernel
time AND host (self CPU) time, by input shape.
python tprof3.py run_train.py ...   (env TP_START, TP_N)"""

import collections
import os
import runpy
import sys

import torch
from boltzgen.model.models import boltz as B
from torch.profiler import ProfilerActivity, profile

START = int(os.environ.get("TP_START", "40"))
N = int(os.environ.get("TP_N", "5"))
STOP = START + N - 1
cnt = [0]
prof = [None]
orig = B.Boltz.training_step


def step(self, batch, batch_idx):
    cnt[0] += 1
    if cnt[0] == START:
        torch.cuda.synchronize()
        prof[0] = profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True
        )
        prof[0].__enter__()
    return orig(self, batch, batch_idx)


B.Boltz.training_step = step


def after(self):
    if cnt[0] == STOP and prof[0] is not None:
        torch.cuda.synchronize()
        prof[0].__exit__(None, None, None)
        p = prof[0]
        prof[0] = None
        ka = p.key_averages(group_by_input_shape=True)
        rows = []
        for e in ka:
            _cuda = getattr(
                e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0.0)
            )
            dev = getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0.0))
            rows.append(
                (
                    e.key,
                    str(e.input_shapes)[:90],
                    e.count / N,
                    e.self_cpu_time_total / 1e3 / N,
                    dev / 1e3 / N,
                )
            )
        print("TP2 by host self-time (ms/mb), count/mb, kernel time (ms/mb)")
        for k, sh, c, cpu, dev in sorted(rows, key=lambda r: -r[3])[:45]:
            print(
                f"TP2 host {cpu:7.2f} ms  n/mb {c:7.1f}  dev {dev:7.2f} ms  {k[:48]} "
                f"{sh}"
            )
        print("TP2 by op name (host self, dev, n/mb)")
        agg = collections.defaultdict(lambda: [0.0, 0.0, 0.0])
        for k, sh, c, cpu, dev in rows:
            a = agg[k]
            a[0] += cpu
            a[1] += dev
            a[2] += c
        for k, (cpu, dev, c) in sorted(agg.items(), key=lambda x: -x[1][0])[:30]:
            print(f"TP2 op host {cpu:7.2f} ms dev {dev:7.2f} ms n/mb {c:8.1f} {k[:60]}")
        tot = sum(r[3] for r in rows)
        print(f"TP2 total host self {tot:.1f} ms/mb")


B.Boltz.on_after_backward = after
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
