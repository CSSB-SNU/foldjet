"""Host-side time of each phase of a BoltzGen micro-batch (no GPU sync added):
training_step = forward + losses, then backward, then the rest.
python hostphase.py run_train.py ..."""

import collections
import runpy
import statistics as st
import sys
import time

from boltzgen.model.models import boltz as B

T = collections.defaultdict(list)
last = {}


def wrap(cls, name, key):
    f = getattr(cls, name)

    def g(self, *a, **k):
        t = time.perf_counter()
        try:
            return f(self, *a, **k)
        finally:
            T[key].append(time.perf_counter() - t)

    setattr(cls, name, g)


wrap(B.Boltz, "forward", "forward_host")
wrap(B.Boltz, "training_step", "training_step_host")
n = [0]
orig_after = getattr(B.Boltz, "on_after_backward", None)
orig_ts = B.Boltz.training_step


def ts(self, *a, **k):
    now = time.perf_counter()
    if "period_start" in last:
        T["period"].append(now - last["period_start"])
    last["period_start"] = now
    out = orig_ts(self, *a, **k)
    last["ts_end"] = time.perf_counter()
    return out


B.Boltz.training_step = ts


def after(self):
    T["backward_host"].append(time.perf_counter() - last["ts_end"])
    n[0] += 1
    if n[0] == 120:
        for k, v in T.items():
            w = v[40:]
            print(
                f"HP {k:20s} median {1e3 * st.median(w):7.2f} ms  mean "
                f"{1e3 * sum(w) / len(w):7.2f}",
                flush=True,
            )


B.Boltz.on_after_backward = after
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
