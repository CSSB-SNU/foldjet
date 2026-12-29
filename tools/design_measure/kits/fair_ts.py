"""k6fair: run a command under the 100 ms nvidia-smi sampler with EVERY output chunk time-stamped (epoch s, split at CR and LF).

``run_ts`` is ``common._run`` with the child's stdout/stderr read through a pipe: the log gets ``<epoch> <text>`` lines, so the
span of a progress bar / a log line can be read off with ~10 ms resolution (a plain log has none). Stdlib only (any python in the GPU job).
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path

import common as C

_SPLIT = re.compile(rb"[\r\n]+")


def run_ts(argv, *, cwd, env=None, wrapper=(), log, timeout=1500) -> C.Run:
    full_env = {**os.environ, **{k: str(v) for k, v in (env or {}).items()}}
    cmd = [*wrapper, *argv]
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    smi = str(log) + ".smi.csv"
    with open(smi, "w") as sf:
        sampler = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=timestamp,utilization.gpu",
                "--format=csv,noheader,nounits",
                "-lms",
                "100",
            ],
            stdout=sf,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(0.5)
        t0 = time.time()
        proc = subprocess.Popen(
            cmd, cwd=cwd, env=full_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        rc = None
        with open(log, "wb") as lf:
            buf = b""
            fd = proc.stdout.fileno()
            while True:
                if time.time() - t0 > timeout:
                    proc.kill()
                    rc = 124
                    break
                chunk = os.read(fd, 65536)
                if not chunk:
                    break
                now = time.time()
                buf += chunk
                parts = _SPLIT.split(buf)
                buf = parts.pop()  # incomplete tail
                for p in parts:
                    if p:
                        lf.write(b"%.3f " % now + p + b"\n")
                lf.flush()
            if buf:
                lf.write(b"%.3f " % time.time() + buf + b"\n")
        proc.wait()
        rc = proc.returncode if rc is None else rc
        t1 = time.time()
        time.sleep(0.3)
        sampler.terminate()
        sampler.wait()
    return C.Run(rc, t0, t1, str(log), smi, C.measure_window(smi, t0, t1))


def lines(log: str):
    """(epoch, text) of every time-stamped line."""
    for ln in Path(log).read_text(errors="replace").splitlines():
        a, _, b = ln.partition(" ")
        try:
            yield float(a), b
        except ValueError:
            continue
