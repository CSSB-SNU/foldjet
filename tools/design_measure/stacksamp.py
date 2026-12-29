"""stacksamp.py ARGS...: foldjet CLI with a 100 ms main-thread stack sampler
(FJ_SAMPLE=out.jsonl); prints per-second dominant frames to stdout at exit (SAMPLE
lines)."""

import atexit
import collections
import sys
import threading
import time
import traceback

T0 = time.time()
recs = []


def sample():
    main = threading.main_thread().ident
    while True:
        fr = sys._current_frames().get(main)
        if fr:
            st = traceback.extract_stack(fr)
            keep = [
                f"{f.filename.split('site-packages/')[-1].split('src/')[-1]}:{f.lineno}:{f.name}"
                for f in st
                if "/foldjet" in f.filename
                or "site-packages" in f.filename
                or "upstream" in f.filename
            ]
            if any(
                "transformer_engine" in f.filename for f in st
            ) and not globals().get("_TE"):
                globals()["_TE"] = 1
                print(
                    "TESTACK "
                    + " < ".join(
                        f"{f.filename[-60:]}:{f.lineno}"
                        for f in reversed(st)
                        if any(
                            k in f.filename
                            for k in (
                                "foldjet",
                                "rfproteina",
                                "lightning",
                                "peft/__init",
                                "transformers/",
                            )
                        )
                        and "transformer_engine" not in f.filename
                    )[:1500],
                    flush=True,
                )
            recs.append((time.time() - T0, keep[-3:] if keep else [st[-1].name]))
        time.sleep(0.1)


threading.Thread(target=sample, daemon=True).start()


def done():
    by = collections.defaultdict(collections.Counter)
    for t, k in recs:
        by[int(t)][" < ".join(reversed(k))[:230]] += 1
    for s in sorted(by):
        c = by[s].most_common(2)
        print(f"SAMPLE t={s:4d}s " + " || ".join(f"{n}x {k}" for k, n in c))


atexit.register(done)
sys.argv = ["foldjet"] + sys.argv[1:]
from foldjet.cli import console

sys.exit(console())
