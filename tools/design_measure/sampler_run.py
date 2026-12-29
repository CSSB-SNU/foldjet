"""cli_run.py with a stack sampler: FJ_SAMPLE=out.jsonl samples every thread's stack
every 50 ms (host-wait hunting)."""

import json
import os
import sys
import threading
import time
import traceback


def sample(path: str) -> None:
    out = open(path, "w")
    me = threading.get_ident()
    while True:
        t = time.time()
        rec = {}
        names = {th.ident: th.name for th in threading.enumerate()}
        for ident, frame in sys._current_frames().items():
            if ident == me:
                continue
            st = traceback.extract_stack(frame)[-12:]
            rec[names.get(ident, str(ident))] = [
                f"{f.filename.split('site-packages/')[-1].split('upstream/src/')[-1]}:{f.lineno}:{f.name}"
                for f in st
            ]
        out.write(json.dumps({"t": t, "s": rec}) + "\n")
        out.flush()
        time.sleep(0.05)


if os.environ.get("FJ_SAMPLE"):
    threading.Thread(
        target=sample, args=(os.environ["FJ_SAMPLE"],), daemon=True
    ).start()
sys.path.insert(0, "/home/psk6950/fj-bg2-scratch")
import cli_run

cli_run.main()
