"""Stamp launcher: wall-clock begin/end of named callables, to $STAMPS (jsonl). No GPU sync."""

import time

T_BOOT = time.time()
import contextlib
import importlib.abc
import json
import os
import runpy
import sys
import threading

OUT = open(os.environ["STAMPS"], "w", buffering=1)


def emit(label, ev):
    if os.environ.get("BUSY_OUT") and ev in "be":
        if label in ("predict_run", "mpnn_run", "analyze_run"):
            import busy

            busy.begin(label) if ev == "b" else busy.end()
        elif label == "predict_step" and ev == "b":
            import busy

            busy.step()
        elif label == "capture":
            import busy

            busy.pause() if ev == "b" else busy.resume()
    OUT.write(
        json.dumps(
            {
                "a": round(time.time(), 3),
                "t": round(time.time() - T_BOOT, 4),
                "ev": ev,
                "l": label,
                "pid": os.getpid(),
                "th": threading.current_thread().name,
            }
        )
        + "\n"
    )


emit("boot", "mark")


def wrap(owner, attr, label):
    orig = getattr(owner, attr)

    def w(*a, **k):
        emit(label, "b")
        try:
            return orig(*a, **k)
        finally:
            emit(label, "e")

    w.__wrapped__ = orig
    with contextlib.suppress(Exception):
        w.__func__ = orig
    setattr(owner, attr, w)


def install(mod, qual, label):
    o = sys.modules[mod]
    *p, a = qual.split(".")
    for x in p:
        o = getattr(o, x)
    # keep staticmethod/classmethod semantics
    raw = o.__dict__.get(a) if isinstance(o, type) else None
    if isinstance(raw, (classmethod, staticmethod)):
        f = raw.__func__

        def w(*aa, **kk):
            emit(label, "b")
            try:
                return f(*aa, **kk)
            finally:
                emit(label, "e")

        setattr(o, a, type(raw)(w))
        return
    wrap(o, a, label)


class F(importlib.abc.MetaPathFinder):
    def __init__(s, todo):
        s.todo = todo

    def find_spec(s, name, path, target=None):
        if name not in s.todo:
            return None
        for f in sys.meta_path:
            if f is s:
                continue
            spec = f.find_spec(name, path, target) if hasattr(f, "find_spec") else None
            if spec is not None and spec.loader is not None:
                oe = spec.loader.exec_module

                def ex(module, _o=oe, _n=name):
                    _o(module)
                    emit("import:" + _n, "e")
                    for q, l in s.todo.get(_n, []):
                        try:
                            install(_n, q, l)
                        except Exception as e:
                            print("stamp hook fail", _n, q, e, file=sys.stderr)

                spec.loader.exec_module = ex
                return spec
        return None


todo = {}
for item in filter(None, os.environ.get("STAMP_HOOKS", "").split(";")):
    t, l = item.split("=")
    m, q = t.split(":")
    todo.setdefault(m, []).append((q, l))
sys.meta_path.insert(0, F(todo))
if os.environ.get("STAMP_SAMPLER"):

    def samp():
        out = open(os.environ["STAMP_SAMPLER"], "w", buffering=1)
        main = threading.main_thread().ident
        while True:
            rec = {"t": round(time.time() - T_BOOT, 3), "th": {}}
            for tid, f in sys._current_frames().items():
                if tid == threading.get_ident():
                    continue
                st = []
                while f is not None and len(st) < 14:
                    st.append(
                        f"{os.path.basename(f.f_code.co_filename)}:{f.f_code.co_name}:{f.f_lineno}"
                    )
                    f = f.f_back
                rec["th"]["M" if tid == main else str(tid)[-4:]] = st
            out.write(json.dumps(rec) + "\n")
            time.sleep(0.05)

    threading.Thread(target=samp, daemon=True, name="stampsampler").start()
rest = sys.argv[1:]
sys.argv = [rest[0], *rest[1:]]
try:
    runpy.run_path(rest[0], run_name="__main__")
finally:
    emit("main_returned", "mark")
