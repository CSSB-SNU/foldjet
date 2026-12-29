"""A batch on N GPUs: a dynamic, bucket-affine scheduler over one worker process per GPU (`foldjet.batch.worker`).

`run(items, out, ...)` is the parent (this process, no CUDA). The items arrive sorted by exact size bucket with a cost estimate each; the parent
serves them to the workers (CUDA_VISIBLE_DEVICES=k) over a unix-socket connection:
  - assignment (`foldjet.batch.schedule.Scheduler`): bucket affinity -> claim the unclaimed bucket with the largest remaining cost -> share (steal)
    the bucket with the largest remaining cost; every worker holds its running target + `lookahead` assigned targets (input load + trunk_seed
    featurisation start on assignment); a worker that runs dry while another still has a queued (not started) target gets it revoked from that worker.
  - failures: a target failing `max_fails` times (default 2) gets `<t>/failed/marker` + a failures.tsv line; out of memory with CUDA graphs ->
    the target is retried without graphs (that worker runs the rest of that bucket without graphs); a dead worker (exit, signal, `stall` seconds
    without a message while running a target) is killed with its process group, its in-flight targets requeued, and it is respawned.
  - resumable: targets with `<t>/done` (or `<t>/failed/marker`) are skipped (`pending`).
  - small concurrency (`small_concurrency` K, default 1 = off): the parent starts one CUDA MPS daemon for the job (node-local pipe dir, stopped at
    the end; `mps="off"` = plain time slicing, measured 2x less gain) and each GPU gets up to K workers while it runs small targets (token bucket <=
    `small_max_tokens`, default 512). Slots 1..K-1 of a GPU (wid = G*slot + gpu index) take small targets only and start on demand: once the
    GPU's primary runs / holds only small targets, no unclaimed large bucket is left and >= `small_min_left_s` estimated seconds of small work per
    GPU are unassigned. While a slot is alive the primary takes small targets only; when no small target is left to assign but a large one is, the
    slots run what they hold and exit, then the primary runs the large target alone. Large buckets are claimed before small ones (K > 1).
    Outputs are byte-identical to K = 1 (measured on 40 FoldBench targets).
Parent events: OUT/multi_events.log; per-target rows: OUT/multi_targets.tsv; summary: OUT/multi_summary.json; worker logs:
OUT/workers/w{k}_{incarnation}.log.
"""
# ruff: noqa: PLR0912, PLR0915, T201, ANN, D103 - the scheduler loop, kept linear

from __future__ import annotations

import atexit
import json
import os
import queue as _queue
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import defaultdict
from multiprocessing.connection import Listener, wait
from pathlib import Path

from foldjet.batch import schedule


def pending(names: list[str], out: Path) -> list[str]:
    """The names without a `<out>/<name>/done` or `failed/marker` (a re-run resumes)."""
    return [
        t
        for t in names
        if not (out / t / "done").exists()
        and not (out / t / "failed" / "marker").exists()
    ]


def run(
    items: list[dict],
    out: str | Path,
    *,
    model: str,
    worker_args: list[str],
    gpus: list[str] | None = None,
    lookahead: int = 2,
    order: str = "total",
    max_fails: int = 2,
    max_respawns: int = 8,
    stall: float = 1800.0,
    startup_timeout: float = 2400.0,
    small_concurrency: int = 1,
    small_max_tokens: int = 512,
    small_min_left_s: float = 120.0,
    mps: str = "auto",
    kill_test: str | None = None,
    worker_env: dict[str, str] | None = None,
    listed: int | None = None,
    cost_desc: str = "",
    quiet: bool = False,
    worker_module: str = "foldjet.batch.worker",
) -> dict:
    """Run every item (dicts t, path, tokens, atoms, bucket, cost, idx) on the GPUs -> the summary (also OUT/multi_summary.json).

    ``worker_args`` go to every worker (``python -m worker_module``, default `foldjet.batch.worker`) as they are; ``worker_env`` is added
    to the workers' environment.
    ``listed`` = the size of the original list (for the log line; items are the not-yet-done ones). Blocks until every item is done or
    failed, or no worker is left (respawn limit).
    """
    import foldjet  # noqa: F401 - applies the FoldJet allocator default (expandable_segments), inherited by the workers

    alloc = os.environ.get(
        "PYTORCH_CUDA_ALLOC_CONF", os.environ.get("PYTORCH_ALLOC_CONF", "")
    )
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "workers").mkdir(exist_ok=True)
    T0 = time.time()
    _evf = open(out / "multi_events.log", "a", buffering=1)  # noqa: SIM115 - the run's event log, closed at the end

    def ev(event, **kw):
        line = (
            f"MW {time.strftime('%Y-%m-%dT%H:%M:%S')} +{time.time() - T0:9.1f} {event:9s} "
            + " ".join(f"{k}={v}" for k, v in kw.items())
        )
        if not quiet:
            print(line, flush=True)
        elif event == "list":
            print(
                f"Batch: {kw.get('targets')} target(s), {kw.get('todo')} to run "
                f"({kw.get('skipped')} done before); events: {out / 'multi_events.log'}",
                flush=True,
            )
        elif event == "done":
            print(f"[{kw.get('n_done')}/{kw.get('of')}] {kw.get('t')} done", flush=True)
        elif event == "failed":
            print(f"{kw.get('t')} FAILED (see failures.tsv)", flush=True)
        _evf.write(line + "\n")

    n_buckets = len({it["bucket"] for it in items})
    listed = len(items) if listed is None else listed
    ev(
        "list",
        targets=listed,
        todo=len(items),
        skipped=listed - len(items),
        buckets=n_buckets,
        est_total_s=round(sum(i["cost"] for i in items)),
        cost=f"'{cost_desc}'",
        alloc=alloc or "-",
    )
    gpus = list(gpus or (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(","))
    if not items:
        ev("end", msg="nothing to do")
        _evf.close()
        return {"wall_s": 0.0, "targets": 0, "done": 0, "failed": [], "per_gpu": []}

    sched = schedule.Scheduler(
        items,
        order,
        first=(lambda b: b[0] > small_max_tokens) if small_concurrency > 1 else None,
    )  # K > 1: large buckets first
    info = {it["t"]: it for it in items}

    # ------------------------------------------------------------ workers
    authkey = secrets.token_bytes(32)
    akf = out / "workers" / ".authkey"
    akf.write_bytes(authkey)
    os.chmod(akf, 0o600)
    addr = f"/tmp/fbmulti_{os.getpid()}_{secrets.token_hex(4)}.sock"  # noqa: S108 - a node-local unix socket, removed at the end
    listener = Listener(addr, family="AF_UNIX", authkey=authkey)
    incoming: _queue.Queue = _queue.Queue()

    def _accept():
        while True:
            try:
                incoming.put(listener.accept())
            except Exception:
                if getattr(listener, "_closed", False):
                    return
                time.sleep(0.1)

    threading.Thread(target=_accept, daemon=True).start()

    class W:
        def __init__(self, wid, gpu, slot=0):
            self.wid, self.gpu, self.slot = (
                wid,
                gpu,
                slot,
            )  # slot 0: the GPU's primary worker (any target); slot > 0: small targets only
            self.retiring = False
            self.crashed = False
            self.inc = 0
            self.respawns = 0
            self.popen = None
            self.conn = None
            self.alive = False
            self.ready = False
            self.queue: list = []  # assigned, not started
            self.current = None  # (t, start_ts)
            self.computed: set = set()  # computed, done marker not yet written
            self.last_msg = 0.0
            self.spawn_t = 0.0
            self.load_s = 0.0
            self.busy_s = 0.0
            self.last_finish = None
            self.first_ready = None
            self.revoke_pending = False
            self.n_done = 0

    K = max(1, small_concurrency)
    workers = [
        W(k, g) for k, g in enumerate(gpus)
    ]  # wid 0..G-1: primaries (GPU index k)
    workers += [
        W(len(gpus) * s + k, g, s) for s in range(1, K) for k, g in enumerate(gpus)
    ]  # wid G*s + k: slot s of GPU k (spawned on demand)

    def small(b) -> bool:
        return b[0] <= small_max_tokens

    def extras(w):
        """The small-only slots of w's GPU."""
        k = w.wid % len(gpus)
        return [workers[len(gpus) * s + k] for s in range(1, K)]

    def restricted(w) -> bool:
        """Small targets only: a slot > 0, or a primary while any slot of its GPU is alive (a GPU on a large target runs one worker)."""
        return w.slot > 0 or any(x.alive for x in extras(w))

    # ------------------------------------------------------------ CUDA MPS (small concurrency): one daemon for the job, node-local pipe dir
    from foldjet.config import child_environment

    env_base = dict(os.environ, **child_environment(), **(worker_env or {}))  # the workers run on this process' config
    ctl = {"mps_dir": None, "exiting": False, "t_end": None}
    if (K > 1 and mps != "off") or mps == "on":
        mps_dir = f"/tmp/fbmps_{os.getpid()}_{secrets.token_hex(4)}"  # noqa: S108 - node-local, removed at the end
        os.makedirs(f"{mps_dir}/pipe")
        os.makedirs(f"{mps_dir}/log")
        _menv = dict(
            env_base,
            CUDA_MPS_PIPE_DIRECTORY=f"{mps_dir}/pipe",
            CUDA_MPS_LOG_DIRECTORY=f"{mps_dir}/log",
        )
        try:
            r = subprocess.run(
                ["nvidia-cuda-mps-control", "-d"],
                check=False,
                env=_menv,
                capture_output=True,
                text=True,
                timeout=60,
            )
            ok = r.returncode == 0
            why = (r.stdout + r.stderr).strip()[:200]
        except (OSError, subprocess.TimeoutExpired) as exc:
            ok, why = False, str(exc)[:200]
        if ok:
            ctl["mps_dir"] = mps_dir
            env_base.update(
                CUDA_MPS_PIPE_DIRECTORY=f"{mps_dir}/pipe",
                CUDA_MPS_LOG_DIRECTORY=f"{mps_dir}/log",
            )  # every worker is an MPS client
        ev(
            "mps",
            on=int(ok),
            dir=env_base.get("CUDA_MPS_PIPE_DIRECTORY", "-"),
            msg=f"'{why}'" if not ok else "-",
        )
    if K > 1:
        ev(
            "slots",
            small_concurrency=K,
            small_max_tokens=small_max_tokens,
            small_targets=sum(small(it["bucket"]) for it in items),
            gpus=len(gpus),
        )

    def stop_mps():
        d = ctl["mps_dir"]
        if d is None:
            return
        ctl["mps_dir"] = None
        try:
            subprocess.run(
                ["nvidia-cuda-mps-control"],
                check=False,
                input="quit\n",
                text=True,
                env=env_base,
                capture_output=True,
                timeout=60,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
        time.sleep(1.0)
        try:
            (out / "workers" / "mps_control.log").write_bytes(
                Path(f"{d}/log/control.log").read_bytes()
            )
            shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass

    def _cleanup():
        """Whatever ends the parent (an exception, SIGTERM from scancel): the workers' process groups go with it (and the MPS daemon)."""
        for w in workers:
            if w.popen and w.popen.poll() is None:
                try:
                    os.killpg(w.popen.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        stop_mps()

    atexit.register(_cleanup)
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    done: set = set()
    failed: set = set()
    fails: dict = defaultdict(int)
    nog_targets: set = set()
    nog_buckets: set = set()
    group_cap: dict = {}
    pending_revoke: dict = {}  # t -> requesting worker
    rows: dict = {}  # t -> per-target record

    def spawn(w):
        w.inc += 1
        env = dict(env_base, CUDA_VISIBLE_DEVICES=w.gpu)
        logf = open(out / "workers" / f"w{w.wid}_{w.inc}.log", "ab")  # noqa: SIM115 - handed to the child
        cmd = [
            sys.executable,
            "-m",
            worker_module,
            "--wid",
            str(w.wid),
            "--addr",
            addr,
            "--authkey-file",
            str(akf),
            "--model",
            model,
            "--out",
            str(out),
            *worker_args,
        ]
        w.popen = subprocess.Popen(
            cmd, env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True
        )
        logf.close()
        w.conn, w.alive, w.ready = None, True, False
        w.spawn_t = w.last_msg = time.time()
        w.queue, w.current, w.computed, w.revoke_pending, w.retiring = (
            [],
            None,
            set(),
            False,
            False,
        )
        ev(
            "spawn",
            w=w.wid,
            gpu=w.gpu,
            inc=w.inc,
            pid=w.popen.pid,
            **({"slot": w.slot} if K > 1 else {}),
        )

    def send(w, *msg):
        try:
            w.conn.send(msg)
        except (OSError, ValueError, AttributeError):
            return False
        return True

    def assign(w, t, how):
        it = info[t]
        nog = t in nog_targets or it["bucket"] in nog_buckets
        w.queue.append(t)
        send(
            w,
            "assign",
            {
                "t": t,
                "path": it.get("path"),
                "bucket": it["bucket"],
                "tokens": it["tokens"],
                "nographs": nog,
            },
        )
        rows.setdefault(t, {})["assigned"] = time.time()
        ev(
            "assign",
            w=w.wid,
            t=t,
            how=how,
            bucket=f"{it['bucket'][0]}/{it['bucket'][1]}",
            tokens=it["tokens"],
            est_s=it["cost"],
            nographs=int(nog),
            queued=len(w.queue),
            left=sched.unassigned(),
        )
        if how == "steal":
            ev(
                "steal",
                w=w.wid,
                t=t,
                bucket=f"{it['bucket'][0]}/{it['bucket'][1]}",
                holders=",".join(
                    str(x) for x in sorted(sched.holders[it["bucket"]] - {w.wid})
                ),
            )

    def _small_t(t) -> bool:
        return small(info[t]["bucket"])

    def maybe_spawn_extras(p):
        """Start the small-only slots of primary p's GPU once p runs / holds only small targets and enough small work is unassigned."""
        if (
            K == 1
            or not (p.alive and p.conn)
            or any(x.retiring and x.alive for x in extras(p))
        ):
            return
        if (p.current and not _small_t(p.current[0])) or not all(
            _small_t(t) for t in p.queue
        ):
            return
        if (
            sched.unassigned(small)
            == 0  # nothing small left (also after the end): never start a slot
            or sum(it["cost"] for b, q in sched.queues.items() if small(b) for it in q)
            / len(gpus)
            < small_min_left_s
        ):
            return
        if any(
            q and not small(b) and not (sched.holders[b] - {p.wid})
            for b, q in sched.queues.items()
        ):
            return  # an unclaimed large bucket is left: big work first, this primary may still claim it alone
        for x in extras(p):
            if not x.alive and x.respawns < max_respawns:
                if x.inc and x.crashed:
                    x.respawns += 1
                spawn(x)

    def retire_extras(p, why):
        """No small target is left to assign but a large one is: the small-only slots of primary p's GPU run what they hold (still concurrently, and
        a dry worker may revoke it as usual) and exit; the primary takes the large target alone once they are gone (restricted() until then).
        """
        for x in extras(p):
            if not x.alive or x.retiring:
                continue
            x.retiring = True
            send(x, "exit")
            ev(
                "retire",
                w=x.wid,
                gpu=x.gpu,
                why=why,
                queued=",".join(x.queue) or "-",
                running=x.current[0] if x.current else "-",
            )

    def fill(w):
        if not (w.alive and w.conn) or w.retiring:
            return
        allow = small if restricted(w) else None
        cap = lookahead + (0 if w.current else 1)
        while len(w.queue) < cap:
            r = sched.pick(w.wid, allow)
            if r is None:
                break
            assign(w, r[0]["t"], r[1])
        if K > 1 and w.slot == 0:
            large_queued = not w.queue and any(
                not _small_t(t)
                for v in workers
                if v is not w and v.alive
                for t in v.queue
            )
            if (
                allow is not None
                and sched.unassigned(small) == 0
                and (sched.unassigned() > 0 or large_queued)
            ):
                retire_extras(
                    w, "large target next"
                )  # the primary takes it alone once the slots have exited
            else:
                maybe_spawn_extras(w)
        if (
            not w.current and not w.queue and not w.revoke_pending
        ):  # dry: take a queued target of a busy worker
            cand = {
                v: [t for t in v.queue if allow is None or _small_t(t)]
                for v in workers
                if v is not w and v.alive and v.queue and v.current
            }
            cand = {v: ts for v, ts in cand.items() if ts}
            if cand:
                v = max(
                    cand,
                    key=lambda v: (len(cand[v]), sum(info[t]["cost"] for t in cand[v])),
                )
                t = cand[v][-1]
                if t not in pending_revoke and send(v, "revoke", t):
                    pending_revoke[t] = w
                    w.revoke_pending = True
                    ev("revoke?", w=v.wid, t=t, for_w=w.wid)

    def mark_failed(t, kind, msg):
        failed.add(t)
        d = out / t / "failed"
        d.mkdir(parents=True, exist_ok=True)
        (d / "marker").write_text(kind + "\n")
        with open(out / "failures.tsv", "a") as f:
            f.write(f"{t}\t{kind}\t{msg[:300]}\n")
        ev("failed", t=t, kind=kind, fails=fails[t])

    def target_failed(w, t, kind, msg):
        fails[t] += 1
        if kind == "oom_graphs":
            nog_targets.add(t)
            nog_buckets.add(info[t]["bucket"])
        # InputError: the input itself is rejected (e.g. templates for a checkpoint without a template
        # path); every retry would fail the same way
        if fails[t] >= max_fails or kind == "InputError":
            mark_failed(t, kind, msg)
        else:
            sched.requeue(t)
            ev(
                "retry",
                w=w.wid if w else -1,
                t=t,
                kind=kind,
                fails=fails[t],
                nographs=int(t in nog_targets),
            )

    def kill(w, reason):
        if not w.alive:
            return
        w.alive = False
        try:
            os.killpg(w.popen.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            w.popen.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
        lost = []
        retired = (
            w.retiring and not w.current and not w.computed
        )  # a small-only slot that exited when asked, everything written
        w.crashed = not retired
        if w.current:
            t = w.current[0]
            target_failed(
                w,
                t,
                f"worker_died:{reason}",
                f"worker {w.wid} died ({reason}) while running it",
            )
            lost.append(t)
        for t in reversed(
            sorted(w.computed) + w.queue
        ):  # computed but not yet written, or not started: no penalty
            sched.requeue(t)
            lost.append(t)
        for t, req in list(pending_revoke.items()):
            if req is w or t in w.queue:
                pending_revoke.pop(t)
                if req is not w and req is not None:
                    req.revoke_pending = False
        sched.drop_worker(w.wid)
        w.queue, w.current, w.computed, w.revoke_pending = [], None, set(), False
        ev(
            "retired" if retired else "dead",
            w=w.wid,
            inc=w.inc,
            reason=reason,
            rc=w.popen.returncode,
            requeued=",".join(lost) or "-",
        )
        if w.conn:
            try:
                w.conn.close()
            except OSError:
                pass
        w.conn = None
        if (
            w.slot == 0 and sched.unassigned() and w.respawns < max_respawns
        ):  # a small-only slot comes back via maybe_spawn_extras
            w.respawns += 1
            spawn(w)
        for v in workers:
            fill(v)

    def handle(w, msg):
        ts, kind, *a = msg
        w.last_msg = time.time()
        if kind == "ready":
            w.ready, w.load_s = True, w.load_s + a[0]
            w.first_ready = w.first_ready or ts
            ev("ready", w=w.wid, inc=w.inc, model_load_s=a[0], msa_depth=a[1])
        elif kind == "start":
            t = a[0]
            if t in w.queue:
                w.queue.remove(t)
            w.current = (t, ts)
            r = rows.setdefault(t, {})
            r.update(start=ts, w=w.wid, graphs=a[1])
            ev(
                "start",
                w=w.wid,
                t=t,
                graphs=int(a[1]),
                idle_before_s=round(ts - w.last_finish, 2) if w.last_finish else "-",
            )
            fill(w)
        elif kind == "progress":
            pass
        elif kind == "release":
            ev("graphs", w=w.wid, t=a[0], released_for_res_bucket=a[1])
        elif kind == "computed":
            t, gpu_s, lw = a
            w.current = None
            w.computed.add(t)
            dt = ts - rows[t]["start"]
            w.busy_s += dt
            w.last_finish = ts
            rows[t].update(computed=ts, gpu_s=gpu_s, load_wait_s=lw)
            ev(
                "computed",
                w=w.wid,
                t=t,
                gpu_s=gpu_s,
                load_wait_s=lw,
                est_s=info[t]["cost"],
            )
            fill(w)
        elif kind == "done":
            t = a[0]
            w.computed.discard(t)
            done.add(t)
            w.n_done += 1
            sched.remove(t)
            rows.setdefault(t, {})["done"] = ts
            ev("done", w=w.wid, t=t, n_done=len(done), of=len(items))
        elif kind == "fail":
            t, fk, m = a
            if w.current and w.current[0] == t:
                w.busy_s += ts - w.current[1]
                w.last_finish = ts
                w.current = None
            w.computed.discard(t)
            ev("fail", w=w.wid, t=t, kind=fk, msg=f"'{m[:120]}'")
            target_failed(w, t, fk, m)
            fill(w)
        elif kind == "revoked":
            t, ok = a
            req = pending_revoke.pop(t, None)
            if req is not None:
                req.revoke_pending = False
            ev("revoked", w=w.wid, t=t, ok=int(ok), for_w=req.wid if req else -1)
            if ok:
                if t in w.queue:
                    w.queue.remove(t)
                if req is not None and req.alive and req.conn and not req.queue:
                    sched.adopt(req.wid, t)
                    assign(req, t, "revoked")
                else:
                    sched.requeue(t)
            for v in workers:
                fill(v)
        elif kind == "groupcap":
            group_cap[int(a[0])] = int(a[1])
            ev("groupcap", w=w.wid, res_bucket=a[0], cap=a[1])
        elif kind == "bye":
            ev("bye", w=w.wid, worker_busy_s=a[0], rc=a[1])

    for w in workers:
        if w.slot == 0:  # small-only slots start on demand (maybe_spawn_extras)
            spawn(w)

    kill_at = kill_w = None
    if kill_test:
        s_, k_ = kill_test.split(":")
        kill_at, kill_w = T0 + float(s_), int(k_)

    def resolved():
        return len(done | failed) >= len(items)

    while True:
        while not incoming.empty():  # a new worker connection: hello identifies it
            c = incoming.get()
            try:
                ts, kind, wid, pid = c.recv()
            except Exception:
                c.close()
                continue
            w = workers[wid]
            if not w.alive or w.popen.pid != pid:
                c.close()
                continue
            w.conn = c
            w.last_msg = time.time()
            send(w, "init", {"group_cap": group_cap})
            ev("hello", w=wid, inc=w.inc, pid=pid)
            if ctl["exiting"]:  # respawned while the last targets finished elsewhere
                send(w, "exit")
            else:
                fill(w)
        conns = {w.conn: w for w in workers if w.alive and w.conn}
        for c in wait(list(conns), timeout=1.0) if conns else (time.sleep(1.0) or []):
            w = conns[c]
            try:
                while w.alive and c.poll():
                    handle(w, c.recv())
            except (EOFError, OSError):
                if ctl["exiting"]:
                    w.alive = False
                else:
                    kill(w, "connection closed")
        now = time.time()
        for w in workers:
            if not w.alive:
                continue
            if w.popen.poll() is not None and not ctl["exiting"]:
                if w.conn:  # read what it said before it died
                    try:
                        while w.conn.poll():
                            handle(w, w.conn.recv())
                    except (EOFError, OSError):
                        pass
                kill(w, f"exit {w.popen.returncode}")
            elif w.current and now - w.last_msg > stall:
                kill(w, f"stall {now - w.last_msg:.0f}s")
            elif not w.ready and now - w.spawn_t > startup_timeout:
                kill(w, "startup timeout")
            elif w.ready and not w.current:
                fill(w)
        if kill_at and now > kill_at:
            kv = workers[kill_w]
            if kv.alive and kv.current:
                ev(
                    "killtest",
                    w=kill_w,
                    pid=kv.popen.pid,
                    t=kv.current[0],
                    queued=",".join(kv.queue),
                )
                os.kill(kv.popen.pid, signal.SIGKILL)
                kill_at = None
        if resolved() and not ctl["exiting"]:
            ctl["exiting"] = True
            ctl["t_end"] = time.time()
            ev("resolved", done=len(done), failed=len(failed))
            for w in workers:
                if w.alive and w.conn:
                    send(w, "exit")
                elif w.alive:  # still starting (a respawn): it holds no work
                    w.alive = False
                    try:
                        os.killpg(w.popen.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
        if ctl["exiting"]:
            if (
                all(not w.alive or w.popen.poll() is not None for w in workers)
                or time.time() - ctl["t_end"] > 600
            ):
                break
        if not ctl["exiting"] and not any(w.alive for w in workers):
            ev(
                "abort",
                msg="no worker left (respawn limit)",
                done=len(done),
                failed=len(failed),
                left=len(items) - len(done | failed),
            )
            ctl["t_end"] = time.time()
            break

    for w in workers:
        if w.popen and w.popen.poll() is None:
            try:
                os.killpg(w.popen.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    stop_mps()
    listener.close()
    try:
        os.unlink(addr)
    except OSError:
        pass
    atexit.unregister(_cleanup)

    # ------------------------------------------------------------ summary
    wall = ctl["t_end"] - T0
    _gl: dict = {}  # per GPU: the last finish of any of its workers
    for w in workers:
        if w.last_finish:
            _gl[w.gpu] = max(_gl.get(w.gpu, 0.0), w.last_finish - T0)
    fin = list(_gl.values())
    per = []
    for w in workers:
        lf = (w.last_finish - T0) if w.last_finish else 0.0
        if not w.inc:  # a small-only slot that never started
            continue
        per.append(
            {
                "worker": w.wid,
                "gpu": w.gpu,
                **({"slot": w.slot} if K > 1 else {}),
                "incarnations": w.inc,
                "targets_done": w.n_done,
                "model_load_s": round(w.load_s, 1),
                "first_ready_s": round(w.first_ready - T0, 1)
                if w.first_ready
                else None,
                "busy_s": round(w.busy_s, 1),
                "idle_s": round(
                    max(
                        0.0,
                        lf - (w.first_ready - T0 if w.first_ready else 0.0) - w.busy_s,
                    ),
                    1,
                )
                if w.first_ready
                else None,
                "last_finish_s": round(lf, 1),
                "tail_idle_s": round(wall - lf, 1),
            }
        )
    summary = {
        "wall_s": round(wall, 1),
        "targets": len(items),
        "done": len(done),
        "failed": sorted(failed),
        "finish_spread_s": round(max(fin) - min(fin), 1) if fin else None,
        "per_gpu": per,
        "order": order,
        "lookahead": lookahead,
        "alloc_conf": alloc,
        "worker_args": worker_args,
        **(
            {
                "small_concurrency": K,
                "small_max_tokens": small_max_tokens,
                "mps": "CUDA_MPS_PIPE_DIRECTORY" in env_base,
            }
            if K > 1
            else {}
        ),
    }
    (out / "multi_summary.json").write_text(json.dumps(summary, indent=1))
    with open(out / "multi_targets.tsv", "w") as f:
        f.write(
            "target\tworker\ttokens\tbucket\test_s\tstart_s\tcomputed_s\tgpu_s\tload_wait_s\tgraphs\tfails\n"
        )
        for t in [it["t"] for it in items]:
            r = rows.get(t, {})
            st = r.get("start")
            f.write(
                f"{t}\t{r.get('w', '')}\t{info[t]['tokens']}\t{info[t]['bucket'][0]}/{info[t]['bucket'][1]}\t{info[t]['cost']}\t"
                f"{round(st - T0, 1) if st else ''}\t{round(r['computed'] - T0, 1) if r.get('computed') else ''}\t{r.get('gpu_s', '')}\t"
                f"{r.get('load_wait_s', '')}\t{int(r['graphs']) if 'graphs' in r else ''}\t{fails.get(t, 0)}\n"
            )
    ev(
        "summary",
        wall_s=summary["wall_s"],
        done=len(done),
        failed=len(failed),
        spread_s=summary["finish_spread_s"],
    )
    for r in per:
        ev("gpu", **r)
    _evf.close()
    return summary
