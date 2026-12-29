"""One GPU worker of a batch run (started by `foldjet.batch.runner` with CUDA_VISIBLE_DEVICES=k; never run by hand).

    python -m foldjet.batch.worker --wid K --addr SOCKET --authkey-file FILE --model MODEL --out DIR [options]

The model is loaded once. Targets arrive from the parent over a multiprocessing connection (a receiver thread): every assignment starts its input load
(thread pool) and queues its trunk_seed featurisations for a pool of forked feature processes (at most `--feature-ahead` results outstanding; a YAML
input only: an AF3 JSON input is featurised on the GPU thread). The GPU thread runs the targets of its local queue in order: every seed's trunk, then
its diffusion samples (trunk_seeds sampled together with `--group` > 1); the layout (`--layout`, `foldjet.batch.layout`) writes each seed and closes
the target (its `done` marker). The parent may revoke a queued, not yet started target.

Failures are reported, never retried here: out of memory with CUDA graphs -> the rest of this bucket runs without graphs on this worker and the parent
requeues the target (flagged no-graphs); a sticky CUDA error -> report, flush the writers, exit 75 (the parent respawns the worker).
PYTORCH_CUDA_ALLOC_CONF comes from the parent (the FoldJet default expandable_segments:True unless the user set one).
FF_ALLOW_SIZE_MISMATCH=1 skips the checkpoint blob size check (a local blob of another converter version; off by default).
"""
# ruff: noqa: PLR0912, PLR0915, T201, ANN, D103 - one long-lived process loop, kept linear like the runner it replaced

from __future__ import annotations

import argparse
import gc
import importlib
import json
import multiprocessing as mp
import os
import queue as _queue
import sys
import threading
import time
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np
import torch


def parse_seeds(text: str) -> list[tuple[int, int]]:
    """ "42,66" -> [(42, 42), (66, 66)] (trunk seed = diffusion seed, as `foldjet fold --seed`); "1:7" -> trunk seed 1, diffusion seed 7."""
    pairs = []
    for part in text.split(","):
        t, _, d = part.strip().partition(":")
        pairs.append((int(t), int(d or t)))
    if len({p[0] for p in pairs}) != len(pairs):
        message = f"every trunk seed may appear once: {text}"
        raise ValueError(message)
    return pairs


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m foldjet.batch.worker")
    p.add_argument("--wid", type=int, required=True)
    p.add_argument("--addr", required=True)
    p.add_argument("--authkey-file", required=True)
    p.add_argument("--model", default="af3")
    p.add_argument(
        "--checkpoint",
        default=None,
        help="a checkpoint file instead of the model's released / converted weights (e.g. a fine-tune's epochNNNN.miniworld.pt)",
    )
    p.add_argument("--out", required=True)
    p.add_argument(
        "--layout",
        default="foldjet.batch.layout:StandardLayout",
        help="module:Class writing the outputs (foldjet.batch.layout)",
    )
    p.add_argument(
        "--specs",
        default=None,
        help="a layout's input directory (the FoldBench layout: <specs>/<target>.yaml + .chains.json)",
    )
    p.add_argument(
        "--config-json",
        default=None,
        help="the full model configuration (foldjet.models.config.Config) as JSON; replaces the options below",
    )
    p.add_argument(
        "--samples",
        type=int,
        default=None,
        help="diffusion samples per seed (omitted: a YAML input's own count, else 5)",
    )
    p.add_argument(
        "--seeds",
        default=None,
        help="comma list of trunk seeds (diffusion seed = trunk seed), or trunk:diffusion pairs",
    )
    p.add_argument(
        "--nd",
        type=int,
        default=None,
        help="samples passed to the sampler (FoldBench runner option; --samples otherwise)",
    )
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--recycles", type=int, default=None)
    p.add_argument("--scope", default="trunk", choices=("trunk", "denoiser"))
    p.add_argument(
        "--backend",
        default="miniworld",
        help="kernel backend of the model (Config.backend): miniworld = FoldJet Engine kernels; anthropic = the engine's connection to Anthropic's released kernels; pytorch",
    )
    p.add_argument("--exec-extra", default="{}")
    p.add_argument(
        "--release-graphs",
        default=None,
        choices=("never", "bucket", "target"),
        help="drop the captured graphs at every residue-bucket change (bucket) or target (target); default never (the per-callable LRU "
        "bounds them), bucket with --no-overlap",
    )
    p.add_argument(
        "--no-overlap",
        action="store_true",
        help="the GPU thread waits for every trunk / sampler and decodes, ranks and hands over each seed itself, and graphs are released per "
        "residue bucket: the runner before 2026-11-29 (FoldBench F1 9.97 bf16 / 8.24 FP8 H100 GPU-h vs 9.44 / 7.76 overlapped)",
    )
    p.add_argument("--eager", action="store_true")
    p.add_argument(
        "--group",
        type=int,
        default=1,
        help="trunk_seeds of one target sampled in one sampler run (1 = one by one)",
    )
    p.add_argument(
        "--group-max-bucket",
        type=int,
        default=None,
        help="DEPRECATED (the earlier runner.s rule, residue buckets of 128); ignored unless --group-max-tokens 0",
    )
    p.add_argument(
        "--group-max-tokens",
        type=int,
        default=512,
        help="trunk_seeds are sampled together only when the target has <= this many AF3 tokens (exact, from the parent's size table); above, one by one",
    )
    p.add_argument("--max-graphs", type=int, default=32)
    p.add_argument("--feature-workers", type=int, default=3)
    p.add_argument(
        "--rank-workers",
        type=int,
        default=4,
        help="processes ranking the samples of a seed (foldjet.eval.ranking's DSSP surface) in parallel; 0 = on the decode thread",
    )
    p.add_argument(
        "--feature-ahead",
        type=int,
        default=6,
        help="featurised (target, trunk_seed) results allowed outstanding (DataLoader: workers x prefetch_factor)",
    )
    p.add_argument(
        "--feature-timeout",
        type=float,
        default=900.0,
        help="seconds the GPU thread waits for one featurisation before it featurises in-process",
    )
    p.add_argument(
        "--ccd-db",
        default=None,
        help="CCD database for AF3 JSON inputs (a YAML spec declares its own)",
    )
    p.add_argument("--loader-threads", type=int, default=2)
    p.add_argument("--writers", type=int, default=2)
    p.add_argument(
        "--af3-ranking",
        type=int,
        default=1,
        help="FoldBench layout: 1 = ranking.csv ranking_score is AlphaFold3's ranking (pTM/ipTM + 0.5 fraction_disordered - 100 has_clash); 0: pTM/ipTM only",
    )
    return p


def load_layout(spec: str, args, writer):
    module, _, name = spec.partition(":")
    return getattr(importlib.import_module(module), name)(args, writer)


def feature_item(
    layout,
    cache: dict,
    name: str,
    path: str,
    seed: int,
    model: str,
    msa_depth: int,
    bucketing: bool,
) -> dict:
    """(target, trunk_seed) -> the featurised model input, as the predictor would make it; keeps the last target's input in ``cache``."""
    try:
        from foldjet.data.inputs.build import limit_msa
        from foldjet.models.io import dense_atoms

        if cache.get("name") != name:
            cache["name"], cache["target"] = (
                name,
                limit_msa(layout.load_target(name, path).target, msa_depth),
            )  # the cap prepare_prediction applies
        target = cache["target"]
        key, result, _ = dense_atoms._prefetch_job(
            target, model, seed, str(target.spec.ccd_db), bucketing
        )
        return {
            "target": name,
            "seed": seed,
            "slot": (target.spec.name, int(seed), bucketing),
            "key": key,
            "sig": dense_atoms._spec_signature(target, seed, bucketing),
            "result": result,
            "error": None,
        }
    except Exception as exc:  # one bad input must not end the feature process
        return {
            "target": name,
            "seed": seed,
            "slot": None,
            "key": None,
            "sig": None,
            "result": None,
            "error": f"{type(exc).__name__}: {str(exc)[:300]}",
        }


class _ForkPool:
    class _R:
        def __init__(self, r):
            self._r = r

        def done(self):
            return self._r.ready()

        def result(self):
            return self._r.get()

    def __init__(self, n):
        self._p = mp.get_context("fork").Pool(n)

    def submit(self, fn, *a):
        return self._R(self._p.apply_async(fn, a))

    def shutdown(self):
        self._p.close()
        self._p.join()


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    if args.release_graphs is None:
        args.release_graphs = "bucket" if args.no_overlap else "never"
    WID = args.wid
    out = Path(args.out)

    import foldjet as ff
    from foldjet.models.grouped import GroupedUnsupported
    from foldjet.models.io import dense_atoms
    from foldjet.models.io.runtime import DeferredFinish

    def log(msg):
        print(f"MWW {time.strftime('%H:%M:%S')} w{WID} {msg}", flush=True)

    # ------------------------------------------------------------ connection to the parent
    conn = Client(args.addr, authkey=Path(args.authkey_file).read_bytes())
    _send_lock = threading.Lock()

    def send(*msg):
        with _send_lock:
            conn.send((time.time(), *msg))

    # ------------------------------------------------------------ model configuration (before any fork: the seeds and the layout need it)
    if args.config_json:
        config = json.loads(args.config_json)
        if not args.no_overlap and not args.eager:
            config.setdefault("execution", {})["deferred_finish"] = True
        execution = config.get("execution", {})
        graphs_on = bool(execution.get("cuda_graph")) and not args.eager
    else:  # the FoldBench runner's configuration
        config = {
            "precision": "bf16",
            "backend": args.backend,
            "diffusion": {"steps": args.steps},
        }
        graphs_on = not args.eager
        if not args.eager:
            config["execution"] = {
                "compile": False,  # ~1 % warm gain vs ~9 s per size bucket (2026-12-09)
                "cuda_graph": True,
                "bucketing": True,
                "scope": args.scope,
                "max_graphs": args.max_graphs,
                "deferred_finish": not args.no_overlap,
                **json.loads(args.exec_extra),
            }
        if args.recycles:
            config["trunk"] = {"recycles": args.recycles}
    if args.seeds:
        seeds = parse_seeds(args.seeds)
    else:  # the configuration's own seeds: exactly `foldjet fold` without seed flags
        from foldjet.api import resolve_config

        resolved = resolve_config(config)
        seeds = [(int(resolved.trunk_seed), int(resolved.diffusion_seed))]
    n_samples = args.nd if args.nd is not None else args.samples

    # ------------------------------------------------------------ forked helpers (before CUDA and before any thread)
    writer = _ForkPool(args.writers)
    rank_pool = None
    if (
        args.rank_workers > 0
    ):  # the samples of a seed ranked in parallel (same rows as in-thread); else the batch tail is this CPU work
        from foldjet.eval import ranking

        rank_pool = mp.get_context("fork").Pool(args.rank_workers)
        ranking.set_executor(rank_pool)
    layout = load_layout(args.layout, args, writer)
    dense_atoms.install_msa_feature_cache()  # before the forks: the feature processes inherit it
    import torch.multiprocessing as tmp  # tensor-sharing queues, as the DataLoader uses

    import foldjet.data.featurise.pipeline

    def _feature_main(jobq, resq):
        """A feature process: (target, path, trunk_seed, msa_depth, bucketing, epoch) jobs -> featurised items."""
        torch.set_num_threads(1)
        cache: dict = {}
        while True:
            job = jobq.get()
            if job is None:
                return
            t, path, s, depth, bucketing, epoch = job
            resq.put(
                (
                    epoch,
                    feature_item(
                        layout,
                        cache,
                        t,
                        path,
                        s,
                        args.model,
                        int(depth),
                        bool(bucketing),
                    ),
                )
            )

    _fctx = tmp.get_context("fork")
    jobq, resq = _fctx.Queue(), _fctx.Queue()
    fprocs: list = []

    def _spawn_features():
        for pr in list(fprocs):
            if not pr.is_alive():
                fprocs.remove(pr)
        while len(fprocs) < args.feature_workers:
            pr = _fctx.Process(target=_feature_main, args=(jobq, resq), daemon=True)
            pr.start()
            fprocs.append(pr)

    _spawn_features()
    # Overlap (default; --no-overlap = off): the staged entries return a DeferredFinish (ExecutionConfig.deferred_finish), and this thread decodes,
    # ranks and hands each seed to the layout while the GPU thread launches the next seed. With the per-seed host waits gone, the GPU is 99-100 %
    # busy in the steady state of a large target (nsys, 2026-11-29). Outputs are byte-identical to --no-overlap.
    decoder = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mw-decode")
    _decode_stream: list[torch.cuda.Stream] = []

    def _finish_deferred(res, d, t, pair, meta, rb, extra):
        """On the decode thread: wait for the seed's GPU work, decode it (own stream: the GPU thread's stream keeps running), write -> its
        ranking rows.
        """
        if not _decode_stream:
            _decode_stream.append(torch.cuda.Stream())
        with torch.cuda.stream(_decode_stream[0]):
            r = res.result()
        return layout.write_seed(r, d, t, pair, meta, rb, extra).result()

    loader = ThreadPoolExecutor(
        max_workers=args.loader_threads, thread_name_prefix="mw-load"
    )

    # ------------------------------------------------------------ local queue, prefetch on assignment
    lock = threading.Condition()
    local: deque = (
        deque()
    )  # assigned, not started: dicts t, path, bucket, tokens, nographs
    loading: dict = {}  # t -> future of layout.load(t, path)
    jobs: deque = (
        deque()
    )  # (t, path, s) featurisations not yet handed to the feature processes
    results: dict = {}  # (t, s) -> item
    epoch_of: dict = {}  # t -> assignment number; a result of an older assignment (revoked / failed) is discarded
    state = {
        "exit": False,
        "depth": None,
        "bucketing": True,
        "group_cap": {},
        "nographs_buckets": set(),
        "outstanding": 0,  # handed out, result not yet consumed
        "epoch": 0,
    }

    def _prefetchable(item) -> bool:
        # only a YAML spec prefetches; AF3 JSON / FASTA inputs featurise on the GPU thread
        return Path(item["path"]).suffix.lower() in {".yaml", ".yml"}

    def _pump():
        """Hand queued featurisations to the feature processes up to the outstanding limit (lock held)."""
        if state["depth"] is None:
            return
        while jobs and state["outstanding"] < args.feature_ahead:
            t, path, s = jobs.popleft()
            jobq.put((t, path, s, state["depth"], state["bucketing"], epoch_of[t]))
            state["outstanding"] += 1

    def _on_assign(item):
        t = item["t"]
        state["epoch"] += 1
        epoch_of[t] = state["epoch"]
        local.append(item)
        loading[t] = loader.submit(layout.load, t, item["path"])
        if _prefetchable(item):
            jobs.extend((t, item["path"], s) for s, _ in seeds)
        _pump()

    def _forget(t):
        """Drop everything prefetched for t (lock held)."""
        epoch_of.pop(t, None)
        f = loading.pop(t, None)
        if f is not None:
            f.cancel()
        for j in [j for j in jobs if j[0] == t]:
            jobs.remove(j)
        for k in [k for k in results if k[0] == t]:
            results.pop(k)
            state["outstanding"] -= 1
        _pump()

    def receiver():
        while True:
            try:
                msg = conn.recv()
            except (EOFError, OSError):
                log("parent connection closed; exiting after the current target")
                with lock:
                    state["exit"] = True
                    lock.notify_all()
                return
            kind = msg[0]
            with lock:
                if kind == "assign":
                    _on_assign(msg[1])
                    lock.notify_all()
                elif kind == "init":
                    state["group_cap"].update(
                        {int(k): v for k, v in msg[1].get("group_cap", {}).items()}
                    )
                elif kind == "revoke":
                    t = msg[1]
                    it = next((x for x in local if x["t"] == t), None)
                    if it is not None:
                        local.remove(it)
                        _forget(t)
                    send("revoked", t, it is not None)
                elif kind == "exit":
                    state["exit"] = True
                    lock.notify_all()

    def get_features(t, s):
        """The featurised item of (t, s), or None (featurise in-process) after --feature-timeout or when no feature process is alive."""
        t0 = time.time()
        while True:
            with lock:
                if (t, s) in results:
                    state["outstanding"] -= 1
                    it = results.pop((t, s))
                    _pump()
                    return it
            try:
                ep, it = resq.get(timeout=2.0)
            except _queue.Empty:
                it = None
            if it is not None:
                with lock:
                    if epoch_of.get(it["target"]) != ep:
                        state["outstanding"] -= 1
                        _pump()
                    else:
                        results[(it["target"], it["seed"])] = it
                continue
            if time.time() - t0 > args.feature_timeout:
                log(
                    f"feature wait for {t} seed {s} > {args.feature_timeout:.0f} s: featurise in-process"
                )
                return None
            if not any(pr.is_alive() for pr in fprocs):
                log("no feature process alive: respawning the pool")
                _spawn_features()

    # ------------------------------------------------------------ model
    threading.Thread(target=receiver, daemon=True, name="mw-recv").start()
    send("hello", WID, os.getpid())
    t_all = time.time()
    pending: list = []
    exit_code = 0
    busy_s = 0.0
    with ff.load_model(
        args.model,
        config=config,
        checkpoint=args.checkpoint,
        device="cuda:0",
        download=False,  # the parent process provisions once, before the workers
    ) as model:
        from foldjet.models.io.request import msa_depth_of

        bucketing = bool(model._options.config.execution.bucketing)
        ex = getattr(model, "_execution", None)
        load_s = time.time() - t_all
        log(f"model {args.model} loaded in {load_s:.0f} s")
        # Engine 3.x FP8 (the engine's FOLDJET_ENGINE_FP8 set): log the routes in force at load, the route counters after the first target and at exit (the
        # saturation check and redo below use fp8_mod).
        FP8 = None
        try:
            import foldjet_engine.fp8 as _fp8

            if _fp8.preset():
                FP8 = _fp8
                log(
                    f"FB_FP8 preset={_fp8.preset()} model={_fp8.model()} status={_fp8.status()}"
                )
        except ImportError:
            pass

        # FP8 guard contract (foldjet_engine/fp8.py): after every forward, outside any graph, fp8.check() once; True = a static-scale route saturated
        # and was rescaled -> run that forward again (at most 3 times). Active only when FOLDJET_ENGINE_FP8 is set; the counts go to run.json ("fp8").
        fp8_mod = None
        if FP8 is not None:  # the engine's own FOLDJET_ENGINE_FP8 switch is set (preset())
            fp8_mod = FP8

        gstate = {"res_bucket": None, "graphs": True}

        def res_bucket(inputs):
            from foldjet.batch.layout import residues

            return (residues(inputs) + 127) // 128

        def group_limit(bucket, tokens=None):
            """--group when the target has <= --group-max-tokens AF3 tokens, else 1; never above what an out-of-memory taught for this residue bucket or a smaller one."""
            if args.group_max_tokens and tokens is not None:
                cap = args.group if tokens <= args.group_max_tokens else 1
                return min(
                    [cap, *(c for b, c in state["group_cap"].items() if b <= bucket)]
                )
            cap = args.group if bucket <= (args.group_max_bucket or 8) else 1
            return min(
                [cap, *(c for b, c in state["group_cap"].items() if b <= bucket)]
            )

        def release_graphs(inputs):
            if args.eager or args.release_graphs == "never" or ex is None:
                return False
            bucket = res_bucket(inputs)
            if args.release_graphs == "bucket" and bucket == gstate["res_bucket"]:
                return False
            gstate["res_bucket"] = bucket
            torch.cuda.synchronize()
            for w in ex.wrappers:
                w.graphs.clear()
            gc.collect()
            torch.cuda.empty_cache()
            return True

        def set_graphs(on):
            """Turn the CUDA graphs of this process off / on without a restart: every wrapper bypassed (the denoiser still runs compiled), the sampler graph scope detached."""
            if ex is None or args.eager or on == gstate["graphs"]:
                return
            torch.cuda.synchronize()
            if not on:
                for w in ex.wrappers:
                    w.graphs.clear()
                    w.bypass += 1
                ex.release_sampler_graphs()
                ex.model.foldjet_sampler_scope = None
            else:
                for w in ex.wrappers:
                    w.bypass -= 1
                ex.model.foldjet_sampler_scope = ex.sampler_scope
            gstate["graphs"] = on
            gc.collect()
            torch.cuda.empty_cache()

        def finish(item, block=False):
            t, d, futs, meta = item
            if not block and not all(f.done() for f in futs):
                return False
            try:
                rank_rows = [r for f in futs for r in f.result()]
                layout.finish(
                    t,
                    d,
                    rank_rows,
                    {
                        **meta,
                        "rank_basis": meta["rank_basis"].get(
                            "v"
                        ),  # every seed is ranked once its future is done
                        "seeds": seeds,
                        "worker": WID,
                        "release_graphs": args.release_graphs,
                        "deferred_finish": not (args.no_overlap or args.eager),
                    },
                )
                print(
                    f"FB_DONE {t}: {meta['chains']} chains, {len(seeds)}x{n_samples or '-'} samples, {meta['gpu_s'] + meta['load_wait_s']:.1f} s on the GPU thread "
                    f"(load wait {meta['load_wait_s']:.1f} s, trunk {np.mean([x[1] for x in meta['timings_s']]):.1f} s per seed)",
                    flush=True,
                )
                send("done", t, round(meta["gpu_s"], 2), round(meta["load_wait_s"], 2))
            except Exception as exc:
                traceback.print_exc(limit=10)
                print(
                    f"FB_FAIL {t}: {type(exc).__name__}: {str(exc)[:200]}", flush=True
                )
                send("fail", t, "write:" + type(exc).__name__, str(exc)[:300])
            return True

        # The MSA cap comes from the resolved config alone. Planning the first
        # assigned target here instead made that target's input errors (e.g. an
        # InputError for templates on esmfold2) kill the worker before the
        # per-target try, so the coordinator respawned it until its retry cap.
        depth = msa_depth_of(model._options.config)
        with lock:
            state["depth"], state["bucketing"] = depth, bucketing
            _pump()
        pending_lock = threading.Lock()
        fin_stop = threading.Event()

        def finisher():
            """Closes targets (layout.finish: their done marker) as soon as their writers finish, not at the next target boundary."""
            while not fin_stop.wait(1.0):
                with pending_lock:
                    ready_ = [it for it in pending if all(f.done() for f in it[2])]
                    for it in ready_:
                        pending.remove(it)
                for it in ready_:
                    finish(it, block=True)

        threading.Thread(target=finisher, daemon=True, name="mw-finish").start()
        send("ready", round(load_s, 1), depth)
        log(
            f"ready: msa_depth {depth}, {args.feature_workers} feature processes x {args.feature_ahead} outstanding, seeds {seeds}"
        )

        while True:
            with lock:
                item = local.popleft() if local else None
                stop = state["exit"]
            if item is None:
                if stop:
                    break
                with lock:
                    if not local and not state["exit"]:
                        lock.wait(0.5)
                continue
            t = item["t"]
            failure = None
            d = out / t
            nog = (
                bool(item.get("nographs"))
                or tuple(item["bucket"]) in state["nographs_buckets"]
            )
            tw = time.time()
            send("start", t, not nog)
            try:
                meta_t, inputs = loading.pop(t).result()
                set_graphs(graphs_on and not nog)
                if release_graphs(inputs):
                    send("release", t, gstate["res_bucket"])
                torch.cuda.reset_peak_memory_stats()
                load_wait = time.time() - tw
                t0 = time.time()
                d.mkdir(parents=True, exist_ok=True)
                futs, timings, stages = [], [], []
                fetched = set()
                si = 0
                rb: dict = {}  # the ranking basis {"v": ...}, set when a seed is ranked
                fp8_info = {"checks": 0, "saturated": 0, "redo": 0, "unresolved": 0}
                if fp8_mod is not None:
                    fp8_mod.check()  # clear a flag left by loading or the previous target
                prefetch = _prefetchable(item)
                while si < len(seeds):
                    bucket = res_bucket(inputs)
                    g = max(
                        1, min(group_limit(bucket, item.get("tokens")), len(seeds) - si)
                    )
                    idx = list(range(si, si + g))
                    w0, f0 = (
                        dense_atoms.PREFETCH_TIMES["wait"],
                        dense_atoms.PREFETCH_TIMES["featurise_here"],
                    )
                    try:
                        with ExitStack() as stack:
                            recs = []
                            for k in idx:
                                s, sd = seeds[k]
                                tl = time.time()
                                if prefetch and k not in fetched:
                                    fetched.add(k)
                                    fi = get_features(t, s)
                                    if fi is not None:
                                        if fi["error"]:
                                            message = (
                                                f"featurisation failed: {fi['error']}"
                                            )
                                            raise RuntimeError(message)
                                        assert (fi["target"], fi["seed"]) == (t, s), (
                                            fi["target"],
                                            fi["seed"],
                                            t,
                                            s,
                                        )
                                        dense_atoms.provide_features_by_signature(
                                            fi["sig"], fi["result"]
                                        )
                                wait_loader = time.time() - tl
                                ts = time.time()
                                trunk = stack.enter_context(
                                    model.run_trunk(
                                        inputs,
                                        seed=s,
                                        # a YAML spec names its own database, and
                                        # plan_prediction refuses a second one
                                        ccd_db=(
                                            args.ccd_db
                                            if inputs.target is None
                                            else None
                                        ),
                                    )
                                )
                                recs.append(
                                    ((s, sd), trunk, time.time() - ts, wait_loader)
                                )
                            t_d0 = time.time()
                            grouped_now = g
                            native = layout.native_save
                            if g > 1:
                                try:
                                    results_ = model.sample_diffusion_group(
                                        [r[1] for r in recs],
                                        samples=n_samples,
                                        steps=args.steps,
                                        seed=recs[0][0][1],
                                    )
                                    extras = (
                                        [(model, r[1]) for r in recs]
                                        if native
                                        else [None] * len(recs)
                                    )
                                except GroupedUnsupported as why:
                                    log(
                                        f"group unsupported ({str(why)[:100]}); one by one"
                                    )
                                    grouped_now = 1
                                    results_ = [
                                        model.sample_diffusion(
                                            r[1],
                                            samples=n_samples,
                                            steps=args.steps,
                                            seed=r[0][1],
                                            out=layout.seed_dir(d, r[0])
                                            if native
                                            else None,
                                        )
                                        for r in recs
                                    ]
                                    extras = [None] * len(recs)
                            else:
                                results_ = [
                                    model.sample_diffusion(
                                        recs[0][1],
                                        samples=n_samples,
                                        steps=args.steps,
                                        seed=recs[0][0][1],
                                        out=layout.seed_dir(d, recs[0][0])
                                        if native
                                        else None,
                                    )
                                ]
                                extras = [None]
                            t_diff = (time.time() - t_d0) / g
                            if any(e is not None for e in extras):
                                # a grouped native save needs the trunk records after the sampler: hold them until the writes are done
                                held = [r[1] for r in recs]
                                stack.pop_all()
                            else:
                                held = []
                    except torch.OutOfMemoryError:
                        if g == 1:
                            raise
                        gc.collect()
                        torch.cuda.empty_cache()
                        state["group_cap"][bucket] = max(1, g // 2)
                        log(
                            f"FB_GROUP out of memory with {g} trunk_seeds at size bucket {bucket}; now at most {state['group_cap'][bucket]}"
                        )
                        send("groupcap", bucket, state["group_cap"][bucket])
                        continue
                    if fp8_mod is not None:
                        fp8_info["checks"] += 1
                        if fp8_mod.check():  # a route saturated: its scales were raised in place; run this group again (as the OOM path does)
                            fp8_info["saturated"] += 1
                            if fp8_info["redo"] < 3:
                                fp8_info["redo"] += 1
                                for h in held:
                                    h.close()
                                continue
                            fp8_info["unresolved"] += (
                                1  # still saturated after 3 redos: kept, flagged in run.json
                            )
                    seed_futs = []
                    for (pair, _trunk, t_trunk, wait_loader), res, extra in zip(
                        recs, results_, extras, strict=True
                    ):
                        if isinstance(
                            res, DeferredFinish
                        ):  # overlap: decode, rank and write on the decode thread
                            seed_futs.append(
                                decoder.submit(
                                    _finish_deferred, res, d, t, pair, meta_t, rb, extra
                                )
                            )
                        else:
                            seed_futs.append(
                                layout.write_seed(res, d, t, pair, meta_t, rb, extra)
                            )
                        timings.append(
                            (pair[0], round(t_trunk, 2), round(t_trunk + t_diff, 2))
                        )
                        stages.append(
                            {
                                "seed": pair[0],
                                "trunk": round(t_trunk, 2),
                                "diffusion": round(t_diff, 2),
                                "group": grouped_now,
                                "wait_loader": round(wait_loader, 2),
                                "wait_prefetch": round(
                                    (dense_atoms.PREFETCH_TIMES["wait"] - w0) / g, 2
                                ),
                                "featurise_here": round(
                                    (dense_atoms.PREFETCH_TIMES["featurise_here"] - f0)
                                    / g,
                                    2,
                                ),
                            }
                        )
                    if held:  # closed once this group's writes are done
                        for f in seed_futs:
                            f.result()
                        for h in held:
                            h.close()
                    futs.extend(seed_futs)
                    si += g
                    send("progress", t, si)
                gpu_s = time.time() - t0
                busy_s += gpu_s + load_wait
                with pending_lock:
                    pending.append(
                        (
                            t,
                            d,
                            futs,
                            {
                                "meta": meta_t,
                                "timings_s": timings,
                                "chains": len(meta_t)
                                if isinstance(meta_t, list)
                                else len(getattr(inputs.target, "chains", ()) or ()),
                                "rank_basis": rb,  # filled by layout.write_seed (maybe on the decode thread); read in finish()
                                "gpu_s": gpu_s,
                                "load_wait_s": load_wait,
                                "stages": stages,
                                "graphs": gstate["graphs"],
                                "fp8": fp8_info if fp8_mod is not None else None,
                                "peak_alloc_gib": round(
                                    torch.cuda.max_memory_allocated() / 2**30, 1
                                ),
                                "peak_reserved_gib": round(
                                    torch.cuda.max_memory_reserved() / 2**30, 1
                                ),
                            },
                        )
                    )
                send("computed", t, round(gpu_s, 2), round(load_wait, 2))
                if (
                    FP8 is not None
                    and hasattr(FP8, "route_stats")
                    and not state.get("fp8_routes_logged")
                ):
                    state["fp8_routes_logged"] = (
                        True  # once, after the first target: the routes this worker's model takes
                    )
                    log(
                        f"FB_FP8_ROUTES first_target={t} {json.dumps(FP8.route_stats(), sort_keys=True)}"
                    )
            except Exception as exc:
                busy_s += time.time() - tw
                kind = type(exc).__name__
                _c = exc
                while (
                    _c is not None and kind != "OutOfMemoryError"
                ):  # a capture wraps the OOM in a RuntimeError: look at the cause chain
                    _c = _c.__cause__ or _c.__context__
                    if type(_c).__name__ == "OutOfMemoryError":
                        kind = "OutOfMemoryError"
                traceback.print_exc(limit=30)
                failure = (kind, str(exc)[:300].replace("\n", " "))
            if failure is None:
                continue
            # outside the except block: its traceback no longer pins the failed target's GPU tensors
            kind, msg = failure
            with lock:
                _forget(t)
            if kind == "OutOfMemoryError":
                with_graphs = gstate["graphs"]
                if with_graphs:
                    state["nographs_buckets"].add(tuple(item["bucket"]))
                    set_graphs(False)
                gc.collect()
                torch.cuda.empty_cache()
                log(
                    f"FB_OOM {t} graphs={with_graphs}: the rest of bucket {item['bucket']} runs without CUDA graphs here"
                )
                send("fail", t, "oom_graphs" if with_graphs else "oom", msg)
                continue
            send("fail", t, kind, msg)
            if kind == "AcceleratorError":
                log("sticky CUDA error: flushing writers, exit 75")
                exit_code = 75
                break
        fin_stop.set()
        with pending_lock:
            rest = list(pending)
            pending.clear()
        for it in rest:
            finish(it, block=True)
        if (
            FP8 is not None and hasattr(FP8, "route_stats")
        ):  # engine >= 3.0.2: which FP8 routes fired (eager / capture-time counts; replays do not count)
            log(f"FB_FP8_ROUTES {json.dumps(FP8.route_stats(), sort_keys=True)}")
        send("bye", round(busy_s, 1), exit_code)
    for _ in fprocs:
        jobq.put(None)
    decoder.shutdown(wait=True)  # its last seeds before the writers stop
    writer.shutdown()
    if rank_pool is not None:
        rank_pool.close()
        rank_pool.join()
    loader.shutdown(wait=False, cancel_futures=True)
    log(
        f"FB_PREFETCH {dense_atoms.PREFETCH_STATS}; end {time.time() - t_all:.0f} s exit {exit_code}"
    )
    sys.stdout.flush()
    os._exit(exit_code)


if __name__ == "__main__":
    main()
