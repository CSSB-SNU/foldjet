"""BoltzGen training: the whole micro-batch (forward, loss, backward, gradient accumulation) as ONE CUDA graph per shape.

A training micro-batch of the engine-connected model is about 12 k kernels. The structure / trunk graphs of :mod:`foldjet.models.design.models.boltzgen.train`
replay the two biggest stretches; what stays eager (embedder, MSA, heads, losses, the autograd engine's node execution, one ``AccumulateGrad``
per parameter) is launch bound on one host thread: forward 38 ms + loss 23 ms + backward 103 ms of host time per micro-batch, the step period,
with the card waiting. Here ``Boltz.training_step`` is captured together with its backward:

* the batch is copied into static buffers (one ``_foreach_copy_``), the graph replays, and Lightning gets a tiny leaf loss to "back-propagate":
  every parameter gradient was already added, inside the graph, into the :class:`~foldjet.models.design.models.boltzgen.train.OwnedGrads` buffer that is also
  ``param.grad`` (``AccumulateGrad`` of a leaf whose ``.grad`` exists adds in place; the loss is divided by ``accumulate_grad_batches`` inside the
  graph, as Lightning divides it);
* the optimiser, the gradient clipping, the EMA and the logging stay outside (the optimiser reads the same buffers it always read);
* losses are read back only at the logging steps: the graph's loss tensors are cloned then, no host wait per micro-batch.

Randomness: nothing in the micro-batch draws from the host. Dropout masks (``rand_like``), the diffusion noise, the random rotation / translation
and the sigma draw are all ``torch.cuda`` generator draws, which a graph captured through ``torch.cuda.graph`` advances at every replay (the
generator state is registered with the graph: two replays differ, and under one seed the replayed stream is the eager stream). The only host draws
of the step, ``recycling_steps`` / ``sampling_steps`` (``numpy`` seeded by ``global_step``), are made OUTSIDE (:func:`boltz_draws`) and name the
graph: one per ``(recycling_steps, sampling_steps, batch shapes)``. The featuriser's randomness (crop, MSA sampling, masks of the data) lives in the
data loader workers and arrives as the batch tensors, which are inputs of the graph, not part of it. Seeds are set only by
:mod:`foldjet.runtime.utils.seed`.

A shape is run eagerly :data:`WARM` times first (every lazy initialisation happens outside the capture), then captured. The graphs share one
memory pool (their outputs are kept referenced, so no graph's output is ever handed to another's capture) with a cuBLAS workspace of their own
each (:func:`foldjet.models.execution.own_cublas_workspace`). A capture that fails turns the graphs off for good (``off`` says why); the step then
runs eagerly. ``runtime.off=micrograph`` selects the earlier per-stack graphs; ``runtime.off=micro_sharedpool`` gives every graph its own pool.

The prewarm (:meth:`MicroBatchGraph._prewarm`) captures every ``(draws, atom bucket, fake_atom_mask dtype)`` shape at the first batch, so no
capture lands in the steady window. Before each capture a probe runs the step eagerly on one side stream (its forward draws are the CUDA
generator draws the run has always made there; its backward only for the first draw of each batch shape, the one that builds the backward
kernels); the captures keep the allocator cache (``capture_graph(release_cache=False)``, one ``empty_cache`` at the end), and Python's cyclic
collector waits until the prewarm is over. The second mask dtype is captured with the first, its probes' draws undone and made again at its first
batch, so every micro-batch draws what it drew when each dtype was prewarmed at its own first batch.
"""

from __future__ import annotations

import collections
import contextlib
import time
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

#: Eager calls of a shape before it is captured (its first forward + backward run once as the probe of the capture).
WARM = 0
#: Eager calls of the run before the first capture (process-wide lazy state: cuBLAS handles, the first engine kernel builds).
GLOBAL_WARM = 2
#: Captured shapes kept (least recently used out first).
MAX_MICRO_GRAPHS = 64


def boltz_draws(module: Any) -> tuple[int, int]:
    """The two host draws of ``Boltz.training_step`` (recycling and sampling steps), exactly as upstream makes them."""
    from foldjet.runtime.utils.seed import numpy_generator

    args = module.training_args
    if module.no_random_recycling_training:
        recycling = int(args.recycling_steps)
    else:
        recycling = int(
            numpy_generator(module.global_step)
            .integers(0, args.recycling_steps + 1)
            .item()
        )
    if args.get("sampling_steps_random", None) is not None:
        sampling = int(
            numpy_generator(module.global_step).choice(args.sampling_steps_random)
        )
    else:
        sampling = int(args.sampling_steps)
    return recycling, sampling


class _Entry:
    """One captured shape."""

    def __init__(self, graph, names, static, loss, logs, key=()) -> None:
        self.graph = graph
        self.key = key
        self.names = names
        self.static = static  # name -> the graph's input buffer
        self.static_list = [static[n] for n in names]
        self.loss = loss  # the graph's (undivided) loss, a tensor of the pool
        self.logs = logs  # name -> (the graph's tensor, kwargs of the log call)


@contextlib.contextmanager
def _instance_attrs(owner: Any, **values: Any) -> Iterator[None]:
    """Set instance attributes for the duration; the earlier instance value (or its absence) comes back."""
    absent = object()
    held = {k: owner.__dict__.get(k, absent) for k in values}
    for k, v in values.items():
        object.__setattr__(owner, k, v)
    try:
        yield
    finally:
        for k, v in held.items():
            if v is absent:
                owner.__dict__.pop(k, None)
            else:
                object.__setattr__(owner, k, v)


class MicroBatchGraph:
    """``module.training_step`` replayed from one CUDA graph per shape (see the module docstring)."""

    def __init__(
        self,
        module: Any,
        owned: Any,
        *,
        accumulate: int = 1,
        draws: Callable[[Any], tuple] = boltz_draws,
        ignore: tuple[str, ...] = (),
        prewarm_atoms: tuple[int, ...] = (),
        draw_space: Callable[[Any], list[tuple]] | None = None,
        force_draws: Callable[[Any, tuple], Any] | None = None,
        shared_pool: bool = True,
        ready: Callable[[], bool] | None = None,
        prewarm_dtypes: dict[str, tuple[torch.dtype, ...]] | None = None,
    ) -> None:
        self.module, self.owned, self.accumulate, self.draws = (
            module,
            owned,
            max(1, int(accumulate)),
            draws,
        )
        self.original = module.training_step
        self.real_log = module.log
        self.real_training_log = module.training_log
        self.entries: collections.OrderedDict[tuple, _Entry] = collections.OrderedDict()
        self.seen: dict[tuple, int] = {}
        self.shapes: dict[
            str, set
        ] = {}  # observability: the distinct shapes of each batch tensor
        self.dtypes: dict[str, set] = {}
        self.off = ""
        self.capture_s = 0.0
        self.captures = self.replays = self.fallbacks = self.evictions = 0
        self.ready = ready  # a gate: no capture before it says so (the loss connection reads back its first calls on the host)
        self.ignore = frozenset(
            ignore
        )  # batch tensors the step never reads (their shapes follow the data, not the graph)
        self.prewarm_atoms, self.draw_space, self.force_draws = (
            tuple(prewarm_atoms),
            draw_space,
            force_draws,
        )
        self.prewarmed: set[tuple] = (
            set()
        )  # the dtype signatures of the batches whose shapes were captured ahead
        self.prewarm_dtypes = dict(
            prewarm_dtypes or {}
        )  # batch tensors whose dtype follows the data: every dtype is captured at the prewarm
        self.pending_draws: dict[
            tuple, int
        ] = {}  # dtype signature -> CUDA generator draws of its probes, made when its first batch arrives
        self.prewarm_s = 0.0
        self.phases: dict[
            str, float
        ] = {}  # seconds of the captures by phase (probe, own, record, end)
        self.replay_counts: collections.Counter = (
            collections.Counter()
        )  # replays per (draws, atoms, dtypes) key
        self.pool = torch.cuda.graph_pool_handle() if shared_pool else None
        self.probe_stream = None
        self.backward_probed: set[tuple] = (
            set()
        )  # the batch shapes whose backward kernels a probe has run
        self.shared_pool = shared_pool

    # -- the step -----------------------------------------------------------------------------------------------------
    def __call__(self, batch: dict, batch_idx: int, *rest: Any) -> Any:
        module = self.module
        usable = (
            not self.off
            and module.training
            and torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not torch.cuda.is_current_stream_capturing()
            and isinstance(batch, dict)
        )
        tensors = (
            {
                k: v
                for k, v in batch.items()
                if torch.is_tensor(v) and k not in self.ignore
            }
            if usable
            else {}
        )
        if not usable or any(not v.is_cuda for v in tensors.values()):
            self.fallbacks += 1
            return self.original(batch, batch_idx, *rest)
        for k, v in tensors.items():
            self.shapes.setdefault(k, set()).add(tuple(v.shape))
            self.dtypes.setdefault(k, set()).add(str(v.dtype))
        sig = tuple(str(v.dtype) for _, v in sorted(tensors.items()))
        if (
            self.prewarm_atoms
            and sig not in self.prewarmed
            and self.fallbacks >= GLOBAL_WARM
            and (self.ready is None or self.ready())
        ):
            self._prewarm(batch, tensors, batch_idx)
        if sig in self.pending_draws:
            # this signature was captured with the first one, its probes' draws undone; they are made now, where the run made them when
            # each signature was prewarmed at its own first batch (the random stream of every micro-batch is the one it always was)
            from foldjet.runtime.utils.seed import advance_cuda_offset

            advance_cuda_offset(self.pending_draws.pop(sig))
        key = (
            *self.draws(module),
            tuple((k, tuple(v.shape), v.dtype) for k, v in sorted(tensors.items())),
        )
        entry = self.entries.get(key)
        if entry is None:
            count = self.seen[key] = self.seen.get(key, 0) + 1
            if (
                count <= WARM
                or self.fallbacks < GLOBAL_WARM
                or (self.ready is not None and not self.ready())
            ):
                self.fallbacks += 1
                return self.original(batch, batch_idx, *rest)
            t0 = time.perf_counter()
            entry = self._capture(key, batch, tensors, batch_idx)
            self.capture_s += time.perf_counter() - t0
            if entry is None:
                self.fallbacks += 1
                return self.original(batch, batch_idx, *rest)
        else:
            self.entries.move_to_end(key)
        return self._replay(entry, tensors)

    def _replay(self, entry: _Entry, tensors: dict) -> torch.Tensor:
        start = time.time()
        module = self.module
        every = getattr(module, "log_loss_every_steps", 0) or 0
        logging = bool(every) and not module.global_step % every
        if logging:
            self.real_training_log()  # upstream logs the norms inside the step, before this micro-batch's backward
        torch._foreach_copy_(
            entry.static_list, [tensors[n] for n in entry.names], non_blocking=True
        )
        entry.graph.replay()
        self.replays += 1
        self.replay_counts[entry.key] += 1
        # what Lightning "back-propagates": a leaf, the gradients are already in the buffers (it divides by the accumulation count and
        # reaches only this leaf)
        loss = entry.loss.detach().clone().requires_grad_(True)
        module._fj_last_loss = loss
        if logging:
            for name, (value, kwargs) in entry.logs.items():
                self.real_log(name, value.clone(), **kwargs)
            self.real_log("train/forward_dur", time.time() - start)
            self.real_log("train/step_dur", time.time() - module.timestamp)
            module.timestamp = time.time()
        return loss

    # -- the capture ---------------------------------------------------------------------------------------------------
    def _own_leaves(self, leaves: list) -> None:
        """Give every parameter the graph's backward reaches its persistent gradient buffer BEFORE the capture (a buffer made inside it would
        live in the graph's pool). The halves of a fused weight (the engine's views) take no buffer: their gradient is added to the fused weight's
        inside the graph (``sync_packed_gradients``), whose buffer is owned instead.
        """
        halves = self.owned._halves()
        for p in leaves:
            if p in halves:
                self.owned._own(halves[p][0])
            else:
                self.owned._own(p)

    def _prewarm(self, batch: dict, tensors: dict, batch_idx: int) -> None:
        """Capture every (draws, atom bucket, dtype) shape of the run once, at the start, from the first batch resized to each bucket (and cast to
        each dtype of :attr:`prewarm_dtypes`): a lazy capture (0.5-1 s with the card idle) at every new shape would otherwise land inside the
        steady window. The batch's own dtype signature is captured first, as it always was; another signature's probes draw from the CUDA
        generator too, so the generator is put back after them and the same draws are made when that signature's first batch arrives
        (:attr:`pending_draws`), where a prewarm per signature made them.
        """
        import gc

        from foldjet.runtime.utils.seed import (
            cuda_rng_offset,
            cuda_rng_state,
            restore_cuda_rng_state,
        )

        t0 = time.perf_counter()
        own_sig = tuple(str(v.dtype) for _, v in sorted(tensors.items()))
        # the captures and probes build and drop autograd graphs of some 10 k nodes each: Python's cyclic collector, run every few hundred
        # allocations over the whole heap of the process, is held off until the prewarm is over (nothing of the prewarm is a cycle to collect)
        collecting = gc.isenabled()
        gc.disable()
        try:
            for variant in [tensors, *self._dtype_variants(tensors)]:
                sig = tuple(str(v.dtype) for _, v in sorted(variant.items()))
                if sig in self.prewarmed:
                    continue
                self.prewarmed.add(sig)
                held = None if sig == own_sig else cuda_rng_state()
                before = cuda_rng_offset()
                self._prewarm_signature(batch, variant, batch_idx)
                if held is not None:
                    self.pending_draws[sig] = cuda_rng_offset() - before
                    restore_cuda_rng_state(held)
        finally:
            if collecting:
                gc.enable()
        torch.cuda.empty_cache()  # once for the whole prewarm (the captures keep the probes' cached blocks)
        self.capture_s += time.perf_counter() - t0
        self.prewarm_s += time.perf_counter() - t0
        # the Philox offset after the prewarm: a change of the prewarm that keeps the run's random stream must print the same number
        print(
            f"MICRO_READY {time.time():.3f} prewarm_s {time.perf_counter() - t0:.1f} graphs {len(self.entries)} rng_offset {cuda_rng_offset()}"
            f" deferred {sorted(self.pending_draws.values())}",
            flush=True,
        )

    def _dtype_variants(self, tensors: dict) -> list[dict]:
        """``tensors`` with the tensors of :attr:`prewarm_dtypes` cast to each other combination of their dtypes (0/1 masks: exact)."""
        import itertools

        names = [n for n in sorted(self.prewarm_dtypes) if n in tensors]
        out = []
        for combo in itertools.product(*(self.prewarm_dtypes[n] for n in names)):
            if all(tensors[n].dtype == d for n, d in zip(names, combo, strict=True)):
                continue
            out.append(
                {
                    **tensors,
                    **{n: tensors[n].to(d) for n, d in zip(names, combo, strict=True)},
                }
            )
        return out

    def _prewarm_signature(self, batch: dict, tensors: dict, batch_idx: int) -> None:
        module = self.module
        n = int(batch["atom_pad_mask"].shape[-1])
        for draws in self.draw_space(module):
            for atoms in self.prewarm_atoms:
                moved = {k: resize_atoms(v, n, atoms) for k, v in tensors.items()}
                synth = {**batch, **moved}
                key = (
                    *draws,
                    tuple(
                        (k, tuple(v.shape), v.dtype) for k, v in sorted(moved.items())
                    ),
                )
                if key in self.entries or self.off:
                    continue
                with self.force_draws(module, draws):
                    entry = self._capture(key, synth, moved, batch_idx)
                self.seen[key] = self.seen.get(key, 0) + 1
                if entry is not None and key not in self.entries:
                    self.entries[key] = entry

    def _capture(
        self, key: tuple, batch: dict, tensors: dict, batch_idx: int
    ) -> _Entry | None:
        from foldjet_engine.kernels import _capture

        from foldjet.models.design.models.boltzgen.core import sync_packed_gradients
        from foldjet.models.execution import _reachable_leaves, capture_graph

        module = self.module
        names = sorted(tensors)
        static = {n: tensors[n].clone() for n in names}
        graph_batch = {**batch, **static}
        ac_on = torch.is_autocast_enabled()
        ac_dtype = torch.get_autocast_dtype("cuda") if ac_on else torch.bfloat16
        logs: dict[str, tuple] = {}

        def collect(name: str, value: Any, *_a: Any, **kwargs: Any) -> None:
            if torch.is_tensor(value):
                logs[name] = (value.detach(), kwargs)

        t_start = time.perf_counter()
        try:
            if hasattr(torch.autograd.graph, "set_override_stale_capture_stream"):
                torch.autograd.graph.set_override_stale_capture_stream(True)
            if hasattr(
                torch.autograd.graph, "set_warn_on_accumulate_grad_stream_mismatch"
            ):
                torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(False)
            torch.cuda.synchronize()
            # the logging of the step is replaced for the duration: every ``self.log`` value of the graph is kept as a graph tensor and logged
            # (cloned) by :meth:`_replay` at the logging steps; the norms of ``training_log`` are not part of the graph
            sm = getattr(module, "structure_module", None)

            def loud_loss(*a: Any, **k: Any) -> Any:
                # upstream turns an error of the loss into "skip this batch"; inside a capture that must be a visible capture failure
                try:
                    return sm.__class__.compute_loss(sm, *a, **k)
                except Exception:
                    import traceback as _tb

                    _tb.print_exc()
                    raise

            with (
                _instance_attrs(
                    module,
                    log=collect,
                    training_log=lambda *a, **k: None,
                    log_loss_every_steps=1,
                ),
                (
                    _instance_attrs(sm, compute_loss=loud_loss)
                    if sm is not None
                    else contextlib.nullcontext()
                ),
            ):
                # probe: which leaves the backward reaches (a parameter it never reaches keeps ``.grad`` None, as upstream's)
                if self.probe_stream is None:
                    self.probe_stream = torch.cuda.Stream()
                with torch.cuda.stream(
                    self.probe_stream
                ):  # one side stream for every probe: its cached blocks serve the next probe
                    probe = self.original(dict(graph_batch), batch_idx)
                    t_fwd = time.perf_counter()
                    if probe is None or not probe.requires_grad:
                        msg = "training_step returned no differentiable loss (the batch was skipped)"
                        raise RuntimeError(msg)
                    leaves = _reachable_leaves(
                        (probe,), set()
                    )  # from the forward's autograd graph alone
                    if key[-1] not in self.backward_probed:
                        # the backward kernels of these batch shapes are built here, not inside the capture; another draw of the same shapes
                        # (recycling steps) runs the same backward kernels, so its probe is the forward only: the forward is still run for
                        # every key, its CUDA generator draws (dropout, noise) are the ones the run has always made before a capture
                        with torch.autocast(
                            "cuda", enabled=False
                        ):  # a backward never runs inside the forward's autocast
                            torch.autograd.grad(probe, leaves, allow_unused=True)
                        self.backward_probed.add(key[-1])
                    del probe
                torch.cuda.synchronize()
                t_probe = time.perf_counter()
                logs.clear()
                self._own_leaves(leaves)
                torch.cuda.synchronize()
                t_own = time.perf_counter()
                with (
                    _capture.mutable_weights(),
                    capture_graph(pool=self.pool, release_cache=False) as graph,
                ):
                    with torch.autocast(
                        "cuda", enabled=ac_on, dtype=ac_dtype, cache_enabled=False
                    ):
                        loss = self.original(dict(graph_batch), batch_idx)
                    if loss is None or not loss.requires_grad:
                        msg = "training_step returned no differentiable loss (the batch was skipped)"
                        raise RuntimeError(msg)
                    with torch.autocast("cuda", enabled=False):
                        (loss / self.accumulate).backward()
                        sync_packed_gradients()
                    static_loss = loss.detach()
                    del loss
                    t_record = time.perf_counter()
            torch.cuda.synchronize()
            t_end = time.perf_counter()
            for name, value in (
                ("probe_fwd", t_fwd - t_start),
                ("probe", t_probe - t_start),
                ("own", t_own - t_probe),
                ("record", t_record - t_own),
                ("end", t_end - t_record),
            ):
                self.phases[name] = self.phases.get(name, 0.0) + value
        except Exception as exc:  # noqa: BLE001 - any capture failure leaves the step eager
            import traceback

            self.off = f"{type(exc).__name__}: {exc} | " + " <- ".join(
                f"{f.name}:{f.lineno}"
                for f in traceback.extract_tb(exc.__traceback__)[-6:]
            )
            traceback.print_exc()
            with contextlib.suppress(Exception):
                torch.cuda.synchronize()
            return None
        self.captures += 1
        entry = _Entry(graph, names, static, static_loss, dict(logs), key)
        while len(self.entries) >= MAX_MICRO_GRAPHS:
            self.entries.popitem(last=False)
            self.evictions += 1
        self.entries[key] = entry
        return entry

    def stats(self) -> dict[str, Any]:
        return {
            "captures": self.captures,
            "replays": self.replays,
            "eager": self.fallbacks,
            "evictions": self.evictions,
            "capture_s": round(self.capture_s, 1),
            "prewarm_s": round(self.prewarm_s, 1),
            "phases_s": {k: round(v, 2) for k, v in self.phases.items()},
            "keys_replayed": len(self.replay_counts),
            "replays_per_key": sorted(self.replay_counts.values(), reverse=True),
            "graphs": len(self.entries),
            "keys_seen": len(self.seen),
            "distinct_draws": len({k[:2] for k in self.seen}),
            "distinct_shape_sigs": len(
                {tuple((n, s) for n, s, _ in k[2]) for k in self.seen}
            ),
            "distinct_dtype_sigs": len(
                {tuple((n, d) for n, _, d in k[2]) for k in self.seen}
            ),
            "distinct_names": len({tuple(n for n, _, _ in k[2]) for k in self.seen}),
            "varying_dtypes": {
                k: sorted(v) for k, v in self.dtypes.items() if len(v) > 1
            },
            "top_key_counts": sorted(self.seen.values(), reverse=True)[:8],
            "varying_shapes": {
                k: (len(v), sorted(v)[:2])
                for k, v in sorted(self.shapes.items(), key=lambda kv: -len(kv[1]))[:8]
                if len(v) > 1
            },
            "shared_pool": self.shared_pool,
            "off": self.off[:300],
        }


@contextlib.contextmanager
def graph_microbatch(
    model: Any,
    owned: Any,
    *,
    accumulate: int = 1,
    shared_pool: bool = True,
    ready: Callable[[], bool] | None = None,
    ignore: tuple[str, ...] = (),
    prewarm_atoms: tuple[int, ...] = (),
    split: bool = False,
    canon_dtypes: bool = False,
) -> Iterator[MicroBatchGraph]:
    """Replay ``model.training_step`` (forward, loss, backward) from a CUDA graph per shape for the duration."""
    split = split and all(
        hasattr(model, a) for a in ("s_norm", "z_norm", "masker", "input_embedder")
    )
    runner = SplitMicroBatchGraph(
        model,
        owned,
        split=split,
        canon_dtypes=(
            {n: d[-1] for n, d in varying_dtypes(model).items()}
            if canon_dtypes
            else None
        ),
        accumulate=accumulate,
        shared_pool=shared_pool,
        ready=ready,
        ignore=ignore,
        prewarm_atoms=prewarm_atoms,
        draw_space=(split_draw_space if split else boltz_draw_space),
        force_draws=forced_boltz_draws,
        prewarm_dtypes=({} if canon_dtypes else varying_dtypes(model)),
    )

    def training_step(batch: dict, batch_idx: int, *rest: Any) -> Any:
        # a plain function: Lightning's ``is_overridden`` reads ``__code__`` of ``training_step``
        return runner(batch, batch_idx, *rest)

    model.training_step = training_step
    try:
        yield runner
    finally:
        model.__dict__.pop("training_step", None)
        print(
            f"micro-batch graph: {runner.stats()} keys {[(k[0], k[1]) for k in runner.entries]}",
            flush=True,
        )


def unsupported(module: Any) -> str | None:
    """Why this model's training step is not captured (None: it is): the confidence / affinity / inverse-folding steps read back the data."""
    for name in ("confidence_prediction", "affinity_prediction", "inverse_fold"):
        if getattr(module, name, False):
            return name
    return None


def ignored(module: Any) -> tuple[str, ...]:
    """Batch tensors this model's step never reads; their shapes follow the data (``r_set_to_rep_atom`` is ``[1, residues, atoms]``, read only by the
    confidence loss), so they must not name a graph.
    """
    del module
    return ("r_set_to_rep_atom",)


def varying_dtypes(module: Any) -> dict[str, tuple[torch.dtype, ...]]:
    """Batch tensors whose dtype follows the data, with every dtype they take. ``fake_atom_mask``: the featuriser concatenates per-token 0/1
    lists with ``np.concatenate``, which gives int64, or float64 when one of the lists is empty; the loss computes with the mask as it comes (a
    float64 mask makes that part of the loss float64), so both are captured, from one batch cast to the other (0/1: exact).
    """
    del module
    return {"fake_atom_mask": (torch.int64, torch.float64)}


def resize_atoms(value: torch.Tensor, n: int, target: int) -> torch.Tensor:
    """``value`` with every axis of length ``n`` (the atom axis) padded with zeros / cut to ``target`` (the padding of the featuriser is zeros)."""
    out = value
    for dim in range(1, value.dim()):
        if value.shape[dim] == n and n != target:
            if target > n:
                shape = list(out.shape)
                shape[dim] = target - n
                out = torch.cat([out, out.new_zeros(shape)], dim=dim)
            else:
                out = out.narrow(dim, 0, target)
    return out.contiguous()


def boltz_draw_space(module: Any) -> list[tuple[int, int]]:
    """Every ``(recycling_steps, sampling_steps)`` the step can draw."""
    args = module.training_args
    sampling = int(args.sampling_steps)
    if module.no_random_recycling_training:
        return [(int(args.recycling_steps), sampling)]
    return [(r, sampling) for r in range(int(args.recycling_steps) + 1)]


@contextlib.contextmanager
def forced_boltz_draws(module: Any, draws: tuple) -> Iterator[None]:
    """Make ``training_step`` draw exactly ``draws`` (recycling steps) for the duration."""
    args = module.training_args
    held = module.no_random_recycling_training, args.recycling_steps
    module.no_random_recycling_training, args.recycling_steps = True, int(draws[0])
    try:
        yield
    finally:
        module.no_random_recycling_training, args.recycling_steps = held


# -- the recycling passes as graphs of their own --------------------------------------------------------------------------------------------
def _tree_tensors(tree: Any) -> list[torch.Tensor]:
    """The tensors of a nested dict / tuple / list, in a fixed order."""
    if torch.is_tensor(tree):
        return [tree]
    if isinstance(tree, dict):
        return [t for k in sorted(tree) for t in _tree_tensors(tree[k])]
    if isinstance(tree, (tuple, list)):
        return [t for v in tree for t in _tree_tensors(v)]
    return []


def _tree_map(tree: Any, fn: Callable[[torch.Tensor], Any]) -> Any:
    """``tree`` with ``fn`` applied to each tensor (anything else is kept)."""
    if torch.is_tensor(tree):
        return fn(tree)
    if isinstance(tree, dict):
        return {k: _tree_map(v, fn) for k, v in tree.items()}
    if isinstance(tree, (tuple, list)):
        return type(tree)(_tree_map(v, fn) for v in tree)
    return tree


def _tree_sig(tree: Any) -> Any:
    if torch.is_tensor(tree):
        return (tuple(tree.shape), tree.dtype)
    if isinstance(tree, dict):
        return tuple((k, _tree_sig(tree[k])) for k in sorted(tree))
    if isinstance(tree, (tuple, list)):
        return tuple(_tree_sig(v) for v in tree)
    return repr(tree)


class _SplitEntry:
    """The embedder graph of one batch shape: the batch goes in, the recycling inputs land in a recycle graph's buffers."""

    def __init__(self, graph, names, static, recycle) -> None:
        self.graph, self.names, self.static, self.recycle = (
            graph,
            names,
            static,
            recycle,
        )
        self.static_list = [static[n] for n in names]


class SplitMicroBatchGraph(MicroBatchGraph):
    """:class:`MicroBatchGraph` whose recycling passes are graphs of their own, replayed ``recycling_steps`` times.

    One graph per ``(recycling_steps, atom bucket, mask dtype)`` of the whole micro-batch repeats the recycling passes inside every graph. Here
    a micro-batch is ``[embedder graph (per atom bucket)] -> recycle graph x r (one for the run) -> micro-batch graph (per atom bucket)``:

    * the micro-batch graph is ``Boltz.training_step`` with ``recycling_steps = 0`` (its one pass is the differentiated one), whose pass reads the
      previous pass's ``s`` / ``z`` from two static buffers (``s_norm`` / ``z_norm`` read the buffers instead of the zeros of the first pass);
      its backward is captured with it, as before. 4 recycling draws x 6 buckets (x 2 mask dtypes) graphs become 6 (x 2) + 6 + 1;
    * the embedder graph runs the masker, the input embedder, the initial embeddings and the recycle-invariant token-distance / template / MSA
      features (with gradients enabled, as ``Boltz.forward`` makes them: the kernels chosen follow the grad mode) into the recycle graph's input buffers and clears the ``s`` / ``z`` buffers; it is replayed only when ``r > 0``;
    * the recycle graph is one no-gradient pass (``s_recycle``, ``z_recycle``, token distance, template, MSA, Pairformer) over those buffers that
      writes its result back into the ``s`` / ``z`` buffers, replayed ``r`` times: every replay advances the CUDA generator, so the passes draw
      different dropout masks, as eager does. Under one seed the micro-batch is the eager one (loss bit-equal, gradients at the eager-vs-eager noise
      floor, ``tools/design_measure/accequiv_split.py``); the Philox offset after the step is the eager one.

    ``canon_dtypes``: batch tensors whose dtype follows the data (the 0/1 ``fake_atom_mask``: int64 or, when a token has no atoms, float64) are cast to the LAST dtype of :func:`varying_dtypes` (float64: the loss then computes that part in fp64 for every
    batch, as it does for the batches that arrive as float64) before they name a graph, which halves the graph count again.
    """

    def __init__(
        self,
        module: Any,
        owned: Any,
        *,
        split: bool = True,
        canon_dtypes: dict[str, torch.dtype] | None = None,
        **kw: Any,
    ) -> None:
        super().__init__(module, owned, **kw)
        self.split = bool(split)
        self.canon = dict(canon_dtypes or {})
        self.draw_r = 0
        self.draws = self._split_draws
        self.e_entries: dict[tuple, _SplitEntry] = {}
        self.r_entries: dict[Any, tuple] = {}  # recycle signature -> (graph, buffers)
        self.prev: tuple[torch.Tensor, torch.Tensor] | None = None
        self.split_s = 0.0
        self.e_replays = self.r_replays = 0

    def _split_draws(self, module: Any) -> tuple[int, int]:
        r, s = boltz_draws(module)
        self.draw_r = r
        return (0, s) if self.split else (r, s)

    def __call__(self, batch: dict, batch_idx: int, *rest: Any) -> Any:
        if isinstance(batch, dict):
            for n, d in self.canon.items():
                v = batch.get(n)
                if torch.is_tensor(v) and v.dtype != d:
                    batch[n] = v.to(d)
        return super().__call__(batch, batch_idx, *rest)

    # -- the step ---------------------------------------------------------------------------------------------------------------------------
    def _replay(self, entry: _Entry, tensors: dict) -> torch.Tensor:
        if not self.split:
            return super()._replay(entry, tensors)
        r = self.draw_r
        if r > 0:
            e = self.e_entries[tuple((k, s) for k, s, _ in entry.key[-1])]
            torch._foreach_copy_(
                e.static_list, [tensors[n] for n in e.names], non_blocking=True
            )
            e.graph.replay()
            self.e_replays += 1
            rgraph = e.recycle[0]
            for _ in range(r):
                rgraph.replay()
            self.r_replays += r
        else:
            self.prev[0].zero_()
            self.prev[1].zero_()
        return super()._replay(entry, tensors)

    # -- the capture ------------------------------------------------------------------------------------------------------------------------
    def _capture(
        self, key: tuple, batch: dict, tensors: dict, batch_idx: int
    ) -> _Entry | None:
        if not self.split:
            return super()._capture(key, batch, tensors, batch_idx)
        if (
            self.prev is None
            or tuple((k, s) for k, s, _ in key[-1]) not in self.e_entries
        ):
            t0 = time.perf_counter()
            try:
                self._capture_embedder(batch, tensors)
            except Exception as exc:  # noqa: BLE001 - any capture failure leaves the step eager
                import traceback

                self.off = f"split: {type(exc).__name__}: {exc} | " + " <- ".join(
                    f"{f.name}:{f.lineno}"
                    for f in traceback.extract_tb(exc.__traceback__)[-6:]
                )
                traceback.print_exc()
                with contextlib.suppress(Exception):
                    torch.cuda.synchronize()
                return None
            self.split_s += time.perf_counter() - t0
        with (
            self._static_prev(),
            forced_boltz_draws(self.module, (0, 0)),
        ):  # the micro-batch graph has no recycling passes of its own
            return super()._capture(key, batch, tensors, batch_idx)

    @contextlib.contextmanager
    def _static_prev(self) -> Iterator[None]:
        """``s_norm`` / ``z_norm`` of the pass read the recycle graph's ``s`` / ``z`` buffers (the ``zeros_like`` of the first pass is ignored)."""
        module = self.module
        with contextlib.ExitStack() as stack:
            for norm, buf in (
                (module.s_norm, self.prev[0]),
                (module.z_norm, self.prev[1]),
            ):
                original = norm.forward

                def forward(
                    _x: Any, *a: Any, _o: Any = original, _b: Any = buf, **k: Any
                ) -> Any:
                    return _o(_b, *a, **k)

                stack.enter_context(_instance_attrs(norm, forward=forward))
            yield

    def _inputs(self, feats: dict) -> dict:
        """What ``Boltz.forward`` computes before its recycling loop (and what the loop reads), as a dict of tensors / constants."""
        m = self.module
        feats = m.masker(feats)
        s_inputs = m.input_embedder(feats, use_kernels=m.use_kernels)
        s_init = m.s_init(s_inputs)
        z_init = m.z_init_1(s_inputs)[:, :, None] + m.z_init_2(s_inputs)[:, None, :]
        rel = m.rel_pos(feats)
        z_init = z_init + rel
        z_init = z_init + m.token_bonds(feats["token_bonds"].float())
        if m.bond_type_feature:
            z_init = z_init + m.token_bonds_type(feats["type_bonds"].long())
        z_init = z_init + m.contact_conditioning(feats)
        mask = feats["token_pad_mask"].float()
        pair_mask = mask[:, :, None] * mask[:, None, :]
        return {
            "s_init": s_init,
            "z_init": z_init,
            "s_inputs": s_inputs,
            "mask": mask,
            "pair_mask": pair_mask,
            "td": m.token_distance_module.precompute_distance_features(feats, rel)
            if m.use_token_distances
            else None,
            "tm": m.template_module.precompute_template_features(feats, pair_mask)
            if m.use_templates
            else None,
            "msa": m.msa_module.precompute_msa_features(s_inputs, feats),
        }

    def _pass(
        self, st: dict, s: torch.Tensor, z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One no-gradient recycling pass, as the loop body of ``Boltz.forward``."""
        m = self.module
        s = st["s_init"] + m.s_recycle(m.s_norm(s))
        z = st["z_init"] + m.z_recycle(m.z_norm(z))
        if m.use_token_distances:
            z = z + m.token_distance_module(
                z,
                None,
                st["pair_mask"],
                None,
                use_kernels=m.use_kernels,
                precomputed_a_ij=st["td"],
            )
        if m.use_templates and not st["tm"]["empty"]:
            z = z + m.template_module(
                z,
                None,
                st["pair_mask"],
                use_kernels=m.use_kernels,
                precomputed=st["tm"],
            )
        z = z + m.msa_module(
            z, st["s_inputs"], None, use_kernels=m.use_kernels, precomputed=st["msa"]
        )
        return m.pairformer_module(
            s, z, mask=st["mask"], pair_mask=st["pair_mask"], use_kernels=m.use_kernels
        )

    def _capture_embedder(self, batch: dict, tensors: dict) -> None:
        from foldjet_engine.kernels import _capture

        from foldjet.models.execution import capture_graph

        names = sorted(tensors)
        static = {n: tensors[n].clone() for n in names}
        graph_batch = {**batch, **static}
        ac_on = torch.is_autocast_enabled()
        ac_dtype = torch.get_autocast_dtype("cuda") if ac_on else torch.bfloat16

        def ac() -> Any:
            return torch.autocast(
                "cuda", enabled=ac_on, dtype=ac_dtype, cache_enabled=False
            )

        if self.probe_stream is None:
            self.probe_stream = torch.cuda.Stream()
        torch.cuda.synchronize()
        with (
            torch.cuda.stream(self.probe_stream),
            _capture.mutable_weights(),
            torch.enable_grad(),
            ac(),
        ):
            probe = self._inputs(
                dict(graph_batch)
            )  # the lazy state of the embedder / feature builders is made here, not inside the capture
            sig = _tree_sig(probe)
            if sig not in self.r_entries:
                buffers = _tree_map(probe, lambda t: t.detach().clone())
                zeros = (
                    torch.zeros_like(buffers["s_init"]),
                    torch.zeros_like(buffers["z_init"]),
                )
                with torch.no_grad():
                    s_out, z_out = self._pass(
                        buffers, *zeros
                    )  # warm-up of the pass; its output dtypes are those of the loop's carried state
                if self.prev is None:
                    self.prev = (torch.zeros_like(s_out), torch.zeros_like(z_out))
                torch.cuda.synchronize()
        torch.cuda.current_stream().wait_stream(self.probe_stream)
        torch.cuda.synchronize()
        if sig not in self.r_entries:
            with (
                _capture.mutable_weights(),
                capture_graph(pool=self.pool, release_cache=False) as rgraph,
                torch.no_grad(),
                ac(),
            ):
                s, z = self._pass(buffers, self.prev[0], self.prev[1])
                self.prev[0].copy_(s)
                self.prev[1].copy_(z)
            self.r_entries[sig] = (rgraph, buffers)
        recycle = self.r_entries[sig]
        del probe
        with (
            _capture.mutable_weights(),
            capture_graph(pool=self.pool, release_cache=False) as egraph,
            torch.enable_grad(),
            ac(),
        ):
            out = self._inputs(
                dict(graph_batch)
            )  # with gradients enabled, as Boltz.forward computes them: the kernels chosen follow the grad mode
            for dst, src in zip(
                _tree_tensors(recycle[1]), _tree_tensors(out), strict=True
            ):
                dst.copy_(src.detach())
            self.prev[0].zero_()
            self.prev[1].zero_()
        del out
        torch.cuda.synchronize()
        self.e_entries[tuple((n, tuple(static[n].shape)) for n in names)] = _SplitEntry(
            egraph, names, static, recycle
        )

    def stats(self) -> dict[str, Any]:
        out = super().stats()
        out.update(
            split=self.split,
            embedder_graphs=len(self.e_entries),
            recycle_graphs=len(self.r_entries),
            embedder_replays=self.e_replays,
            recycle_replays=self.r_replays,
            split_capture_s=round(self.split_s, 1),
        )
        return out


def split_draw_space(module: Any) -> list[tuple[int, int]]:
    """The one micro-batch graph of a split run: ``recycling_steps = 0`` (the recycling passes are the recycle graph's)."""
    return [(0, int(module.training_args.sampling_steps))]
