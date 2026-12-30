# Optional chemistry/GPU backends load at the selected execution boundary.
"""Execution boundaries: bounded compile + CUDA-graph callables, complete-forward measurements."""

from __future__ import annotations

import contextlib
import dataclasses
import gc
import importlib
import time
from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Protocol, TypeVar, cast

import numpy as np
import torch

from foldjet.runtime.utils.seed import RNGState, fork_torch_rng

if TYPE_CHECKING:
    from collections.abc import Callable

    from foldjet.models.config import ExecutionConfig


def _unique_graphs() -> int:
    """Graphs ``torch.compile`` has built so far; ``torch._dynamo`` (1 s to import) is loaded only by a command that asks."""
    from torch._dynamo.utils import counters

    return counters["stats"]["unique_graphs"]


#: `Execution.release_fold_state` frees a fold's diffusion state (before that fold's heads and before the next fold's trunk) only when the kept pair
#: holds at least this many bytes: below it the release costs more (gc, synchronize, per-fold graphs rebuilt) than it saves. The engine tables
#: derived from the kept pair (the token-DiT pair biases, about 3x its bytes) are not counted, so the bound is 2 GiB, not the 4 GiB of the banded
#: conditioning: OpenDDE n = 16 keeps 3.75 GiB (11.3 GiB of engine bias behind it) and has to release.
RELEASE_MIN_BYTES = 2 << 30


def _clear_cublas_workspaces() -> None:
    # torch's own capture code (inductor cudagraph trees) calls it
    clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    if clear is not None:
        clear()


@contextlib.contextmanager
def own_cublas_workspace():
    """Around a CUDA-graph capture: the graph gets a cuBLAS / cuBLASLt workspace of its own, in its own memory pool.

    torch keeps one cuBLAS workspace per (handle, stream) for the life of the process and hands it to every later call on that stream, captured
    or not. The first capture on the (shared) capture stream allocates it from THAT graph's private pool, and every later capture bakes the same
    address in. Once that first graph is dropped (an LRU eviction, ``release_fold``, a caller freeing its graphs) and its pool goes back to the
    driver (``torch.cuda.empty_cache``, which every capture runs), the others still read and write the freed block: a per-shape sampler graph
    replayed after the trunk graphs of an earlier size were dropped gave non-finite coordinates (the block reused by another tensor) or a
    segmentation fault inside ``cuGraphLaunch`` (the block unmapped). Clearing the workspaces before the capture makes the capture allocate its
    own (from its pool, freed with it); clearing them after it keeps the next capture, or an eager call, from inheriting it. The pattern of
    torch's own CUDA-graph trees (``torch._inductor.cudagraph_trees.clear_cublas_manager``). Every capture site of FoldJet uses it: a graph
    captured without it could again share a workspace that the clearing here returns to a pool."""
    _clear_cublas_workspaces()
    try:
        yield
    finally:
        _clear_cublas_workspaces()


def new_graph() -> torch.cuda.CUDAGraph:
    """An empty ``torch.cuda.CUDAGraph`` (the only place besides :func:`capture_graph` that builds one)."""
    return torch.cuda.CUDAGraph()


@contextlib.contextmanager
def capture_graph(
    graph: torch.cuda.CUDAGraph | None = None,
    *,
    pool: Any = None,
    stream: torch.cuda.Stream | None = None,
    capture_error_mode: str = "thread_local",
    generator: torch.Generator | None = None,
    release_cache: bool = True,
):
    """The one way FoldJet captures a CUDA graph: ``with capture_graph(pool=..., stream=...) as graph: out = fn(...)``.

    * ``own_cublas_workspace`` always surrounds the capture: ``torch.cuda.graph`` runs ``empty_cache`` on entry, which frees torch's per-(handle,
      stream) cuBLAS workspace, and an earlier graph's fp32 split-K GEMMs then write into the freed memory (Warp illegal address).
    * ``capture_error_mode`` is ``thread_local``: another thread of the process (a data loader's pin-memory thread, a finishing thread decoding the
      previous sample) may use CUDA while the capture runs; torch's default ``global`` mode fails that thread's call or the capture. Pass
      ``"global"`` only for a process known to be single-threaded.
    * Never put ``torch.autocast`` around the capture of a backward pass (``make_graphed``: it switches autocast off for the capture; a
      ``torch.autograd`` backward captured under autocast replays the casts of the wrong dtype). A site that captures a forward under autocast
      enters it itself, with ``cache_enabled=False`` (a cast made during the capture would live in the graph pool).
    * DataLoader ``pin_memory`` must be off while a graph is captured in the same process (``cudaHostAlloc`` during a capture fails it): the
      BoltzGen training loader defaults to it.

    ``generator`` registers a custom CUDA generator's state with the graph before the capture. Yields the graph (a new one unless given).

    ``release_cache=False`` skips the entry's ``torch.cuda.empty_cache`` (and the pinned host cache's): a caller that captures many graphs in a row
    with eager work between them (a probe of each shape) keeps its cached blocks instead of handing gigabytes back to the driver and allocating
    them again at every capture; it releases the cache itself, once, when the captures are done."""
    if graph is None:
        graph = torch.cuda.CUDAGraph()
    if generator is not None:
        graph.register_generator_state(generator)
    entry = torch.cuda.graph if release_cache else _GraphKeepingCache
    with (
        own_cublas_workspace(),
        entry(graph, pool=pool, stream=stream, capture_error_mode=capture_error_mode),
    ):
        yield graph


class _GraphKeepingCache(torch.cuda.graph):
    """``torch.cuda.graph`` whose entry keeps the allocator caches (the rest of the entry, and the exit, are torch's)."""

    def __enter__(self) -> None:
        torch.cuda.synchronize()
        self.stream_ctx.__enter__()
        self.cuda_graph.capture_begin(
            *self.pool, capture_error_mode=self.capture_error_mode
        )


def make_graphed(
    module_or_fn: Any, sample_args: tuple, *, num_warmup_iters: int = 3, **kwargs: Any
) -> Any:
    """``torch.cuda.make_graphed_callables`` (forward AND backward graphs) with its own cuBLAS workspace and autocast OFF.

    The captured backward must not be recorded under autocast (the ``GraphedGradModule`` fix, 32a1f95): the caller enters the autocast of the
    replay itself, around the call of the returned callable."""
    with own_cublas_workspace(), torch.autocast("cuda", enabled=False):
        return torch.cuda.make_graphed_callables(
            module_or_fn, sample_args, num_warmup_iters=num_warmup_iters, **kwargs
        )


def _reachable_leaves(outputs: tuple, exclude: set[int]) -> list[torch.Tensor]:
    """Every leaf tensor that requires grad and that autograd reaches from ``outputs`` (an ``AccumulateGrad`` node's ``variable``), in discovery order.

    A module's ``parameters()`` is not that set: a block of the engine reads weights that live in another module (the conditioning's pair-bias
    projections) or are views over one fused weight (the swish gate's two halves). ``torch.autograd.grad`` over ``module.parameters()`` alone
    never computes their gradients."""
    seen: set[int] = set()
    leaves: list[torch.Tensor] = []
    stack = [o.grad_fn for o in outputs if o.grad_fn is not None]
    while stack:
        node = stack.pop()
        if node is None or id(node) in seen:
            continue
        seen.add(id(node))
        variable = getattr(node, "variable", None)
        if variable is not None:
            if variable.requires_grad and id(variable) not in exclude:
                leaves.append(variable)
            continue
        stack.extend(fn for fn, _ in node.next_functions)
    return leaves


def make_graphed_accumulating(
    module: torch.nn.Module,
    sample_args: tuple,
    grad_buffer: Callable[[torch.nn.Parameter], torch.Tensor | None],
    *,
    num_warmup_iters: int = 3,
) -> Callable[..., tuple]:
    """A module's forward AND backward as two CUDA graphs whose parameter gradients accumulate INSIDE the backward graph.

    ``torch.cuda.make_graphed_callables`` hands the parameters' gradients back to autograd: one ``AccumulateGrad`` (an eager ``add_``, one
    launch from the host) per parameter per backward, and, while ``param.grad`` is ``None``, ``param.grad`` IS the graph's static buffer (the next
    replay rewrites it). Here the parameters are not inputs of the autograd function: the backward graph computes their gradients and adds them,
    with one foreach kernel, into the buffer ``grad_buffer(param)`` (a tensor that lives as long as the graph, e.g. a persistent ``param.grad``;
    ``None`` leaves that parameter's gradient out). The caller zeroes the buffers in place between optimiser steps. Graph capture is
    ``make_graphed``'s (the module's own cuBLAS workspace, autocast off, one private pool for the pair of graphs); the outputs are tensors, the
    arguments tensors (a ``requires_grad`` argument gets its gradient returned to autograd, as before). Returns ``fn(*tensors) -> tuple``."""
    n_user = len(sample_args)
    static_in = tuple(sample_args)
    wanted = [i for i, a in enumerate(static_in) if a.requires_grad]
    with own_cublas_workspace(), torch.autocast("cuda", enabled=False):
        torch.cuda.synchronize()
        with torch.cuda.stream(torch.cuda.Stream()):
            probe = tuple(module(*static_in))
            found = _reachable_leaves(
                tuple(o for o in probe if o.requires_grad), {id(a) for a in static_in}
            )
            del probe
        torch.cuda.synchronize()
        params = list(
            dict.fromkeys(
                [*(p for p in module.parameters() if p.requires_grad), *found]
            )
        )
        surface = [static_in[i] for i in wanted] + params
        got: tuple = (None,) * len(surface)
        with torch.cuda.stream(torch.cuda.Stream()):
            for _ in range(num_warmup_iters):
                outs = tuple(module(*static_in))
                og = tuple(o for o in outs if o.requires_grad)
                if og:
                    got = torch.autograd.grad(
                        og,
                        surface,
                        tuple(torch.empty_like(o) for o in og),
                        only_inputs=True,
                        allow_unused=True,
                    )
            used = [
                g is not None for g in got[len(wanted) :]
            ]  # a parameter this module never reads keeps ``.grad`` None (the optimiser skips it)
            del outs, og, got
        # BEFORE the capture: a buffer allocated inside it would live in the graph's pool
        buffers = [
            grad_buffer(p) if u else None for p, u in zip(params, used, strict=True)
        ]
        torch.cuda.synchronize()
        pool = torch.cuda.graph_pool_handle()
        fwd_graph, bwd_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(fwd_graph, pool=pool):
            static_outs = tuple(module(*static_in))
        og = tuple(o for o in static_outs if o.requires_grad)
        static_go = tuple(torch.empty_like(o) for o in og)
        static_gi: tuple = ()
        if og:
            with torch.cuda.graph(bwd_graph, pool=pool):
                grads = torch.autograd.grad(
                    og, surface, static_go, only_inputs=True, allow_unused=True
                )
                static_gi = tuple(grads[: len(wanted)])
                targets, values = [], []
                for buffer, g in zip(buffers, grads[len(wanted) :], strict=True):
                    if g is None or buffer is None:
                        continue
                    targets.append(buffer)
                    values.append(g if g.dtype == buffer.dtype else g.to(buffer.dtype))
                if targets:
                    torch._foreach_add_(targets, values)
                del targets, values, grads
    grad_slots = dict(enumerate(wanted))
    out_requires = [o.requires_grad for o in static_outs]

    class Graphed(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, anchor: torch.Tensor, *inputs: torch.Tensor) -> tuple:  # noqa: ARG004
            for static, live in zip(static_in, inputs, strict=True):
                if static.data_ptr() != live.data_ptr():
                    static.copy_(live)
            fwd_graph.replay()
            return tuple(o.detach() for o in static_outs)

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx: Any, *grads: torch.Tensor) -> tuple:  # noqa: ARG004
            it = iter(zip(out_requires, grads, strict=True))
            targets = [g for need, g in it if need]
            for static, g in zip(static_go, targets, strict=True):
                if g is None:
                    static.zero_()
                elif static.data_ptr() != g.data_ptr():
                    static.copy_(g)
            bwd_graph.replay()
            result: list = [None] * (n_user + 1)
            for j, i in grad_slots.items():
                g = static_gi[j]
                result[i + 1] = None if g is None else g.detach()
            return tuple(result)

    anchor = torch.zeros(
        (), device=static_in[0].device if static_in else "cuda", requires_grad=True
    )

    def graphed(*user_args: torch.Tensor) -> tuple:
        # ``anchor`` makes the outputs require grad even when no argument does (the parameters are not inputs here)
        return Graphed.apply(anchor, *user_args)

    graphed.fwd_graph, graphed.bwd_graph = fwd_graph, bwd_graph  # type: ignore[attr-defined]
    return graphed


class ExecutionPolicy(Protocol):
    """Configuration supplied by the terminal application."""

    compile: bool
    cuda_graph: bool
    max_graphs: int
    graph_pool_snapshot: bool


def _map(value: Any, tensor_fn: Callable[[torch.Tensor], torch.Tensor]) -> Any:
    if isinstance(value, torch.Tensor):
        return tensor_fn(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.replace(
            value,
            **{
                f.name: _map(getattr(value, f.name), tensor_fn)
                for f in dataclasses.fields(value)
                if f.init
            },
        )
    if isinstance(value, dict):
        return type(value)((k, _map(v, tensor_fn)) for k, v in value.items())
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return type(value)(*(_map(v, tensor_fn) for v in value))
    if isinstance(value, (list, tuple)):
        return type(value)(_map(v, tensor_fn) for v in value)
    if value is None or isinstance(
        value, (str, int, float, bool, torch.dtype, torch.device)
    ):
        return value
    raise TypeError(f"Unsupported graph input/output type: {type(value).__name__}")


def _flatten(value):
    tensors = []

    def add(t):
        if t.device.type == "cpu":
            if t.numel() > 64 or t.dtype not in (torch.int32, torch.int64, torch.bool):
                raise ValueError(
                    "Only small integer CPU shape metadata is supported in CUDA graphs"
                )
            return (
                "cpu_metadata",
                tuple(t.shape),
                str(t.dtype),
                tuple(t.reshape(-1).tolist()),
            )
        tensors.append(t)
        return (
            "tensor",
            len(tensors) - 1,
            tuple(t.shape),
            str(t.dtype),
            str(t.device),
            tuple(t.stride()),
        )

    # Dataclasses cannot always be rebuilt with signature tuples in tensor fields.
    def visit(v):
        if isinstance(v, torch.Tensor):
            return add(v)
        if dataclasses.is_dataclass(v) and not isinstance(v, type):
            return (
                type(v),
                # `input_shape` of an atom-layout gather is only a validity check (the padded layout must be at least as large as the real input).
                # It holds the UNPADDED token count and would make every target of one bucket a different graph; it never shapes a computation.
                tuple(
                    (
                        f.name,
                        None if f.name == "input_shape" else visit(getattr(v, f.name)),  # noqa: F821 - see `del visit`
                    )
                    for f in dataclasses.fields(v)
                    if f.init
                ),
            )
        if isinstance(v, dict):
            return (type(v), tuple((k, visit(x)) for k, x in v.items()))  # noqa: F821 - see `del visit`
        if isinstance(v, (tuple, list)):
            return (type(v), tuple(visit(x) for x in v))  # noqa: F821 - see `del visit`
        if v is None or isinstance(
            v, (str, int, float, bool, torch.dtype, torch.device)
        ):
            return v
        raise TypeError(f"Unsupported graph input: {type(v).__name__}")

    result = visit(value)
    # The recursive closure references its own cell: a reference cycle that keeps `tensors` (every graph input, e.g. the cold forward's pair tensors:
    # 3 GiB at boltz2 n = 16) alive until a full collection, whose timing then shifts the peak memory between engine versions.
    # (ruff then reports the recursive `visit(...)` calls as F821: the scoped noqa above says why.)
    del visit
    return result, tensors


def _static_inputs(on: bool):
    """The engine's ``static_weights`` + ``static_inputs`` scopes while a graph is captured; a no-op when off.

    ``static_weights``: the weights stay fixed between replays (inference). ``static_inputs``: the
    callable's pair and conditioning inputs keep their contents for the life of the graph. Together a
    capture serves from the eager entries of the engine's hoisted tables (the token DiT's pair bias,
    the atom blocks' conditioning), so a replay re-runs none of the kernels that make them.
    """
    if not on:
        return contextlib.nullcontext()
    from foldjet.models.modules.engine.capture import static_inputs, static_weights

    return _StaticScopes(static_weights, static_inputs)


class _StaticScopes(contextlib.AbstractContextManager):
    """``static_weights()`` + ``static_inputs()``; entering yields the engine's ``StaticTables`` handle of the capture (``None`` on an engine
    without the refresh API)."""

    def __init__(self, static_weights, static_inputs) -> None:
        self._contexts = (static_weights, static_inputs)
        self._stack: contextlib.ExitStack | None = None

    def __enter__(self):
        stack = contextlib.ExitStack()
        try:
            stack.enter_context(self._contexts[0]())
            handle = stack.enter_context(self._contexts[1]())
        except BaseException:
            stack.close()
            raise
        self._stack = stack
        return handle

    def __exit__(self, *exc):
        # set by __enter__, which always runs first
        stack = cast("contextlib.ExitStack", self._stack)
        self._stack = None
        return stack.__exit__(*exc)


class _Graph:
    def __init__(self, fn, args, kwargs, *, static_inputs=False, pool_snapshot=False):
        _, inputs = _flatten((args, kwargs))
        if not inputs or any(t.device.type != "cuda" for t in inputs):
            raise ValueError("CUDA graph tensor inputs must be on the GPU")
        self.args, self.kwargs = _map((args, kwargs), lambda t: t.detach().clone())
        _, self.inputs = _flatten((self.args, self.kwargs))
        # Warmup/autotuning must not consume the sampler's random stream.
        # Replay itself advances any generator used by the captured callable.
        # `static_inputs`: the engine hoists tables made from per-item inputs (a pair's
        # bias, an
        # atom block's conditioning) out of the replay. Valid here because the
        # callable's pair and
        # conditioning inputs keep their contents for the life of the graph (see
        # `epoch_key`).
        hoist = _static_inputs(static_inputs)
        with hoist, fork_torch_rng([torch.cuda.current_device()]):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    fn(*self.args, **self.kwargs)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            # thread_local: another thread of the process (a finishing thread decoding
            # the previous sample, ExecutionConfig.deferred_finish) may use CUDA while
            # this graph is captured; the default "global" mode fails that capture
            with capture_graph() as self.graph:
                self.output = fn(*self.args, **self.kwargs)
            torch.cuda.synchronize()
        # Freed capture temporaries remain reserved in this private pool. Live
        # tensor allocation deltas miss them and cannot bound graph-cache memory.
        # `torch.cuda.memory_snapshot(pool)` runs only under `execution.graph_pool_snapshot` (default off, see ExecutionConfig): the number is read only
        # by `release_large_graphs`, which nothing calls, and a process that captured a few hundred graphs crashed with heap corruption after it.
        pool_bytes = (
            sum(
                segment["total_size"]
                for segment in torch.cuda.memory_snapshot(self.graph.pool())
            )
            if pool_snapshot
            else 0
        )
        self.retained_bytes = pool_bytes + sum(
            value.numel() * value.element_size() for value in self.inputs
        )
        # The tensor object and version last copied into each static input: a caller
        # that passes
        # the very same, unmodified tensor again (a fold's conditioning, the batch
        # features)
        # needs no copy. Identity, not address: a freed tensor's address is reused at
        # once.
        self._copied: list[tuple[torch.Tensor, Any] | None] = [None] * len(self.inputs)

    def __call__(self, args, kwargs):
        _, values = _flatten((args, kwargs))
        for index, (dst, src) in enumerate(zip(self.inputs, values, strict=True)):
            seen = self._copied[index]
            version = getattr(src, "_version", None)
            if seen is not None and seen[0] is src and seen[1] == version:
                continue
            dst.copy_(src)
            self._copied[index] = (src, version) if version is not None else None
        self.graph.replay()
        # Caller may retain or modify outputs across denoising steps/samples.
        return _map(self.output, lambda t: t.clone())


def _pair_tokens(args, kwargs) -> int:
    """Token count of the largest pair-shaped ([N, N, ...]) tensor among the inputs, 0 if none."""
    _, tensors = _flatten((args, kwargs))
    return max(
        (t.shape[0] for t in tensors if t.ndim >= 3 and t.shape[0] == t.shape[1]),
        default=0,
    )


def _has_compiled_code(fn) -> bool:
    """Whether the compiler holds compiled code for ``fn`` in this process (any earlier wrapper of the same function may have compiled it)."""
    code = getattr(getattr(fn, "__func__", fn), "__code__", None)
    try:
        from torch._dynamo.eval_frame import _debug_get_cache_entry_list
    except ImportError:
        return False
    return code is not None and bool(_debug_get_cache_entry_list(code))


class ExecutedCallable:
    def __init__(
        self,
        fn,
        config: ExecutionPolicy,
        label: str,
        max_graph_tokens=None,
        *,
        epoch_key: str | None = None,
        epoch_fn: Callable[[], object] | None = None,
        static_inputs: bool = False,
    ):
        # `epoch_fn` is the same idea for a callable whose fold is not an argument: it
        # is asked at each
        # call, and a changed answer drops the graphs.
        self.epoch_fn = epoch_fn
        self.max_graph_tokens = max_graph_tokens
        # >0 while an enclosing capture owns this callable: it then runs `fn` directly,
        # so the
        # compiled function is traced into the outer graph instead of starting a graph
        # of its own.
        self.bypass = 0
        # `epoch_key` names a keyword argument that changes when the callable's per-fold
        # inputs were remade: the graphs of an older epoch are dropped, not kept beside
        # the new.
        self.epoch_key = epoch_key
        self.epoch = None
        self.static_inputs = static_inputs
        self.uncaptured = 0
        self.original = fn
        self.config = config
        self.label = label
        self.calls = 0
        self.replays = 0
        self.captures = 0
        self.evictions = 0
        #: Bytes of GPU memory the previous capture of this callable reserved (0 before the first): the next capture is made only when about this much is free.
        self.last_capture_bytes = 0
        self.graphs = OrderedDict()
        self.fn = (
            torch.compile(
                fn,
                backend="inductor",
                dynamic=False,
                # Preserve the native-BF16 rounding boundaries used by checkpoints.
                options={
                    "triton.cudagraphs": False,
                    "emulate_precision_casts": True,
                },
            )
            if config.compile
            else fn
        )

    def _make_room(self) -> None:
        """Before a capture: when less than 1.5x the previous capture's reserved memory is free, drop this callable's least recently used graphs.

        Each graph keeps a private memory pool; a size-sorted run captures a few new graphs per token bucket and the pools of all of them add up. Dropping
        the oldest graphs (they are captured again if their bucket is visited again) turns a hard out-of-memory into an eviction.
        """
        if not self.graphs or not self.last_capture_bytes:
            return
        need = int(1.5 * self.last_capture_bytes)
        if torch.cuda.mem_get_info()[0] >= need:
            return
        torch.cuda.synchronize()
        while self.graphs and torch.cuda.mem_get_info()[0] < need:
            self.graphs.popitem(last=False)
            self.evictions += 1
            torch.cuda.empty_cache()

    def release_fold(self) -> bool:
        """Drop the graphs of the current fold epoch (a callable keyed per fold only; the signature-cached ones stay). True when any were held."""
        if (self.epoch_key is None and self.epoch_fn is None) or not self.graphs:
            return False
        torch.cuda.synchronize()
        self.graphs.clear()
        self.epoch = None
        return True

    def __call__(self, *args, **kwargs):
        if torch.is_grad_enabled():
            raise RuntimeError("Inference execution requires no_grad or inference_mode")
        self.calls += 1
        # The epoch keys the graphs only: the wrapped callable (and the compiler) never
        # see it,
        # or every new fold would recompile.
        epoch = kwargs.pop(self.epoch_key, None) if self.epoch_key is not None else None
        if self.bypass or not self.config.cuda_graph:
            return self.fn(*args, **kwargs)
        if (
            self.max_graph_tokens is not None
            and _pair_tokens(args, kwargs) > self.max_graph_tokens
        ):
            self.uncaptured += 1
            return self.fn(*args, **kwargs)
        if self.epoch_fn is not None:
            epoch = self.epoch_fn()
        if (
            self.epoch_key is not None or self.epoch_fn is not None
        ) and epoch != self.epoch:
            if self.graphs:
                torch.cuda.synchronize()
                self.graphs.clear()
            self.epoch = epoch
        signature, _ = _flatten((args, kwargs))
        if signature not in self.graphs:
            if len(self.graphs) >= self.config.max_graphs:
                torch.cuda.synchronize()
                self.graphs.popitem(last=False)
                self.evictions += 1
            self._make_room()
            reserved_before = torch.cuda.memory_reserved()
            try:
                self.graphs[signature] = _Graph(
                    self.fn,
                    args,
                    kwargs,
                    static_inputs=self.static_inputs,
                    pool_snapshot=getattr(self.config, "graph_pool_snapshot", False),
                )
            except torch.OutOfMemoryError as exc:
                # Stays an OutOfMemoryError (with the site named) so a caller's out-of-memory handling still sees it.
                raise torch.OutOfMemoryError(
                    f"CUDA graph capture failed at {self.label}: {exc}"
                ) from exc
            except Exception as exc:
                raise RuntimeError(
                    f"CUDA graph capture failed at {self.label}: {exc}"
                ) from exc
            self.last_capture_bytes = max(
                0, torch.cuda.memory_reserved() - reserved_before
            )
            self.captures += 1
        self.graphs.move_to_end(signature)
        self.replays += 1
        return self.graphs[signature](args, kwargs)


class SamplerScope:
    """Capture scope of the sampler graph: the denoiser runs inside it, under the engine's static contracts.

    Also the owner of the per-shape cache of sampler graphs (``sampler_graph.SamplerGraphCache``; ``None`` when the config turns it off or the
    engine has no refresh API: every fold is then captured on its own, as before R26) and of the counters of the sampler graph."""

    #: Counters reset by ``Execution.begin_request`` and reported by ``Execution.report``.
    COUNTERS = (
        "captures",
        "replays",
        "refreshes",
        "cache_hits",
        "cache_misses",
        "cache_evictions",
        "stale_recaptures",
        "uncached",
    )

    def __init__(
        self, denoiser: ExecutedCallable, config: ExecutionPolicy | None = None
    ) -> None:
        from foldjet.models import sampler_graph
        from foldjet.models.modules.engine import capture as engine_capture

        self.denoiser = denoiser
        self.reset_counters()
        self.cache = None
        if (
            config is not None
            and getattr(config, "sampler_graph_cache", True)
            and engine_capture.refresh_available()
        ):
            self.cache = sampler_graph.SamplerGraphCache(
                self,
                max_entries=config.max_graphs,
                budget_fraction=getattr(config, "sampler_graph_cache_fraction", 0.3),
                max_fold_bytes=getattr(
                    config, "sampler_graph_cache_max_fold_bytes", 2 << 30
                ),
            )

    def reset_counters(self) -> None:
        for name in self.COUNTERS:
            setattr(self, name, 0)

    def release_graphs(self) -> None:
        """Drop every cached sampler graph (the runner's per-size memory release)."""
        if self.cache is not None:
            self.cache.clear()

    @contextlib.contextmanager
    def __call__(self):
        self.denoiser.bypass += 1
        try:
            with _static_inputs(True) as tables:
                yield tables
        finally:
            self.denoiser.bypass -= 1


Result = TypeVar("Result")
MAX_BENCHMARK_REPEATS = 20


def _autocast_entries(model: torch.nn.Module) -> None:
    """Run the model's entry points under its activation autocast (``master`` precision: fp32 parameters, bf16 activations; a no-op for
    ``fp32``). Installed once per model; the graph-captured sites inside run in the same context."""
    if getattr(model, "foldjet_autocast_entries", False):
        return
    from foldjet.models.modules.engine.configure import activation_autocast

    for name in ("run_trunk", "sample_diffusion", "forward"):
        inner = getattr(model, name, None)
        if inner is None:
            continue

        def entry(*args, _inner=inner, **kwargs):
            with activation_autocast(model):
                return _inner(*args, **kwargs)

        setattr(model, name, entry)
    model.foldjet_autocast_entries = True  # pyright: ignore[reportArgumentType]  # Module.__setattr__ stub types only Tensor/Module values


class Execution:
    """Install actual call wrappers; reports never infer execution from flags."""

    _collect_pending = False  # a release ran inside `sample_diffusion`: one more collection is due at the next release call

    def __init__(
        self, model: torch.nn.Module, family: str, config: ExecutionConfig
    ) -> None:
        from foldjet.models.modules.engine.serving import reset_observations

        self.model = model
        reset_observations(model)
        tf32 = bool(config.tf32 or getattr(model, "reference_tf32", False))
        torch.set_float32_matmul_precision("high" if tf32 else "highest")
        # The engine's FP32 kernels are TF32 tensor core kernels: they serve where TF32
        # is allowed, and in the
        # diffusion head of the af3_default policy (``reference_precision``).
        from foldjet.models.modules.engine.configure import set_tf32_policy

        set_tf32_policy(
            model,
            tf32=tf32,
            diffusion_tf32=bool(getattr(model, "reference_precision", False)),
        )
        _autocast_entries(model)
        # called by `AlphaFold3.run_trunk` before a new fold's trunk
        model.foldjet_release_fold_state = self.release_fold_state  # pyright: ignore[reportArgumentType]  # Module.__setattr__ stub types only Tensor/Module values
        self.autocast_scopes = getattr(model, "reference_autocast_scopes", [])
        head = getattr(model, "confidence_head", None)
        if head is not None and hasattr(head, "sample_chunk_override"):
            head.sample_chunk_override = config.confidence_sample_chunk
        self.config = config
        self.wrappers = []
        self.sampler_scope = None
        self.initial_graphs = _unique_graphs()
        self.compiled_seen = False
        self.compiled_before_request = False
        if not (config.compile or config.cuda_graph):
            return
        if config.scope == "model":
            sites = [(model, "forward", "model", config.compile)]
        else:
            sites = [
                (
                    model.get_submodule("diffusion_head"),
                    "_step",
                    "denoiser",
                    config.compile,
                )
            ]
            if config.scope == "trunk":
                # One graph per trunk pass (first / middle / last differ in their
                # flags), the confidence head and the distogram head: everything
                # that runs on the GPU between featurisation and decoding.
                # Host-side randomness (the MC-dropout coin, the sampler's noise)
                # stays outside; only deterministic GPU work is captured.
                # These sites are graph-only: compiling the trunk gained no time
                # over the graph (Protenix1 5I28: 0.73 s vs 0.74 s) and changed
                # the result (pLDDT 73.86 vs 70.34 eager).
                sites += [
                    (model.get_submodule(name), "forward", name, False)
                    for name in config.trunk_sites
                    # a family without the head (chai-1 has no distogram) skips it
                    if getattr(model, name, None) is not None
                ]
        for owner, method, site, compile_site in sites:
            site_config = config.model_copy(update={"compile": compile_site})
            denoiser = site == "denoiser"
            wrapped = ExecutedCallable(
                getattr(owner, method),
                site_config,
                f"{family}.{config.scope}.{site}",
                max_graph_tokens=None if denoiser else config.trunk_graph_max_tokens,
                epoch_key="fold_epoch" if denoiser else None,
                static_inputs=denoiser,
            )
            setattr(owner, method, wrapped)
            self.wrappers.append(wrapped)
        self.sampler_scope = None
        if config.cuda_graph and config.scope == "trunk" and config.sampler_graph:
            # The whole sampler step goes in one graph (see `models.sampler_graph`).
            self.sampler_scope = SamplerScope(self.wrappers[0], config)
        model.foldjet_sampler_scope = self.sampler_scope  # pyright: ignore[reportArgumentType]  # Module.__setattr__ stub types only Tensor/Module values

    def release_fold_state(self) -> None:
        """Release the PREVIOUS fold's diffusion state before the next fold's trunk runs, so the trunk does not run next to it.

        The head's fold conditioning and kept pair, the per-fold denoiser graphs (each keeps a private pool holding that fold's conditioning), and the
        engine's dead captured inputs. The trunk / confidence / distogram graphs are signature-cached across folds and stay.
        """
        if self._collect_pending:
            # The previous release ran inside `sample_diffusion`, whose frame still held the sampler closures: their reference cycles (and the
            # tensors behind them, an 8 GiB conditioning block at esmfold2 n = 16) are collectable only now. Without this the next fold's sampler
            # ran next to them (peak 64.2 GiB instead of 56.2 GiB).
            self._collect_pending = False
            gc.collect()
            self._release_engine_dead_inputs()
        head = getattr(self.model, "diffusion_head", None)
        held = getattr(head, "fold_state_bytes", None)
        if held is not None and held() < RELEASE_MIN_BYTES:
            # The previous fold's state is small next to the device: dropping it early only costs (a collection, a synchronize and the per-fold
            # graphs rebuilt: 8-50% of a small warm forward); the new fold's first denoiser call drops it anyway.
            return
        if head is not None:
            head.release_fold_state()
        # The per-shape sampler graphs keep a static copy of a fold's conditioning (pair, atom state: the size of the state being released here):
        # for a fold this large the capture they save is a few percent of the forward, the copy is what the next trunk needs the memory for.
        self.release_sampler_graphs()
        for wrapped in self.wrappers:
            wrapped.release_fold()
        # The previous fold's sampler closures (`denoise`, `conditioning`) and its tensors form reference cycles: only a collection frees them, and
        # the engine's per-input entries (below) die with their tensors.
        gc.collect()
        self._release_engine_dead_inputs()
        self._collect_pending = True  # the closures of the fold being sampled right now are still referenced by the caller's frame

    @staticmethod
    def _release_engine_dead_inputs() -> None:
        try:
            capture = importlib.import_module("foldjet_engine.kernels._capture")
        except ImportError:  # no engine: nothing of it to release
            capture = None
        release_dead_inputs = getattr(
            capture, "release_dead_inputs", None
        )  # engines before 2.5.5 have none
        if release_dead_inputs is not None:
            release_dead_inputs()

    def begin_request(self) -> None:
        """Reset observations while preserving compiled callables and graph caches."""
        from foldjet.models.modules.engine.serving import reset_observations

        reset_observations(self.model)
        self.initial_graphs = _unique_graphs()
        self.compiled_before_request = self.compiled_seen
        tf32 = bool(self.config.tf32 or getattr(self.model, "reference_tf32", False))
        torch.set_float32_matmul_precision("high" if tf32 else "highest")
        for wrapped in self.wrappers:
            for name in ("calls", "replays", "captures", "evictions", "uncaptured"):
                setattr(wrapped, name, 0)
        if self.sampler_scope is not None:
            self.sampler_scope.reset_counters()

    def sampler_cache_report(self) -> dict[str, Any]:
        """The per-shape sampler graph cache: whether it is on, this request's hits / misses / evictions / stale recaptures / uncached folds, and what it holds."""
        scope = self.sampler_scope
        cache = getattr(scope, "cache", None)
        return {
            "enabled": cache is not None,
            "hits": getattr(scope, "cache_hits", 0),
            "misses": getattr(scope, "cache_misses", 0),
            "evictions": getattr(scope, "cache_evictions", 0),
            "stale_recaptures": getattr(scope, "stale_recaptures", 0),
            "uncached": getattr(scope, "uncached", 0),
            "entries": 0 if cache is None else len(cache.entries),
            "retained_bytes": 0 if cache is None else cache.retained_bytes,
        }

    def release_sampler_graphs(self) -> None:
        """Drop the cached sampler graphs (and with them their static buffers and pools)."""
        scope = getattr(self, "sampler_scope", None)
        if scope is not None:
            scope.release_graphs()

    def report(self, *, require_compile: bool = True) -> dict[str, Any]:
        """Report observed compiler graphs and successful manual replays."""
        from foldjet.models.modules.engine.serving import report_observations

        compiled = int(_unique_graphs() - self.initial_graphs)
        # A second predictor of the same model in one process reuses the compiled code of the first (its guards pass: no new graph is counted).
        self.compiled_seen = (
            self.compiled_seen
            or compiled > 0
            or any(
                w.config.compile and w.calls and _has_compiled_code(w.original)
                for w in self.wrappers
            )
        )
        if (
            require_compile
            and self.config.compile
            and self.wrappers
            and not self.compiled_seen
        ):
            message = "Compilation was requested but no compiled graph executed"
            raise RuntimeError(message)
        replays = sum(x.replays for x in self.wrappers)
        return {
            **(
                {"trunk_passes": self.model.num_recycles}
                if hasattr(self.model, "num_recycles")
                else {}
            ),
            "engine_dispatch": report_observations(self.model),
            "autocast": bool(self.autocast_scopes),
            "autocast_scopes": self.autocast_scopes,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "compile_requested": self.config.compile,
            "cuda_graph_requested": self.config.cuda_graph,
            "compile": self.config.compile and self.compiled_seen,
            "compile_observation_scope": "predictor_lifetime",
            "compiled_wrappers_reused": self.config.compile
            and self.compiled_before_request,
            "cuda_graph": replays > 0 or getattr(self.sampler_scope, "replays", 0) > 0,
            "execution_scope": self.config.scope,
            "compiled_graphs": compiled,
            "cuda_graph_captures": sum(x.captures for x in self.wrappers),
            "cuda_graph_evictions": sum(x.evictions for x in self.wrappers),
            "cuda_graph_replays": replays,
            "wrapped_calls": sum(x.calls for x in self.wrappers),
            "sampler_graph_captures": getattr(self.sampler_scope, "captures", 0),
            "sampler_graph_replays": getattr(self.sampler_scope, "replays", 0),
            # one graph per shape (R26): refreshes = folds served by writing into a cached graph's buffers; the rest are the cache's own ledger
            "sampler_graph_refreshes": getattr(self.sampler_scope, "refreshes", 0),
            **{
                f"sampler_graph_cache_{name}": value
                for name, value in self.sampler_cache_report().items()
            },
            "uncaptured_calls": sum(x.uncaptured for x in self.wrappers),
        }


def measured_forward[Result](
    fn: Callable[[], Result], repeats: int, *, sync: bool = True
) -> tuple[Result, dict[str, Any]]:
    """Time complete model forwards, preserving identical per-call random state.

    ``sync=False`` (``ExecutionConfig.deferred_finish``) with ``repeats=0``: no host
    wait around the forward; the timing is then its launch time.
    """
    if not 0 <= repeats <= MAX_BENCHMARK_REPEATS:
        message = f"benchmark_repeats must be in [0,{MAX_BENCHMARK_REPEATS}]"
        raise ValueError(message)
    rng_state = RNGState.capture()
    timings = []
    result = None
    torch.cuda.reset_peak_memory_stats()
    for iteration in range(repeats + 1):
        if iteration:
            # Do not inflate peak memory by retaining the previous full prediction.
            del result
        rng_state.restore()
        wait = sync or repeats > 0
        if wait:
            torch.cuda.synchronize()
        start = time.perf_counter()
        result = fn()
        if wait:
            torch.cuda.synchronize()
        timings.append(time.perf_counter() - start)
    # repeats + 1 always executes at least once after the range check.
    return cast("Result", result), {
        "model_seconds_cold": timings[0],
        "model_seconds_warm": timings[1:],
        "model_seconds_warm_median": float(np.median(timings[1:])) if repeats else None,
        "model_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "model_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "benchmark_scope": (
            "model_forward; excludes input featurization and output decoding"
        ),
    }
