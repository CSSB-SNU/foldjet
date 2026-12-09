"""RFD4-Proteina generation: the upstream pipeline with its trunk on foldjet-engine.

Everything but the trunk step (inputs, sampler, autoencoder, writers) is the upstream
``rfd4-proteina`` package, which is not a FoldJet dependency. See docs/guides/DESIGN.md.
"""
# ruff: noqa: PLC0415 - the upstream package and the engine are optional

from __future__ import annotations

import contextlib
import gc
import importlib
import os
import sys
import types
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from pathlib import Path

#: Padded token counts given to the engine kernels; upstream pads each design up to one.
#: Design models pad in steps of 64 tokens (folding models in steps of 128).
LENGTHS = (128, 192, 256, 320, 384, 448, 512)

#: CUDA capability -> (trunk backend, triangle-multiplication backend if different).
_BACKENDS = {(9, 0): ("cuda", None), (12, 0): ("triton", "cuda")}


def backends_for_this_gpu() -> tuple[str, str | None]:
    """Return the engine backends measured for the visible card (H100, RTX 5090)."""
    if not torch.cuda.is_available():
        msg = "RFD4 generation needs a CUDA GPU"
        raise ValueError(msg)
    capability = torch.cuda.get_device_capability()
    if capability not in _BACKENDS:
        msg = (
            f"no engine trunk for CUDA capability {capability} "
            "(supported: H100, RTX 5090); use --engine off"
        )
        raise ValueError(msg)
    return _BACKENDS[capability]


def lengths_for_this_gpu() -> tuple[int, ...]:
    """Return the padded token counts, refusing a card without an engine trunk."""
    backends_for_this_gpu()  # the same refusal for an unsupported card
    return LENGTHS


#: Set while a whole sampling step is being captured: the trunk then runs inside
#: that graph instead of capturing (or replaying) one of its own.
_INSIDE_STEP_GRAPH = False

#: Upstream features whose tensor shapes depend on the data; they run before the replay.
_OUTSIDE_THE_GRAPH = frozenset(
    {
        "CoordGroupSeqFeat",
        "ChiralitySeqFeat",
        "ConditionalAtom37NanometersInternalCoorsSeqFeat",
    }
)


@contextlib.contextmanager
def _no_gc() -> Iterator[None]:
    """No garbage collection during a capture: a collected tensor frees CUDA memory."""
    gc.collect()
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


def _compiling_torch() -> types.ModuleType:
    """``torch`` as one module sees it while capturing: ``is_compiling()`` is true."""
    view = types.ModuleType("torch")
    view.__getattr__ = lambda name: getattr(torch, name)  # type: ignore[method-assign]
    names = {n: getattr(torch.compiler, n) for n in dir(torch.compiler)}
    names["is_compiling"] = lambda: True
    view.compiler = types.SimpleNamespace(**names)
    return view


class NetworkRunner:
    """The upstream network call of one sampling step, replayed from a CUDA graph.

    One graph per batch layout (tensor shapes, scalar entries, recycle depth). The
    feature code and heads around the trunk then cost one launch, not ~2000.
    """

    def __init__(self, model: torch.nn.Module) -> None:
        """Wrap the upstream ``Proteina`` model."""
        self.model = model
        self.graphs: dict = {}
        self.calls = 0
        self._pool = None

    @staticmethod
    def _layout(leaves: list, spec: object) -> tuple:
        """Return what a graph is specific to: shapes, scalar values, tree shape."""
        parts = []
        for leaf in leaves:
            if isinstance(leaf, torch.Tensor):
                parts.append((tuple(leaf.shape), leaf.dtype, leaf.device))
            elif isinstance(leaf, bool | int | float):
                parts.append(leaf)
            else:  # names for logging only: the network does not read them
                parts.append(type(leaf).__name__)
        amp = (
            torch.get_autocast_dtype("cuda")
            if torch.is_autocast_enabled("cuda")
            else None
        )
        return (spec, tuple(parts), amp)

    def __call__(self, batch: dict) -> dict:
        """``model.nn(batch)``, through the captured graph."""
        from torch.utils._pytree import tree_flatten, tree_map

        self.calls += 1
        # upstream's batch is its own mapping class, which a pytree takes as one leaf
        batch = dict(batch.items())
        leaves, spec = tree_flatten(batch)
        key = self._layout(leaves, spec)
        if key not in self.graphs:
            self.graphs[key] = self._capture(leaves, spec)
        graph, buffers, outputs, hosted = self.graphs[key]
        tensors = [leaf for leaf in leaves if isinstance(leaf, torch.Tensor)]
        for buffer, value in zip(buffers, tensors, strict=True):
            buffer.copy_(value)
        # the features no graph can hold, as upstream draws them
        for module, held in hosted:
            held.copy_(module(batch))
        graph.replay()
        # the next replay overwrites the graph's outputs; the sampler keeps them
        return tree_map(
            lambda x: x.clone() if isinstance(x, torch.Tensor) else x, outputs
        )

    def _capture(self, leaves: list, spec: object) -> tuple:
        global _INSIDE_STEP_GRAPH  # noqa: PLW0603
        from foldjet_engine.capture import clear_weight_caches
        from torch.utils._pytree import tree_unflatten

        amp = (
            torch.get_autocast_dtype("cuda")
            if torch.is_autocast_enabled("cuda")
            else None
        )
        with torch.inference_mode(mode=False), torch.no_grad():
            buffers = [
                torch.empty_like(leaf)
                for leaf in leaves
                if isinstance(leaf, torch.Tensor)
            ]
            static = []
            fresh = iter(buffers)
            for leaf in leaves:
                if isinstance(leaf, torch.Tensor):
                    buffer = next(fresh)
                    buffer.copy_(leaf)
                    static.append(buffer)
                else:
                    static.append(leaf)
            batch = tree_unflatten(static, spec)
            context = (
                torch.autocast("cuda", dtype=amp, cache_enabled=False)
                if amp
                else contextlib.nullcontext()
            )
            _INSIDE_STEP_GRAPH = True
            features = None
            try:
                with context:
                    for _ in range(2):
                        self.model.nn(batch)  # these run the input checks
                    clear_weight_caches()
                    self.model.nn(batch)  # forms a capture reads are built outside it
                    # the shapes of these depend on the data (a `unique`, a random
                    # relabelling per call): computed eagerly before every replay
                    hosted = [
                        (m, m(batch))
                        for m in self.model.nn.modules()
                        if type(m).__name__ in _OUTSIDE_THE_GRAPH
                    ]
                    for module, held in hosted:
                        module.forward = lambda _batch, held=held: held
                    # upstream's feature code skips its input checks (they read tensors
                    # back to the host) while compiling; a capture cannot read back
                    # either. Only that module is told, not the engine's.
                    features = importlib.import_module("rfproteina.nn.feature_factory")
                    features.torch = _compiling_torch()
                    if self._pool is None:
                        self._pool = torch.cuda.graph_pool_handle()
                    graph = torch.cuda.CUDAGraph()
                    # thread_local: the data loader's pinning thread may touch CUDA
                    with (
                        _no_gc(),
                        torch.cuda.graph(
                            graph, pool=self._pool, capture_error_mode="thread_local"
                        ),
                    ):
                        outputs = self.model.nn(batch)
            finally:
                if features is not None:
                    features.torch = torch
                _INSIDE_STEP_GRAPH = False
                for module in self.model.nn.modules():
                    if type(module).__name__ in _OUTSIDE_THE_GRAPH:
                        module.__dict__.pop("forward", None)
        return graph, buffers, outputs, hosted


def _static_batch(leaves: list, spec: object) -> tuple[list[torch.Tensor], dict]:
    """Copy the tensor leaves into fresh buffers; returns them and the rebuilt batch."""
    from torch.utils._pytree import tree_unflatten

    buffers = [
        torch.empty_like(leaf) for leaf in leaves if isinstance(leaf, torch.Tensor)
    ]
    fresh = iter(buffers)
    static = []
    for leaf in leaves:
        if isinstance(leaf, torch.Tensor):
            buffer = next(fresh)
            buffer.copy_(leaf)
            static.append(buffer)
        else:
            static.append(leaf)
    return buffers, tree_unflatten(static, spec)


class TrainStepRunner:
    """Forward and backward of one training step, replayed from a CUDA graph.

    ``step(batch)`` returns the scalar loss. The gradients accumulate into the
    parameters' ``.grad`` (the replay zeroes them first); the optimizer stays outside.
    One graph per batch layout, as :class:`NetworkRunner`; the features whose shapes
    depend on the data run before each replay. The engine trunk must be tied
    (``engine_trunk(share_parameters=True)``) and without its own graph.
    """

    def __init__(
        self, model: torch.nn.Module, step: Callable[[dict], torch.Tensor]
    ) -> None:
        """Wrap ``model`` (its parameters get static gradients) and its ``step``."""
        self.model = model
        self.step = step
        self.graphs: dict = {}
        self.calls = 0
        self._pool = None
        self._parameters = [p for p in model.parameters() if p.requires_grad]
        self._grads: list[torch.Tensor] = []

    def _zero(self) -> None:
        if any(
            p.grad is not g for p, g in zip(self._parameters, self._grads, strict=True)
        ):
            msg = (
                "a parameter's .grad was replaced after the capture: "
                "zero gradients with set_to_none=False"
            )
            raise RuntimeError(msg)
        torch._foreach_zero_(self._grads)

    def __call__(self, batch: dict) -> torch.Tensor:
        """Fill the gradients of ``batch``; returns its loss."""
        from torch.utils._pytree import tree_flatten

        self.calls += 1
        batch = dict(batch.items())
        leaves, spec = tree_flatten(batch)
        key = (*NetworkRunner._layout(leaves, spec), self.model.training)  # noqa: SLF001
        if key not in self.graphs:
            self.graphs[key] = self._capture(leaves, spec)
        graph, buffers, loss, hosted = self.graphs[key]
        tensors = [leaf for leaf in leaves if isinstance(leaf, torch.Tensor)]
        for buffer, value in zip(buffers, tensors, strict=True):
            buffer.copy_(value)
        for module, held in hosted:
            held.copy_(module(batch))
        self._zero()
        graph.replay()
        return loss.clone()

    def _capture(self, leaves: list, spec: object) -> tuple:
        global _INSIDE_STEP_GRAPH  # noqa: PLW0603
        from foldjet_engine.capture import clear_weight_caches, mutable_weights

        amp = (
            torch.get_autocast_dtype("cuda")
            if torch.is_autocast_enabled("cuda")
            else None
        )
        with (
            torch.inference_mode(mode=False),
            torch.enable_grad(),
            mutable_weights(),  # the optimizer changes the weights between replays
        ):
            for parameter in self._parameters:
                if parameter.grad is None:
                    parameter.grad = torch.zeros_like(parameter)
            self._grads = [p.grad for p in self._parameters]
            buffers, batch = _static_batch(leaves, spec)
            context = (
                torch.autocast("cuda", dtype=amp, cache_enabled=False)
                if amp
                else contextlib.nullcontext()
            )

            def run() -> torch.Tensor:
                with context:
                    loss = self.step(batch)
                loss.backward()
                return loss.detach()

            _INSIDE_STEP_GRAPH = True
            features = None
            try:
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    run()  # the input checks, the engine's first-call work
                    clear_weight_caches()
                    for _ in range(2):
                        self._zero()
                        run()
                torch.cuda.current_stream().wait_stream(side)
                hosted = [
                    (m, m(batch))
                    for m in self.model.nn.modules()
                    if type(m).__name__ in _OUTSIDE_THE_GRAPH
                ]
                for module, held in hosted:
                    module.forward = lambda _batch, held=held: held
                features = importlib.import_module("rfproteina.nn.feature_factory")
                features.torch = _compiling_torch()
                if self._pool is None:
                    self._pool = torch.cuda.graph_pool_handle()
                graph = torch.cuda.CUDAGraph()
                self._zero()
                with (
                    _no_gc(),
                    torch.cuda.graph(
                        graph, pool=self._pool, capture_error_mode="thread_local"
                    ),
                ):
                    loss = run()
            finally:
                if features is not None:
                    features.torch = torch
                _INSIDE_STEP_GRAPH = False
                for module in self.model.nn.modules():
                    if type(module).__name__ in _OUTSIDE_THE_GRAPH:
                        module.__dict__.pop("forward", None)
        return graph, buffers, loss, hosted


class TrunkRunner:
    """One trunk module, called directly or replayed from a CUDA graph per shape."""

    def __init__(self, module: torch.nn.Module, *, graph: bool) -> None:
        """Wrap ``module``; graphs are captured at the first call of each shape."""
        self.module = module
        self.graph = graph
        self.graphs: dict = {}
        self.calls = 0
        self._pool = None

    def __call__(self, *inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """``module(*inputs)``, through the captured graph when graphs are on."""
        self.calls += 1
        if not self.graph or _INSIDE_STEP_GRAPH:
            return self.module(*inputs)
        amp = (
            torch.get_autocast_dtype("cuda")
            if torch.is_autocast_enabled("cuda")
            else None
        )
        key = (amp, *((t.shape, t.dtype) for t in inputs))
        if key not in self.graphs:
            self.graphs[key] = self._capture(inputs, amp)
        graph, buffers, outputs = self.graphs[key]
        for buffer, value in zip(buffers, inputs, strict=True):
            buffer.copy_(value)
        graph.replay()
        # the next replay overwrites the graph's outputs; the sampler keeps them
        return tuple(output.clone() for output in outputs)

    def _capture(
        self, inputs: tuple[torch.Tensor, ...], amp: torch.dtype | None
    ) -> tuple:
        from foldjet_engine.capture import clear_weight_caches

        # the sampler runs in inference mode; a graph keeps normal tensors
        with torch.inference_mode(mode=False), torch.no_grad():
            buffers = [torch.empty_like(value) for value in inputs]
            for buffer, value in zip(buffers, inputs, strict=True):
                buffer.copy_(value)
            with (
                torch.autocast("cuda", dtype=amp, cache_enabled=False)
                if amp
                else contextlib.nullcontext()
            ):
                for _ in range(2):
                    self.module(*buffers)
                clear_weight_caches()
                if getattr(self.module, "backend", None) == "triton":
                    # makes the weight forms a capture reads instead of rebuilding
                    # them in every replay (the engine keeps those allocated)
                    self.module(*buffers)
                if self._pool is None:
                    self._pool = torch.cuda.graph_pool_handle()
                graph = torch.cuda.CUDAGraph()
                # thread_local: the data loader's pinning thread may touch CUDA
                with (
                    _no_gc(),
                    torch.cuda.graph(
                        graph, pool=self._pool, capture_error_mode="thread_local"
                    ),
                ):
                    outputs = self.module(*buffers)
        return graph, buffers, outputs


def tie_parameters(target: torch.nn.Module, source: torch.nn.Module) -> int:
    """Make each parameter of ``target`` the ``Parameter`` of ``source`` it is saved as.

    ``target``'s state dict names the parameters as ``source`` does (the engine trunk
    saves under upstream's keys), whatever it calls them inside. A parameter its state
    dict leaves out (the engine's frozen zero biases) stays its own. Training the engine
    trunk then trains the upstream model: gradients land in the parameters an optimizer
    over ``source`` owns, and its updates are what the trunk reads.
    Returns the number tied; a name the source lacks, or a shape or dtype mismatch,
    raises.
    """
    owned = dict(source.named_parameters())
    saved_as = {t.data_ptr(): key for key, t in target.state_dict().items()}
    count = 0
    for name, parameter in list(target.named_parameters()):
        key = saved_as.get(parameter.data_ptr())
        if key is None:
            continue
        other = owned.get(key)
        if other is None:
            msg = f"the source has no parameter {key!r} to tie ({name!r})"
            raise KeyError(msg)
        if other.shape != parameter.shape or other.dtype != parameter.dtype:
            msg = (
                f"{key}: {tuple(other.shape)} {other.dtype} in the source, "
                f"{tuple(parameter.shape)} {parameter.dtype} in the target"
            )
            raise ValueError(msg)
        owner_name, _, leaf = name.rpartition(".")
        holder = target.get_submodule(owner_name) if owner_name else target
        holder._parameters[leaf] = other  # noqa: SLF001
        count += 1
    return count


def compile_blocks(module: torch.nn.Module) -> None:
    """Compile each trunk block, fusing the PyTorch operations between the kernels."""
    # one compiled graph per block and padded length; the default limit is 8
    limit = 2 * len(LENGTHS)
    torch._dynamo.config.cache_size_limit = max(  # noqa: SLF001
        torch._dynamo.config.cache_size_limit,  # noqa: SLF001
        limit,
    )
    for block in (*module.transformer_layers, *module.pair_update_layers):
        if block is not None:
            block.compile(dynamic=False)


@contextlib.contextmanager
def engine_trunk(
    *,
    graph: bool,
    compile: bool,  # noqa: A002
    network: bool = True,
    share_parameters: bool = False,
) -> Iterator[list[TrunkRunner]]:
    """Run the upstream model's trunk step on ``RFD4Trunk`` inside this context.

    With ``graph`` the trunk is replayed from CUDA graphs; with ``network`` as well, the
    whole network call of a sampling step is (and the trunk runs inside that graph).
    With ``share_parameters`` the trunk reads and trains the upstream model's own
    parameters (training: it follows the model's train/eval mode, and ``graph`` must be
    off, a replay has no autograd). After a fused optimizer step call
    ``foldjet_engine.kernels._capture.weights_changed(optimizer)``.
    Yields the runners built so far, one per upstream model.
    """
    from foldjet_engine.modules import RFD4Trunk, load_rfd4_trunk_state_dict
    from rfproteina.nn.local_latents_transformer import LocalLatentsTransformer
    from rfproteina.proteina import Proteina

    backend, trimul_backend = backends_for_this_gpu()
    runners: list[TrunkRunner] = []
    saved = (
        LocalLatentsTransformer._trunk_step,  # noqa: SLF001
        LocalLatentsTransformer.reserve_shape_cache,
        Proteina.call_nn,
    )

    def call_nn(model, batch, n_recycle):  # noqa: ANN001, ANN202 - upstream's signature
        batch["n_recycle"] = n_recycle
        runner = model.__dict__.get("_foldjet_network")
        if runner is None:
            runner = model.__dict__["_foldjet_network"] = NetworkRunner(model)
            runners.append(runner)
        return runner(batch)

    def step(model, s, z, c, seq_mask):  # noqa: ANN001, ANN202 - upstream's signature
        runner = model.__dict__.get("_foldjet_trunk")
        if runner is None:
            with torch.inference_mode(mode=False):
                module = RFD4Trunk(backend=backend, trimul_backend=trimul_backend)
                load_rfd4_trunk_state_dict(module, model.state_dict())
                if share_parameters:
                    tie_parameters(module, model)
                module = module.to(s.device)
                if not share_parameters:
                    module.eval()
                if compile and not share_parameters:
                    compile_blocks(module)
            # not a submodule: the pipeline's state dict stays upstream's
            runner = TrunkRunner(module, graph=graph)
            model.__dict__["_foldjet_trunk"] = runner
            runners.append(runner)
        if share_parameters:
            runner.module.train(model.training)
        return runner(s, z, c, seq_mask.bool())

    LocalLatentsTransformer._trunk_step = step  # noqa: SLF001
    # upstream would torch.compile its own trunk here; the length padding stays
    LocalLatentsTransformer.reserve_shape_cache = lambda _self, _lengths: None
    if graph and network:
        Proteina.call_nn = call_nn
    try:
        yield runners
    finally:
        (
            LocalLatentsTransformer._trunk_step,  # noqa: SLF001
            LocalLatentsTransformer.reserve_shape_cache,
            Proteina.call_nn,
        ) = saved


def _quoted(path: Path) -> str:
    """Quote a path as a Hydra string value."""
    return "'" + str(path.resolve()).replace("'", "\\'") + "'"


def arguments(
    spec: Path,
    weights: Path,
    out: Path,
    *,
    num: int,
    seed: int,
    lengths: Sequence[int] | None,
    overrides: Sequence[str] = (),
) -> list[str]:
    """Build the ``rfd4-generate`` command line. Later ``overrides`` win.

    ``lengths``: the engine's padded token counts, or None for plain upstream.
    """
    argv = [
        "rfd4-generate",
        f"inputs={_quoted(spec)}",
        f"hf_ckpt_path={_quoted(weights)}",
        f"out_dir={_quoted(out)}",
        f"num_replicates={num}",
        f"seed={seed}",
        "~metrics",  # the refolding oracles are a separate installation
    ]
    if lengths:
        argv.append(f"compile_lengths=[{','.join(map(str, lengths))}]")
    return [*argv, *overrides]


def generate(
    argv: list[str],
    *,
    weights: Path,
    engine: bool,
    graph: bool,
    compile: bool = True,  # noqa: A002
    network: bool = True,
) -> list[TrunkRunner | NetworkRunner]:
    """Run upstream generation with ``argv``; returns the engine runners it used."""
    try:
        from script_utils.entrypoints import generate as upstream
    except ImportError as error:
        msg = (
            "RFD4 generation needs the upstream rfd4-proteina package in this "
            "environment (docs/guides/DESIGN.md)"
        )
        raise ImportError(msg) from error

    # upstream's configuration interpolates it even when the weights are given
    os.environ.setdefault("DATA_PATH", str(weights.resolve()))
    os.environ.setdefault("WANDB_MODE", "disabled")
    previous = sys.argv
    sys.argv = argv
    try:
        with (
            engine_trunk(graph=graph, compile=compile, network=network)
            if engine
            else contextlib.nullcontext([])
        ) as runners:
            upstream()
    finally:
        sys.argv = previous
    return runners
