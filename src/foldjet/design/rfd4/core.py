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
import types
import warnings
from typing import TYPE_CHECKING, Any

import torch

from foldjet.utils import seed as seeding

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


def announce_backends() -> None:
    """``rfd4: backends: ...`` for the card (before anything is timed); the generation context and the native backend both call it."""
    from foldjet.design.generation import sampler_base  # noqa: PLC0415

    trunk, trimul = backends_for_this_gpu()
    sampler_base.announce_backends(
        "rfd4", {"RFD4Trunk": trunk, "triangle multiplication": trimul or trunk}, detail="engine RFD4Trunk blocks"
    )


#: ``PSK`` (off in this build): the rfd4-proteina-psk architecture variant (not the release).
#: Each pair update runs one bidirectional TriMul (``PSK_TRI_HIDDEN`` channels per
#: direction) in place of the outgoing-then-incoming pair. A checkpoint's TriMul weights
#: are dropped and the new module keeps its initial weights.
PSK = False
PSK_TRI_HIDDEN = 384


class _UpstreamBidirTriMul(torch.nn.Module):
    """The upstream model's parameters of the psk bidirectional TriMul, under the keys of
    the engine adapter (``tri_mult.*``); only the engine trunk runs it."""

    def __init__(self, pair_dim: int, hidden: int) -> None:
        super().__init__()
        two = 2 * hidden
        self.linear_a_p = torch.nn.Linear(pair_dim, two, bias=False)
        self.linear_a_g = torch.nn.Linear(pair_dim, two, bias=False)
        self.linear_b_p = torch.nn.Linear(pair_dim, two, bias=False)
        self.linear_b_g = torch.nn.Linear(pair_dim, two, bias=False)
        self.linear_g = torch.nn.Linear(pair_dim, pair_dim, bias=False)
        self.linear_z = torch.nn.Linear(two, pair_dim, bias=False)
        self.layer_norm_in = torch.nn.LayerNorm(pair_dim, bias=False)
        self.layer_norm_out = torch.nn.LayerNorm(two, bias=False)
        with torch.no_grad():  # the engine module's initialisation
            for lin in (self.linear_a_g, self.linear_b_g, self.linear_g, self.linear_z):
                lin.weight.zero_()

    def forward(self, *_args: object) -> torch.Tensor:
        msg = "the psk bidirectional TriMul runs in the engine trunk only"
        raise RuntimeError(msg)


@contextlib.contextmanager
def _psk_pair_updates() -> Iterator[None]:
    """Build upstream's pair updates with the psk TriMul while inside."""
    from rfproteina.nn.modules.pair_update import PairReprUpdate

    saved = PairReprUpdate.__init__

    def load_hook(module, state_dict, prefix, *_args):  # noqa: ANN001, ANN202
        for key in [k for k in state_dict if k.startswith((prefix + "tri_mult_out.", prefix + "tri_mult_in."))]:
            del state_dict[key]
        for key, value in module.tri_mult.state_dict().items():
            state_dict.setdefault(prefix + "tri_mult." + key, value)

    def init(self, *args, **kwargs) -> None:  # noqa: ANN001, ANN002, ANN003
        saved(self, *args, **kwargs)
        if self.use_tri_mult:
            del self.tri_mult_out, self.tri_mult_in
            self.tri_mult = _UpstreamBidirTriMul(self.linear_x.out_features // 2, PSK_TRI_HIDDEN)
            self._register_load_state_dict_pre_hook(load_hook, with_module=True)

    PairReprUpdate.__init__ = init
    try:
        yield
    finally:
        PairReprUpdate.__init__ = saved


def lengths_for_this_gpu() -> tuple[int, ...]:
    """Return the padded token counts, refusing a card without an engine trunk."""
    backends_for_this_gpu()  # the same refusal for an unsupported card
    return LENGTHS


#: Set while a whole sampling step is being captured: the trunk then runs inside
#: that graph instead of capturing (or replaying) one of its own.
_INSIDE_STEP_GRAPH = False

#: Set by a sampling loop (rfd4_sampler): the ``id``s of the batch tensors it edits in place;
#: every other tensor it hands to the network runner twice is not copied twice.
#: ``None``: copy everything at every call.
CHANGING_LEAVES: frozenset[int] | None = None

#: True while the sampling network call is replayed from a graph (``engine_trunk``).
NETWORK_GRAPHS = False

#: True while the per-step features without host reads are on (``fused``).
HOST_FREE_FEATURES = False

#: Upstream features whose tensor shapes depend on the data; they run before the replay.
_OUTSIDE_THE_GRAPH = frozenset(
    {
        "CoordGroupSeqFeat",
        "ChiralitySeqFeat",
        "ConditionalAtom37NanometersInternalCoorsSeqFeat",
    }
)


def _outside(module: torch.nn.Module) -> bool:
    """A data-shaped feature module computed eagerly before every replay (not one the engine
    made graph-safe: ``_foldjet_graph_safe``)."""
    return type(module).__name__ in _OUTSIDE_THE_GRAPH and not getattr(
        module, "_foldjet_graph_safe", False
    )


@contextlib.contextmanager
def _no_gc(*, collect: bool = True) -> Iterator[None]:
    """No garbage collection during a capture: a collected tensor frees CUDA memory."""
    if collect:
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


def _device_scalar_torch() -> types.ModuleType:
    """``torch`` as one module sees it while capturing: scalars are made on the device.

    ``torch.tensor(1.0)`` is a host tensor moved to the GPU by the op that reads it,
    which a capture cannot do; a filled device scalar is the same value.
    """
    view = types.ModuleType("torch")
    view.__getattr__ = lambda name: getattr(torch, name)  # type: ignore[method-assign]

    def tensor(data: object, **kwargs: object) -> torch.Tensor:
        if isinstance(data, int | float) and "device" not in kwargs:
            kwargs.setdefault("dtype", torch.get_default_dtype())
            return torch.full((), data, device="cuda", **kwargs)
        return torch.tensor(data, **kwargs)

    view.tensor = tensor  # type: ignore[attr-defined]
    return view


class NetworkRunner:
    """The upstream network call of one sampling step, replayed from a CUDA graph.

    One graph per batch layout (tensor shapes, scalar entries, recycle depth). The
    feature code and heads around the trunk then cost one launch, not ~2000.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        call: Callable | None = None,
        root: torch.nn.Module | None = None,
        stubs: tuple[str, ...] = ("rfproteina.nn.feature_factory",),
        cap: int | None = None,
    ) -> None:
        """Wrap the upstream ``Proteina`` model (or, with ``call`` and ``root``, one of its
        sub-networks, e.g. the autoencoder); ``stubs`` are the upstream modules whose
        ``torch.compiler.is_compiling()`` host checks are skipped while capturing; ``cap``
        bounds the layouts captured (a design count that keeps adding new ones runs eager)."""
        self.model = model
        self.call = call if call is not None else model.nn
        self.root = root if root is not None else model.nn
        self.stubs = stubs
        self.cap = cap
        self.fallback = False
        self.graphs: dict = {}
        self.calls = 0
        self._pool = None
        self._last: dict = {}
        self._warmed_shapes: set[tuple] = set()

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

    def __call__(self, batch: dict, *, clone: bool = True) -> dict:
        """``model.nn(batch)``, through the captured graph.

        ``clone=False`` hands out the graph's own output tensors (in new containers):
        only for a caller that has consumed them before the next replay.
        """
        from torch.utils._pytree import tree_flatten, tree_map

        self.calls += 1
        # upstream's batch is its own mapping class, which a pytree takes as one leaf
        batch = dict(batch.items())
        leaves, spec = tree_flatten(batch)
        key = self._layout(leaves, spec)
        if key not in self.graphs:
            if self.fallback or (self.cap is not None and len(self.graphs) >= self.cap):
                return self.call(batch)
            # a capture runs the call a few times: the generator is put back, so the draws
            # that follow are the ones an uncaptured run makes
            state = seeding.RNGState.capture() if self.cap is not None else None
            try:
                self.graphs[key] = self._capture(leaves, spec)
            except Exception:  # noqa: BLE001 - a call a graph cannot hold runs as it always did
                if self.cap is None:
                    raise
                self.fallback = True
                return self.call(batch)
            finally:
                if state is not None:
                    state.restore()
        graph, buffers, outputs, hosted = self.graphs[key]
        tensors = [leaf for leaf in leaves if isinstance(leaf, torch.Tensor)]
        volatile = CHANGING_LEAVES
        if volatile is None:
            copy_into(buffers, tensors)
        else:
            # a sampling loop that replaces, never edits in place, the tensors of a design's
            # batch (the ones it does edit are named): a tensor this graph already holds a
            # copy of is not copied again
            last = self._last.get(key)
            todo = [
                i
                for i, tensor in enumerate(tensors)
                if last is None or last[i] is not tensor or id(tensor) in volatile
            ]
            copy_into([buffers[i] for i in todo], [tensors[i] for i in todo])
            self._last[key] = tensors
        # the features no graph can hold, as upstream draws them
        for module, held in hosted:
            held.copy_(module(batch))
        graph.replay()
        if not clone:
            return tree_map(lambda x: x, outputs)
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
            if HOST_FREE_FEATURES:
                from foldjet.design.rfd4.sampler import route_chirality  # noqa: PLC0415

                route_chirality(self.root, batch)
            context = (
                torch.autocast("cuda", dtype=amp, cache_enabled=False)
                if amp
                else contextlib.nullcontext()
            )
            _INSIDE_STEP_GRAPH = True
            features = None
            shape_sig = (
                tuple(
                    (tuple(leaf.shape), leaf.dtype)
                    for leaf in leaves
                    if isinstance(leaf, torch.Tensor)
                ),
                int(batch.get("n_recycle", 1)) > 1 if isinstance(batch, dict) else False,
            )
            try:
                with context:
                    if not self.graphs:
                        self.call(batch)  # input checks and lazy init
                        clear_weight_caches()
                        self.call(batch)  # forms a capture reads are built outside it
                    elif shape_sig not in self._warmed_shapes:
                        self.call(batch)  # warm kernels for this shape / recycle path
                    self._warmed_shapes.add(shape_sig)
                    # the shapes of these depend on the data (a `unique`, a random
                    # relabelling per call): computed eagerly before every replay
                    hosted = [
                        (m, m(batch))
                        for m in self.root.modules()
                        if _outside(m)
                    ]
                    for module, held in hosted:
                        module.forward = lambda _batch, held=held: held
                    # upstream's feature code skips its input checks (they read tensors
                    # back to the host) while compiling; a capture cannot read back
                    # either. Only that module is told, not the engine's.
                    features = [importlib.import_module(name) for name in self.stubs]
                    for stubbed in features:
                        stubbed.torch = _compiling_torch()
                    if self._pool is None:
                        self._pool = torch.cuda.graph_pool_handle()
                    from foldjet.models.execution import capture_graph

                    # thread_local: the data loader's pinning thread may touch CUDA
                    with (
                        _no_gc(collect=not self.graphs),
                        capture_graph(pool=self._pool) as graph,
                    ):
                        outputs = self.call(batch)
            finally:
                for stubbed in features or ():
                    stubbed.torch = torch
                _INSIDE_STEP_GRAPH = False
                for module in self.root.modules():
                    if _outside(module):
                        module.__dict__.pop("forward", None)
        return graph, buffers, outputs, hosted


_MIN_VOLUME = 0.1


def _signed_volume_loss(
    predicted_coords: torch.Tensor,
    reference_coords: torch.Tensor,
    tetrahedron_indices: torch.Tensor,
    supervised_tokens: torch.Tensor,
) -> torch.Tensor:
    """Upstream's ``signed_volume_loss`` without its host-side finiteness check."""
    batch_index = torch.arange(
        predicted_coords.shape[0], device=predicted_coords.device
    )
    batch_index = batch_index[:, None, None]
    has_tetrahedron = tetrahedron_indices[..., 0] >= 0
    tetrahedron_indices = tetrahedron_indices.clamp_min(0)
    p = predicted_coords.float()[batch_index, tetrahedron_indices]
    r = reference_coords.detach().float()[batch_index, tetrahedron_indices]
    eligible = (
        has_tetrahedron
        & supervised_tokens
        & supervised_tokens[batch_index, tetrahedron_indices].all(-1)
    )
    eligible = eligible & torch.isfinite(r).all((-1, -2))
    p = torch.where(eligible[..., None, None], p, 0.0)
    r = torch.where(eligible[..., None, None], r, 0.0)
    pv = p[..., :3, :] - p[..., 3:4, :]
    rv = r[..., :3, :] - r[..., 3:4, :]
    normalizer = torch.linalg.vector_norm(rv, dim=-1).clamp_min(0.01).prod(-1)
    cross_r = torch.linalg.cross(rv[..., 1, :], rv[..., 2, :])
    cross_p = torch.linalg.cross(pv[..., 1, :], pv[..., 2, :])
    ref_volume = (rv[..., 0, :] * cross_r).sum(-1)
    pred_volume = (pv[..., 0, :] * cross_p).sum(-1)
    normalized_reference = ref_volume / normalizer
    eligible = eligible & (normalized_reference.abs() >= _MIN_VOLUME)
    score = ref_volume.sign() * pred_volume / normalizer
    margin = (normalized_reference.abs() * 0.5).clamp_max(0.2)
    penalty = torch.relu(margin - score).square()
    return torch.where(eligible, penalty, 0.0).sum(-1) / eligible.sum(-1).clamp_min(1)


@contextlib.contextmanager
def graph_safe_loss() -> Iterator[None]:
    """Replace the one host-bound step of upstream's flow-matching loss.

    The signed-volume loss checks the reference's finiteness on the host.
    """
    from rfproteina.flow_matching import product_space_flow_matcher as product

    saved = product.signed_volume_loss
    product.signed_volume_loss = _signed_volume_loss
    try:
        yield
    finally:
        product.signed_volume_loss = saved


def prepare_training_batch(
    model: torch.nn.Module, batch: dict, *, exploration_k: int = 1
) -> dict:
    """Run what upstream's ``training_step`` does to an atom37 batch before the network.

    The coordinates in nm, the clean samples (the frozen autoencoder) and the
    flow-matching corruption, all upstream's own calls with its own random draws.
    They run eagerly, before the graph: features whose shapes depend on the data read
    the noisy coordinates.
    """
    from rfproteina.nn.modules.pair_bias_attn import sdpa_training_context

    batch["coords_nm"] = batch["coords"] / 10.0
    batch["coord_mask"] = batch["atom37_mask"]
    batch = model.add_clean_samples(batch)
    with sdpa_training_context():
        if exploration_k > 1:
            physical = batch["padding_mask"].shape[0]
            if physical % exploration_k:
                msg = f"batch size {physical} is not divisible by {exploration_k=}"
                raise ValueError(msg)
            t = model.fm.sample_t(
                shape=(physical // exploration_k,), device=batch["padding_mask"].device
            )
            return model.fm.corrupt_batch(
                batch,
                t={m: v.repeat_interleave(exploration_k) for m, v in t.items()},
            )
        return model.fm.corrupt_batch(batch)


#: batch key of the recycle-condition draw (:func:`draw_recycle_condition`)
_CONDITION = "_foldjet_recycle_condition"


def draw_recycle_condition(network: torch.nn.Module, batch: dict) -> None:
    """Make upstream's draw "condition on the recycles left?" before the network.

    Upstream's forward draws it from the CPU RNG; a graph would keep the value of its
    capture and replay without drawing. Drawn here, at the same place in the random
    stream, it is a batch entry (and so a graph key) that :func:`training_loss` hands
    to the network. ``batch["n_recycle"]`` must be set.
    """
    if (
        getattr(network, "recycle_enabled", False)
        and getattr(network, "condition_on_recycle_remaining", False)
        and network.training
        and batch["n_recycle"] > 1
    ):
        probability = network.recycle_condition_probability
        batch[_CONDITION] = bool(torch.rand(()) < probability)


@contextlib.contextmanager
def _recycle_condition(network: torch.nn.Module, batch: dict) -> Iterator[None]:
    """Run the network with the condition drawn by :func:`draw_recycle_condition`."""
    condition = batch.pop(_CONDITION, None)
    if condition is None:
        yield
        return
    probability = network.recycle_condition_probability
    network.recycle_condition_probability = float(condition)
    try:
        # the forward still draws: its draw decides nothing and must not count
        with seeding.fork_torch_rng():
            yield
    finally:
        network.recycle_condition_probability = probability


def training_loss(
    model: torch.nn.Module,
    batch: dict,
    *,
    exploration_k: int = 1,
    return_losses: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict]:
    """Return the loss of upstream's ``Proteina.training_step``, without Lightning.

    ``batch``: a prepared batch (:func:`prepare_training_batch`) whose ``n_recycle``
    entry is the recycle depth (drawn by the caller: it is a host decision and a graph
    key). The network, the flow-matching loss and the exploration winner are
    upstream's own calls. ``return_losses`` adds the detached per-example loss terms
    that upstream logs.
    """
    from rfproteina.nn.modules.pair_bias_attn import sdpa_training_context
    from rfproteina.utils.torch import minimum_loss_attempt_indices

    with sdpa_training_context(), graph_safe_loss():
        # upstream's loss writes into the batch
        batch = dict(batch)
        with _recycle_condition(model.nn, batch):
            nn_out = model.nn(batch)
        losses = model.fm.compute_loss(batch=batch, nn_out=nn_out)
        if exploration_k > 1:
            names = model.cfg_exp.training.get(
                "exploration_losses", model.fm.data_modes
            )
            winner = minimum_loss_attempt_indices(
                losses=losses, loss_names=names, attempts_per_example=exploration_k
            )
            losses = {name: loss[winner] for name, loss in losses.items()}
        total = sum(v.mean() for v in model.fm.optimization_terms(losses).values())
    if return_losses:
        return total, {name: loss.detach() for name, loss in losses.items()}
    return total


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


def copy_into(buffers: list[torch.Tensor], values: list[torch.Tensor]) -> None:
    """``buffer.copy_(value)`` for every pair, as one multi-tensor copy per dtype.

    A multi-tensor copy takes one dtype per call; one call over a mixed batch falls back
    to a copy per tensor (about 170 launches for a training batch).
    """
    if len(buffers) != len(values):
        msg = f"{len(values)} values for {len(buffers)} buffers"
        raise ValueError(msg)
    groups: dict = {}
    for buffer, value in zip(buffers, values, strict=True):
        fast = buffer.dtype == value.dtype and buffer.is_contiguous() and value.is_contiguous()
        mine, theirs = groups.setdefault(buffer.dtype if fast else None, ([], []))
        mine.append(buffer)
        theirs.append(value)
    for dtype, (mine, theirs) in groups.items():
        if dtype is None:
            for buffer, value in zip(mine, theirs, strict=True):
                buffer.copy_(value)
        else:
            torch._foreach_copy_(mine, theirs)  # noqa: SLF001


def hand_over(tree: object, side: torch.cuda.Stream) -> None:
    """Let the current stream use the tensors of ``tree`` made on ``side``.

    The current stream waits for ``side`` (the host does not), and the allocator
    keeps each block until the current stream has passed its use.
    """
    from torch.utils._pytree import tree_leaves

    current = torch.cuda.current_stream()
    current.wait_stream(side)
    for leaf in tree_leaves(tree):
        if isinstance(leaf, torch.Tensor) and leaf.is_cuda:
            leaf.record_stream(current)


def _grads_in_place(*, zeroed: bool = False) -> contextlib.AbstractContextManager:
    """Return the engine's in-place parameter-gradient accumulation context."""
    if False:  # in-place parameter grad accumulation always enabled
        return contextlib.nullcontext()
    try:
        from foldjet_engine.kernels._grad_into import grads_in_place
    except ImportError:  # an engine without it
        return contextlib.nullcontext()
    return grads_in_place(zeroed=zeroed)


class TrainStepRunner:
    """Forward and backward of one training step, replayed from CUDA graphs.

    ``step(batch)`` returns the scalar loss, or ``(loss, extras)`` with a tree of
    detached tensors to read after the step. The gradients accumulate into the
    parameters' ``.grad`` (call :meth:`zero_grads` before each optimizer step; the
    optimizer stays outside).
    One graph per batch layout and recycle depth (the number of recycles without
    grad is part of the recorded operations); the features whose shapes depend on
    the data run before each replay. What the graph cannot serve (more than
    ``max_graphs`` layouts, a capture that fails, a pool that ran out of memory --
    after which no further layout is captured) runs ``step`` eagerly, counted in
    ``fallbacks``. The engine trunk must be tied (``engine_trunk(share_parameters=
    True)``) and without its own graph.

    The recipe is FoldJet's ``train.step_graph``: the gradient tensors exist before
    the capture and are never replaced (zero them with ``zero_()``, not
    ``set_to_none``); the caller's accumulated gradients and the RNG state survive the
    warm-up (made for the first graph only: later graphs share its pool, next to which
    an eager warm-up may not fit); the engine cache entries a capture builds are held
    as long as the graph.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        step: Callable[[dict], torch.Tensor],
        *,
        max_graphs: int = 8,
    ) -> None:
        """Wrap ``model`` (its parameters get static gradients) and its ``step``."""
        self.model = model
        self.step = step
        self.max_graphs = max_graphs
        self.graphs: dict = {}
        self.failed: dict = {}
        self.captures = self.replays = self.fallbacks = 0
        self._pool = None
        self._parameters = [p for p in model.parameters() if p.requires_grad]
        self._grads: list[torch.Tensor] = []
        #: a side stream for the features computed outside the graph: some of them
        #: read values back, and there the host waits for that stream's work only
        self.prepare_stream: torch.cuda.Stream | None = None
        #: every call starts from zero gradients (no accumulation over calls): the engine then
        #: writes the first gradient of a weight into .grad instead of adding it
        self.grads_zeroed = False
        #: "warn" / "error": report the host syncs of a capture (to find what breaks it)
        self.sync_debug: str | None = None
        #: modules that skip their host-side input checks while a graph is captured
        self.checked_modules: tuple[str, ...] = ("rfproteina.nn.feature_factory",)

    @property
    def pool(self) -> object | None:
        """The memory pool the graphs share (None before the first capture)."""
        return self._pool

    def _check_grads(self) -> None:
        if self._grads and any(
            p.grad is not g for p, g in zip(self._parameters, self._grads, strict=True)
        ):
            msg = (
                "a parameter's .grad was replaced after the capture: "
                "zero gradients with zero_(), not set_to_none"
            )
            raise RuntimeError(msg)

    def zero_grads(self) -> None:
        """Zero the gradients in place; the graphs keep accumulating into them."""
        self._check_grads()
        torch._foreach_zero_([p.grad for p in self._parameters if p.grad is not None])

    def __call__(self, batch: dict, *, clone: bool = True) -> torch.Tensor:
        """Add ``batch``'s gradients to the parameters' ``.grad``; return the loss.

        ``clone=False`` returns the graph's own output tensors (in new containers): only for
        a caller that has queued every use of them before the next replay.
        """
        from torch.utils._pytree import tree_flatten, tree_map

        batch = dict(batch.items())
        leaves, spec = tree_flatten(batch)
        key = (
            *NetworkRunner._layout(leaves, spec),  # noqa: SLF001
            self.model.training,
        )
        entry = self.graphs.get(key)
        if entry is None and key not in self.failed:
            entry = self._try_capture(key, leaves, spec)
        if entry is None:
            return self._eager(batch)
        self._check_grads()
        graph, buffers, result, hosted, _held = entry
        tensors = [leaf for leaf in leaves if isinstance(leaf, torch.Tensor)]
        copy_into(buffers, tensors)
        for (_, held), value in zip(hosted, self._hosted_values(hosted, batch), strict=True):
            held.copy_(value)
        graph.replay()
        self.replays += 1
        # the next replay overwrites the graph's outputs
        if not clone:
            return tree_map(lambda x: x, result)
        return tree_map(lambda x: x.clone(), result)

    def _hosted_values(self, hosted: list, batch: dict) -> list:
        side = self.prepare_stream
        if side is None:
            return [module(batch) for module, _ in hosted]
        with torch.cuda.stream(side):
            values = [module(batch) for module, _ in hosted]
        hand_over(values, side)
        return values

    def _eager(self, batch: dict) -> torch.Tensor:
        self.fallbacks += 1
        with torch.enable_grad():
            return self._backward(batch)

    def _backward(self, batch: dict) -> torch.Tensor | tuple[torch.Tensor, object]:
        """``step`` and the backward of its loss.

        The engine's backward passes add parameter gradients straight into the kept ``.grad``
        tensors (no accumulation kernel per parameter): ``grads_in_place``.
        """
        result = self.step(batch)
        loss, extras = result if isinstance(result, tuple) else (result, None)
        with _grads_in_place(zeroed=self.grads_zeroed):
            loss.backward()
        return (loss.detach(), extras) if isinstance(result, tuple) else loss.detach()

    def _try_capture(self, key: tuple, leaves: list, spec: object) -> tuple | None:
        if not self.max_graphs:
            return None
        if len(self.graphs) >= self.max_graphs:
            if not self.failed.get("full"):
                warnings.warn(
                    f"training step graphs: {len(self.graphs)} captured, a new layout "
                    "runs eager (pad batches to few shapes)",
                    stacklevel=3,
                )
                self.failed["full"] = "too many layouts"
            return None
        try:
            entry = self._capture(leaves, spec)
        except torch.OutOfMemoryError as error:
            # The graphs' shared pool is full, and an eager step needs the memory the
            # captured graphs hold: drop them all and run eagerly from now on. A run of
            # tens of thousands of updates must not die when training first draws a
            # recycle depth that no longer fits (a long crop on a smaller card).
            captured = len(self.graphs)
            self.graphs.clear()
            self.max_graphs = 0
            self._pool = None
            self.failed["full"] = "out of memory"
            torch.cuda.synchronize()
            # the engine's caches hold packs and casts made inside the pool, which keep
            # it alive after the graphs are gone
            with contextlib.suppress(ImportError):
                from foldjet_engine.capture import clear_weight_caches

                clear_weight_caches(self.model)
            torch.cuda.empty_cache()
            warnings.warn(
                f"training step graphs: {captured} captured, then out of memory "
                f"({str(error)[:200]}): the graphs are dropped and every step runs "
                "eagerly (a shorter crop, fewer recycle depths or activation "
                "checkpointing keeps them)",
                stacklevel=3,
            )
            return None
        except Exception as error:  # noqa: BLE001 - this layout runs eagerly from now on
            warnings.warn(
                f"training step graph capture failed ({type(error).__name__}: "
                f"{str(error)[:300]}): this layout runs eagerly",
                stacklevel=3,
            )
            self.failed[key] = str(error)
            torch.cuda.synchronize()
            return None
        self.graphs[key] = entry
        self.captures += 1
        return entry

    def _host_features(self, batch: dict) -> list:
        """Compute the data-shaped features once, and make the network read them."""
        # the engine's feature rows take these from the host batch instead (when it has them)
        on_host = any(str(k).startswith("_foldjet_seqfeat_") for k in batch)
        hosted = [
            (m, m(batch))
            for m in self.model.modules()
            if _outside(m)
            and not (on_host and getattr(m, "_foldjet_on_host", False))
        ]
        for module, held in hosted:
            module.forward = lambda _batch, held=held: held
        return hosted

    def _check_new_grads(self) -> None:
        """Refuse a gradient made during the capture: it would live in the pool."""
        pairs = list(zip(self._parameters, self._grads, strict=True))
        if any(p.grad is not g for p, g in pairs):
            for p, g in pairs:
                p.grad = g
            msg = "a parameter got a new .grad tensor during the capture"
            raise RuntimeError(msg)

    def _warm_up(self, run: Callable[[], torch.Tensor], *, first: bool) -> None:
        """Eager steps on the static batch; the gradients and RNG state are put back.

        The first graph gets three (the engine's first-call work, its caches); a later
        one gets a single step on the side stream, which makes the autograd nodes drop
        the default stream a step outside the graph left them with.
        """
        from foldjet_engine.capture import clear_weight_caches

        saved_streams = seeding.RNGState.capture()
        saved = [
            None if p.grad is None else p.grad.detach().clone()
            for p in self._parameters
        ]
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            run()  # the input checks
            if first:
                clear_weight_caches()
            for _ in range(2 if first else 0):
                run()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        for parameter, grad in zip(self._parameters, saved, strict=True):
            if parameter.grad is None:
                continue
            if grad is None:
                parameter.grad.zero_()
            else:
                parameter.grad.copy_(grad)
        saved_streams.restore()

    def _capture(self, leaves: list, spec: object) -> tuple:
        global _INSIDE_STEP_GRAPH  # noqa: PLW0603
        from foldjet_engine.capture import mutable_weights

        from foldjet.modules.engine import capture as engine_capture

        amp = (
            torch.get_autocast_dtype("cuda")
            if torch.is_autocast_enabled("cuda")
            else None
        )
        marks = engine_capture.cache_marks()
        # a capture draws (warm-up, the features outside the graph): put the RNG
        # back, so a captured step draws what any other step does
        saved_streams = seeding.RNGState.capture()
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

            def run() -> torch.Tensor | tuple[torch.Tensor, object]:
                with context:
                    return self._backward(batch)

            _INSIDE_STEP_GRAPH = True
            features = None
            scalars = None
            try:
                self._warm_up(run, first=not self.graphs)
                # held for the capture only (each replay computes them again): a random
                # feature (CoordGroupSeqFeat's permutation) must not draw here twice
                saved_streams = seeding.RNGState.capture()
                hosted = self._host_features(batch)
                saved_streams.restore()
                features = [importlib.import_module(n) for n in self.checked_modules]
                for module in features:
                    module.torch = _compiling_torch()
                scalars = importlib.import_module("rfproteina.utils.align")
                scalars.torch = _device_scalar_torch()
                if self._pool is None:
                    self._pool = torch.cuda.graph_pool_handle()
                from foldjet.models.execution import capture_graph

                with (
                    _no_gc(),
                    capture_graph(pool=self._pool) as graph,
                ):
                    # set inside the context: capture_begin itself synchronizes
                    previous = torch.cuda.get_sync_debug_mode()
                    if self.sync_debug:
                        torch.cuda.set_sync_debug_mode(self.sync_debug)
                    try:
                        result = run()
                    finally:
                        torch.cuda.set_sync_debug_mode(previous)
            finally:
                for module in features or ():
                    module.torch = torch
                if scalars is not None:
                    scalars.torch = torch
                _INSIDE_STEP_GRAPH = False
                for module in self.model.modules():
                    if _outside(module):
                        module.__dict__.pop("forward", None)
        torch.cuda.synchronize()
        saved_streams.restore()
        self._check_new_grads()
        return graph, buffers, result, hosted, engine_capture.hold_new(marks)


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
                from foldjet.models.execution import capture_graph

                # thread_local: the data loader's pinning thread may touch CUDA
                with (
                    _no_gc(),
                    capture_graph(pool=self._pool) as graph,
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
    raises. A PEFT-adapted layer of ``source`` is named as its base layer (``x.weight``
    for ``x.base_layer.weight``); :func:`attach_lora` then adds its adapter.
    """
    owned = {
        _base_name(name): p
        for name, p in source.named_parameters()
        if ".lora_" not in name
    }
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


def _base_name(name: str) -> str:
    """A PEFT base layer's key as the unadapted model saves it."""
    return name.replace(".base_layer.", ".")


def base_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """``model.state_dict()`` without its PEFT adapters, under the unadapted keys."""
    return {
        _base_name(k): v for k, v in model.state_dict().items() if ".lora_" not in k
    }


class _LoRAWeight(torch.nn.Module):
    """``W + scale * B @ A``: a PEFT LoRA layer's effective weight (no dropout).

    The engine's fused kernels read a projection's weight tensor directly, past the
    adapter's forward; as a parametrization of that weight the adapter is in it. The
    sum is not a leaf, so the kernels hand its gradient back to autograd, which takes
    it to A and B.
    """

    def __init__(
        self, a: torch.nn.Parameter, b: torch.nn.Parameter, scale: float
    ) -> None:
        super().__init__()
        self.a, self.b, self.scale = a, b, scale

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        return weight + self.scale * (self.b @ self.a).to(weight.dtype)


def attach_lora(target: torch.nn.Module, source: torch.nn.Module) -> int:
    """Put each PEFT LoRA adapter of ``source`` into the weight of the ``target``
    layer that shares its base weight (after :func:`tie_parameters`). Returns the
    number attached. One adapter per layer, no dropout, adapter-only training."""
    from torch.nn.utils import parametrize

    adapted = {}
    for name, layer in source.named_modules():
        lora_a = getattr(layer, "lora_A", None)
        if not isinstance(lora_a, torch.nn.ModuleDict) or not len(lora_a):
            continue
        if len(lora_a) != 1:
            msg = f"{name}: {len(lora_a)} LoRA adapters (one is supported)"
            raise ValueError(msg)
        (key,) = lora_a.keys()
        dropout = layer.lora_dropout[key]
        if not isinstance(dropout, torch.nn.Identity) and dropout.p:
            msg = f"{name}: LoRA dropout {dropout.p} (training here takes 0)"
            raise ValueError(msg)
        if getattr(layer, "use_dora", {}).get(key, False):
            msg = f"{name}: DoRA is not supported"
            raise ValueError(msg)
        adapted[id(layer.base_layer.weight)] = (
            lora_a[key].weight,
            layer.lora_B[key].weight,
            float(layer.scaling[key]),
        )
    count = 0
    for module in target.modules():
        if not isinstance(module, torch.nn.Linear) or parametrize.is_parametrized(module):
            continue
        entry = adapted.get(id(module.weight))
        if entry is None:
            continue
        parametrize.register_parametrization(
            module, "weight", _LoRAWeight(*entry), unsafe=True
        )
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


def checkpoint_blocks(module: torch.nn.Module) -> None:
    """Recompute each trunk block in the backward instead of saving its activations.

    About 15 % more time per step for under half the peak memory. The trunk draws no
    random numbers, so no RNG state is kept (reading it would break a graph capture).
    """
    from torch.utils.checkpoint import checkpoint

    for block in (*module.transformer_layers, *module.pair_update_layers):
        if block is None or "_foldjet_forward" in block.__dict__:
            continue
        forward = block.forward

        def run(*inputs, _block=block, _forward=forward, **options):  # noqa: ANN002, ANN003, ANN202
            if not (_block.training and torch.is_grad_enabled()):
                return _forward(*inputs, **options)
            return checkpoint(
                _forward,
                *inputs,
                use_reentrant=False,
                preserve_rng_state=False,
                **options,
            )

        block.__dict__["_foldjet_forward"] = forward
        block.forward = run


def _norm_linear(norm, lin, x):  # noqa: ANN001, ANN202
    """``lin(norm(x))``: the engine's row norm and GEMM where it serves (no inductor kernel), else upstream's modules."""
    if True:  # fused RFD4 output heads always enabled
        try:
            from foldjet_engine.modules.rfd4_heads import norm_linear
        except ImportError:
            pass
        else:
            return norm_linear(norm, lin, x)
    return lin(norm(x))


def _run_trunk(model, input, s_init, z_init, c, seq_mask):  # noqa: A002, ANN001, ANN202 - upstream's signature
    """Upstream ``LocalLatentsTransformer._run_trunk`` without the projections of the first cycle.

    The first cycle reads zero states: upstream adds ``proj(norm(0))``, an RMSNorm and a
    matrix product over the whole pair tensor that are exactly zero, forward and
    backward (their weight gradients from that cycle are zero too). They are skipped;
    the projections' parameters keep zero gradients, as upstream gives them when there
    is no later cycle.
    """
    from rfproteina.nn.feature_factory import RECYCLE_GRAD_DEPTHS
    from torch.utils.checkpoint import checkpoint

    trunk = model._trunk_step  # noqa: SLF001
    if not model.recycle_enabled:
        return trunk(s_init, z_init, c, seq_mask)
    if torch.is_grad_enabled():
        for module in (model.s_cycle_norm, model.s_cycle_proj, model.z_cycle_norm, model.z_cycle_proj):
            for parameter in module.parameters():
                if parameter.requires_grad and parameter.grad is None:
                    parameter.grad = torch.zeros_like(parameter)
    n_recycle = max(1, int(input.get("n_recycle", 1)))
    grad_k = n_recycle if model.recycle_grad == "all" else RECYCLE_GRAD_DEPTHS[model.recycle_grad]
    condition_remaining = model.condition_on_recycle_remaining and n_recycle > 1
    if condition_remaining:
        condition_remaining = (
            bool(torch.rand(()) < model.recycle_condition_probability)
            if model.training
            else input.get("condition_on_recycle_remaining", True)
        )
    s = z = None
    for cycle in range(n_recycle):
        if cycle == 0:
            z_in, s_in = z_init.contiguous(), s_init
        else:
            z_in = (z_init + _norm_linear(model.z_cycle_norm, model.z_cycle_proj, z)).contiguous()
            s_in = s_init + _norm_linear(model.s_cycle_norm, model.s_cycle_proj, s)
        grad_on = torch.is_grad_enabled() and cycle >= n_recycle - grad_k
        with torch.set_grad_enabled(grad_on):
            if cycle > 0 and condition_remaining:
                c = model.cond_factory({**input, "recycle_remaining": n_recycle - cycle - 1})
                c = model.transition_c_2(model.transition_c_1(c, seq_mask), seq_mask)
            if grad_on and model.recycle_checkpoint:
                s, z = checkpoint(trunk, s_in, z_in, c, seq_mask, use_reentrant=False)
            else:
                s, z = trunk(s_in, z_in, c, seq_mask)
        if not grad_on:
            s, z = s.detach(), z.detach()
    return s, z


def _connect_infer_kernels(model: torch.nn.Module) -> None:
    """Connect the engine kernels around the trunk (pair embed, heads, AE) for inference.

    Each connection is optional (a refusal runs upstream's own) but never silent: the
    result of every one goes on a backend line, a refusal with its reason.
    """
    if model.__dict__.get("_foldjet_infer_kernels"):
        return
    taken: dict[str, str] = {}

    def attempt(name: str, connect: Callable[[], bool | None]) -> None:
        try:
            ok = connect()
        except Exception as error:  # noqa: BLE001 - optional: upstream stays, the line says so
            taken[name] = f"upstream ({type(error).__name__}: {str(error)[:60]})"
        else:
            taken[name] = "cuda" if ok is None or ok else "upstream"

    def pair_embed() -> bool | None:
        from foldjet_engine.modules import rfd4_embed  # noqa: PLC0415

        builder = getattr(getattr(model, "nn", None), "pair_repr_builder", None)
        return rfd4_embed.connect(builder) if builder is not None else False

    def heads() -> bool | None:
        from foldjet_engine.modules import rfd4_heads  # noqa: PLC0415

        nn_mod = getattr(model, "nn", None)
        return rfd4_heads.connect_heads(nn_mod) if nn_mod is not None else False

    def autoencoder(part: str) -> Callable[[], bool | None]:
        def connect() -> bool | None:
            from foldjet_engine.modules import rfd4_ae  # noqa: PLC0415

            ae = getattr(model, "autoencoder", None)
            module = getattr(ae, part, None) if ae is not None else None
            return rfd4_ae.connect(module) if module is not None else False

        return connect

    attempt("pair_embed", pair_embed)
    attempt("output_heads", heads)
    attempt("ae_encoder", autoencoder("encoder"))
    attempt("ae_decoder", autoencoder("decoder"))
    model.__dict__["_foldjet_infer_kernels"] = True
    from foldjet.design import report  # noqa: PLC0415

    detail = "engine kernels around the trunk; upstream where one is refused"
    report.say_backends("rfd4", taken, detail=detail)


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
    from foldjet_engine.modules.rfd4 import RFD4TrunkConfig
    from rfproteina.nn.local_latents_transformer import LocalLatentsTransformer
    from rfproteina.proteina import Proteina

    backend, trimul_backend = backends_for_this_gpu()
    runners: list[TrunkRunner] = []
    saved = (
        LocalLatentsTransformer._trunk_step,  # noqa: SLF001
        LocalLatentsTransformer._run_trunk,  # noqa: SLF001
        LocalLatentsTransformer.reserve_shape_cache,
        Proteina.call_nn,
    )

    def call_nn(model, batch, n_recycle):  # noqa: ANN001, ANN202 - upstream's signature
        batch["n_recycle"] = n_recycle
        runner = model.__dict__.get("_foldjet_network")
        if runner is None:
            if not share_parameters:
                _connect_infer_kernels(model)
            runner = model.__dict__["_foldjet_network"] = NetworkRunner(model)
            runners.append(runner)
        from foldjet.design.rfd4 import sampler as rfd4_sampler  # noqa: PLC0415

        return runner(batch, clone=not rfd4_sampler.RAW_OUTPUTS)

    def step(model, s, z, c, seq_mask):  # noqa: ANN001, ANN202 - upstream's signature
        runner = model.__dict__.get("_foldjet_trunk")
        if runner is None:
            # the module's weights all come from the upstream model one line later
            # (``load_rfd4_trunk_state_dict`` is a strict load), so the draws it would
            # make are skipped; what is left of its initialisation draws from the CPU
            # and numpy RNGs, which also draw training's flow times and data
            # transforms, so keep their state
            numpy_state = seeding.numpy_global_state()
            with seeding.fork_torch_rng(), torch.inference_mode(mode=False):
                config = (
                    RFD4TrunkConfig(tri_hidden=PSK_TRI_HIDDEN, bidir_trimul=True)
                    if PSK
                    else None
                )
                with _no_draws():
                    module = RFD4Trunk(
                        config, backend=backend, trimul_backend=trimul_backend
                    )
                load_rfd4_trunk_state_dict(module, base_state_dict(model))
                adapters = getattr(model, "peft_config", None)
                if adapters and not share_parameters:
                    msg = "a PEFT adapter on the trunk: merge it into the weights first"
                    raise ValueError(msg)
                if share_parameters:
                    tie_parameters(module, model)
                    if adapters:
                        attach_lora(module, model)
                module = module.to(s.device)
                if not share_parameters:
                    module.eval()
                if compile and not share_parameters:
                    compile_blocks(module)
            seeding.restore_numpy_global_state(numpy_state)
            # not a submodule: the pipeline's state dict stays upstream's
            runner = TrunkRunner(module, graph=graph)
            model.__dict__["_foldjet_trunk"] = runner
            runners.append(runner)
        if share_parameters:
            runner.module.train(model.training)
            # upstream's ``nn.checkpointing`` (low, medium): here every trunk block
            if getattr(model, "checkpoint_pair_update", False):
                checkpoint_blocks(runner.module)
        return runner(s, z, c, seq_mask.bool())

    LocalLatentsTransformer._trunk_step = step  # noqa: SLF001
    LocalLatentsTransformer._run_trunk = _run_trunk  # noqa: SLF001
    # upstream would torch.compile its own trunk here; the length padding stays
    LocalLatentsTransformer.reserve_shape_cache = lambda _self, _lengths: None
    global NETWORK_GRAPHS  # noqa: PLW0603
    if graph and network:
        Proteina.call_nn = call_nn
        NETWORK_GRAPHS = True
    try:
        with _psk_pair_updates() if PSK else contextlib.nullcontext():
            yield runners
    finally:
        (
            LocalLatentsTransformer._trunk_step,  # noqa: SLF001
            LocalLatentsTransformer._run_trunk,  # noqa: SLF001
            LocalLatentsTransformer.reserve_shape_cache,
            Proteina.call_nn,
        ) = saved
        NETWORK_GRAPHS = False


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
    """Build the arguments of ``rfd4-generate``. Later ``overrides`` win.

    The program's own name is not here: it is
    :attr:`foldjet.design.generation.spec.GenerationSpec.prog`, which the one
    generation driver puts in front of these when it sets ``sys.argv``.
    ``lengths``: the engine's padded token counts, or None for plain upstream.
    """
    argv = [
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


#: The ``torch.nn.init`` draws :func:`undrawn_weights` leaves out. Each one writes into
#: a parameter or a persistent buffer, so each one is a key of the model's state dict;
#: the deterministic fills (``zeros_``, ``ones_``, ``constant_``) are not here because
#: they cost nothing to run.
DRAWS = (
    "kaiming_uniform_",
    "kaiming_normal_",
    "xavier_uniform_",
    "xavier_normal_",
    "normal_",
    "uniform_",
)


@contextlib.contextmanager
def undrawn_weights() -> Iterator[None]:
    """Skip the random draw inside ``Proteina.from_pretrained``, which replaces it.

    That classmethod ends in ``model.load_state_dict(state, strict=True, assign=True)``:
    **strict** means every parameter and persistent buffer of the model is a key of the
    checkpoint, and **assign** means each one is replaced by the checkpoint's tensor
    rather than copied into. Every draw the model makes while being built is therefore
    thrown away, and :data:`DRAWS` -- 2.2 s of ``kaiming_uniform_`` in a command,
    measured -- is work no sampled design can depend on. A key the checkpoint does not
    hold is still an error from the strict load, not an undrawn tensor.

    Only around that call, and only for the draws named: upstream's deterministic
    initialisations (``zeros_`` on a gate, ``ones_`` on a gate's bias) run as they are,
    and nothing outside the load is patched. The psk variant (:data:`PSK`) keeps the
    initial weights of its own TriMul, which no checkpoint holds, so there the draw
    stays.
    """
    from rfproteina.proteina import Proteina

    if PSK:  # the psk TriMul's own initial weights go into the state dict
        yield
        return
    inner = Proteina.from_pretrained
    saved = Proteina.__dict__["from_pretrained"]

    def from_pretrained(*args: Any, **options: Any) -> Any:
        with _no_draws():
            return inner(*args, **options)

    Proteina.from_pretrained = staticmethod(from_pretrained)
    try:
        yield
    finally:
        Proteina.from_pretrained = saved


def _undrawn(tensor: torch.Tensor, *_args: object, **_options: object) -> torch.Tensor:
    """Leave the tensor as it is; the checkpoint's own tensor replaces it."""
    return tensor


@contextlib.contextmanager
def _no_draws() -> Iterator[None]:
    """Make :data:`DRAWS` do nothing while inside, whoever calls them."""
    drawn = {name: getattr(torch.nn.init, name) for name in DRAWS}
    for name in drawn:
        setattr(torch.nn.init, name, _undrawn)
    try:
        yield
    finally:
        for name, draw in drawn.items():
            setattr(torch.nn.init, name, draw)


@contextlib.contextmanager
def unpinned_batches() -> Iterator[None]:
    """Build upstream's generation dataloader without pinned batches, for the captures.

    ``rfproteina.generate`` builds its loader with ``pin_memory=True`` and
    ``num_workers`` from the configuration (``inference.yaml``: **4**), so torch pins
    every fetched batch in a thread of its own. A pinned host allocation is prohibited
    device-wide while a CUDA graph is capturing, and this pipeline captures whenever a
    padded length appears for the first time -- which is not only the first batch. A
    fetch that lands on one of those captures raises
    ``cudaErrorStreamCaptureUnsupported`` inside the pin-memory thread, and
    ``capture_error_mode="thread_local"`` does not help: it keeps the capture from
    blaming the other thread, it does not make the allocation legal. BoltzGen's loader
    showed exactly this at the first design count that asks for a worker
    (docs/guides/DESIGN.md), and upstream's own default here asks for four.

    So while the engine's graphs are on, the loader is built unpinned. What a batch
    carries to the device is small next to a trunk step, and the alternative is a run
    that stops in the middle. PXDesign needs none of this: its
    ``get_inference_dataloader`` passes no ``pin_memory`` at all, so there is no thread.
    """
    from rfproteina import generate as upstream

    from foldjet.design import dataloader as _dl  # noqa: PLC0415

    inner = upstream.DataLoader
    upstream.DataLoader = _dl.configured_loader_factory(inner)
    try:
        with _dl.file_system_sharing():
            yield
    finally:
        upstream.DataLoader = inner


#: Upstream's LoRA module. ``rfproteina.proteina`` imports it at its own import, and it
#: imports PEFT, which imports Transformer Engine.
LORA = "rfproteina.utils.lora"

#: The names upstream binds from :data:`LORA` at its own import. Everything else in that
#: module goes through the stub's ``__getattr__``, which loads the real one.
LORA_NAMES = ("add_lora_adapter", "load_lora_adapter", "save_lora_adapter")


@contextlib.contextmanager
def deferred_lora() -> Iterator[None]:
    """Let a generation run import PEFT only if it really adapts the denoiser.

    ``rfproteina.proteina`` ends its own import with
    ``from rfproteina.utils.lora import add_lora_adapter``, that module begins with
    ``from peft import LoraConfig, ...`` -- and PEFT's LoRA package imports
    **Transformer Engine** to define its TE adapter. ``python -X importtime`` over a
    whole ``generate`` command on this box: ``peft`` 8.24 s cumulative, 7.56 s of it
    ``transformer_engine``, out of 17.0 s of imports in a 43 s command. Nothing in a
    generation run uses any of it. LoRA belongs to fine-tuning, and the two ways in are
    both guarded by a configured adapter: ``Proteina.__init__`` calls
    ``add_lora_adapter`` only when ``cfg_exp.lora`` is set, and
    ``rfproteina.generate`` imports ``load_lora_adapter`` inside the branch that an
    ``adapter_path`` takes. (Upstream loads Transformer Engine itself only for
    ``precision: fp8``, through its own ``_load_transformer_engine``, which this does
    not touch.)

    So for the duration that module is a stub whose three functions import the real one
    on their first call. Nothing is skipped and nothing is faked: a run that adapts the
    denoiser imports PEFT exactly as it would have, a few milliseconds later, and a
    name the stub does not carry loads the real module through ``__getattr__``. The
    stub is in place only while the run is, and only if upstream has not been imported
    already -- a process that has it in ``sys.modules`` has paid for it and keeps it.
    """
    import sys

    if LORA in sys.modules:
        yield  # already imported: there is nothing left to defer
        return
    stub = types.ModuleType(LORA)

    def real() -> types.ModuleType:
        """Upstream's own module, in place of this stub, from here on."""
        if sys.modules.get(LORA) is stub:
            del sys.modules[LORA]
        return importlib.import_module(LORA)

    def deferred(name: str) -> Callable[..., Any]:
        def call(*args: Any, **options: Any) -> Any:
            return getattr(real(), name)(*args, **options)

        call.__name__ = call.__qualname__ = name
        call.__doc__ = f"{LORA}.{name}, imported when it is called."
        return call

    def attribute(name: str) -> Any:
        """PEP 562: a name the stub does not carry comes from the real module."""
        # import-system and library probes of every module in sys.modules
        # (``__file__``, ``__path__``...) must not load PEFT
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(real(), name)

    stub.__doc__ = deferred_lora.__doc__
    for name in LORA_NAMES:
        setattr(stub, name, deferred(name))
    stub.__getattr__ = attribute  # pyright: ignore[reportAttributeAccessIssue]
    sys.modules[LORA] = stub

    wandb_stub = None
    if "wandb" not in sys.modules:
        wandb_stub = types.ModuleType("wandb")

        def _real_wandb(name: str) -> Any:
            if sys.modules.get("wandb") is wandb_stub:
                del sys.modules["wandb"]
            return getattr(importlib.import_module("wandb"), name)

        wandb_stub.__getattr__ = _real_wandb  # pyright: ignore[reportAttributeAccessIssue]
        sys.modules["wandb"] = wandb_stub
    try:
        yield
    finally:
        if sys.modules.get(LORA) is stub:
            del sys.modules[LORA]
        if wandb_stub is not None and sys.modules.get("wandb") is wandb_stub:
            del sys.modules["wandb"]


@contextlib.contextmanager
def _fast_ckpt_load() -> Iterator[None]:
    """Use ``mmap=True`` for file-based ``torch.load`` calls during generation startup."""
    orig_load = torch.load

    def fast_load(f: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        if "mmap" not in kwargs and isinstance(f, (str, os.PathLike)):
            try:
                return orig_load(f, *args, mmap=True, **kwargs)
            except Exception:  # noqa: BLE001
                pass
        return orig_load(f, *args, **kwargs)

    torch.load = fast_load
    try:
        yield
    finally:
        torch.load = orig_load


@contextlib.contextmanager
def generation_context(
    *,
    weights: Path,
    engine: bool = True,
    graph: bool = True,
    compile: bool = True,  # noqa: A002
    network: bool = True,
    draw: bool = False,
) -> Iterator[list[TrunkRunner | NetworkRunner]]:
    """What :mod:`foldjet.design.generation` enters around an upstream RFD4 run.

    The engine part is :func:`engine_trunk`; what is RFD4's own, and so is here, is
    the two environment variables upstream's Hydra configuration interpolates even
    when the weights are given on the command line. ``engine=False`` runs plain
    upstream and yields no runners. ``draw=True`` keeps the initial draw the
    checkpoint replaces (:func:`undrawn_weights`).
    """
    # upstream's configuration interpolates it even when the weights are given
    os.environ.setdefault("DATA_PATH", str(weights.resolve()))
    os.environ.setdefault("WANDB_MODE", "disabled")
    # upstream imports atomworks and biotite by name: the native structure core answers to those names,
    # and it must be in place before the first upstream import
    from foldjet.structure import compat  # noqa: PLC0415

    compat.install("rfd4")
    if engine:
        announce_backends()
    trunk = (
        engine_trunk(graph=graph, compile=compile, network=network)
        if engine
        else contextlib.nullcontext([])
    )
    with (
        _fast_ckpt_load(),
        contextlib.nullcontext() if draw else undrawn_weights(),
        unpinned_batches() if engine and graph else contextlib.nullcontext(),
        trunk as runners,
        overlapped(),
        fused(),
    ):
        yield runners


@contextlib.contextmanager
def fused() -> Iterator[None]:
    """The sampler's step arithmetic as one graph replay and the per-step features without
    host reads (:mod:`rfd4_sampler`). Off with ``FOLDJET_OFF=sampler`` / ``hostfree``."""
    global HOST_FREE_FEATURES  # noqa: PLW0603
    from foldjet.design.generation.driver import switched_off

    with contextlib.ExitStack() as stack:
        if not switched_off("streams"):
            from foldjet.design.rfd4 import sampler as _streams  # noqa: PLC0415

            stack.enter_context(_streams.sample_streams())
        if not switched_off("sampler") or not switched_off("hostfree"):
            from foldjet.design.rfd4 import sampler as rfd4_sampler  # noqa: PLC0415

            if not switched_off("sampler"):
                stack.enter_context(rfd4_sampler.fused_sampler())
            if not switched_off("aegraph"):
                stack.enter_context(rfd4_sampler.graphed_autoencoder())
            if not switched_off("outdirs"):
                stack.enter_context(rfd4_sampler.cached_output_dirs())
            if not switched_off("hostfree"):
                stack.enter_context(rfd4_sampler.host_free_features())
                HOST_FREE_FEATURES = True
        try:
            yield
        finally:
            HOST_FREE_FEATURES = False


def overlapped() -> contextlib.AbstractContextManager:
    """The host work after a design beside the next one's sampling (:mod:`rfd4_overlap`).

    Off with ``FOLDJET_OFF=overlap``.
    """
    from foldjet.design.generation.driver import switched_off

    if switched_off("overlap"):
        return contextlib.nullcontext()
    from foldjet.design.rfd4.overlap import overlapped_host_work  # noqa: PLC0415

    return overlapped_host_work()
