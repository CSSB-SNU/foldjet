"""BoltzGen (HannesStark/boltzgen, MIT) with its Pairformer stacks on the engine.

BoltzGen designs a binder by running Boltz-2's trunk over the design spec
(``recycling_steps`` times) and then sampling coordinates with a fully fused,
CUDA-graphed diffusion module. Measured on an H100 at the quick-start target
(``example/vanilla_protein/1g13prot.yaml``, 249 tokens, 16 designs), the trunk is
where the time is, and inside it the two **pair-only** stacks:

* ``token_distance_module.pairformer`` -- a ``PairformerNoSeqModule``, which upstream
  does **not** CUDA-graph;
* ``pairformer_module`` -- a ``PairformerModule``, 64 blocks with the single track,
  which upstream does graph (``pairformer_graphs=2``).

Both are Boltz-2's blocks, which the engine already has as
``foldjet_engine.modules.pairformer`` (``Pairformer`` / ``PairformerBlock``,
``model="boltz2"``). The connector puts them there:

* :func:`engine_pairformer`: the stack's layers on ``Pairformer`` with
  ``PairformerConfig(model="boltz2", ...)`` read off upstream's own module, the
  single track only where upstream has one (``d_single = 0`` is the no-seq stack);
* :func:`connect`: a contextmanager that replaces only ``forward`` on the upstream
  stacks and restores them at exit, and (on a kernel backend) replays each stack from
  a CUDA graph of its own once a shape repeats -- the engine's blocks are fast enough
  per launch that a 64-block trunk call is launch-bound where upstream's is not, and
  most of the saving is in the replay (:class:`_Graphed`).

Nothing is copied: every engine leaf is upstream's own ``Parameter``, except the
triangle multiplication's two fused ``Linear(c, 2c)`` projections, which the engine
keeps as the separate left / right halves Boltz concatenates -- those are **views**
into upstream's weight (``weight[:c]`` / ``weight[c:]``, both contiguous rows), so
the release's storage is still what runs. :data:`ABSORBED` lists the one upstream
leaf the engine's block has no home for (the single attention's pair-norm bias,
which is a per-head constant on every logit and cancels in the softmax); every other
leaf of either side must map or :func:`engine_pairformer` raises.

One thing to know before reading a short A/B. Upstream's cuEq / Triton kernels are
compiled at their first call for a given width, and with ``pairformer_module`` on the
engine that first call is no longer there: the JIT does not disappear, it **moves** to
whichever upstream module asks for those kernels next, which is ``msa_module`` (its
first call went 33 -> 1,225 ms at 16 designs, 204 -> 1,592 ms at 48). It is not a cost
this connector adds and it does not grow -- but it is charged to a different module,
and at a small design count there is nothing to amortise it over, so a connected run
looks worse than its steady state. Compare steady per-call times, or enough designs.

The tying, the backend choice, the bucket and the ``connect`` contextmanager itself
are :mod:`foldjet.models.design.shared.connector`, the contract every design connector shares; what
is here is BoltzGen's own: the leaf maps, the pair mask reading and the graph cache.
"""

from __future__ import annotations

import contextlib
import os
import pickle
from typing import TYPE_CHECKING, Any

import torch

from foldjet.config import get_config
from foldjet.models.design.generation import sampler_base
from foldjet.models.design.shared import connector
from foldjet.models.execution import capture_graph
from foldjet.runtime.utils import seed as seeding
from foldjet.runtime.utils.seed import RNGState, seed_context

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

#: One triangle multiplication's leaves that map one-to-one (Boltz's
#: ``TriangleMultiplicationOutgoing`` / ``Incoming`` -> the engine's
#: ``TriangleMultiplication``). The two fused ``Linear(c, 2c)`` projections are not
#: here: :data:`_TRIMUL_FUSED` splits them.
_TRIMUL = {
    "norm_in.weight": "ln_pair.weight",
    "norm_in.bias": "ln_pair.bias",
    "norm_out.weight": "ln_out.weight",
    "norm_out.bias": "ln_out.bias",
    "p_out.weight": "to_out.weight",
    "g_out.weight": "to_gate.weight",
}

#: Boltz fuses each gated projection of the triangle multiplication as one
#: ``Linear(c, 2c)`` whose output is read as the blocks ``[left | right]``; the engine
#: keeps the two halves as separate ``Linear(c, c)``. ``theirs -> (left, right)``.
_TRIMUL_FUSED = {
    "p_in.weight": ("to_left.weight", "to_right.weight"),
    "g_in.weight": ("to_left_gate.weight", "to_right_gate.weight"),
}

#: One triangle attention's leaves (Boltz's ``TriangleAttention{Starting,Ending}Node``,
#: whose attention sits under ``mha`` -- an OpenFold ``Attention``).
_TRIATTN = {
    "layer_norm.weight": "ln_pair.weight",
    "layer_norm.bias": "ln_pair.bias",
    "linear.weight": "to_bias.weight",
    "mha.linear_q.weight": "to_query.weight",
    "mha.linear_k.weight": "to_key.weight",
    "mha.linear_v.weight": "to_value.weight",
    "mha.linear_g.weight": "to_gate.weight",
    "mha.linear_o.weight": "to_out.weight",
}

#: One transition's leaves (Boltz's ``Transition``: LayerNorm + SwiGLU, no biases).
_TRANSITION = {
    "norm.weight": "ln_in.weight",
    "norm.bias": "ln_in.bias",
    "fc1.weight": "expand_a.weight",
    "fc2.weight": "expand_b.weight",
    "fc3.weight": "squeeze.weight",
}

#: The single track of a ``PairformerLayer``: the block-scope ``pre_norm_s`` (Boltz
#: norms the single outside the attention and hands it in as both the query and the
#: key input, which is what the engine's ``ln_single`` does), the attention's
#: projections, and the pair bias under ``proj_z`` (``Sequential(LayerNorm, Linear)``).
_SINGLE = {
    "pre_norm_s.weight": "single_attention.ln_single.weight",
    "pre_norm_s.bias": "single_attention.ln_single.bias",
    "attention.proj_q.weight": "single_attention.to_query.weight",
    "attention.proj_q.bias": "single_attention.to_query.bias",
    "attention.proj_k.weight": "single_attention.to_key.weight",
    "attention.proj_v.weight": "single_attention.to_value.weight",
    "attention.proj_g.weight": "single_attention.to_gate.weight",
    "attention.proj_o.weight": "single_attention.to_out.weight",
    "attention.proj_z.0.weight": "single_attention.ln_pair.weight",
    "attention.proj_z.1.weight": "single_attention.to_bias.weight",
}

#: The upstream leaves of a block WITH the single track that the engine's block
#: deliberately has no parameter for. ``attention.proj_z.0.bias`` is the offset of the
#: LayerNorm in front of the single attention's pair-bias projection:
#: ``to_bias(LN(z))`` adds ``W_bias @ bias`` to EVERY logit of a head, the same
#: constant for every key, so it cancels in the softmax. The engine's
#: ``AttentionPairBias`` builds its pair norm without a bias for exactly that reason
#: (``LayerNorm(d_pair, bias=False)``). A pair-only block has no single attention and
#: so absorbs nothing.
ABSORBED = ("attention.proj_z.0.bias",)


#: A ``PairformerNoSeqLayer``'s leaves -> the engine ``PairformerBlock``'s.
PAIR_BLOCK: dict[str, str] = {
    **connector.under("tri_mul_out", _TRIMUL, "tri_multi_outgoing"),
    **connector.under("tri_mul_in", _TRIMUL, "tri_multi_incoming"),
    **connector.under("tri_att_start", _TRIATTN, "tri_atten_starting"),
    **connector.under("tri_att_end", _TRIATTN, "tri_atten_ending"),
    **connector.under("transition_z", _TRANSITION, "transition_pair"),
}

#: ``theirs -> (ours left, ours right)`` for the whole block.
PAIR_BLOCK_FUSED: dict[str, tuple[str, str]] = {
    f"{theirs}.{leaf}": (f"{ours}.{left}", f"{ours}.{right}")
    for theirs, ours in (
        ("tri_mul_out", "tri_multi_outgoing"),
        ("tri_mul_in", "tri_multi_incoming"),
    )
    for leaf, (left, right) in _TRIMUL_FUSED.items()
}

#: A ``PairformerLayer``'s leaves: the pair block's, the single track and its
#: transition.
FULL_BLOCK: dict[str, str] = {
    **PAIR_BLOCK,
    **_SINGLE,
    **connector.under("transition_s", _TRANSITION, "single_transition"),
}

#: CUDA capability -> the engine backend of these blocks: the diffusion models' one table
#: (:data:`foldjet.models.design.shared.connector.GENERATIVE_BACKENDS`), the cards the blocks were measured on.
_BACKENDS = connector.GENERATIVE_BACKENDS

#: Tokens are padded up to a multiple of this before a kernel backend's blocks (the
#: H100 triangle attention runs whole tiles of 16 rows; the design bucket is 64).
BUCKET = connector.BUCKET


def backend_for_this_gpu() -> str:
    """The engine backend measured for the visible card (H100, RTX 5090)."""
    return connector.backend_for_gpu(
        _BACKENDS, blocks="pairformer blocks", kind="pairformer"
    )


def _shape(layer: torch.nn.Module) -> dict[str, int]:
    """The widths of one upstream layer, read off its own parameters."""
    start = layer.tri_att_start
    bias = start.linear.weight  # [n_head_tri, d_pair]
    value = start.mha.linear_v.weight  # [n_head_tri * d_head, d_pair]
    multi = layer.tri_mul_out.p_in.weight  # [2 * d_hidden, d_pair]
    return {
        "d_pair": int(bias.shape[1]),
        "n_head_tri_attention": int(bias.shape[0]),
        "d_hidden_tri_attention": int(value.shape[0]) // int(bias.shape[0]),
        "d_hidden_tri_multi": int(multi.shape[0]) // 2,
        "pair_transition_n": int(layer.transition_z.fc1.weight.shape[0])
        // int(bias.shape[1]),
    }


def engine_pairformer(
    module: torch.nn.Module, *, backend: str = "auto"
) -> torch.nn.Module:
    """The engine stack for one of upstream's Pairformer stacks, sharing its weights.

    ``module``: BoltzGen's ``PairformerModule`` (with the single track) or
    ``PairformerNoSeqModule`` (pair only). Every parameter of the returned stack IS
    upstream's parameter object, or a contiguous view of one for the fused triangle
    projections, so the release's weights are what runs. A leaf either module has and
    the other does not raises (:data:`ABSORBED` is the one documented exception).
    ``backend``: ``"auto"`` is :func:`backend_for_this_gpu`, else an engine backend.
    """
    from foldjet_engine.modules.pairformer import Pairformer, PairformerConfig

    layers = list(module.layers)
    if not layers:
        msg = "upstream's stack has no layers"
        raise ValueError(msg)
    first = layers[0]
    single = hasattr(first, "attention")
    post = getattr(first, "s_post_norm", None)
    if post is not None and not isinstance(post, torch.nn.Identity):
        msg = "the engine block has no post-layer-norm on the single track"
        raise ValueError(msg)
    widths = _shape(first)
    config = PairformerConfig(
        model="boltz2",
        n_block=len(layers),
        # eval applies no dropout; a training stack applies upstream's own rate
        p_drop=float(getattr(first, "dropout", 0.0)) if module.training else 0.0,
        **widths,
    )
    if single:
        config.d_single = int(first.pre_norm_s.weight.shape[0])
        config.n_head_single = int(first.num_heads)
        config.single_transition_n = (
            int(first.transition_s.fc1.weight.shape[0]) // config.d_single
        )
    what = "pairformer" if single else "pair-only pairformer"
    stack = connector.on_meta(
        lambda: Pairformer(
            config, backend=backend_for_this_gpu() if backend == "auto" else backend
        )
    )
    connector.tie(
        stack.pairformer_blocks,
        layers,
        connector.Leaves(
            FULL_BLOCK if single else PAIR_BLOCK,
            packed=PAIR_BLOCK_FUSED,
            absorbed=ABSORBED if single else (),
        ),
        upstream_is=f"BoltzGen's {what} block",
        engine_is=what,
    )
    # upstream's mode, not nn.Module's default: a training stack applies the engine's
    # dropout and is never replayed from a graph (:func:`_capturable`)
    stack.train(module.training)
    return connector.real(stack, what)


def _fp32_tracks(stack: torch.nn.Module, dtype: torch.dtype | None) -> bool:
    """Whether this call's pair goes to the engine as an fp32 residual stream (the H100 kernel backend's default)."""
    if (
        dtype is None
        or get_config().design.boltzgen.single_precision == "bf16"
        or stack.training
        or torch.is_grad_enabled()
    ):  # inference only: the engine's fp32 pair stream has no backward
        return False
    if getattr(stack, "backend", None) != "cuda" or not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability() == (9, 0)


def _prepare(
    stack: torch.nn.Module,
    pair: torch.Tensor,
    residue: torch.Tensor,
    single: torch.Tensor | None = None,
) -> connector.Padded:
    """The call as the stack's backend wants it, and the rows it was padded by.

    A kernel backend's kernels compute in bfloat16; on them the whole block is bf16
    and the outputs are cast back to the dtypes upstream handed in. The pair track is
    bf16 upstream too (its trunk is a bf16 autocast region that keeps only the
    residual in fp32), but the SINGLE track is not: upstream runs it under
    ``autocast(enabled=False)`` in fp32, and the engine's H100 block has no mixed
    schedule -- its triangle multiplications are bf16 by policy and its
    ``AttentionPairBias`` takes bf16 activations or fp32 ones with fp32 parameters,
    not one of each. So a kernel backend moves the single track to bf16 as well; see
    ``docs/guides/DESIGN.md`` for what that costs.

    Such a backend also takes whole tiles of rows, so the pair and the mask are padded
    up to :data:`BUCKET` and the padding masked out of every update's keys, as the
    folding path masks its buckets. The ``pytorch`` backend takes the call as it comes,
    with upstream's own fp32 single.
    """
    dtype = connector.activation_dtype(stack.backend)
    # H100 kernel backend: the pair is an fp32 residual stream (the engine's bf16 update-only kernels + fp32 adds, upstream's layout; a bf16
    # pair costs 5-6x upstream's error on the real trunk) and the single stays fp32; ``design.boltzgen.single_precision=bf16`` opts both out.
    single_dtype = (
        torch.float32
        if get_config().design.boltzgen.single_precision == "fp32"
        else dtype
    )
    if _fp32_tracks(stack, dtype):
        dtype = torch.float32
    if single is not None:
        single = single.to(torch.float32 if single_dtype is None else single_dtype)
    return connector.cast_and_pad(
        pair,
        residue,
        single,
        dtype=dtype,
        single_dtype=single_dtype,
        multiple=1 if stack.backend == "pytorch" else BUCKET,
    )


#: How many captured shapes a connected stack keeps (upstream keeps 2 of its own).
MAX_GRAPHS = 2

#: How often a shape must come round before it is worth the capture.
#:
#: A capture is not free and a short run never earns it back: measured on an H100 at
#: 64 blocks, one call is 134 ms eager and 63 ms replayed, so a replay saves 0.53 of a
#: call, while the capture costs :data:`_WARMUPS_AFTER` + 1 eager passes plus the
#: graph's own instantiation -- about 3.7 calls once the first capture of a process
#: has been paid. A shape therefore has to come round about four more times before the
#: capture is worth making, and betting that a shape will recur as often as it already
#: has is what this threshold is. At 2 a design run captured shapes it then used twice
#: (the odd padded length a target's designs fall into), which is most of why a
#: 16-design run went backwards.
CAPTURE_AFTER = 4

#: Warm-up calls on the capture stream before the FIRST capture of a stack.
_WARMUPS = 3

#: ...and before every capture after it. The warm-ups exist so that whatever a kernel
#: allocates on first use -- a cuBLAS workspace, an autotuned configuration, the
#: engine's own lazily built extension -- is in place before the capture, and once a
#: capture of this stack has succeeded in this process that work has been done; one
#: pass is enough to put the next shape's kernels on the capture stream. Three passes
#: cost about 0.40 s of the 0.76 s a capture took, which is paid once a shape.
_WARMUPS_AFTER = 1


def _capturable(stack: torch.nn.Module, args: Sequence[torch.Tensor]) -> bool:
    """Whether this call may be replayed from a graph (upstream's own conditions)."""
    return (
        not stack.training
        and not torch.is_grad_enabled()
        and args[0].is_cuda
        and not torch.cuda.is_current_stream_capturing()
        and not torch.compiler.is_compiling()
    )


class _Graphed:
    """``stack`` replayed from a CUDA graph, one per input shape (LRU, bounded).

    The engine's blocks are much faster per launch than upstream's, and the trunk is
    64 of them, so a connected call is launch-bound where upstream's is not: on an
    H100 at 64 blocks and L 320 the same call is 134 ms run eagerly and 63 ms
    replayed, against upstream's own 182 ms (whose graphs buy it 2 %). The capture
    needs static inputs, so a call copies into them and clones the outputs out; a
    capture that fails (out of memory, a shape the kernels decline) turns the graphs
    off for good and the stack runs eagerly.
    """

    def __init__(self, stack: torch.nn.Module) -> None:
        self.stack = stack
        self.graphs: dict[tuple, tuple] = {}
        self.order: list[tuple] = []
        self.hits: dict[tuple, int] = {}
        #: Captures made, evictions included: the first one pays the warm-up in full.
        self.captured: int = 0
        #: Why the graphs are off, once a capture has failed (falsy while they are on).
        self.off: str = ""
        self.stream: torch.cuda.Stream | None = None

    def __repr__(self) -> str:
        state = f"off ({self.off})" if self.off else f"{len(self.graphs)} captured"
        return (
            f"<{type(self).__name__} {state}, {self.captured} captures, "
            f"{len(self.hits)} shapes seen>"
        )

    @staticmethod
    def _key(args: Sequence[torch.Tensor]) -> tuple:
        return tuple((tuple(a.shape), a.dtype) for a in args)

    def __call__(self, *args: torch.Tensor):
        if self.off or not _capturable(self.stack, args):
            return self.stack(*args)
        key = self._key(args)
        entry = self.graphs.get(key)
        if entry is None:
            self.hits[key] = self.hits.get(key, 0) + 1
            if self.hits[key] < CAPTURE_AFTER:
                return self.stack(*args)
            entry = self._capture(args, key)
            if entry is None:
                return self.stack(*args)
        graph, statics, out = entry
        for static, live in zip(statics, args, strict=True):
            static.copy_(live)
        graph.replay()
        return tuple(o.clone() for o in out) if isinstance(out, tuple) else out.clone()

    def _capture(self, args: Sequence[torch.Tensor], key: tuple) -> tuple | None:
        statics = tuple(a.clone() for a in args)
        if self.stream is None or self.stream.device != statics[0].device:
            self.stream = torch.cuda.Stream(device=statics[0].device)
        warmups = _WARMUPS_AFTER if self.captured else _WARMUPS
        try:
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                for _ in range(warmups):
                    self.stack(*statics)
            torch.cuda.current_stream().wait_stream(self.stream)
            torch.cuda.synchronize()
            # thread_local, not torch's default `global`: a global capture mode makes
            # EVERY thread of the process fail any CUDA call that is not capture-safe
            # for as long as the capture runs, and upstream's prediction dataloader
            # has a pin-memory thread doing exactly that (`pin_memory: true` in
            # BoltzGen's own design config). The capture is ours, on our own stream,
            # in this thread; the loader's copies have nothing to do with it, and
            # under `global` a capture that happened to overlap a prefetch killed the
            # run with `operation not permitted when stream is capturing`.
            with capture_graph(stream=self.stream) as graph:
                out = self.stack(*statics)
        except (RuntimeError, torch.cuda.OutOfMemoryError) as exc:
            # eager from here: a replay is an optimisation, never the arithmetic
            self.off = f"{type(exc).__name__}: {exc}"
            return None
        self.captured += 1
        while len(self.order) >= MAX_GRAPHS:
            self.graphs.pop(self.order.pop(0), None)
        entry = (graph, statics, out)
        self.graphs[key] = entry
        self.order.append(key)
        return entry


def precapture_trunk(model: torch.nn.Module, lengths: Sequence[int]) -> list[tuple]:
    """Capture the connected trunk's graph of each token count in ``lengths`` before the step that will need it.

    A graph is keyed by the shapes of the stack's padded call (:func:`_prepare`), and a replay reads its static inputs, which
    every call refills: what was in them at the capture is never read again. So a stand-in of the same shapes -- ``n`` valid
    tokens padded to the bucket exactly as a real call of ``n`` tokens is -- captures the graph the step's first call would
    capture itself (the same warm-ups, :meth:`_Graphed._capture`), only earlier, while the card has nothing else to do. The
    stand-in draws from a private generator (never the process's streams). Returns the keys captured.
    """
    from foldjet.runtime.utils import seed as seeding

    module = getattr(model, "pairformer_module", None)
    if module is None:
        return []
    forward = getattr(getattr(module, "_orig_mod", module), "forward", None)
    runner, stack = (
        getattr(forward, "engine_runner", None),
        getattr(forward, "engine_stack", None),
    )
    if (
        not isinstance(runner, _Graphed)
        or runner.off
        or stack is None
        or stack.training
    ):
        return []
    first = next(iter(module.layers))
    d_pair, d_single = _shape(first)["d_pair"], int(first.pre_norm_s.weight.shape[0])
    device = next(stack.parameters()).device
    generator = seeding.make_generator(0)
    done = []
    with torch.no_grad():
        for n in lengths:
            z = torch.randn((1, n, n, d_pair), generator=generator).to(device)
            s = torch.randn((1, n, d_single), generator=generator).to(device)
            ready = _prepare(
                stack, z, torch.ones((1, n), dtype=torch.bool, device=device), s
            )
            args = (ready.pair, ready.mask, ready.single)
            key = runner._key(args)
            if key in runner.graphs or len(runner.graphs) >= MAX_GRAPHS:
                continue
            if runner._capture(args, key) is not None:
                runner.hits[key] = CAPTURE_AFTER
                done.append(key)
    return done


def _runner(stack: torch.nn.Module, *, graphs: bool):
    """The stack, or on a kernel backend with ``graphs`` a :class:`_Graphed` of it."""
    if graphs and stack.backend != "pytorch":
        return _Graphed(stack)
    return stack


def _checkpointed(stack, upstream, run, *args):
    """``run(*args)``, or -- for a training stack whose upstream module has
    ``activation_checkpointing`` set (``boltzgen.yaml``: the 64-block trunk, the MSA module,
    the diffusion transformer) -- every block recomputed in the backward, as upstream does it.

    The engine's training blocks keep their activations for the backward; at 64 blocks and a
    512-token pair that is tens of GiB, which is what upstream's flag is there to avoid.
    """
    if not (
        getattr(upstream, "activation_checkpointing", False)
        and stack.training
        and torch.is_grad_enabled()
    ):
        return run(*args)
    from torch.utils.checkpoint import checkpoint

    pair, mask, *single = args
    for block in stack.pairformer_blocks:
        if single:
            pair, single[0] = checkpoint(
                block, pair, mask, single[0], use_reentrant=False
            )
        else:
            pair = checkpoint(block, pair, mask, use_reentrant=False)
    return (pair, single[0]) if single else pair


def _engine_pair_forward(
    stack: torch.nn.Module, upstream: torch.nn.Module, *, graphs: bool = True
):
    """Upstream's ``PairformerNoSeqModule.forward(z, pair_mask, ...)`` on the stack."""
    run = _runner(stack, graphs=graphs)

    def forward(z, pair_mask, *args, **kwargs):
        del args, kwargs  # the chunk size and the kernel flag are the torch path's
        length, dtype = z.shape[1], z.dtype
        ready = _prepare(stack, z, connector.residue_mask(pair_mask, defer=True))
        return _checkpointed(stack, upstream, run, ready.pair, ready.mask)[
            :, :length, :length
        ].to(dtype)

    forward.engine_stack, forward.engine_runner = stack, run
    return forward


def _engine_forward(
    stack: torch.nn.Module, upstream: torch.nn.Module, *, graphs: bool = True
):
    """Upstream's ``PairformerModule.forward(s, z, mask, pair_mask, ...)``.

    Upstream runs its single track under ``autocast(enabled=False)`` on an fp32
    single and keeps the pair's residual in fp32 while its kernels compute in bf16.
    The engine's blocks do the same: the single is handed over in its own dtype, the
    pair in the backend's (:func:`_prepare`).
    """
    run = _runner(stack, graphs=graphs)

    def forward(s, z, mask, pair_mask, *args, **kwargs):
        del args, kwargs
        residue = connector.residue_mask(pair_mask, defer=True)
        if not connector._capturing():
            connector._note((residue != (mask > 0)).any())
        length, dtype = z.shape[1], z.dtype
        if torch.is_grad_enabled() and stack.training:
            # the single attention's pair-norm offset: absorbed by the softmax, its gradient is exactly zero (see ABSORBED); routed so the leaf has one
            s = (
                s
                + sum(layer.attention.proj_z[0].bias.sum() for layer in upstream.layers)
                * 0.0
            )
        ready = _prepare(stack, z, residue, s)
        # the engine blocks cast their own operands (the pair is bf16, the single fp32 as upstream's): no autocast region around them
        with torch.autocast("cuda", enabled=False):
            pair, single = _checkpointed(
                stack, upstream, run, ready.pair, ready.mask, ready.single
            )
        return single[:, :length].float(), pair[:, :length, :length].to(dtype)

    # the stack and its graph cache, for a caller that wants to look at them
    forward.engine_stack, forward.engine_runner = stack, run
    return forward


#: The stacks :func:`connect` moves, each on :func:`engine_pairformer`.
_PARTS = (
    connector.Part(
        "token_distance",
        ("token_distance_module", "pairformer"),
        engine_pairformer,
        _engine_pair_forward,
    ),
    connector.Part("trunk", ("pairformer_module",), engine_pairformer, _engine_forward),
    # the confidence head's own 4-block Pairformer (the folding steps and the design-folding step run it once a batch, over the
    # ``multiplicity`` copies of one pair); a model without a confidence module has no such stack and the part is empty
    connector.Part(
        "confidence",
        ("confidence_module", "pairformer_stack"),
        engine_pairformer,
        _engine_forward,
    ),
)

#: BoltzGen's ``OuterProductMean`` leaves -> the engine's (Boltz-2's block: LayerNorm, two projections of the MSA, the product's
#: out-projection with its bias, the product divided by the pair counts before the projection).
_OPM = connector.Leaves(
    {
        "norm.weight": "ln_msa.weight",
        "norm.bias": "ln_msa.bias",
        "proj_a.weight": "to_left.weight",
        "proj_b.weight": "to_right.weight",
        "proj_o.weight": "to_out.weight",
        "proj_o.bias": "to_out.bias",
    }
)

#: ``PairWeightedAveraging`` -> ``MSAPairWeightedAveraging``. ``norm_z.bias`` is the offset of the LayerNorm in front of the pair-bias
#: projection: it adds one constant to every key's logit of a head, which the softmax cancels.
_PWA = connector.Leaves(
    {
        "norm_m.weight": "ln_msa.weight",
        "norm_m.bias": "ln_msa.bias",
        "norm_z.weight": "ln_pair.weight",
        "proj_m.weight": "to_value.weight",
        "proj_g.weight": "to_gate.weight",
        "proj_z.weight": "to_bias.weight",
        "proj_o.weight": "to_out.weight",
    },
    absorbed=("norm_z.bias",),
)

#: The MSA module's part: pair-weighted averaging and outer product mean of every ``MSALayer``, on the engine's ``cuda`` kernels.
MSA = "msa"

#: The ``stats`` of every :func:`connect_msa` entered by :func:`connect` (``engine`` / ``upstream`` layer calls), for a caller that wants to see who ran.
MSA_STATS: list[dict[str, int]] = []

#: Token counts the connected MSA layers serve in inference (the PWA kernel's pair row of logits).
MSA_TOKENS = 2048


@contextlib.contextmanager
def connect_msa(
    model: torch.nn.Module, *, backend: str = "auto"
) -> Iterator[dict[str, int]]:
    """The MSA module's pair-weighted averaging and outer product mean on the engine, for the duration.

    ``MSALayer`` is: pair-weighted averaging (``m += pwa(m, z)``), the MSA transition, the outer product mean (``z += opm(m)``), a
    pair block (Miniformer or Pairformer layer). The first and third are Boltz-2's blocks, which the engine has as ``cuda`` kernels;
    the transition and the pair block stay upstream's (the Pairformer layer of a model that has one is the ``trunk`` part's, the
    layer's own ``forward`` is what runs). The engine blocks take bf16 activations; the MSA and the pair stay fp32 between them
    (cast on the way in, back on the way out). Only the layer's ``forward`` is replaced. The kernels take any token count (a length
    that is not a multiple of 128, or an odd depth, is padded to whole tiles by the engine, the padded keys masked) up to
    :data:`MSA_TOKENS`; a call they refuse (a width they do not have, a longer pair) runs upstream's own, and ``stats`` counts both.
    """
    from foldjet_engine.modules.msa import (
        MSAPairWeightedAveraging,
        OuterProductMean,
    )
    from foldjet_engine.modules.primitives import BackendUnsupported

    module = model.msa_module
    layers = list(module.layers)
    backend = backend_for_this_gpu() if backend == "auto" else backend
    first = layers[0]
    d_msa = int(first.outer_product_mean.norm.weight.shape[0])
    d_pair = int(first.outer_product_mean.proj_o.weight.shape[0])
    d_hidden = int(first.outer_product_mean.c_hidden)
    pwa_up = first.pair_weighted_averaging
    heads, head_dim = int(pwa_up.num_heads), int(pwa_up.c_h)

    opms = connector.on_meta(
        lambda: torch.nn.ModuleList(
            OuterProductMean(
                d_msa, d_pair, d_hidden, master_weights=True, backend=backend
            )
            for _ in layers
        )
    )
    pwas = connector.on_meta(
        lambda: torch.nn.ModuleList(
            MSAPairWeightedAveraging(
                d_msa,
                d_pair,
                heads,
                head_dim,
                p_drop=float(first.msa_dropout),
                master_weights=True,
                backend=backend,
            )
            for _ in layers
        )
    )
    connector.tie(
        opms,
        [layer.outer_product_mean for layer in layers],
        _OPM,
        upstream_is="BoltzGen's outer product mean",
        engine_is="outer product mean",
        unit="layer",
    )
    connector.tie(
        pwas,
        [layer.pair_weighted_averaging for layer in layers],
        _PWA,
        upstream_is="BoltzGen's pair weighted averaging",
        engine_is="pair weighted averaging",
        unit="layer",
    )
    connector.real(opms, "outer product mean")
    connector.real(pwas, "pair weighted averaging")
    stats = {"engine": 0, "upstream": 0, "layers": len(layers)}
    originals = []

    def make(layer, opm, pwa):
        original = layer.forward
        originals.append((layer, original))

        def forward(
            z,
            m,
            token_mask,
            msa_mask,
            chunk_heads_pwa=False,
            chunk_size_transition_z=None,
            chunk_size_transition_msa=None,
            chunk_size_outer_product=None,
            chunk_size_tri_attn=None,
            use_kernels=False,
        ):
            def upstream():
                stats["upstream"] += 1
                return original(
                    z,
                    m,
                    token_mask,
                    msa_mask,
                    chunk_heads_pwa,
                    chunk_size_transition_z,
                    chunk_size_transition_msa,
                    chunk_size_outer_product,
                    chunk_size_tri_attn,
                    use_kernels=use_kernels,
                )

            limit = (
                1024 if torch.is_grad_enabled() else MSA_TOKENS
            )  # the training backward of the pair kernel holds 1024
            if not z.is_cuda or z.shape[1] > limit:
                return upstream()
            for part in (opm, pwa):
                if part.training != layer.training:
                    part.train(layer.training)
            key = (
                torch.diagonal(token_mask, dim1=1, dim2=2) > 0
                if token_mask.dim() == 3
                else token_mask > 0
            )
            try:
                mm = pwa(m.to(torch.bfloat16), z.to(torch.bfloat16), key).float()
                if torch.is_grad_enabled():
                    mm = mm + layer.pair_weighted_averaging.norm_z.bias.sum() * 0.0
                mm = mm + layer.msa_transition(mm, chunk_size_transition_msa)
                zz = z + opm(mm.to(torch.bfloat16), msa_mask > 0).float()
            except BackendUnsupported:  # nothing of the call was written to its inputs: upstream's layer runs it whole
                return upstream()
            stats["engine"] += 1
            zz = layer.pairformer_layer(
                zz, token_mask, chunk_size_tri_attn, use_kernels=use_kernels
            )
            return zz, mm

        return forward

    for layer, opm, pwa in zip(layers, opms, pwas, strict=True):
        layer.forward = make(layer, opm, pwa)
    try:
        yield stats
    finally:
        for layer, original in originals:
            layer.forward = original


#: The diffusion part: the sampler's denoiser step (:mod:`foldjet.models.design.models.boltzgen.step`), connected beside the Pairformer stacks.
DIFFUSION = "diffusion"
# Opt-in, not a default. H100, 10 samples, real 1g13 fold, CUDA-graph step, fp64 reference, rms of the update (mean of 5 noise levels; median of 7 warm replays):
# upstream 4.85 ms / 5.4e-2; engine bf16 5.08 ms (0.95x) / 1.6e-1; engine fp32 (TF32) 11.1 ms (0.44x) / 2.6e-2; engine "mixed" (bf16 token stack, atom encoder on the
# fp32-stream bf16-operand kernels, decoder on TF32) 5.12 ms (0.95x) / 4.5e-2 (max 1.34-1.77 vs 1.20-1.35). Accurate as upstream, not >= 1.05x faster, so upstream's Triton step stays
# the default. ``design.boltzgen.diffusion_mode`` = mixed (default of the part) / bf16 / fp32 / mixed32.

#: The names :func:`connect` takes.
PARTS = (*connector.names(_PARTS), MSA, DIFFUSION)


#: Config ``design.boltzgen.opt_in = ["diffusion"]`` (like ``runtime.off``) connects the diffusion part when ``parts`` is not given.
#: Off by default: the engine's denoiser step keeps the residual stream in bf16 and BoltzGen's structures come out about
#: 7x less accurate than upstream's (the fp32-stream fix has not landed); ``parts=[..., DIFFUSION]`` still asks for it.
def _default_parts() -> tuple[str, ...]:
    asked = set(get_config().design.boltzgen.opt_in)
    return tuple(name for name in PARTS if name not in OPT_IN or name in asked)


#: Parts a bare ``connect`` leaves off: ``diffusion`` (see :data:`DIFFUSION`) and ``confidence`` -- measured against an fp64 reference on real
#: calls, the engine Pairformer's bf16 single track is 15x (single) / 2x (pair) less accurate than upstream's fp32 single track, which feeds the
#: confidence heads (pLDDT / PAE / ipTM) the designs are ranked by.
OPT_IN = (DIFFUSION, "confidence")


@contextlib.contextmanager
def connect(
    model: torch.nn.Module,
    *,
    backend: str = "auto",
    parts: Sequence[str] | None = None,
    graphs: bool = True,
) -> Iterator[dict[str, int]]:
    """Run ``model``'s Pairformer stacks and its diffusion step on the engine for the duration.

    ``model``: BoltzGen's ``Boltz`` LightningModule. ``parts``: which of :data:`PARTS`
    to move (the Pairformer stacks by default; ``diffusion`` too with ``design.boltzgen.opt_in=diffusion``). ``graphs``: replay a kernel backend's stack from
    a CUDA graph once a shape repeats (:class:`_Graphed`; most of the saving is there).
    Yields ``{part: blocks moved}``. The module objects stay upstream's (their
    parameters, their place in the model): only the ``forward`` the trunk calls is the
    engine's, so upstream's embedder, MSA module, recycling and diffusion sampler are
    untouched. ``"diffusion"`` (:data:`DIFFUSION`) is the sampler's denoiser step,
    :mod:`foldjet.models.design.models.boltzgen.step`: the three DiT stacks and the row ops between them (the number moved is its blocks; it is
    only served on the H100 backend, and a model whose decoder predicts residue types keeps upstream's step).
    """
    wanted = set(_default_parts()) if parts is None else set(parts)
    unknown = sorted(wanted - set(PARTS))
    if unknown:
        msg = f"BoltzGen has no part {unknown}; known: {list(PARTS)}"
        raise ValueError(msg)
    with contextlib.ExitStack() as held:
        moved = held.enter_context(
            connector.connected(
                model,
                _PARTS,
                parts=sorted(wanted - {DIFFUSION, MSA}),
                backend=backend,
                upstream="BoltzGen",
                # a release that does not build this stack has the attribute, empty
                holds=lambda module: bool(list(getattr(module, "layers", ()))),
                graphs=graphs,
            )
        )
        chosen = backend_for_this_gpu() if backend == "auto" else backend
        if (
            MSA in wanted
            and chosen == "cuda"
            and list(getattr(getattr(model, "msa_module", None), "layers", ()))
        ):
            MSA_STATS.append(held.enter_context(connect_msa(model, backend=chosen)))
            moved[MSA] = len(list(model.msa_module.layers))
        if DIFFUSION in wanted:
            from foldjet.models.design.models.boltzgen import step as boltzgen_step

            if chosen == "cuda":
                step = held.enter_context(
                    boltzgen_step.connected_step(model, backend=chosen)
                )
                if step is not None:
                    moved[DIFFUSION] = step.blocks
        yield moved


# ------------------------------------------------------------------ training
#
# Upstream's training step (``Boltz.training_step``) runs the same modules as its
# design step, with gradients: the trunk under bf16 autocast, then the diffusion module
# in fp32 (``autocast(enabled=False)``) over ``diffusion_multiplicity`` noised copies of
# the structure. The diffusion module is where a training step spends most of its
# time: 8 (small) or 24 (large) token blocks over the multiplicity, and the atom
# encoder and decoder (3 blocks each) over the atoms. They are Boltz-2's blocks, the
# engine's ``TokenDiTBoltz2`` / ``AtomDiTBoltz2``, which have training kernels
# (``token_dit_train``, ``dit_variants``): fp32 master weights, forward AND backward.

#: One diffusion-transformer layer's leaves (BoltzGen's ``DiffusionTransformerLayer``)
#: and the engine's ``TokenDiTBoltz2`` / ``AtomDiTBoltz2`` block. ``layer.`` is upstream's
#: block; ``proj.`` is the layer's own pair-bias projection, which upstream keeps in
#: ``DiffusionConditioning`` (``token_trans_proj_z[i]`` / ``atom_{enc,dec}_proj_z[i]``,
#: ``Sequential(LayerNorm, Linear(c, heads))``) and the engine block keeps in the block
#: (``attention.ln_pair`` / ``attention.to_bias``).
_DIT_LAYER = {
    "adaln.s_norm.weight": "attention.ada_ln_in.ln_cond.weight",
    "adaln.s_scale.weight": "attention.ada_ln_in.to_scale.weight",
    "adaln.s_scale.bias": "attention.ada_ln_in.to_scale.bias",
    "adaln.s_bias.weight": "attention.ada_ln_in.to_bias.weight",
    "pair_bias_attn.proj_q.weight": "attention.to_query.weight",
    "pair_bias_attn.proj_q.bias": "attention.to_query.bias",
    "pair_bias_attn.proj_k.weight": "attention.to_key.weight",
    "pair_bias_attn.proj_v.weight": "attention.to_value.weight",
    "pair_bias_attn.proj_g.weight": "attention.to_gate.weight",
    "pair_bias_attn.proj_o.weight": "attention.to_out.weight",
    "output_projection_linear.weight": "attention.to_scale.weight",
    "output_projection_linear.bias": "attention.to_scale.bias",
    "transition.adaln.s_norm.weight": "transition.ada_ln_in.ln_cond.weight",
    "transition.adaln.s_scale.weight": "transition.ada_ln_in.to_scale.weight",
    "transition.adaln.s_scale.bias": "transition.ada_ln_in.to_scale.bias",
    "transition.adaln.s_bias.weight": "transition.ada_ln_in.to_bias.weight",
    "transition.a_to_b.weight": "transition.up.weight",
    "transition.b_to_a.weight": "transition.squeeze.weight",
    "transition.output_projection.0.weight": "transition.to_scale.weight",
    "transition.output_projection.0.bias": "transition.to_scale.bias",
}
_DIT_PROJ = {
    "proj.0.weight": "attention.ln_pair.weight",
    "proj.1.weight": "attention.to_bias.weight",
}

#: Boltz's ``SwiGLU`` reads ``Linear(c, 2h)`` as ``[x | gates]`` and returns
#: ``silu(gates) * x``; the engine's up-gated transition is ``silu(W_a h) (W_b h) (W_u h)``,
#: so ``expand_b`` is the first half, ``expand_a`` the second (views of one weight).
_DIT_PACKED = {
    "layer.transition.swish_gate.0.weight": (
        "transition.expand_b.weight",
        "transition.expand_a.weight",
    )
}

#: ``proj.0.bias``: the pair-bias LayerNorm's offset reaches every logit of a head as
#: the same constant (``W_bias @ bias``), which the softmax cancels -- exactly the leaf
#: :data:`ABSORBED` names for the single attention, and its gradient is zero.
DIT_ABSORBED = ("proj.0.bias",)

DIT_BLOCK = connector.Leaves(
    {
        **{f"layer.{theirs}": ours for theirs, ours in _DIT_LAYER.items()},
        **_DIT_PROJ,
    },
    packed=_DIT_PACKED,
    absorbed=DIT_ABSORBED,
    as_parameter=True,
)

#: ``(upstream fused weight, its engine halves)`` of every connected DiT block, for
#: :func:`sync_packed_gradients`. The engine's training block takes its leaves with
#: ``get_parameter`` and hooks their ``AccumulateGrad`` nodes, so the two halves of the
#: swish gate are real ``Parameter`` objects over the SAME storage as upstream's fused
#: weight (an optimiser update of the fused weight is seen by both halves); their
#: gradients are written back onto the fused weight after each backward.
_PACKED: list[tuple[torch.nn.Parameter, tuple[torch.nn.Parameter, ...]]] = []


def sync_packed_gradients(*_args: object) -> None:
    """Add the halves' gradients to upstream's fused weights' ``.grad`` and clear them."""
    for fused, halves in _PACKED:
        if any(h.grad is None for h in halves):
            continue
        grad = torch.cat([h.grad for h in halves], 0)
        fused.grad = grad if fused.grad is None else fused.grad.add_(grad)
        for half in halves:
            half.grad = None


class _Layer(torch.nn.Module):
    """One upstream layer with its pair-bias projection, so :func:`connector.tie` sees both."""

    def __init__(self, layer: torch.nn.Module, proj: torch.nn.Module) -> None:
        super().__init__()
        self.layer, self.proj = layer, proj


def engine_diffusion_transformer(
    module: torch.nn.Module,
    projections: Sequence[torch.nn.Module],
    *,
    kind: str,
    backend: str = "auto",
) -> torch.nn.Module:
    """The engine stack for one of upstream's ``DiffusionTransformer`` modules.

    ``module``: the token transformer (``kind="token"``) or an atom transformer's
    ``diffusion_transformer`` (``kind="atom"``). ``projections``: the layers' pair-bias
    projections in ``DiffusionConditioning``. Every parameter of the returned stack IS
    upstream's (the swish gate's two halves are views of one weight), gradients land on
    upstream's tensors.
    """
    from foldjet_engine.modules.dit_stack import AtomDiTStack, TokenDiTStack

    layers = list(module.layers)
    first = layers[0]
    if first.pair_bias_attn.use_qk_norm or not isinstance(
        first.post_lnorm, torch.nn.Identity
    ):
        msg = "the engine Boltz-2 DiT block has no q/k norm and no post-layer-norm"
        raise ValueError(msg)
    d_single = int(first.pair_bias_attn.proj_q.weight.shape[0])
    d_cond = int(first.adaln.s_norm.weight.shape[0])
    d_pair = int(projections[0][1].weight.shape[1])
    n_head = int(projections[0][1].weight.shape[0])
    backend = backend_for_this_gpu() if backend == "auto" else backend
    build = TokenDiTStack if kind == "token" else AtomDiTStack
    stack = connector.on_meta(
        lambda: build(
            "boltz2",
            len(layers),
            d_single=d_single,
            d_cond=d_cond,
            d_pair=d_pair,
            n_head=n_head,
            backend=backend,
        )
    )
    connector.tie(
        stack.blocks,
        [_Layer(layer, proj) for layer, proj in zip(layers, projections, strict=True)],
        DIT_BLOCK,
        upstream_is="BoltzGen's diffusion transformer layer",
        engine_is=kind,
    )
    stack.train(module.training)
    for block, layer in zip(stack.blocks, layers, strict=True):
        fused = layer.transition.swish_gate[0].weight
        halves = []
        for name in _DIT_PACKED["layer.transition.swish_gate.0.weight"]:
            owner, _, leaf = name.rpartition(".")
            holder = block.get_submodule(owner)
            half = torch.nn.Parameter(holder._parameters[leaf].detach())
            holder._parameters[leaf] = half
            halves.append(half)
        _PACKED.append((fused, tuple(halves)))
    return connector.real(stack, kind)


def _engaged(module: torch.nn.Module) -> bool:
    """Whether this call is a training call (the engine's blocks carry the backward)."""
    return (
        module.training
        and torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
    )


#: Upstream's per-layer pair-bias projections of ``DiffusionConditioning``, by consumer.
_PROJECTIONS = {
    "token": "token_trans_proj_z",
    "atom_encoder": "atom_enc_proj_z",
    "atom_decoder": "atom_dec_proj_z",
}


def _absorbed_zero(projections: Sequence[torch.nn.Module]) -> torch.Tensor:
    """``0 * (the absorbed LayerNorm offsets)``: gives them the zero gradient they have.

    Their true gradient is exactly zero (the softmax cancels them); a leaf with no
    gradient at all would make upstream's ``on_before_optimizer_step`` print it every
    step, so a zero is routed to it, which costs one scalar.
    """
    return sum(p[0].bias.sum() for p in projections) * 0.0


def _token_forward(stack, upstream, projections, *, compute_dtype):
    """Upstream's ``DiffusionTransformer.forward(a, s, bias, mask, ..., multiplicity)``."""
    original = upstream.forward

    def forward(
        a, s, bias=None, mask=None, to_keys=None, multiplicity=1, use_uniform_bias=False
    ):
        if not _engaged(upstream) or to_keys is not None or use_uniform_bias:
            return original(a, s, bias, mask, to_keys, multiplicity, use_uniform_bias)
        a = a + _absorbed_zero(projections)
        rows, length, width = a.shape
        batch = rows // multiplicity
        single = a.view(batch, multiplicity, length, width).transpose(0, 1)
        cond = s.view(batch, multiplicity, length, -1).transpose(0, 1)
        keep = mask.view(batch, multiplicity, length)[:, 0] > 0
        kw = {} if compute_dtype is None else {"compute_dtype": compute_dtype}
        if (
            getattr(upstream, "activation_checkpointing", False)
            and torch.is_grad_enabled()
        ):
            # boltzgen.yaml checkpoints the diffusion transformer: the engine blocks keep their
            # activations otherwise (69 GiB at multiplicity 32 against upstream's 37)
            from torch.utils.checkpoint import checkpoint

            out = single
            for block in stack.blocks:
                out = checkpoint(
                    lambda x, b=block: b(x, cond, bias, keep, **kw),
                    out,
                    use_reentrant=False,
                )
        else:
            out = stack(single, cond, bias, keep, **kw)
        return out.transpose(0, 1).reshape(rows, length, width)

    return forward


def _atom_forward(stack, upstream, projections):
    """Upstream's ``AtomTransformer.forward(q, c, bias, to_keys, mask, multiplicity)``."""
    original = upstream.forward

    def forward(q, c, bias, to_keys, mask, multiplicity=1):
        if not _engaged(upstream):
            return original(q, c, bias, to_keys, mask, multiplicity)
        q = q + _absorbed_zero(projections)
        rows, atoms, width = q.shape
        batch = rows // multiplicity
        single = q.view(batch, multiplicity, atoms, width).transpose(0, 1)
        cond = c.view(batch, multiplicity, atoms, -1).transpose(0, 1)
        keep = mask.view(batch, multiplicity, atoms)[:, 0] > 0
        if (
            getattr(upstream.diffusion_transformer, "activation_checkpointing", False)
            and torch.is_grad_enabled()
        ):
            # upstream checkpoints every atom layer too (boltzgen.yaml): without it the engine's atom activations at
            # multiplicity 128 are the 4 GiB the large configuration's peak is above upstream's
            from torch.utils.checkpoint import checkpoint

            out = single
            for block in stack.blocks:
                out = checkpoint(
                    lambda x, b=block: b(x, cond, bias, keep), out, use_reentrant=False
                )
        else:
            out = stack(single, cond, bias, keep)
        return out.transpose(0, 1).reshape(rows, atoms, width)

    return forward


def _conditioning_forward(upstream: torch.nn.Module, names: Sequence[str]):
    """``DiffusionConditioning.forward`` leaving the pair biases to the engine blocks.

    Upstream projects the pair once per layer (``LayerNorm`` + ``Linear`` to the head
    count) and hands the projected biases to the transformers; the engine blocks do that
    projection themselves, on their own copies of the same parameters, so the
    conditioning returns the *unprojected* pair for the stacks it was told about.
    """
    original = upstream.forward
    inner = upstream._run_proj_list

    def passthrough(x, name, *, use_kernels=True):
        if name in names:
            return x
        return inner(x, name, use_kernels=use_kernels)

    def forward(*args, **kwargs):
        # not tied to grad mode: boltzgen.yaml checkpoints the conditioning, whose first forward runs under no_grad
        if not (upstream.training and not torch.compiler.is_compiling()):
            return original(*args, **kwargs)
        upstream._run_proj_list = passthrough
        try:
            return original(*args, **kwargs)
        finally:
            del upstream._run_proj_list

    return forward


def _training_parts(
    conditioning: torch.nn.Module, compute_dtype: torch.dtype | None
) -> tuple[connector.Part, ...]:
    """The diffusion module's parts: three stacks and the conditioning that feeds them."""

    def build(kind: str, path: tuple[str, ...]):
        def make(module, backend="auto"):
            projections = list(getattr(conditioning, _PROJECTIONS[kind]))
            inner = module if kind == "token" else module.diffusion_transformer
            return engine_diffusion_transformer(
                inner,
                projections,
                kind="token" if kind == "token" else "atom",
                backend=backend,
            )

        return make

    def wrap(kind: str):
        def make(stack, module, **_):
            projections = list(getattr(conditioning, _PROJECTIONS[kind]))
            if kind == "token":
                return _token_forward(
                    stack, module, projections, compute_dtype=compute_dtype
                )
            return _atom_forward(stack, module, projections)

        return make

    return (
        connector.Part(
            "token_dit",
            ("structure_module", "score_model", "token_transformer"),
            build("token", ()),
            wrap("token"),
        ),
        connector.Part(
            "atom_encoder",
            (
                "structure_module",
                "score_model",
                "atom_attention_encoder",
                "atom_encoder",
            ),
            build("atom_encoder", ()),
            wrap("atom_encoder"),
        ),
        connector.Part(
            "atom_decoder",
            (
                "structure_module",
                "score_model",
                "atom_attention_decoder",
                "atom_decoder",
            ),
            build("atom_decoder", ()),
            wrap("atom_decoder"),
        ),
    )


#: The diffusion module's parts (training).
DIFFUSION_PARTS = ("token_dit", "atom_encoder", "atom_decoder")


@contextlib.contextmanager
def connect_training(
    model: torch.nn.Module,
    *,
    backend: str = "auto",
    parts: Sequence[str] | None = None,
    compute_dtype: torch.dtype | None = None,
    trunk: bool = True,
) -> Iterator[dict[str, int]]:
    """Run ``model``'s training step on the engine for the duration.

    ``model``: BoltzGen's ``Boltz`` LightningModule, **on the device it trains on**
    (the Pairformer's packed halves are views of upstream's storage, which a later
    ``.to(device)`` would leave behind). ``parts``: which of :data:`DIFFUSION_PARTS` to
    move (all by default); ``trunk``: also move the Pairformer stacks
    (:data:`PARTS`) when the model has the real Pairformer (the ``boltzgen.yaml`` model;
    the small model's trunk is a Miniformer, which the engine has no block for).
    ``compute_dtype``: ``None`` runs the diffusion blocks in upstream's own fp32 (TF32
    tensor cores); ``torch.bfloat16`` runs their GEMMs and attention in bf16.
    Yields ``{part: blocks moved}``. Only the modules' ``forward`` is replaced.
    """
    conditioning = model.diffusion_conditioning
    wanted = set(DIFFUSION_PARTS if parts is None else parts)
    # the H100 atom blocks take a 16-wide atom pair (the small model's atom_z); a model with another width
    # (boltzgen.yaml: 12) keeps its atom encoder / decoder on upstream's own
    atom_z = int(conditioning.atom_enc_proj_z[0][1].weight.shape[1])
    if atom_z != 16:
        wanted -= {"atom_encoder", "atom_decoder"}
    table = [
        p for p in _training_parts(conditioning, compute_dtype) if p.name in wanted
    ]
    names = [_PROJECTIONS[p.name.replace("token_dit", "token")] for p in table]
    moved: dict[str, int] = {}
    with contextlib.ExitStack() as stack:
        moved.update(
            stack.enter_context(
                connector.connected(
                    model,
                    table,
                    backend=backend,
                    upstream="BoltzGen",
                    noun="diffusion part",
                    optional=False,
                )
            )
        )
        original = conditioning.forward
        conditioning.forward = _conditioning_forward(conditioning, names)
        stack.callback(setattr, conditioning, "forward", original)
        if trunk:
            moved.update(
                stack.enter_context(
                    connect(
                        model,
                        backend=backend,
                        parts=[
                            part.name for part in _PARTS if _is_pairformer(model, part)
                        ],
                    )
                )
            )
        yield moved


def _is_pairformer(model: torch.nn.Module, part: connector.Part) -> bool:
    """Whether the module a trunk part names is a real Pairformer (not a Miniformer)."""
    module = connector._walk(model, part.path, optional=True)
    layers = list(getattr(module, "layers", ()))
    return bool(layers) and hasattr(layers[0], "tri_att_start")


#: BoltzGen's ``OuterProductMean`` leaves -> the engine's (Boltz-2's block: LayerNorm, two
#: projections of the MSA, the product's out-projection with its bias, the product divided
#: by the pair counts before the projection).
_OPM = connector.Leaves(
    {
        "norm.weight": "ln_msa.weight",
        "norm.bias": "ln_msa.bias",
        "proj_a.weight": "to_left.weight",
        "proj_b.weight": "to_right.weight",
        "proj_o.weight": "to_out.weight",
        "proj_o.bias": "to_out.bias",
    }
)

#: ``PairWeightedAveraging`` -> ``MSAPairWeightedAveraging``. ``norm_z.bias`` is the offset
#: of the LayerNorm in front of the pair-bias projection: it adds one constant to every
#: key's logit of a head, which the softmax cancels (the same leaf :data:`ABSORBED` names for
#: the single attention); its gradient is exactly zero.
_PWA = connector.Leaves(
    {
        "norm_m.weight": "ln_msa.weight",
        "norm_m.bias": "ln_msa.bias",
        "norm_z.weight": "ln_pair.weight",
        "proj_m.weight": "to_value.weight",
        "proj_g.weight": "to_gate.weight",
        "proj_z.weight": "to_bias.weight",
        "proj_o.weight": "to_out.weight",
    },
    absorbed=("norm_z.bias",),
)


@contextlib.contextmanager
def connect_transitions(
    model: torch.nn.Module,
    *,
    backend: str = "auto",
    skip_inside: Sequence[str] = ("MiniformerLayer", "MiniformerNoSeqLayer"),
) -> Iterator[dict[str, int]]:
    """Every square SwiGLU ``Transition`` of ``model`` (the MSA module's pair and MSA transitions, the diffusion
    conditioning's pair transitions, ...) on the engine's :class:`~foldjet_engine.modules.transition.Transition`.

    Upstream's ``Transition(dim, hidden)`` is ``fc3(silu(fc1 h) * fc2 h)`` with ``h = LayerNorm(x)`` and returns the update;
    the engine block is that with the residual (``x + update``), same leaves, upstream's own ``Parameter`` objects. The
    activations go through in fp32 (the engine's fp32 kernels: the TF32 ones where torch allows TF32, else its IEEE fp32
    chain), so the update is the fp32 ``(x + update) - x`` of the fp32 stream, free of the bf16 rounding of ``x`` that
    upstream's autocast puts on the GEMM operands. A transition whose output width differs from its input (the token
    distance encoder's) or one inside a Miniformer layer (which :func:`connect_miniformer` moves as a whole) is left alone;
    a call the backend refuses runs upstream's.
    """
    from foldjet_engine.modules.transition import (
        Transition as EngineTransition,
    )

    backend = backend_for_this_gpu() if backend == "auto" else backend
    stats = {"modules": 0, "engine": 0, "upstream": 0}
    leaves = connector.Leaves(
        {
            "norm.weight": "ln_in.weight",
            "norm.bias": "ln_in.bias",
            "fc1.weight": "expand_a.weight",
            "fc2.weight": "expand_b.weight",
            "fc3.weight": "squeeze.weight",
        }
    )
    inside: set[int] = set()
    for layer in model.modules():
        if type(layer).__name__ in skip_inside:
            inside.update(
                id(m) for m in layer.modules() if type(m).__name__ == "Transition"
            )
    patched = []
    for module in model.modules():
        if (
            type(module).__name__ != "Transition"
            or id(module) in inside
            or not hasattr(module, "fc3")
        ):
            continue
        d_in, hidden = int(module.fc1.weight.shape[1]), int(module.fc1.weight.shape[0])
        if int(module.fc3.weight.shape[0]) != d_in or hidden % d_in:
            continue
        engine = connector.on_meta(
            lambda d=d_in, n=hidden // d_in: EngineTransition(
                d, n, master_weights=True, backend=backend
            )
        )
        connector.tie(
            [engine],
            [module],
            leaves,
            upstream_is="BoltzGen's transition",
            engine_is="transition",
            unit="transition",
        )
        engine = connector.real(engine, "transition")
        original = module.forward

        def forward(x, chunk_size=None, *, engine=engine, original=original):
            if x.is_cuda and chunk_size is None:
                xf = x.float()
                with torch.autocast("cuda", enabled=False):
                    if engine.unsupported(xf) is None:
                        stats["engine"] += 1
                        return engine(xf) - xf
            stats["upstream"] += 1
            return original(x, chunk_size)

        module.forward = forward
        patched.append((module, original))
        stats["modules"] += 1
    try:
        yield stats
    finally:
        for module, original in patched:
            module.forward = original


@contextlib.contextmanager
def connect_distance_encoder(
    model: torch.nn.Module, *, backend: str = "auto"
) -> Iterator[dict[str, int]]:
    """Every ``DistanceTokenEncoder`` (the token-distance module's backbone-distance pair feature) on the engine's
    :class:`~foldjet_engine.modules.token_distance.TokenDistanceEncoder`, tied to upstream's own parameters.
    """
    from foldjet_engine.modules.token_distance import (
        TokenDistanceEncoder,
    )

    backend = backend_for_this_gpu() if backend == "auto" else backend
    stats = {"modules": 0, "engine": 0, "upstream": 0}
    leaves = connector.Leaves(
        {
            "distance_token_bias_trans.norm.weight": "ln_in.weight",
            "distance_token_bias_trans.norm.bias": "ln_in.bias",
            "distance_token_bias_trans.fc1.weight": "expand_a.weight",
            "distance_token_bias_trans.fc2.weight": "expand_b.weight",
            "distance_token_bias_trans.fc3.weight": "squeeze.weight",
        }
    )
    patched = []
    for module in model.modules():
        if type(module).__name__ != "DistanceTokenEncoder":
            continue
        trans = module.distance_token_bias_trans
        d_in, hidden, d_out = (
            int(trans.fc1.weight.shape[1]),
            int(trans.fc1.weight.shape[0]),
            int(trans.fc3.weight.shape[0]),
        )
        n_gauss = int(module.distance_gaussian_smearing.offset.numel())
        engine = TokenDistanceEncoder(
            d_in - n_gauss - 1, n_gauss, hidden, d_out, backend=backend
        )
        engine = engine.to(trans.fc1.weight.device)
        connector.tie(
            [engine],
            [module],
            leaves,
            upstream_is="BoltzGen's distance token encoder",
            engine_is="distance encoder",
            unit="encoder",
        )
        original = module.forward

        def forward(
            relative_position_encoding, feats, *, engine=engine, original=original
        ):
            B, N = relative_position_encoding.shape[:2]
            r_repr = torch.bmm(
                feats["token_to_bb4_atoms"].float().view(B, N * 4, -1),
                feats["coords"].view(B, -1, 3),
            )
            r_repr = r_repr.reshape(B, N, 4, 3).permute(0, 2, 1, 3)
            if engine.unsupported(r_repr, relative_position_encoding) is None:
                stats["engine"] += 1
                return engine(r_repr, relative_position_encoding)
            stats["upstream"] += 1
            return original(relative_position_encoding, feats)

        module.forward = forward
        patched.append((module, original))
        stats["modules"] += 1
    try:
        yield stats
    finally:
        for module, original in patched:
            module.forward = original


class _TensorBody(torch.nn.Module):
    """A stack's no-gradient forward on tensors only, for a CUDA graph: ``fn(body, *tensors)``; ``training`` follows ``owner``."""

    def __init__(self, owner: torch.nn.Module, fn) -> None:
        super().__init__()
        object.__setattr__(self, "_owner", owner)
        object.__setattr__(self, "_fn", fn)
        self.use_kernels = False

    @property
    def training(self) -> bool:
        return self._owner.training

    @training.setter
    def training(self, value: bool) -> None:
        pass

    def forward(self, *tensors):
        return self._fn(self, *tensors)


def _tensor_graph(owner: torch.nn.Module, name: str, fn):
    """``(body, runner)`` of ``owner``'s hoisted-tensor graph ``name`` (own stream, own pool: one graph per stack, never shared)."""
    from foldjet.models.design.models.boltzgen.train import GraphedNoGrad

    key = f"_fj_graph_{name}"
    cached = getattr(
        owner, key, None
    )  # the graphs outlive one connection (a benchmark / a run connects once)
    if cached is None:
        body = _TensorBody(owner, fn)
        cached = (body, GraphedNoGrad(body, f"{name}_body"))
        object.__setattr__(owner, key, cached)
    return cached


@contextlib.contextmanager
def connect_hoisted(
    model: torch.nn.Module, *, graph: Sequence[str] | bool = False
) -> Iterator[dict[str, int]]:
    """Compute the recycle-invariant token-distance, template and MSA input features once per forward, not once per recycling pass.

    ``Boltz.forward`` hoists ``precompute_*`` out of the recycle loop only for inference (``hoist_recycles``); a training step
    runs them again in every pass (``recycling_steps + 1`` times). They depend on the batch and the parameters only, so the
    value of the first call serves every pass: it is computed with gradients on (the last pass is differentiated through it, the
    earlier passes read it under ``no_grad`` and record nothing), keyed by the tensor ``Boltz.forward`` builds once per forward
    (the relative-position encoding, the pair mask, the single embedding). Same values, same parameter gradients, no RNG draw.
    ``graph``: the stacks whose no-gradient passes replay from a CUDA graph over the hoisted tensors, each stack its own graph
    (own stream and memory pool) -- ``"template"``, ``"token_distance"``, ``"msa"``; ``True`` is all three.
    Yields ``{"token_distance": hits, "template": hits, "msa": hits}``.
    """
    graphs = (
        {"template", "token_distance", "msa"} if graph is True else set(graph or ())
    )
    stats = {"token_distance": 0, "template": 0, "msa": 0}
    runners: dict[str, Any] = {}
    patched = []
    td = getattr(model, "token_distance_module", None)
    if td is not None:
        original = td.forward
        memo: dict[str, Any] = {}
        td_body = td_runner = None
        if "token_distance" in graphs:
            td_body, td_runner = _tensor_graph(
                td,
                "token_distance",
                lambda body, z, a_ij, pair_mask: original(
                    z,
                    None,
                    pair_mask,
                    None,
                    use_kernels=body.use_kernels,
                    precomputed_a_ij=a_ij,
                ),
            )
            runners["token_distance"] = td_runner

        def td_forward(
            z,
            feats,
            pair_mask,
            relative_position_encoding,
            use_kernels=False,
            precomputed_a_ij=None,
        ):
            if (
                precomputed_a_ij is None
                and td.training
                and not torch.compiler.is_compiling()
            ):
                if memo.get("key") is not relative_position_encoding:
                    with torch.enable_grad():
                        memo["a"] = td.precompute_distance_features(
                            feats, relative_position_encoding
                        )
                    memo["key"] = relative_position_encoding
                else:
                    stats["token_distance"] += 1
                precomputed_a_ij = memo["a"]
                if td_runner is not None and not torch.is_grad_enabled():
                    td_body.use_kernels = use_kernels
                    return td_runner(z, precomputed_a_ij, pair_mask)
            return original(
                z,
                feats,
                pair_mask,
                relative_position_encoding,
                use_kernels=use_kernels,
                precomputed_a_ij=precomputed_a_ij,
            )

        td.forward = td_forward
        patched.append((td, original, memo))
    tm = getattr(model, "template_module", None)
    if tm is not None:
        original_t = tm.forward
        memo_t: dict[str, Any] = {}
        tm_body = tm_runner = None
        if "template" in graphs:

            def tm_fn(body, z, a_tij, pair_mask_exp, template_mask, num_templates):
                pre = {
                    "empty": False,
                    "B": template_mask.shape[0],
                    "T": template_mask.shape[1],
                    "a_tij": a_tij,
                    "pair_mask": pair_mask_exp,
                    "template_mask": template_mask,
                    "num_templates": num_templates,
                }
                return original_t(
                    z, None, None, use_kernels=body.use_kernels, precomputed=pre
                )

            tm_body, tm_runner = _tensor_graph(tm, "template", tm_fn)
            runners["template"] = tm_runner

        def tm_forward(z, feats, pair_mask, use_kernels=False, precomputed=None):
            if (
                precomputed is None
                and tm.training
                and not torch.compiler.is_compiling()
            ):
                if memo_t.get("key") is not pair_mask:
                    with torch.enable_grad():
                        memo_t["p"] = tm.precompute_template_features(feats, pair_mask)
                    memo_t["key"] = pair_mask
                else:
                    stats["template"] += 1
                precomputed = memo_t["p"]
                if (
                    tm_runner is not None
                    and not torch.is_grad_enabled()
                    and not precomputed["empty"]
                ):
                    tm_body.use_kernels = use_kernels
                    return tm_runner(
                        z,
                        precomputed["a_tij"],
                        precomputed["pair_mask"],
                        precomputed["template_mask"],
                        precomputed["num_templates"],
                    )
            return original_t(
                z, feats, pair_mask, use_kernels=use_kernels, precomputed=precomputed
            )

        tm.forward = tm_forward
        patched.append((tm, original_t, memo_t))
    ms = getattr(model, "msa_module", None)
    if ms is not None and hasattr(ms, "precompute_msa_features"):
        original_m = ms.forward
        memo_m: dict[str, Any] = {}
        ms_body = ms_runner = None
        if "msa" in graphs:
            ms_body, ms_runner = _tensor_graph(
                ms,
                "msa",
                lambda body, z, emb, m, token_mask, msa_mask: original_m(
                    z,
                    emb,
                    None,
                    use_kernels=body.use_kernels,
                    precomputed=(m, token_mask, msa_mask),
                ),
            )
            runners["msa"] = ms_runner

        def ms_forward(z, emb, feats, use_kernels=False, precomputed=None):
            if (
                precomputed is None
                and ms.training
                and not torch.compiler.is_compiling()
            ):
                if memo_m.get("key") is not emb:
                    with torch.enable_grad():
                        memo_m["p"] = ms.precompute_msa_features(emb, feats)
                    memo_m["key"] = emb
                else:
                    stats["msa"] += 1
                precomputed = memo_m["p"]
                if ms_runner is not None and not torch.is_grad_enabled():
                    ms_body.use_kernels = use_kernels
                    return ms_runner(z, emb, *precomputed)
            return original_m(
                z, emb, feats, use_kernels=use_kernels, precomputed=precomputed
            )

        ms.forward = ms_forward
        patched.append((ms, original_m, memo_m))
    try:
        yield stats
    finally:
        for name, runner in runners.items():
            print(
                f"{name} graph: captures {runner.captures} replays {runner.replays} eager {runner.fallbacks} keys {len(runner.entries)} off: {runner.off[:200]}",
                flush=True,
            )
        for module, original_forward, held in patched:
            module.forward = original_forward
            held.clear()


@contextlib.contextmanager
def connect_embedder(
    model: torch.nn.Module, *, backend: str = "auto"
) -> Iterator[dict[str, int]]:
    """The input embedder's atom transformer (3 adaLN-attention blocks over the atom windows) on the engine's atom stack.

    ``InputEmbedder`` projects the atom pair once with ONE ``Sequential(LayerNorm, Linear(atom_z, depth * heads))`` and
    hands the ``depth * heads`` biases to the transformer; the engine blocks project the pair themselves, so the projection
    returns the pair unprojected and every block reads its own ``heads`` rows of the SAME weight (a ``Parameter`` over the
    same storage, its gradient written back by :func:`sync_packed_gradients`) and the same ``LayerNorm`` parameters.
    Yields ``{"embedder_atom": blocks moved}``; a pair width other than 16 moves nothing.
    """
    embedder = getattr(model, "input_embedder", None)
    moved: dict[str, int] = {"embedder_atom": 0}
    if embedder is None or not hasattr(embedder, "atom_enc_proj_z"):
        yield moved
        return
    norm, linear = embedder.atom_enc_proj_z[0], embedder.atom_enc_proj_z[1]
    transformer = embedder.atom_attention_encoder.atom_encoder
    depth = len(transformer.diffusion_transformer.layers)
    atom_z = int(linear.weight.shape[1])
    if atom_z != 16 or linear.weight.shape[0] % depth:
        yield moved
        return
    heads = linear.weight.shape[0] // depth
    halves, projections = [], []
    for layer in range(depth):
        part = torch.nn.Linear(atom_z, heads, bias=False, device="meta")
        half = torch.nn.Parameter(
            linear.weight.detach()[layer * heads : (layer + 1) * heads]
        )
        part.weight = half
        halves.append(half)
        projections.append(torch.nn.Sequential(norm, part))
    start = len(_PACKED)
    _PACKED.append((linear.weight, tuple(halves)))
    stack = engine_diffusion_transformer(
        transformer.diffusion_transformer, projections, kind="atom", backend=backend
    )
    original_transformer = transformer.forward
    original_proj = embedder.atom_enc_proj_z.forward
    atom_forward = _atom_forward(stack, transformer, projections)

    def proj_forward(x):
        return x if _engaged(transformer) else original_proj(x)

    def transformer_forward(q, c, bias, to_keys, mask, multiplicity=1):
        # the embedder runs inside the step's bf16 autocast; the engine blocks take fp32 activations outside it (TF32 kernels)
        with torch.autocast("cuda", enabled=False):
            return atom_forward(
                q.float(), c.float(), bias.float(), to_keys, mask, multiplicity
            ).to(q.dtype)

    embedder.atom_enc_proj_z.forward = proj_forward
    transformer.forward = transformer_forward
    moved["embedder_atom"] = depth
    try:
        yield moved
    finally:
        transformer.forward = original_transformer
        embedder.atom_enc_proj_z.forward = original_proj
        del _PACKED[start:]


@contextlib.contextmanager
def connect_msa_train(
    model: torch.nn.Module, *, backend: str = "auto"
) -> Iterator[dict[str, int]]:
    """The MSA module's pair-weighted averaging and outer product mean on the engine, for the duration.

    ``MSALayer`` is: pair-weighted averaging (``m += dropout * pwa(m, z)``), the MSA
    transition, the outer product mean (``z += opm(m)``), a pair block (Miniformer or
    Pairformer layer). The first and third are Boltz-2's blocks, which the engine has with
    training kernels (``opm_train`` / ``pwa_train``); the transition and the pair block
    stay upstream's. The engine blocks take bf16 activations; the MSA and the pair stay
    fp32 between them (cast on the way in, back on the way out). Only the layer's
    ``forward`` is replaced; a call the kernels refuse (token count not a multiple of 128,
    odd MSA depth, a width they do not have) runs upstream's own.
    """
    from foldjet_engine.modules.msa import (
        MSAPairWeightedAveraging,
        OuterProductMean,
    )

    module = model.msa_module
    layers = list(module.layers)
    backend = backend_for_this_gpu() if backend == "auto" else backend
    first = layers[0]
    d_msa = int(first.outer_product_mean.norm.weight.shape[0])
    d_pair = int(first.outer_product_mean.proj_o.weight.shape[0])
    d_hidden = int(first.outer_product_mean.c_hidden)
    pwa_up = first.pair_weighted_averaging
    heads, head_dim = int(pwa_up.num_heads), int(pwa_up.c_h)

    opms = connector.on_meta(
        lambda: torch.nn.ModuleList(
            OuterProductMean(
                d_msa, d_pair, d_hidden, master_weights=True, backend=backend
            )
            for _ in layers
        )
    )
    pwas = connector.on_meta(
        lambda: torch.nn.ModuleList(
            MSAPairWeightedAveraging(
                d_msa,
                d_pair,
                heads,
                head_dim,
                p_drop=float(first.msa_dropout),
                master_weights=True,
                backend=backend,
            )
            for _ in layers
        )
    )
    connector.tie(
        opms,
        [layer.outer_product_mean for layer in layers],
        _OPM,
        upstream_is="BoltzGen's outer product mean",
        engine_is="outer product mean",
        unit="layer",
    )
    connector.tie(
        pwas,
        [layer.pair_weighted_averaging for layer in layers],
        _PWA,
        upstream_is="BoltzGen's pair weighted averaging",
        engine_is="pair weighted averaging",
        unit="layer",
    )
    connector.real(opms, "outer product mean")
    connector.real(pwas, "pair weighted averaging")
    stats = {"engine": 0, "upstream": 0}
    originals = []

    def make(layer, opm, pwa):
        original = layer.forward
        originals.append((layer, original))

        def forward(
            z,
            m,
            token_mask,
            msa_mask,
            chunk_heads_pwa=False,
            chunk_size_transition_z=None,
            chunk_size_transition_msa=None,
            chunk_size_outer_product=None,
            chunk_size_tri_attn=None,
            use_kernels=False,
        ):
            n_tok, depth = z.shape[1], m.shape[1]
            if not z.is_cuda or n_tok % 128 or depth % 2 or n_tok > 1024:
                stats["upstream"] += 1
                return original(
                    z,
                    m,
                    token_mask,
                    msa_mask,
                    chunk_heads_pwa,
                    chunk_size_transition_z,
                    chunk_size_transition_msa,
                    chunk_size_outer_product,
                    chunk_size_tri_attn,
                    use_kernels=use_kernels,
                )
            stats["engine"] += 1
            for part in (opm, pwa):
                if part.training != layer.training:
                    part.train(layer.training)
            key = torch.diagonal(token_mask, dim1=1, dim2=2) > 0
            m = pwa(m.to(torch.bfloat16), z.to(torch.bfloat16), key).float()
            m = m + layer.pair_weighted_averaging.norm_z.bias.sum() * 0.0
            m = m + layer.msa_transition(m, chunk_size_transition_msa)
            z = z + opm(m.to(torch.bfloat16), msa_mask > 0).float()
            z = layer.pairformer_layer(
                z, token_mask, chunk_size_tri_attn, use_kernels=use_kernels
            )
            return z, m

        return forward

    for layer, opm, pwa in zip(layers, opms, pwas, strict=True):
        layer.forward = make(layer, opm, pwa)
    try:
        yield stats
    finally:
        for layer, original in originals:
            layer.forward = original


@contextlib.contextmanager
def connect_mini_triangular(
    model: torch.nn.Module,
    *,
    backend: str = "auto",
    stats: dict[str, int] | None = None,
) -> Iterator[dict[str, int]]:
    """Every ``MiniTriangularUpdate`` of ``model`` (the Miniformer layers of the trunk, the MSA module
    and the token-distance stack) on the engine's :class:`~foldjet_engine.modules.mini_triangle.MiniTriangularUpdate`.

    The engine module has the same leaves (``norm_in`` / ``p_in`` / ``g_in`` / ``norm_out`` / ``p_out``
    / ``g_out``); they are upstream's own ``Parameter`` objects. A call the backend refuses runs upstream's.
    """
    from foldjet_engine.modules.mini_triangle import (
        MiniTriangularUpdate,
    )

    leaves = {
        "norm_in.weight": "ln_in.weight",
        "norm_in.bias": "ln_in.bias",
        "p_in.weight": "to_p.weight",
        "g_in.weight": "to_g.weight",
        "norm_out.weight": "ln_out.weight",
        "norm_out.bias": "ln_out.bias",
        "p_out.weight": "to_out.weight",
        "g_out.weight": "to_out_gate.weight",
    }
    backend = backend_for_this_gpu() if backend == "auto" else backend
    stats = {} if stats is None else stats
    stats.update({"modules": 0, "engine": 0, "upstream": 0})
    patched = []
    for module in model.modules():
        if type(module).__name__ != "MiniTriangularUpdate":
            continue
        theirs = dict(module.named_parameters())
        if set(theirs) != set(leaves):
            msg = f"MiniTriangularUpdate leaves {sorted(theirs)} are not the ones the map names"
            raise KeyError(msg)
        engine = MiniTriangularUpdate(int(module.p_in.weight.shape[0]), backend=backend)
        owner = dict(engine.named_modules())
        for their_name, our_name in leaves.items():
            holder, _, leaf = our_name.rpartition(".")
            owner[holder]._parameters[leaf] = theirs[their_name]
        original = module.forward

        def forward(x, mask, *, use_kernels=False, engine=engine, original=original):
            if engine.unsupported(x, mask) is None:
                stats["engine"] += 1
                return engine(x, mask)
            stats["upstream"] += 1
            return original(x, mask, use_kernels=use_kernels)

        module.forward = forward
        patched.append((module, original))
        stats["modules"] += 1
    try:
        yield stats
    finally:
        for module, original in patched:
            module.forward = original


@contextlib.contextmanager
def connect_miniformer(
    model: torch.nn.Module,
    *,
    backend: str = "auto",
    z_transition: bool = True,
    single_track: bool = True,
) -> Iterator[dict[str, int]]:
    """The whole Miniformer on the engine: every ``MiniformerLayer`` / ``MiniformerNoSeqLayer`` of ``model``.

    A layer is: the mini triangular update (:func:`connect_mini_triangular`), the pair transition,
    and -- with the single track -- the single attention over the pair bias and the single transition.
    The transitions and the attention are Boltz-2's blocks (the engine's ``Transition`` and
    ``AttentionPairBias``, the same leaves as :data:`FULL_BLOCK`), tied to upstream's parameters. The row-wise
    dropout is upstream's own function. A piece the backend refuses runs upstream's statements.
    """
    from foldjet_engine.modules.attention import AttentionPairBias
    from foldjet_engine.modules.transition import Transition

    from boltzgen.model.layers.dropout import get_dropout_mask_rowise

    backend = backend_for_this_gpu() if backend == "auto" else backend
    stats = {"layers": 0, "z_engine": 0, "s_engine": 0, "s_upstream": 0}
    patched = []

    def tied(build, leaves, layer, name):
        engine = connector.on_meta(build)
        connector.tie(
            [engine],
            [layer],
            leaves,
            upstream_is=f"BoltzGen's {name}",
            engine_is=name,
            unit=name,
        )
        return connector.real(engine, name)

    transition = connector.Leaves(
        {
            "norm.weight": "ln_in.weight",
            "norm.bias": "ln_in.bias",
            "fc1.weight": "expand_a.weight",
            "fc2.weight": "expand_b.weight",
            "fc3.weight": "squeeze.weight",
        }
    )
    with connect_mini_triangular(model, backend=backend, stats=stats):
        for layer in model.modules():
            kind = type(layer).__name__
            if kind not in ("MiniformerLayer", "MiniformerNoSeqLayer"):
                continue
            if getattr(layer, "use_s_to_z", False) or getattr(
                layer, "post_layer_norm", False
            ):
                continue
            d_pair = int(layer.transition_z.fc1.weight.shape[1])
            z_up = layer.transition_z
            z_eng = tied(
                lambda d=d_pair: Transition(d, 4, master_weights=True, backend=backend),
                transition,
                z_up,
                "pair transition",
            )
            single = kind == "MiniformerLayer"
            if single:
                d_s = int(layer.pre_norm_s.weight.shape[0])
                heads = int(layer.attention.num_heads)

                class _Single(torch.nn.Module):
                    """upstream's single-track leaves as one module, so tie() sees them under the engine's names."""

                    def __init__(self, norm, attention):
                        super().__init__()
                        self.pre_norm_s, self.attention = norm, attention

                attn_leaves = connector.Leaves(
                    {
                        k: v.removeprefix("single_attention.")
                        for k, v in _SINGLE.items()
                    },
                    absorbed=ABSORBED,
                )
                s_up = _Single(layer.pre_norm_s, layer.attention)
                a_eng = tied(
                    lambda d_s=d_s, d_pair=d_pair, heads=heads: AttentionPairBias(
                        d_s, d_pair, heads, master_weights=True, backend=backend
                    ),
                    attn_leaves,
                    s_up,
                    "single attention",
                )
                t_up = layer.transition_s
                t_eng = tied(
                    lambda d_s=d_s: Transition(
                        d_s, 4, master_weights=True, backend=backend
                    ),
                    transition,
                    t_up,
                    "single transition",
                )
            original = layer.forward
            patched.append((layer, original))

            def forward(
                *args,
                layer=layer,
                z_eng=z_eng if True else None,
                single=single,
                original=original,
                a_eng=a_eng if single else None,
                t_eng=t_eng if single else None,
                **kwargs,
            ):
                if single:
                    s, z, mask, pair_mask = args[:4]
                    use_kernels = kwargs.get(
                        "use_kernels", args[4] if len(args) > 4 else False
                    )
                else:
                    z, pair_mask = args[:2]
                    use_kernels = kwargs.get("use_kernels", False)
                if not z.is_cuda:
                    return original(*args, **kwargs)
                stats["layers"] += 1
                if layer.training:
                    dropout = get_dropout_mask_rowise(layer.dropout, z, layer.training)
                    z = z + dropout * layer.triangular(z, mask=pair_mask)
                else:
                    tri_out = layer.triangular(z, mask=pair_mask)
                    z = z + (
                        tri_out.float()
                        if tri_out.dtype in (torch.float16, torch.bfloat16)
                        else tri_out
                    )
                if z_transition and z_eng.unsupported(z.to(torch.bfloat16)) is None:
                    stats["z_engine"] += 1
                    # bf16 kernels (fp32 with TF32 off would run the IEEE chain); the fp32 residual stream keeps its own value, only the update is bf16
                    zb = z.to(torch.bfloat16)
                    z = z + (z_eng(zb) - zb).float()
                else:
                    z = z + layer.transition_z(z)
                if not single:
                    return z
                with torch.autocast("cuda", enabled=False):
                    keep = mask > 0
                    if layer.training and torch.is_grad_enabled():
                        s = s + layer.attention.proj_z[0].bias.sum() * 0.0
                    if (
                        single_track
                        and a_eng.unsupported(s.float(), z, keep) is None
                        and t_eng.unsupported(s.float()) is None
                    ):
                        stats["s_engine"] += 1
                        s = t_eng(a_eng(s.float(), z, keep))
                    else:
                        stats["s_upstream"] += 1
                        s_normed = layer.pre_norm_s(s.float())
                        s = s.float() + layer.attention(
                            s=s_normed,
                            z=z,
                            mask=mask.float(),
                            k_in=s_normed,
                            use_kernels=use_kernels,
                        )
                        s = s + layer.transition_s(s)
                return s, z

            layer.forward = forward
        try:
            yield stats
        finally:
            for layer, original in patched:
                layer.forward = original


@contextlib.contextmanager
def connect_layernorms(
    model: torch.nn.Module, *, backend: str = "auto"
) -> Iterator[dict[str, int]]:
    """Every fp32 ``nn.LayerNorm`` call of ``model`` on the engine's LayerNorm kernels, for the duration.

    The trunk's pair stack (Miniformer layers, the transitions, the token-distance and
    template modules) normalises the fp32 ``[N, N, 128]`` pair many times a step; torch's
    kernel takes 80 us a call forward and 180 us for the affine gradients, a third of the
    step's GPU time on the small configuration. The engine's LayerNorm (fp32 statistics,
    forward and backward, the affine gradients without atomics) takes the same input and
    returns the same dtype. Its ``weight`` / ``bias`` ARE the module's own ``Parameter``
    objects. A bf16 input (which autocast would normalise to an fp32 output) and a
    non-CUDA input run torch's own.
    """
    from foldjet_engine.modules.norm import (
        LayerNorm as EngineLayerNorm,
    )

    backend = backend_for_this_gpu() if backend == "auto" else backend
    patched: list[tuple[torch.nn.Module, Any]] = []
    stats = {"modules": 0, "engine": 0, "upstream": 0}
    for module in model.modules():
        if (
            type(module) is not torch.nn.LayerNorm
            or len(module.normalized_shape) != 1
            or module.weight is None
        ):
            continue
        engine = EngineLayerNorm(
            module.normalized_shape,
            eps=module.eps,
            bias=module.bias is not None,
            backend=backend,
        )
        engine._parameters["weight"] = module.weight
        if module.bias is not None:
            engine._parameters["bias"] = module.bias
        original = module.forward

        def forward(x, engine=engine, original=original):
            if x.is_cuda and x.dtype == torch.float32:
                stats["engine"] += 1
                return engine(x)
            stats["upstream"] += 1
            return original(x)

        module.forward = forward
        patched.append((module, original))
        stats["modules"] += 1
    try:
        yield stats
    finally:
        for module, original in patched:
            module.forward = original


#: ``smooth_lddt_loss`` calls whose ground truth is compared across the rows of a structure before the engine loss is trusted with it
CHECKED_CALLS = 8


@contextlib.contextmanager
def connect_losses(*, backend: str = "auto") -> Iterator[dict[str, int]]:
    """Upstream's ``smooth_lddt_loss`` on the engine's ``SmoothLddtLoss`` kernels, for the duration.

    Upstream loops over the ``batch * multiplicity`` rows in Python; every row builds a dense
    ``[N, N]`` distance matrix, a pair mask and a ``nonzero`` (a host synchronisation per row).
    The engine's loss takes all rows at once (``[A, B, N, 3]``: the ``A = multiplicity``
    augments of ``B`` structures share one ground-truth pair set) and has an analytic
    backward. The semantics are upstream's (cutoffs 30 A for a nucleotide atom, 15 A
    otherwise; ``t`` in 0.5, 1, 2, 4); the two differ in the ``1e-5`` upstream adds to the
    pair count. A call this does not understand (other cutoffs, a ground truth that is not
    the same for every row of one structure, the ensemble case) runs upstream's own.
    """
    from foldjet_engine.modules.smooth_lddt import SmoothLddtLoss

    import boltzgen.model.modules.diffusion as diffusion

    module = SmoothLddtLoss(
        backend=backend_for_this_gpu() if backend == "auto" else backend
    )
    original = diffusion.smooth_lddt_loss
    calls = {"engine": 0, "upstream": 0}

    def smooth_lddt_loss(
        pred_coords,
        true_coords,
        is_nucleotide,
        coords_mask,
        nucleic_acid_cutoff: float = 30.0,
        other_cutoff: float = 15.0,
        multiplicity: int = 1,
    ):
        rows, atoms = pred_coords.shape[:2]
        batch = rows // multiplicity
        same = (
            (nucleic_acid_cutoff, other_cutoff) == (30.0, 15.0)
            and pred_coords.is_cuda
            and batch * multiplicity == rows
            and is_nucleotide.shape[0] == batch
        )
        if same and calls["upstream"] + calls["engine"] < CHECKED_CALLS:
            # upstream repeats one ground truth per structure (``repeat_interleave`` in ``compute_loss``); read back to confirm on
            # the first calls only, a per-call ``torch.equal`` is a host wait that drains the launch queue
            gt = true_coords.view(batch, multiplicity, atoms, 3)
            same = bool(torch.equal(gt, gt[:, :1].expand_as(gt)))
        if not same:
            calls["upstream"] += 1
            return original(
                pred_coords,
                true_coords,
                is_nucleotide,
                coords_mask,
                nucleic_acid_cutoff,
                other_cutoff,
                multiplicity,
            )
        calls["engine"] += 1
        pred = (
            pred_coords.view(batch, multiplicity, atoms, 3).transpose(0, 1).contiguous()
        )
        return module(
            pred,
            true_coords.view(batch, multiplicity, atoms, 3)[:, 0].contiguous(),
            is_nucleotide > 0,
            coords_mask > 0,
        )

    diffusion.smooth_lddt_loss = smooth_lddt_loss
    try:
        yield calls
    finally:
        diffusion.smooth_lddt_loss = original


def fast_ema(callback: Any) -> None:
    """Upstream's ``EMA.apply_ema`` as two ``torch._foreach`` launches over every tensor.

    Upstream walks ``state_dict()`` in Python and launches ``sub / mul_ / sub_`` three
    times per tensor, every optimiser step (about 1.2k tensors). ``ema -= (ema - w) * (1 -
    decay)`` is ``lerp_(ema, w, 1 - decay)``; the weights are the state dict's own tensors,
    so the list is built once and stays valid while the model's parameters are not
    replaced.
    """
    state: dict[str, Any] = {}

    def apply_ema(pl_module: torch.nn.Module) -> None:
        decay = callback.decay
        if callback.warm_start:
            decay = min(decay, (1 + callback._cur_step) / (10 + callback._cur_step))
        if "lists" not in state:
            pairs = [
                (callback._ema_weights[k], w)
                for k, w in pl_module.state_dict().items()
                if w.dtype != torch.long
                and callback._ema_weights[k].dtype != torch.long
            ]
            state["lists"] = ([e.data for e, _ in pairs], [w.data for _, w in pairs])
        ema, weights = state["lists"]
        torch._foreach_lerp_(ema, weights, 1.0 - decay)

    callback.apply_ema = apply_ema


def fast_optimizer(optimizer: torch.optim.Optimizer) -> None:
    """Upstream's AdamW on torch's fused kernel (one launch for all parameters, same update rule)."""
    _optimizer_mode(optimizer, fused=True)
    if not getattr(optimizer, "_fj_weights_changed_hook", False):
        # torch's fused optimizers write the parameters WITHOUT bumping ``_version``: the engine's weight packs and
        # casts are keyed on it, so tell it after every step (foldjet_engine.capture contract)
        from foldjet_engine.kernels import _capture

        optimizer.register_step_post_hook(
            lambda opt, *_a, **_k: _capture.weights_changed(opt)
        )
        optimizer._fj_weights_changed_hook = True


def plain_optimizer(optimizer: torch.optim.Optimizer) -> None:
    """Back to the default (foreach) AdamW, for a caller that compares the two on one optimiser."""
    _optimizer_mode(optimizer, fused=False)


def _optimizer_mode(optimizer: torch.optim.Optimizer, *, fused: bool) -> None:
    for group in optimizer.param_groups:
        group["fused"] = fused
        group["foreach"] = None
    # the fused kernel keeps the step count on the device, the foreach one on the host
    for state in optimizer.state.values():
        if "step" in state:
            step = state["step"]
            state["step"] = step.to(
                next(iter(optimizer.param_groups[0]["params"])).device
                if fused
                else "cpu"
            )


#: Items of the prediction dataset from which one loader worker pays for itself. **The
#: 4.9 s a worker used to cost was the `spawn`, not the worker**: started with
#: ``multiprocessing_context="fork"`` (:data:`FORK`), ``DataLoader.__iter__`` is
#: 0.027 s, measured. So this is no longer a cost threshold -- a run of one item has
#: nothing to fetch ahead, a run of two or more has.
WORKERS_FROM = 2

#: How many workers a run of at least :data:`WORKERS_FROM` items gets. Two were no
#: better than one at 12 items and eight were far worse: the residual saturates with the
#: first worker (featurisation is 0.34 s an item and a batch is 1.8 s of GPU, so one
#: worker already runs ahead of the loop).
WORKERS = 1

#: Batches a worker fetches ahead. Upstream's own loader leaves torch's default here;
#: a loader this gives a worker to had none, because it was built for no workers.
PREFETCH = 2

#: How that worker is started. Upstream asks for ``spawn`` whenever CUDA is initialised
#: -- a fresh interpreter importing torch and ``boltzgen``, 4.9 s -- and then forces the
#: count to 0 below five items because that is what the start-up is worth. A **fork**
#: costs milliseconds, and it is safe here for the same reason PXDesign's loader forks
#: its own workers out of a CUDA-initialised interpreter: the child featurises on the
#: host and never touches the device. It is a fork at the *iterator*, before the
#: prediction loop and before any capture, not out of the middle of one.
FORK = "fork"


_loaders_made = [0]
_IF_ACTIVE = [False]


def _seed_workers(loader: Any) -> None:
    """Give a loader's workers their random state from the run seed, not from the parent's stream.

    A worker is seeded by torch with ``base_seed + worker_id``, ``base_seed`` drawn from the
    parent's global generator when the iterator is made: whatever the parent drew before (which
    depends on how many designs the run asked for) changes what a worker's featuriser draws,
    so design ``i`` was not the same design under a different ``--num_designs``. Here the
    worker is seeded by ``derive(run seed, "loader", ordinal of this loader, worker id)``
    (:func:`foldjet.runtime.utils.seed.seed_all`), after upstream's own initialiser.
    """
    from foldjet.models.design.shared import dataloader as _dl

    if not getattr(loader, "num_workers", 0):
        return
    run_seed = torch.initial_seed()  # the driver's seed_all(derive(seed, "process"))
    _run_seed()  # fixed here, in the parent, so no forked worker derives it from its own initial seed
    ordinal = _loaders_made[0]
    _loaders_made[0] += 1
    _dl.seed_loader_workers(loader, run_seed, ordinal)


def workers_for(items: int) -> int:
    """How many prediction-dataloader workers ``items`` items are worth."""
    return WORKERS if items >= WORKERS_FROM else 0


@contextlib.contextmanager
def chosen_workers(workers: int | str = "auto") -> Iterator[None]:
    """Pick the predict dataloader's worker count from the size of the run.

    Upstream's design step used to spend a fixed 4.9 s a worker starting it -- the
    dataloader asks for the ``spawn`` context whenever CUDA is initialised, so a worker
    is a fresh interpreter importing torch and ``boltzgen`` -- against 0.34 s an item of
    featurisation that a worker can hide. The whole design step followed the count
    exactly (48 designs: 41.7 s at 0 workers, 47.3 s at 2, 76.8 s at 8), which is why
    this used to ask for none below 25 items.

    **That cost was the start method, not the worker.** Started with
    ``multiprocessing_context="fork"`` (:data:`FORK`), ``DataLoader.__iter__`` is
    0.027 s, and the featurisation of every item after the first runs beside the step
    instead of between two of them. Three repeats an arm, interleaved, whole-command
    shell wall and the design step:

    * 48 designs, the whole command: 48, 47, 47 s -> **45, 44, 44 s** (1.068x);
      the design step: 37.33, 36.71, 36.21 s -> **34.48** median (1.065x);
    * 100 designs: 78 s -> **71, 73 s**, the step 68.05 -> 61.36, 61.98 s;
    * 16 designs (four items, one of them in hand before the loop starts): 28 s
      either way -- nothing to hide, and nothing lost by asking.

    So for the duration this reads the dataset's length, sets the count from
    :func:`workers_for` and starts whatever worker it asks for by forking -- which is
    **upstream's own flag being overridden**: pass ``workers="upstream"`` to leave
    ``--num_workers`` alone, or an integer to fix it. Upstream forces the count to 0
    itself below five items when CUDA is initialised (its worker would be a spawn), so
    a count this asked for is put back on the loader it built. The padding, the
    batching and the featurisation are upstream's, and so is the worker's own
    initialiser.

    .. _UNPINNED:

    **A worker's pinned batches and a capture do not mix.** With a worker, torch pins
    each fetched batch in a *thread*; at zero workers the same pinning happens inline in
    the main thread, between steps, where a capture can never overlap it. A pinned host
    allocation is prohibited device-wide while a graph is capturing, so the thread's
    `pin_memory` lands on `cudaErrorStreamCaptureUnsupported` the moment a fetch runs
    next to a capture of a new shape -- 100 designs (25 items, the first count that asks
    for a worker) raised it in every repeat, in both arms, before and after an unrelated
    prefetch experiment. ``capture_error_mode="thread_local"`` keeps the capture from
    blaming the fetching thread; it cannot make the allocation legal. So a loader that
    ends up with a worker has its pinning turned off here: what these batches carry to
    the device is small, and a run that finishes is worth more than a pinned copy.
    """
    from boltzgen.task.predict import data_from_yaml as upstream

    if workers == "upstream":
        yield
        return
    from foldjet.models.design.shared import dataloader as _dl

    inner = upstream.FromYamlDataModule.predict_dataloader
    inner_yaml_transfer = upstream.FromYamlDataModule.transfer_batch_to_device

    def predict_dataloader(self):
        chosen = None
        if workers != "auto":
            chosen = int(workers)
        else:
            # a release that builds its dataset later than this one is left alone
            items = getattr(self, "predict_set", None)
            if items is not None:
                chosen = workers_for(len(items))
        if chosen is not None:
            self.num_workers = chosen  # pyright: ignore[reportArgumentType]
        loader = inner(self)
        if chosen and not getattr(loader, "num_workers", 0):
            # upstream zeroes the count itself below five items when CUDA is
            # initialised, because the worker it would start is a spawn; ours is not
            loader.num_workers = chosen
            loader.prefetch_factor = PREFETCH
            # in the child only, as upstream's spawned worker does it: the mols it
            # sends back keep their properties
            loader.worker_init_fn = upstream._spawn_rdkit_worker_init
        _dl.configure_loader(loader, fork=True, unpinned=True)
        _seed_workers(loader)
        if torch.cuda.is_available() and len(loader) > 1:
            device = torch.device("cuda", torch.cuda.current_device())

            def move_yaml(batch: dict) -> dict:
                moved = moved_with_twins(inner_yaml_transfer, self, batch, device, 0)
                moved["_fj_on_device"] = True
                return moved

            return _dl.SideStreamPrefetch(loader, move_yaml, device=device, maxsize=2)
        return loader

    def transfer_yaml(self, batch, device, dataloader_idx=0):
        if isinstance(batch, dict) and batch.pop("_fj_on_device", False):
            return batch
        return moved_with_twins(
            inner_yaml_transfer, self, batch, device, dataloader_idx
        )

    # The later steps (inverse folding, the two refolds) read the designs back through
    # ``FromGeneratedDataModule``, whose loader is the same ``spawn`` (4.9 s a step, the
    # worker's interpreter importing torch and boltzgen) and, with ``pin_memory: true``
    # in every one of those step configs, the same pinned-batch-next-to-a-capture crash
    # (``design_folding`` raised it at its 7th design of 30). The count is the step
    # config's own; only the start method and the pinning change.
    from boltzgen.task.predict import data_from_generated as generated

    inner_generated = generated.FromGeneratedDataModule.predict_dataloader
    inner_gen_transfer = generated.FromGeneratedDataModule.transfer_batch_to_device

    def predict_dataloader_generated(self):
        loader = inner_generated(self)
        n_items = len(getattr(self, "predict_set", ()))
        if (
            not getattr(loader, "num_workers", 0)
            and n_items >= WORKERS_FROM
            and getattr(self.cfg, "num_workers", 0) > 0
        ):
            loader.num_workers = min(int(self.cfg.num_workers), 2)
            loader.prefetch_factor = PREFETCH
            loader.worker_init_fn = generated._spawn_rdkit_worker_init
        _dl.configure_loader(loader, fork=True, unpinned=True)
        _seed_workers(loader)
        if not _IF_ACTIVE[0] and torch.cuda.is_available() and n_items > 1:
            device = torch.device("cuda", torch.cuda.current_device())

            def move_gen(batch: dict) -> dict:
                moved = moved_with_twins(inner_gen_transfer, self, batch, device, 0)
                moved["_fj_on_device"] = True
                return moved

            return _dl.SideStreamPrefetch(loader, move_gen, device=device, maxsize=2)
        return loader

    def transfer_generated(self, batch, device, dataloader_idx=0):
        if isinstance(batch, dict) and batch.pop("_fj_on_device", False):
            return batch
        return moved_with_twins(inner_gen_transfer, self, batch, device, dataloader_idx)

    upstream.FromYamlDataModule.predict_dataloader = predict_dataloader
    upstream.FromYamlDataModule.transfer_batch_to_device = transfer_yaml
    generated.FromGeneratedDataModule.predict_dataloader = predict_dataloader_generated
    generated.FromGeneratedDataModule.transfer_batch_to_device = transfer_generated
    try:
        with _dl.file_system_sharing():
            yield
    finally:
        upstream.FromYamlDataModule.predict_dataloader = inner
        upstream.FromYamlDataModule.transfer_batch_to_device = inner_yaml_transfer
        generated.FromGeneratedDataModule.predict_dataloader = inner_generated
        generated.FromGeneratedDataModule.transfer_batch_to_device = inner_gen_transfer


#: What the first design step imports from inside itself, in the order it needs them.
#: ``cuequivariance_torch.primitives.triangle`` is upstream's own lazy import, inside
#: the triangle multiplication it calls with ``use_kernels=True``
#: (``boltzgen.model.layers.triangular``), and it is **1.28 s** the first time;
#: ``foldjet_engine.kernels._launch_config`` is the engine's, and importing it installs
#: the memo that keeps Triton from re-hashing its own installation. A module that is
#: not installed is not an error: the step would have raised on it either way, and this
#: is a warm-up.
WARM_IMPORTS = (
    "cuequivariance_torch.primitives.triangle",
    "foldjet_engine.kernels._launch_config",
)


@contextlib.contextmanager
def stat_first_triton_cache() -> Iterator[None]:
    """Triton's file cache, with a lookup that does not ``mkdir`` a directory that exists.

    Every Triton kernel a process launches for the first time (a new kernel, or a new specialisation of one) makes a
    ``FileCacheManager`` for its key, whose constructor is ``os.makedirs(<cache dir>/<key>, exist_ok=True)``: a ``mkdir`` system
    call that fails with ``EEXIST`` on a warm cache, and takes the cache directory's inode lock exclusively while it does. With
    a few hundred thousand entries in that directory and every lane taking the same lock at the same moment, it was 10-60 ms a
    kernel (``mkdir`` timed on the directory; stack samples: both lanes inside ``cache.py`` ``__init__`` for 2 s with the card
    idle, at the first forward of the first refold). A ``stat`` of the directory first is a shared lookup; a missing directory
    is still made, by Triton's own code. The files read and written, and therefore every kernel, are the same.
    ``runtime.off=tritonstat``, or a ``TRITON_CACHE_MANAGER`` of the user's own, leaves Triton's.
    """
    from foldjet.models.design.generation.driver import switched_off

    try:
        from triton import knobs
        from triton.runtime import cache as triton_cache
    except ImportError:
        yield
        return
    if (
        switched_off("tritonstat")
        or os.environ.get("TRITON_CACHE_MANAGER")
        or knobs.cache.manager_class not in (None, triton_cache.FileCacheManager)
    ):
        yield
        return

    class StatFirst(triton_cache.FileCacheManager):
        def __init__(
            self, key: str, override: bool = False, dump: bool = False
        ) -> None:
            base = knobs.cache.dir
            if (
                override
                or dump
                or not base
                or not os.path.isdir(os.path.join(base, key))
            ):
                super().__init__(key, override=override, dump=dump)
                return
            self.key = key
            self.cache_dir = os.path.join(base, key)
            self.lock_path = os.path.join(self.cache_dir, "lock")

    previous = knobs.cache.manager_class
    knobs.cache.manager_class = StatFirst
    try:
        yield
    finally:
        if previous is None:
            del knobs.cache.manager_class  # back to the environment's (unset)
        else:
            knobs.cache.manager_class = previous


@contextlib.contextmanager
def warmed_imports(modules: Sequence[str] = WARM_IMPORTS) -> Iterator[None]:
    """Import what the first step imports, while upstream is still building its model.

    A design command builds its two ``Boltz`` models and loads their checkpoints before
    it runs a step -- 18.8 s of construction and a checkpoint read, measured -- and the
    first step then pays 0.95 s of one-off work that is mostly module imports
    (:data:`WARM_IMPORTS`). The imports do not need the GPU, the model or the engine's
    stacks, so a daemon thread runs them for the duration of the build; Python's import
    lock makes the duplicate import the step would do a no-op once this has finished.

    Only imports: nothing here touches CUDA, so there is no stream, no context and no
    capture to collide with, and an import that fails is left for the step to raise.
    """
    import importlib
    import threading

    def warm() -> None:
        for name in modules:
            try:
                importlib.import_module(name)
            except ImportError:
                continue  # not installed: the step would raise on it either way

    thread = threading.Thread(target=warm, name="foldjet-import", daemon=True)
    thread.start()
    try:
        yield
    finally:
        thread.join(timeout=60.0)


@contextlib.contextmanager
def cached_artifacts() -> Iterator[None]:
    """Resolve the release's Hugging Face artifacts from the local cache first.

    Upstream resolves every checkpoint and its molecule directory through
    ``huggingface_hub.hf_hub_download`` (``boltzgen.cli.boltzgen.get_artifact_path``),
    which asks the hub for the file's ETag even when the cache already holds the file.
    On a node with no route out that is a DNS lookup and ``http_backoff``'s retries --
    **6.7 s of the design command's lead**, measured, before the cached file is used
    anyway.

    So for the duration ``hf_hub_download`` is asked for the cached copy first
    (``local_files_only``) and upstream's own call runs only when the cache has not got
    it, which is also what ``--force-download`` asks for. Nothing is resolved that would
    not have been: the same file, from the same cache, or the same download.
    """
    import huggingface_hub

    inner = huggingface_hub.hf_hub_download

    def hf_hub_download(*args: Any, **kwargs: Any) -> str:
        if not kwargs.get("force_download"):
            try:
                return inner(*args, **kwargs, local_files_only=True)
            except (OSError, ValueError):
                pass  # not in the cache (LocalEntryNotFoundError): go and get it
        return inner(*args, **kwargs)

    huggingface_hub.hf_hub_download = hf_hub_download
    try:
        yield
    finally:
        huggingface_hub.hf_hub_download = inner


# A prefetch thread was built here and taken out again (2026-12-15). It put one item in
# hand while the loop predicted the one before it, which is the work
# `process_token_features` does serially in the main process at zero workers -- and at
# 16, 24 and 48 designs it moved the command's wall not at all (28 against 28 s, 47
# against 47 s, three repeats a cell, 12 batches confirmed through the thread), because
# that work is Python under the GIL next to a step that is Python under the GIL. At 100
# designs it also **broke the run**: upstream's loader pins its batches, and a fetch
# that overlaps a capture puts `pin_memory` in another thread while the main thread is
# capturing -- `cudaErrorStreamCaptureUnsupported`, which `capture_error_mode` cannot
# help with because a pinned allocation is prohibited device-wide for the duration.
# Zero workers means no fetch runs next to the loop, and that is load-bearing
# (docs/guides/DESIGN.md).


#: Writer processes the design step forks per writer. One writer is 0.9-1.1 s of host
#: work per ten designs against 2.8 s of GPU for the same ten, so one would keep up; two
#: leave room for a longer design (more atoms, a slower filesystem).
WRITER_PROCS = get_config().design.boltzgen.writers

#: Batches a writer may be behind by, per process, before the loop waits for it.
WRITER_BACKLOG = 2

#: Writer processes a writer instance forks when :data:`WRITER_PROCS` is more than one. At ``N <= 10`` a step is one batch
#: of ten designs whose files the next stage waits for: three processes wrote them in 0.3 s (three or four designs each,
#: ~0.07 s a design), one process a design in ~0.07 s. Idle processes cost nothing but a fork (~30 ms, before the batch).
BURST_WRITERS = 10


class _Array:
    """A host tensor on its way to a writer process: pickled as a NumPy array, not as a torch storage."""

    __slots__ = ("array",)

    def __init__(self, array: Any) -> None:
        self.array = array

    def __reduce__(self) -> tuple[Any, ...]:
        return (torch.from_numpy, (self.array,))


def _memoised_slotnames() -> None:
    """``copyreg._slotnames`` remembers its answer for the classes it cannot store it on.

    ``pickle`` asks for a class's ``__slots__`` once per object; for builtin and extension
    classes (no ``__slotnames__`` can be set) the answer was recomputed every time.
    """
    import copyreg

    if getattr(copyreg._slotnames, "memoised", False):
        return
    inner, seen = copyreg._slotnames, {}

    def slotnames(cls: type) -> list[str]:
        try:
            return seen[cls]
        except KeyError:
            seen[cls] = names = inner(cls)
            return names

    slotnames.memoised = True  # type: ignore[attr-defined]
    copyreg._slotnames = slotnames  # type: ignore[assignment]


#: Host twins of the device tensors a step's batch was moved from: ``id(device) -> (host, device, version at the move)``.
#: The writers take a batch's tensors back to the host after the step; a tensor the step did not write (the same object, its
#: version counter where the move left it) is the host tensor it was copied from, byte for byte, so that one is handed over
#: and no device-to-host copy is made (the inverse-folding step's ten items: ~1000 copies and pinned allocations, 0.17 s).
_TWINS: dict[int, tuple[torch.Tensor, torch.Tensor, int]] = {}
_TWINS_LOCK: list[Any] = []
#: Tensors remembered at most (the oldest go first): a few steps' batches.
TWINS_CAP = 20000


def _twins_lock() -> Any:
    if not _TWINS_LOCK:
        import threading

        _TWINS_LOCK.append(threading.Lock())
    return _TWINS_LOCK[0]


def moved_with_twins(move: Any, module: Any, batch: Any, *args: Any) -> Any:
    """``move(module, batch, *args)`` (upstream's ``transfer_batch_to_device``, which replaces the dict's values in place), the host
    tensors it moved remembered as the twins of the device tensors it made.
    """
    if not isinstance(batch, dict) or switched_off_twins():
        return move(module, batch, *args)
    host = dict(batch)
    # outside inference mode (the loop pulls a batch inside it): an inference tensor keeps no version counter, and the
    # counter is how a tensor the step wrote is told from one it only read. Values, dtypes and layouts are the move's own.
    with torch.inference_mode(False):
        moved = move(module, batch, *args)
    if isinstance(moved, dict):
        pairs = []
        for key, value in moved.items():
            before = host.get(key)
            if (
                isinstance(value, torch.Tensor)
                and value.is_cuda
                and not value.is_inference()
                and isinstance(before, torch.Tensor)
                and not before.is_cuda
                and before is not value
                and before.dtype == value.dtype
                and before.shape == value.shape
            ):
                pairs.append((id(value), (before, value, value._version)))
        if pairs:
            with _twins_lock():
                _TWINS.update(pairs)
                excess = len(_TWINS) - TWINS_CAP
                if excess > 0:
                    for key in list(_TWINS)[:excess]:
                        del _TWINS[key]
    return moved


def switched_off_twins() -> bool:
    from foldjet.models.design.generation.driver import switched_off

    return switched_off("hosttwins")


def with_host_twins(value: Any) -> Any:
    """``value`` with each device tensor the step left untouched replaced by its host twin (on the step's thread, at the
    hand-over: the version counters are read where the step's writes were issued).
    """
    if not _TWINS:
        return value
    if isinstance(value, torch.Tensor):
        twin = _TWINS.get(id(value))
        if twin is not None and twin[1] is value and value._version == twin[2]:
            return twin[0]
        return value
    if isinstance(value, dict):
        return {k: with_host_twins(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(with_host_twins(v) for v in value)
    return value


def _host_copy_async(value: Any) -> Any:
    """Queue non-blocking D2H copies on the current CUDA stream (pageable RAM, capture-safe)."""
    if isinstance(value, torch.Tensor):
        t = value.detach()
        return t.to("cpu", non_blocking=True) if t.is_cuda else t
    if isinstance(value, dict):
        return {k: _host_copy_async(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_host_copy_async(v) for v in value)
    return value


def _wrap_arrays(value: Any) -> Any:
    """Wrap already-synchronised CPU tensors as ``_Array`` for fast pickling."""
    if isinstance(value, torch.Tensor):
        return (
            value
            if value.dtype == torch.bfloat16 or value.requires_grad
            else _Array(value.numpy())
        )
    if isinstance(value, dict):
        return {k: _wrap_arrays(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_wrap_arrays(v) for v in value)
    return value


def _unwrap_arrays(value: Any) -> Any:
    """The inverse of :func:`_wrap_arrays`: ``_Array`` back to the host tensor it holds."""
    if isinstance(value, _Array):
        return torch.from_numpy(value.array)
    if isinstance(value, dict):
        return {k: _unwrap_arrays(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_unwrap_arrays(v) for v in value)
    return value


def _host_copy(value: Any) -> Any:
    """``value`` with every tensor in it moved to the host (dicts, lists, tuples walked); NumPy-backed where it can be."""
    if isinstance(value, torch.Tensor):
        host = value.detach().cpu()
        return (
            host
            if host.dtype == torch.bfloat16 or host.requires_grad
            else _Array(host.numpy())
        )
    if isinstance(value, dict):
        return {k: _host_copy(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_host_copy(v) for v in value)
    return value


#: The loop over a batch's samples in upstream's ``DesignWriter.write_on_batch_end``: the one line a design batch is split on.
_WRITE_LOOP = "for n in range(n_samples):"


def _subset_writer(write: Any) -> Any:
    """``write`` (upstream's ``DesignWriter.write_on_batch_end``) recompiled from its own source to write only the samples
    in ``write.subset_box[0]`` (all when ``None``); ``write`` itself when its source is not the one this knows.

    A design step is one batch of ``diffusion_samples`` designs and the writer builds a structure and three files per
    design in pure Python (0.9-1.1 s a batch of ten), so one writer process left the step waiting 1-1.5 s for its files
    after the last sampler step. The file names depend on the sample's index in the batch, not on the loop, so each
    writer process takes the samples ``k, k+P, ...`` of the same batch and the files are the ones one process writes.
    """
    import inspect
    import textwrap

    from boltzgen.task.predict import writer as released

    try:
        text = textwrap.dedent(inspect.getsource(write))
    except (OSError, TypeError):
        return write
    if text.count(_WRITE_LOOP) != 1:
        return write
    box: list[Any] = [None]

    def samples(count: int) -> Any:
        subset = box[0]
        return range(count) if subset is None else [i for i in subset if i < count]

    scope = dict(released.__dict__)
    scope["_foldjet_samples"] = samples
    exec(  # noqa: S102 -- upstream's own source, one loop bound swapped
        compile(
            text.replace(_WRITE_LOOP, "for n in _foldjet_samples(n_samples):"),
            released.__file__,
            "exec",
        ),
        scope,
    )
    patched = scope[write.__name__]
    patched.subset_box = box
    return patched


def _dump_arguments(path: str, arguments: Any) -> None:
    with open(path, "wb") as handle:
        pickle.dump(arguments, handle, protocol=pickle.HIGHEST_PROTOCOL)


_DUMP_POOL: list[Any] = []


def _dump_pool() -> Any:
    """Threads that pickle a hand-over's separate chunks side by side (made once)."""
    if not _DUMP_POOL:
        from concurrent.futures import ThreadPoolExecutor

        _DUMP_POOL.append(
            ThreadPoolExecutor(max_workers=4, thread_name_prefix="foldjet-writer-dump")
        )
    return _DUMP_POOL[0]


def _serve_writes(
    connection: Any, write: Any, writer: Any, trainer: Any, inherited: Any = ()
) -> None:
    """A writer process: run upstream's own ``write_on_batch_end`` on what arrives."""
    import traceback

    for end in (
        inherited
    ):  # the parent's ends: with them open here, a dead parent is never EOF
        end.close()
    torch.set_num_threads(1)
    while True:
        payload = connection.recv_bytes()
        if not payload:
            break
        try:
            name, shared, samples = payload.partition(
                b"\0"
            )  # a file in /dev/shm the parent wrote for this one batch
            path = name.decode()
            with open(path, "rb") as handle:
                arguments = pickle.load(handle)  # noqa: S301 -- our own parent's file
            os.unlink(
                path
            )  # a split batch's file is one hard link a writer: its data goes with the last link
            if shared:
                arguments["_subset"] = [
                    int(k) for k in samples.decode().split(",") if k
                ]
            if "_batch_group" in arguments:
                for item_args in arguments["_batch_group"]:
                    write(writer, trainer, None, **item_args)
            else:
                box = getattr(write, "subset_box", None)
                if box is not None:
                    box[0] = arguments.pop("_subset", None)
                write(writer, trainer, None, **arguments)
            connection.send_bytes(b"ok")
        except BaseException:  # noqa: BLE001 -- reported to the parent, which raises
            connection.send_bytes(traceback.format_exc().encode())
    connection.close()


class _WriterProcesses:
    """The processes one writer instance's ``write_on_batch_end`` is handed to.

    Forked at the writer's first batch, out of a CUDA-initialised interpreter -- which
    is safe for the reason PXDesign's writers and the loader's worker are: the child
    only ever holds host tensors and never touches the device. The batch's tensors are
    moved to the host **once** in the parent (one wait for the step that produced
    them, which the writer would have made anyway) and pickled over a pipe; upstream's
    own writer then runs on them, unchanged, in the child. The loop does not wait for
    the files; :meth:`close` waits for all of them and raises if one writer failed.
    """

    def __init__(self, write: Any, writer: Any, trainer: Any, processes: int) -> None:
        import multiprocessing

        context = multiprocessing.get_context("fork")
        self.pipes: list[Any] = []
        self.children: list[Any] = []
        self.pending: list[int] = []
        for _ in range(processes):
            parent, child = context.Pipe()
            process = context.Process(
                target=_serve_writes,
                args=(child, write, writer, trainer, [parent, *self.pipes]),
                name="foldjet-boltzgen-writer",
                daemon=True,
            )
            process.start()
            child.close()
            self.pipes.append(parent)
            self.children.append(process)
            self.pending.append(0)
        self.sent = 0
        self.errors: list[str] = []

    def _collect(self, index: int) -> None:
        reply = self.pipes[index].recv_bytes()
        self.pending[index] -= 1
        if reply != b"ok":
            self.errors.append(reply.decode())

    def submit(self, payload: bytes) -> None:
        index = self.sent % len(self.pipes)
        self.sent += 1
        while self.pending[index] >= WRITER_BACKLOG:
            self._collect(index)
        self.pipes[index].send_bytes(payload)
        self.pending[index] += 1

    def close(self) -> None:
        for index, pipe in enumerate(self.pipes):
            while self.pending[index]:
                self._collect(index)
            pipe.send_bytes(b"")
        for process in self.children:
            process.join(timeout=60.0)
            if process.is_alive():
                process.kill()
        if self.errors:
            msg = "a BoltzGen writer process failed:\n" + "\n".join(self.errors)
            raise RuntimeError(msg)


@contextlib.contextmanager
def background_writers(processes: int = WRITER_PROCS) -> Iterator[None]:
    """Write a batch's files while the next batch is on the GPU.

    Upstream's ``DesignWriter.write_on_batch_end`` runs in the main process, between two
    ``predict_step`` calls, and takes **0.9-1.1 s per ten designs** while the GPU holds
    0.16 s of work in it (``nsys``, 600-1,500 designs on an H100: the batch's 2.8 s of
    graph replays are 96 % busy, this is the other quarter of the command's time). It
    builds a ``Structure`` per sample out of device tensors -- tens of thousands of tiny
    launches and copies, each a host wait -- and then writes two mmCIFs and an ``npz``
    in pure Python. Nothing in it needs the next batch not to start.

    So for the duration the writer's method moves its batch to the host in the parent
    and hands it to a forked process (:class:`_WriterProcesses`) that runs upstream's
    method on it, unchanged; ``on_predict_epoch_end`` waits for every file first, so a
    step is still finished when its epoch is, and a writer that raised makes the command
    fail. ``processes`` of 0, or ``runtime.off=writers``, leaves upstream's.
    """
    from foldjet.models.design.generation.driver import switched_off

    if processes < 1 or switched_off("writers"):
        yield
        return
    import itertools
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from boltzgen.task.predict import writer as released

    counter = itertools.count()
    handing: dict[int, list[Any]] = {}
    executor: list[ThreadPoolExecutor] = []
    d2h_stream: list[Any] = []
    in_flight = threading.Semaphore(max(2, WRITER_BACKLOG * processes + 2))

    def pool() -> (
        ThreadPoolExecutor
    ):  # one thread: the batches reach the writers in order
        if not executor:
            executor.append(
                ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="foldjet-writer-handover"
                )
            )
        return executor[0]

    def _d2h() -> Any:
        if not d2h_stream and torch.cuda.is_available():
            d2h_stream.append(torch.cuda.Stream())
        return d2h_stream[0] if d2h_stream else None

    owners: dict[int, _WriterProcesses] = {}
    patched: list[tuple[type, str, Any]] = []
    burst = max(processes, BURST_WRITERS) if processes > 1 else processes

    def width(writer: Any) -> int:
        """How many writer processes ``writer``'s batches are split over."""
        owner = owners.get(id(writer))
        return len(owner.pipes) if owner is not None else burst

    def patch(cls: type) -> None:
        write = cls.write_on_batch_end
        worker_write = _subset_writer(write)
        epoch_end = cls.on_predict_epoch_end

        def write_on_batch_end(
            self,
            trainer=None,
            pl_module=None,
            prediction=None,
            batch_indices=None,
            batch=None,
            batch_idx=None,
            dataloader_idx=0,
            sample_id=None,
        ):
            is_group = (
                isinstance(batch, dict)
                and "_group" in batch
                and isinstance(prediction, dict)
                and "_group" in prediction
            )
            if not is_group:
                exception = prediction.get("exception", False)
                if isinstance(exception, list):
                    exception = exception[0]
                if exception:  # upstream counts it and returns: so do we, here
                    self.failed += 1
                    return
            _memoised_slotnames()
            ev = None
            if torch.cuda.is_available():
                ev = torch.cuda.Event()
                ev.record()
            prediction, batch = (
                with_host_twins(prediction),
                with_host_twins(batch),
            )  # what the step left alone: its host copy
            in_flight.acquire()

            def hand_over() -> None:
                try:
                    stream = _d2h()
                    if is_group:
                        items: list[dict[str, Any]] = []
                        if stream is not None and ev is not None:
                            with torch.cuda.stream(stream):
                                stream.wait_event(ev)
                                raw_preds = [
                                    _host_copy_async(p) for p in prediction["_group"]
                                ]
                                raw_batches = [
                                    _host_copy_async(b) for b in batch["_group"]
                                ]
                            stream.synchronize()
                            preds_h = [_wrap_arrays(p) for p in raw_preds]
                            batches_h = [_wrap_arrays(b) for b in raw_batches]
                        else:
                            preds_h = [_host_copy(p) for p in prediction["_group"]]
                            batches_h = [_host_copy(b) for b in batch["_group"]]
                        for one_pred, one_batch in zip(preds_h, batches_h, strict=True):
                            exc = one_pred.get("exception", False)
                            if isinstance(exc, list):
                                exc = exc[0]
                            if exc:
                                self.failed += 1
                                continue
                            items.append(
                                {
                                    "prediction": one_pred,
                                    "batch_indices": batch_indices,
                                    "batch": one_batch,
                                    "batch_idx": batch_idx,
                                    "dataloader_idx": dataloader_idx,
                                    "sample_id": sample_id,
                                }
                            )
                        if not items:
                            return
                        n_chunks = min(width(self), len(items))
                        chunks: list[dict[str, Any]] = [
                            {"_batch_group": items[k::n_chunks]}
                            for k in range(n_chunks)
                        ]
                    else:
                        if stream is not None and ev is not None:
                            with torch.cuda.stream(stream):
                                stream.wait_event(ev)
                                raw_pred = _host_copy_async(prediction)
                                raw_batch = _host_copy_async(batch)
                            stream.synchronize()
                            pred_h = _wrap_arrays(raw_pred)
                            batch_h = _wrap_arrays(raw_batch)
                        else:
                            pred_h = _host_copy(prediction)
                            batch_h = _host_copy(batch)
                        chunks = [
                            {
                                "prediction": pred_h,
                                "batch_indices": batch_indices,
                                "batch": batch_h,
                                "batch_idx": batch_idx,
                                "dataloader_idx": dataloader_idx,
                                "sample_id": sample_id,
                            }
                        ]
                        coords = pred_h.get("coords")
                        count = (
                            int(
                                (
                                    coords.array
                                    if isinstance(coords, _Array)
                                    else coords
                                ).shape[0]
                            )
                            if coords is not None
                            else 0
                        )
                        if (
                            hasattr(worker_write, "subset_box")
                            and processes > 1
                            and count > 1
                        ):  # one design batch: the writers split its samples
                            parts = min(width(self), count)
                            chunks = [
                                {**chunks[0], "_subset": list(range(k, count, parts))}
                                for k in range(parts)
                            ]
                    # on the hand-over thread: the host copy is already made, what is left is the
                    # file in /dev/shm (its large writes release the GIL) and the pipe
                    payloads: list[bytes] = []
                    paths_written: list[str] = []
                    try:
                        if "_subset" in chunks[0]:
                            # one design batch split over the writers: its arguments are pickled once (were: once a
                            # writer, ten times the batch), and each writer gets a hard link of the one file (its own to
                            # unlink) and its samples (the payload after a NUL)
                            path = (
                                f"/dev/shm/foldjet-writer-{os.getpid()}-{next(counter)}"  # noqa: S108 - POSIX shared memory, named per process
                            )
                            paths_written.append(path)
                            _dump_arguments(
                                path,
                                {k: v for k, v in chunks[0].items() if k != "_subset"},
                            )
                            for k, arguments in enumerate(chunks):
                                link = path if k == 0 else f"{path}.{k}"
                                if k:
                                    os.link(path, link)
                                    paths_written.append(link)
                                payloads.append(
                                    link.encode()
                                    + b"\0"
                                    + ",".join(map(str, arguments["_subset"])).encode()
                                )
                        else:
                            paths = [
                                f"/dev/shm/foldjet-writer-{os.getpid()}-{next(counter)}"  # noqa: S108 - POSIX shared memory, named per process
                                for _ in chunks
                            ]
                            paths_written.extend(paths)
                            if (
                                len(chunks) > 1
                            ):  # separate chunks: pickled side by side (their large writes release the GIL)
                                list(_dump_pool().map(_dump_arguments, paths, chunks))
                            else:
                                _dump_arguments(paths[0], chunks[0])
                            payloads.extend(path.encode() for path in paths)
                    except Exception:  # noqa: BLE001 -- not picklable: write it inline, as upstream
                        for path in paths_written:
                            with contextlib.suppress(OSError):
                                os.unlink(path)
                        # the host copies made above, not the device tensors: this thread runs beside the loop, and a writer
                        # that reads device tensors here races the loop's graph captures (a design file was lost that way)
                        for arguments in (
                            chunks[:1] if "_subset" in chunks[0] else chunks
                        ):  # split chunks hold one batch
                            for one in _unwrap_arrays(
                                arguments.get("_batch_group", [arguments])
                            ):
                                write(
                                    self,
                                    trainer,
                                    None,
                                    **{k: v for k, v in one.items() if k != "_subset"},
                                )
                        return
                    owner = owners.get(id(self))
                    if owner is None:
                        owner = owners[id(self)] = _WriterProcesses(
                            worker_write, self, trainer, burst
                        )
                    for payload in payloads:
                        owner.submit(payload)
                finally:
                    in_flight.release()

            handing.setdefault(id(self), []).append(pool().submit(hand_over))
            return

        def on_predict_epoch_end(self, *args: Any, **kwargs: Any) -> None:
            for future in handing.pop(id(self), []):
                future.result()  # a failed hand-over raises here
            owner = owners.pop(id(self), None)
            if owner is not None:
                owner.close()
            epoch_end(self, *args, **kwargs)

        start = getattr(cls, "on_predict_start", None)

        def on_predict_start(self, trainer=None, *args: Any, **kwargs: Any) -> None:
            # the step's writers are forked here, before its first batch (the design step's sampler, the inverse-folding
            # step's loader are still to come): forking a CUDA process takes a moment (~30 ms a child), and at the first
            # batch it would be on the way from the batch's last kernel to its files. On this thread: a fork from another
            # one can meet a lock mid-change (``filelock`` refuses it); a refused fork leaves it to the first batch, as before
            if (
                processes > 1
                and hasattr(worker_write, "subset_box")
                and id(self) not in owners
            ):
                try:
                    owners[id(self)] = _WriterProcesses(
                        worker_write, self, trainer, burst
                    )
                except RuntimeError as error:
                    print(
                        f"[writers] forked at the first batch instead: {error}",
                        flush=True,
                    )
            if start is not None:
                start(self, trainer, *args, **kwargs)

        patched.append((cls, "write_on_batch_end", write))
        patched.append((cls, "on_predict_epoch_end", epoch_end))
        patched.append((cls, "on_predict_start", start))
        cls.write_on_batch_end = write_on_batch_end
        cls.on_predict_epoch_end = on_predict_epoch_end
        cls.on_predict_start = on_predict_start

    patch(released.DesignWriter)
    try:
        yield
    finally:
        for cls, name, original in patched:
            setattr(cls, name, original)
        for pool_ in executor:
            pool_.shutdown(wait=True)
        left = list(owners.values())
        owners.clear()
        for owner in left:
            owner.close()


#: Designs an inverse-folding ``predict_step`` takes at once. Upstream's SolubleMPNN
#: asserts ``batch_size == 1``: one backbone per call, and its autoregressive decoder
#: runs one position at a time -- 0.32 s of a 0.40 s design step, of which the device
#: holds ~0.1 s (10-100 us kernels, launch bound). The decode is the same program for
#: every backbone, so B of them take the time of one.
IF_GROUP = 16

#: Loader workers of the inverse-folding step (the step config asks for one). Forked, like
#: every loader here (:data:`FORK`); ``design.boltzgen.if_workers`` overrides.
IF_WORKERS = get_config().design.boltzgen.if_workers


#: Compare :func:`_decode` against upstream's ``sample`` on the first group (off by default).
_CHECK = False
#: the fixed seed the IFCHECK comparisons draw under (inside :func:`seed_context`, which puts the run's streams back)
_IFCHECK_SEED = 77

#: The run seed as the driver set it (``seed_all(derive(seed, "process"))``), read once -- a later
#: ``seed_context`` moves ``torch.initial_seed``.
_RUN: dict[str, int] = {}
#: Position of the next design in the inverse-folding step (its draws are a function of it).
_if_next = [0]


def _run_seed() -> int:
    return _RUN.setdefault("seed", torch.initial_seed())


def _pad_to(value: torch.Tensor, length: int, fill: float) -> torch.Tensor:
    """``value`` ([1, L, ...]) zero-extended along dim 1 to ``length``."""
    extra = length - value.shape[1]
    if extra == 0:
        return value
    shape = (value.shape[0], extra, *value.shape[2:])
    return torch.cat([value, value.new_full(shape, fill)], dim=1)


def _decode(model: Any, f: dict[str, Any]) -> torch.Tensor:
    """Upstream's untied ``ProteinMPNN.sample`` for ``B`` backbones, sequences only.

    The same recurrence line for line (``vendor/ligandmpnn/model_utils.py``: encode,
    decoding order from ``randn``, one position at a time through the decoder layers,
    sampling at ``temperature`` with the bias). Upstream's is written for one backbone
    repeated ``batch_size`` times (``E_idx.repeat(batch_size)``, outputs sized by it), so
    it cannot take ``B`` different backbones; the probability and log-probability
    tensors it also fills are not read by the step and are not computed here.
    """
    st = _decode_state(model, f)
    for t_ in range(st["S"].shape[1]):
        _decode_step(model, st, st["decoding_order"][:, t_])
    return st["S"]


def engine_mpnn(model: Any) -> Any:
    """The engine's ``ProteinMPNN`` encoder over ``model``'s weights, built once and kept on the model (``False``: not compatible)."""
    cached = model.__dict__.get("_foldjet_engine_mpnn")
    if cached is None:
        cached = False
        if getattr(model, "model_type", None) in ("protein_mpnn", "soluble_mpnn", None):
            try:
                from foldjet_engine.modules.mpnn import (
                    ProteinMPNN,
                    ProteinMPNNConfig,
                )
                from foldjet_engine.modules.mpnn.dauparas import (
                    load_dauparas_state_dict,
                )

                from foldjet.models.design.shared.mpnn_backend import mpnn_backend

                k_neighbors = int(
                    getattr(getattr(model, "features", None), "top_k", 48)
                )
                dev = next(model.parameters()).device
                backend = mpnn_backend(dev)
                eng = ProteinMPNN(
                    ProteinMPNNConfig(
                        k_neighbors=k_neighbors,
                        neighbor_scale=30,
                        coordinate_noise=0.0,
                        dropout=0.0,
                    ),
                    backend=backend,
                )
                load_dauparas_state_dict(eng, model.state_dict())
                cached = eng.to(dev).eval()
            except Exception:  # noqa: BLE001
                cached = False
        model.__dict__["_foldjet_engine_mpnn"] = cached
    return cached


def _engine_mpnn_encode(
    model: Any, f: dict[str, Any]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run SolubleMPNN / ProteinMPNN encoding on ``foldjet_engine.modules.mpnn.ProteinMPNN`` when compatible."""
    cached = engine_mpnn(model)
    if cached:
        dev_type = f["X"].device.type
        out_dtype = f["X"].dtype
        ac = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if dev_type == "cuda"
            else contextlib.nullcontext()
        )
        with torch.inference_mode(False), torch.no_grad(), ac:
            enc = cached.encode_backbone(
                f["X"].clone(),
                f["mask"].clone(),
                f["R_idx"].long().clone(),
                f["chain_labels"].long().clone(),
            )
        return (
            enc.node_states.to(out_dtype),
            enc.edge_states.to(out_dtype),
            enc.neighbor_indices,
        )
    return model.encode(f)


def _decode_state(model: Any, f: dict[str, Any]) -> dict[str, Any]:
    """Everything the position loop reads or fills (the encode and the decoding order)."""
    from boltzgen._vendor.ligandmpnn.model_utils import (
        _backward_attend_mask,
        cat_neighbors_nodes,
    )

    S_true, mask = f["S"], f["mask"]
    B, L = S_true.shape
    h_V, h_E, E_idx = _engine_mpnn_encode(model, f)
    chain_mask = mask * f["chain_mask"]
    decoding_order = torch.argsort((chain_mask + 0.0001) * torch.abs(f["randn"]))
    mask_attend = _backward_attend_mask(decoding_order, E_idx)
    mask_1D = mask.view([B, L, 1, 1])
    mask_bw = mask_1D * mask_attend
    mask_fw = mask_1D * (1.0 - mask_attend)
    h_S = torch.zeros_like(h_V)
    h_EX_encoder = cat_neighbors_nodes(torch.zeros_like(h_S), h_E, E_idx)
    return {
        "S_true": S_true,
        "mask": mask,
        "bias": f["bias"],
        "chain_mask": chain_mask,
        "temperature": f["temperature"],
        "decoding_order": decoding_order,
        "E_idx": E_idx,
        "h_E": h_E,
        "mask_bw": mask_bw,
        "h_S": h_S,
        "S": 20 * torch.ones((B, L), dtype=torch.int64, device=S_true.device),
        "h_V_stack": [h_V] + [torch.zeros_like(h_V) for _ in model.decoder_layers],
        "h_EXV_encoder_fw": mask_fw * cat_neighbors_nodes(h_V, h_EX_encoder, E_idx),
        "gumbel": f["gumbel"],
    }


def _decode_step(model: Any, st: dict[str, Any], t: torch.Tensor) -> None:
    """One decoding position per backbone (``t``: [B] position indices), in place in ``st``.

    No host synchronisation and no shape that depends on a value, so it can be captured.
    """
    from boltzgen._vendor.ligandmpnn.model_utils import (
        cat_neighbors_nodes,
    )

    h_V_stack, h_S, S = st["h_V_stack"], st["h_S"], st["S"]
    rows = torch.arange(S.shape[0], device=S.device)
    mask_t = st["mask"][rows, t]
    chain_mask_t = st["chain_mask"][rows, t]
    bias_t = st["bias"][rows, t]
    E_idx_t = st["E_idx"][rows, t][:, None]
    h_E_t = st["h_E"][rows, t][:, None]
    h_ES_t = cat_neighbors_nodes(h_S, h_E_t, E_idx_t)
    h_EXV_encoder_t = st["h_EXV_encoder_fw"][rows, t][:, None]
    mask_bw_t = st["mask_bw"][rows, t][:, None]
    for layer_index, layer in enumerate(model.decoder_layers):
        h_ESV_decoder_t = cat_neighbors_nodes(h_V_stack[layer_index], h_ES_t, E_idx_t)
        h_V_t = h_V_stack[layer_index][rows, t][:, None]
        h_ESV_t = mask_bw_t * h_ESV_decoder_t + h_EXV_encoder_t
        h_V_stack[layer_index + 1][rows, t] = layer(h_V_t, h_ESV_t, mask_V=mask_t)[:, 0]
    logits = model.W_out(h_V_stack[-1][rows, t])
    sampling_logits = (logits + bias_t).double()
    sampling_logits -= sampling_logits.amax(dim=-1, keepdim=True)
    probs = torch.nn.functional.softmax(
        sampling_logits / st["temperature"], dim=-1
    ).float()
    probs_sample = probs[:, :20] / torch.sum(probs[:, :20], dim=-1, keepdim=True)
    # a draw from probs_sample with the randomness handed in (per design, :func:`seeding.sample_gumbel`)
    S_t = torch.argmax(torch.log(probs_sample) + st["gumbel"][rows, t], dim=-1)
    S_true_t = st["S_true"][rows, t]
    S_t = (S_t * chain_mask_t + S_true_t * (1.0 - chain_mask_t)).long()
    h_S[rows, t] = model.W_s(S_t)
    S[rows, t] = S_t


#: Positions per captured replay (the padded length is a multiple of the 64-token bucket).
IF_UNROLL = 8
#: Pad a decode to a multiple of this many positions so one captured graph serves many designs.
IF_BUCKET = 64


class _DecodeGraphs:
    """The position loop of :func:`_decode` as CUDA graphs, one per ``(B, length)`` shape.

    A graph holds ``IF_UNROLL`` consecutive positions; the position index lives in a
    device counter the graph advances, so ``length / IF_UNROLL`` replays decode a whole
    batch and the host only launches them. Static buffers are refilled for every call.
    """

    def __init__(self) -> None:
        self.graphs: dict[tuple, Any] = {}

    def decode(self, model: Any, f: dict[str, Any]) -> torch.Tensor:
        st = _decode_state(model, f)
        B, L = st["S"].shape
        key = (B, L, float(st["temperature"]), id(model))
        entry = self.graphs.get(key)
        if entry is None:
            print(f"[IF] decode graph capture B={B} L={L}", flush=True)
            entry = self.graphs[key] = self._capture(model, st)
        static, graph, counter = entry
        for name, value in st.items():
            if name == "temperature":
                continue
            if name == "h_V_stack":
                for dst, src in zip(static[name], value, strict=True):
                    dst.copy_(src)
            else:
                static[name].copy_(value)
        counter.zero_()
        for _ in range(L // IF_UNROLL):
            graph.replay()
        return static["S"].clone()

    @staticmethod
    def _capture(
        model: Any, st: dict[str, Any]
    ) -> tuple[dict[str, Any], Any, torch.Tensor]:
        static = {
            k: (
                [x.clone() for x in v]
                if k == "h_V_stack"
                else (v if k == "temperature" else v.clone())
            )
            for k, v in st.items()
        }
        B = static["S"].shape[0]
        counter = torch.zeros((), dtype=torch.int64, device=static["S"].device)

        def body() -> None:
            for _ in range(IF_UNROLL):
                t = static["decoding_order"].gather(1, counter.view(1, 1).expand(B, 1))[
                    :, 0
                ]
                _decode_step(model, static, t)
                counter.add_(1)

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        state = RNGState.capture()  # the warm-up draws are not part of the run's stream
        with torch.cuda.stream(side):
            body()  # warm-up (lazy init); results are overwritten by the refill
        state.restore()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        with capture_graph() as graph:  # the loader thread copies meanwhile
            body()
        return static, graph, counter


_GRAPHS = _DecodeGraphs()


def _gumbel(rows: list[int], length: int, device: Any) -> torch.Tensor:
    """The decode's Gumbel noise for design positions ``rows`` (:func:`foldjet.runtime.utils.seed.sample_gumbel`).

    Rows are independent, so four threads draw a quarter of them each (torch's CPU ops release the
    GIL), and the result goes to the device pinned and non-blocking: no wait for the replays queued
    in front of it.
    """
    from concurrent.futures import ThreadPoolExecutor

    seed = seeding.derive(_run_seed(), "inverse_folding")
    parts = [rows[k::4] for k in range(4) if rows[k::4]]
    with ThreadPoolExecutor(max_workers=len(parts)) as pool:
        drawn = list(
            pool.map(
                lambda r: seeding.sample_gumbel(
                    seed, r, (length, 20), device="cpu", stream="decode"
                ),
                parts,
            )
        )
    out = torch.empty((len(rows), length, 20))
    for k, part in enumerate(drawn):
        out[k::4] = part
    return out.pin_memory().to(device, non_blocking=True)


def _grouped_sample(
    model: Any,
    calls: list[dict[str, Any]],
    originals: Any,
    indices: list[int],
) -> list[torch.Tensor]:
    """Decode every call's backbone in one ``sample``, padded to the longest.

    Pad positions have ``mask = 0`` (so no real position attends to them: the
    neighbour search puts a masked pair at the row's maximum distance, behind all
    ``top_k`` real neighbours, which holds when the backbone has more than ``top_k``
    positions -- shorter ones, and any with symmetry ties, take upstream's call) and
    sort first in the decoding order (``randn = 0``, ``chain_mask = 0``), where only
    fixed positions are anyway.
    """
    from foldjet.models.design.generation.driver import switched_off

    top_k = int(model.features.top_k)
    results: list[torch.Tensor | None] = [None] * len(calls)
    batched = [
        i
        for i, f in enumerate(calls)
        if f["S"].shape[1] > top_k and not f["symmetry_residues"][0]
    ]
    for i, f in enumerate(calls):
        if i not in batched:
            results[i] = originals(f)["S"]
    if batched:
        fs = [calls[i] for i in batched]
        length = max(f["S"].shape[1] for f in fs)
        graphed = not switched_off("ifgraph")
        if graphed:
            length = -(-length // IF_BUCKET) * IF_BUCKET
            rows = [indices[i] for i in batched]
            rows += [rows[0]] * (IF_GROUP - len(rows))
            fs = fs + [fs[0]] * (
                IF_GROUP - len(fs)
            )  # a short last group: dummy rows, dropped below
        if not graphed:
            rows = [indices[i] for i in batched]
        merged = {
            "X": torch.cat([_pad_to(f["X"], length, 0.0) for f in fs]),
            "S": torch.cat([_pad_to(f["S"], length, 20) for f in fs]),
            "mask": torch.cat([_pad_to(f["mask"], length, 0.0) for f in fs]),
            "chain_mask": torch.cat(
                [_pad_to(f["chain_mask"], length, 0.0) for f in fs]
            ),
            "chain_labels": torch.cat(
                [_pad_to(f["chain_labels"], length, 0) for f in fs]
            ),
            "R_idx": torch.cat([_pad_to(f["R_idx"], length, 0) for f in fs]),
            "bias": torch.cat([_pad_to(f["bias"], length, 0.0) for f in fs]),
            "randn": torch.cat([_pad_to(f["randn"], length, 0.0) for f in fs]),
            "gumbel": _gumbel(
                rows, length, fs[0]["S"].device
            ),  # no wait for the replays queued before it
            "batch_size": 1,
            "temperature": fs[0]["temperature"],
            "symmetry_residues": [[]],
            "symmetry_weights": [[]],
        }
        if graphed and _CHECK:
            with seed_context(_IFCHECK_SEED):
                eager = _decode(model, merged)
            with seed_context(_IFCHECK_SEED):
                graph = _GRAPHS.decode(model, merged)
            print(
                f"IFCHECK graph == eager decode: {int(torch.equal(eager, graph))}, "
                f"identity {(eager == graph).float().mean().item():.4f}",
                flush=True,
            )
        sampled = _GRAPHS.decode(model, merged) if graphed else _decode(model, merged)
        for row, i in enumerate(batched):
            results[i] = sampled[row : row + 1, : fs[row]["S"].shape[1]]
    return results  # pyright: ignore[reportReturnType]


class _Lane:
    """One persistent worker thread that parks a design's ``predict_step`` at ``sample``.

    The lanes run one after the other (never at once), so the generator's draws are
    taken in design order exactly as upstream takes them; only the decode in the middle
    is shared. A design that never reaches ``sample`` (skipped, nothing to redesign,
    an out-of-memory) simply finishes. Reusing lanes across groups avoids spawning and
    joining 16 OS threads per group.
    """

    def __init__(self) -> None:
        import threading

        self.features: dict[str, Any] | None = None
        self.result: torch.Tensor | None = None
        self.output: Any = None
        self.error: BaseException | None = None
        self.parked = threading.Event()
        self.done = threading.Event()
        self._start = threading.Event()
        self._go = threading.Event()
        self._stop = False
        self._step: Any = None
        self._item: Any = None

        def sampler(features: dict[str, Any]) -> dict[str, torch.Tensor]:
            self.features = features
            self.parked.set()
            self._go.wait()
            return {"S": self.result}

        def body() -> None:
            while True:
                self._start.wait()
                self._start.clear()
                if self._stop:
                    return
                try:
                    self.output = self._step(self._item, sampler)
                except BaseException as error:  # noqa: BLE001
                    self.error = error
                finally:
                    self._step = None
                    self._item = None
                    self.done.set()
                    self.parked.set()

        self.thread = threading.Thread(target=body, daemon=True, name="foldjet-if-lane")
        self.thread.start()

    def run(self, step: Any, item: dict[str, Any]) -> None:
        self.features = None
        self.result = None
        self.output = None
        self.error = None
        self.parked.clear()
        self.done.clear()
        self._go.clear()
        self._step = step
        self._item = item
        self._start.set()
        self.parked.wait()

    def resume(self, result: torch.Tensor) -> None:
        self.result = result
        self._go.set()
        self.done.wait()

    def close(self) -> None:
        self._stop = True
        self._go.set()
        self._start.set()
        self.thread.join(timeout=5.0)


@contextlib.contextmanager
def batched_inverse_folding(group: int = IF_GROUP) -> Iterator[None]:
    """Run the inverse-folding step ``group`` designs at a time.

    The loader of the step is wrapped to yield groups of ``group`` designs, one
    ``predict_step`` takes the group (the prefix of each design is upstream's own code,
    on a :class:`_Lane`), the decodes are one batched ``sample`` (:func:`_grouped_sample`)
    and the writer is called per design, as upstream does. ``group`` of 1, or
    ``runtime.off=ifbatch``, leaves upstream's.

    The random stream differs from upstream's: each design's positions draw from its own
    Gumbel noise (:func:`foldjet.runtime.utils.seed.sample_gumbel` of the run seed and the design's
    position in the step), so **sequences are not the ones upstream's serial step draws for the
    same seed** -- they are draws from the same distribution (same logits, same temperature,
    same bias), a design's draws do not depend on the group it was decoded in or on the
    number of designs, and the run is reproducible under a seed (a backbone shorter than
    ``top_k`` or with symmetry takes upstream's own call and its global stream). A design is padded only with masked positions (see :func:`_grouped_sample`).
    """
    from foldjet.models.design.generation.driver import switched_off

    if group < 2 or switched_off("ifbatch"):
        yield
        return
    from boltzgen.task.predict import data_from_generated as generated
    from boltzgen.task.predict import predict_solublempnn as released
    from boltzgen.task.predict import writer as written

    active = {"on": False}
    lane_pool: list[_Lane] = []
    mpnn, task = released.SolubleMPNN, released.PredictSolubleMPNN
    run, predict_step = task.run, mpnn.predict_step
    inner_loader = generated.FromGeneratedDataModule.predict_dataloader
    inner_transfer = generated.FromGeneratedDataModule.transfer_batch_to_device
    write = written.DesignWriter.write_on_batch_end

    class Grouped:
        def __init__(self, loader: Any) -> None:
            from foldjet.models.design.models.boltzgen import lanes as stage_lanes

            self.loader = loader
            # a lane that takes designs from sampler sub-batches decodes one sub-batch at a time (the decode graph pads to IF_GROUP rows
            # either way, and a design's draws are its own): the first group needs only the first sub-batch's designs
            self.size = stage_lanes.if_group(group)

        def __len__(self) -> int:
            return -(-len(self.loader) // self.size)  # noqa: PLE0303 - ceiling division of two non-negative integers

        def _groups(self) -> Iterator[dict[str, Any]]:
            held: list[Any] = []
            for item in self.loader:
                held.append(item)
                if len(held) == self.size:
                    yield {"_group": held}
                    held = []
            if held:
                yield {"_group": held}

        def __iter__(self) -> Iterator[dict[str, Any]]:
            """Groups, each already on the device via shared :class:`SideStreamPrefetch`."""
            if (
                get_config().design.boltzgen.if_prefetch < 1
                or not torch.cuda.is_available()
            ):
                yield from self._groups()
                return
            from foldjet.models.design.shared import dataloader as _dl

            device = torch.device("cuda", torch.cuda.current_device())

            def move_group(g: dict[str, Any]) -> dict[str, Any]:
                return {
                    "_group": [
                        moved_with_twins(inner_transfer, None, b, device)
                        for b in g["_group"]
                    ],
                    "_on_device": True,
                }

            yield from _dl.SideStreamPrefetch(
                self._groups(),
                move_group,
                device=device,
                maxsize=get_config().design.boltzgen.if_prefetch,
            )

    def run_marked(self, *args: Any, **kwargs: Any) -> Any:
        _if_next[0] = 0
        active["on"] = True
        _IF_ACTIVE[0] = True
        try:
            return run(self, *args, **kwargs)
        finally:
            active["on"] = False
            _IF_ACTIVE[0] = False

    def predict_dataloader(self):
        loader = inner_loader(self)
        if (
            active["on"]
            and getattr(loader, "num_workers", 0)
            and loader.num_workers < IF_WORKERS
        ):
            # the step config's one worker featurises a design in ~0.1 s, which is the
            # whole step once the decode and the writes are off the critical path
            loader.num_workers = min(
                IF_WORKERS, max(1, len(loader.dataset))
            )  # one design a worker: a group is only ready when all of its designs are
            loader.prefetch_factor = PREFETCH
        return Grouped(loader) if active["on"] else loader

    def transfer(self, batch, device, dataloader_idx=0):
        if isinstance(batch, dict) and "_group" in batch:
            if batch.get("_on_device"):  # the loader's prefetch thread has done it
                return batch
            return {
                "_group": [
                    moved_with_twins(inner_transfer, self, b, device, dataloader_idx)
                    for b in batch["_group"]
                ]
            }
        return moved_with_twins(inner_transfer, self, batch, device, dataloader_idx)

    def grouped_step(self, batch, batch_idx=0, dataloader_idx=0):
        if not (isinstance(batch, dict) and "_group" in batch):
            return predict_step(self, batch, batch_idx, dataloader_idx)
        decode = self.model.sample

        from foldjet.models.design.models.boltzgen import lanes as stage_lanes

        items = batch["_group"]
        base = _if_next[0]
        where = {
            id(item): at
            for item, at in zip(items, stage_lanes.positions(items, base), strict=True)
        }

        def one(item: dict[str, Any], sampler: Any) -> Any:
            self.model.sample = sampler  # per-lane: the lane's own parking call
            # the decoding order's ``torch.randn`` (upstream draws it in ``predict_step`` from the device's stream) is the design's own
            if torch.cuda.is_available():
                seeding.seed_cuda(
                    seeding.derive(
                        _run_seed(), "inverse_folding", "order", where[id(item)]
                    )
                )
            return predict_step(self, item, batch_idx, dataloader_idx)

        # ``self.model.sample`` is one attribute; lanes run one at a time up to their
        # park, so each one sets it for itself and nothing else reads it meanwhile.
        while len(lane_pool) < len(items):
            lane_pool.append(_Lane())
        lanes = lane_pool[: len(items)]
        try:
            for lane, item in zip(lanes, items, strict=True):
                lane.run(one, item)
            _if_next[0] += len(lanes)
            self.model.sample = decode
            parked = [lane for lane in lanes if not lane.done.is_set()]
            if parked:
                sampled = _grouped_sample(
                    self.model,
                    [lane.features for lane in parked],
                    decode,
                    [
                        where[id(item)]
                        for lane, item in zip(lanes, items, strict=True)
                        if not lane.done.is_set()
                    ],
                )
                for lane, result in zip(parked, sampled, strict=True):
                    lane.resume(result)
        finally:
            self.model.sample = decode
        for lane in lanes:
            if lane.error is not None:
                raise lane.error
        return {"_group": [lane.output for lane in lanes]}

    def write_group(
        self,
        trainer=None,
        pl_module=None,
        prediction=None,
        batch_indices=None,
        batch=None,
        batch_idx=None,
        dataloader_idx=0,
        sample_id=None,
    ):
        if isinstance(batch, dict) and "_group" in batch:
            # When background_writers is active, hand the whole group through in one async D2H + /dev/shm batch.
            if (
                getattr(write, "__name__", "") == "write_on_batch_end"
                and getattr(write, "__module__", "") == __name__
            ):
                return write(
                    self,
                    trainer,
                    pl_module,
                    prediction=prediction,
                    batch_indices=batch_indices,
                    batch=batch,
                    batch_idx=batch_idx,
                    dataloader_idx=dataloader_idx,
                    sample_id=sample_id,
                )
            for one_prediction, one_batch in zip(
                prediction["_group"], batch["_group"], strict=True
            ):
                write(
                    self,
                    trainer,
                    pl_module,
                    prediction=one_prediction,
                    batch_indices=batch_indices,
                    batch=one_batch,
                    batch_idx=batch_idx,
                    dataloader_idx=dataloader_idx,
                    sample_id=sample_id,
                )
            return None
        return write(
            self,
            trainer,
            pl_module,
            prediction=prediction,
            batch_indices=batch_indices,
            batch=batch,
            batch_idx=batch_idx,
            dataloader_idx=dataloader_idx,
            sample_id=sample_id,
        )

    task.run = run_marked
    generated.FromGeneratedDataModule.predict_dataloader = predict_dataloader
    generated.FromGeneratedDataModule.transfer_batch_to_device = transfer
    mpnn.predict_step = grouped_step
    written.DesignWriter.write_on_batch_end = write_group
    try:
        yield
    finally:
        task.run = run
        generated.FromGeneratedDataModule.predict_dataloader = inner_loader
        generated.FromGeneratedDataModule.transfer_batch_to_device = inner_transfer
        mpnn.predict_step = predict_step
        written.DesignWriter.write_on_batch_end = write
        for lane in lane_pool:
            lane.close()
        lane_pool.clear()


#: Forked processes that compute the analysis step's per-design metrics while the last refold runs.
ANALYSIS_PROCS = get_config().design.boltzgen.analysis_procs


def _analysis_child(
    conn: Any,
    stop: Any,
    config_path: str,
    design_dir: str,
    index: int,
    count: int,
) -> None:
    """One process of the early analysis: ``Analyze.compute_metrics`` on each design the refold has written.

    Forked out of the CUDA-initialised parent (like the writers: it only reads files and
    never touches the device). Its share is the designs whose name hashes to ``index``.
    A design is taken once its ``design_folding`` archive exists (archives are written
    atomically, after the refold's cif). What it computed goes back to the parent.
    """
    import time
    import zlib
    from pathlib import Path

    import hydra
    import omegaconf
    import rdkit

    from boltzgen.data import const

    torch.set_num_threads(1)
    done: list[str] = []
    try:
        rdkit.Chem.SetDefaultPickleProperties(rdkit.Chem.PropertyPickleOptions.AllProps)
        task = hydra.utils.instantiate(omegaconf.OmegaConf.load(config_path))
        folded = Path(design_dir) / const.folding_design_dirname
        seen: set[str] = set()
        while True:
            last = (
                stop.is_set()
            )  # read before listing: what the parent finished is all listed
            for path in sorted(folded.glob("*.npz")):
                name = path.stem
                if name in seen or zlib.crc32(name.encode()) % count != index:
                    continue
                seen.add(name)
                result = task.compute_metrics(sample_id=name)
                if result is not None:
                    done.append(result)
            if last:
                break
            time.sleep(0.5)
        conn.send(("ok", done))
    except BaseException as error:  # noqa: BLE001 -- the step then computes everything itself
        conn.send(("error", repr(error)))
    finally:
        conn.close()
        os._exit(
            0
        )  # a forked child that has sent its result: no interpreter teardown (the parent waits for the exit)


#: the per-design metrics the analysis children computed, by refold directory
_COVERED: dict[str, set[str]] = {}


def start_analysis_watch(
    output: Any, processes: int = ANALYSIS_PROCS, design_dir: Any = None
) -> Any:
    """Fork the analysis children over a configured run's refold directory (for the stage-pipeline lanes): they take
    each design as a lane refolds it, until :func:`finish_analysis_watch`. ``None`` when there is nothing to start.
    """
    import multiprocessing
    from pathlib import Path

    import omegaconf

    from foldjet.models.design.generation.driver import switched_off

    config = Path(output) / "config" / "analysis.yaml"
    refold = Path(output) / "config" / "design_folding.yaml"
    if (
        processes < 1
        or switched_off("earlyanalysis")
        or not (config.is_file() and refold.is_file())
    ):
        return None
    configured = str(omegaconf.OmegaConf.load(refold).data.design_dir)
    if design_dir is not None and Path(configured) != Path(design_dir):
        return None
    design_dir = configured
    context = multiprocessing.get_context("fork")
    stop = context.Event()
    pipes, children = [], []
    for index in range(processes):
        parent, child = context.Pipe()
        process = context.Process(
            target=_analysis_child,
            args=(child, stop, str(config), design_dir, index, processes),
            name="foldjet-boltzgen-analysis",
            daemon=True,
        )
        process.start()
        child.close()
        pipes.append(parent)
        children.append(process)
    return design_dir, stop, pipes, children


def finish_analysis_watch(watch: Any) -> None:
    """Stop the children of :func:`start_analysis_watch` once every design is refolded and record what they computed."""
    if watch is None:
        return
    design_dir, stop, pipes, children = watch
    stop.set()
    names: set[str] = set()
    for parent, process in zip(pipes, children, strict=True):
        if parent.poll(900.0):
            kind, value = parent.recv()
            if kind == "ok":
                names |= set(value)
            else:
                print(f"[lane] analysis child: {value}", flush=True)
        process.join(timeout=60.0)
        if process.is_alive():
            process.kill()
    _COVERED[design_dir] = names
    print(
        f"[lane] analysis children computed the metrics of {len(names)} designs",
        flush=True,
    )


@contextlib.contextmanager
def early_analysis(processes: int = ANALYSIS_PROCS) -> Iterator[None]:
    """Compute the analysis metrics of a design while the last refold works on the others.

    The analysis step is host-only (the device idle for all of it: 38 s of a 300-design
    command) and its per-design metrics read only that design's own files. So while the
    last refold (``design_folding``) runs, ``processes`` forked children
    (:func:`_analysis_child`) compute each design's metrics as its refold archive
    appears -- upstream's own ``compute_metrics``, same config, same files in
    ``metrics_tmp``. When that step ends the children finish what is left; the analysis
    step then skips the per-design pass if every design is covered (its aggregation
    over the files is untouched) and runs upstream's own pass otherwise.
    ``runtime.off=earlyanalysis`` leaves upstream's.
    """
    from foldjet.models.design.generation.driver import switched_off

    if processes < 1 or switched_off("earlyanalysis"):
        yield
        return
    import multiprocessing
    from pathlib import Path

    from boltzgen.task.analyze import analyze as analysed
    from boltzgen.task.predict import predict as predicted

    run, distribute = predicted.Predict.run, analysed.Analyze.distribute_tasks
    covered = _COVERED

    def predict_run(self, *args, **kwargs):
        from foldjet.models.design.models.boltzgen import lanes

        if (
            lanes.STATE is not None
        ):  # a stage-pipeline lane: the command's process watches the whole directory
            return run(self, *args, **kwargs)
        data = getattr(self, "data", None)
        paths = getattr(getattr(data, "predict_set", None), "generated_paths", None)
        if not (
            getattr(getattr(data, "cfg", None), "return_designfolding", False) and paths
        ):
            return run(self, *args, **kwargs)
        design_dir = Path(paths[0]).parent
        config = design_dir.parent / "config" / "analysis.yaml"
        if not config.is_file():
            return run(self, *args, **kwargs)
        context = multiprocessing.get_context("fork")
        stop = context.Event()
        pipes, children = [], []
        for index in range(processes):
            parent, child = context.Pipe()
            process = context.Process(
                target=_analysis_child,
                args=(child, stop, str(config), str(design_dir), index, processes),
                name="foldjet-boltzgen-analysis",
                daemon=True,
            )
            process.start()
            child.close()
            pipes.append(parent)
            children.append(process)
        try:
            return run(self, *args, **kwargs)
        finally:
            stop.set()
            names: set[str] = set()
            for parent, process in zip(pipes, children, strict=True):
                if parent.poll(900.0):
                    kind, value = parent.recv()
                    if kind == "ok":
                        names |= set(value)
                process.join(timeout=60.0)
                if process.is_alive():
                    process.kill()
            covered[str(design_dir)] = names

    def distribute_tasks(self):
        names = covered.get(str(self.design_dir))
        stems = {Path(p).stem for p in self.data.predict_set.generated_paths}
        if names and stems <= names:
            print(
                f"Computed metrics successfully for {len(stems)} out of {len(stems)} (during the refold)."
            )
            return None
        return distribute(self)

    predicted.Predict.run = predict_run
    analysed.Analyze.distribute_tasks = distribute_tasks
    try:
        yield
    finally:
        predicted.Predict.run = run
        analysed.Analyze.distribute_tasks = distribute


#: The three places in ``AtomDiffusion._sample_fast_graph`` that draw from the global generator:
#: the initial noise, and the chunk pre-draw (a loop of three ``randn`` + ``copy_`` launches per step,
#: ~190 host launches with the device idle, 2.7-3.0 s of every ~120 s refold).
_NOISE_SWAPS = (
    (
        "atom_coords = sigmas[0].float() * torch.randn(shape, **f32)\n",
        "atom_coords = sigmas[0].float() * _foldjet_noise.initial()\n",
    ),
    (
        "chunk_len = min(S, 64)\n",
        "chunk_len = min(S, 64)\n_foldjet_noise = _foldjet_sampler_noise(multiplicity, shape, f32['device'])\n",
    ),
    (
        "for j in range(count):\n"
        "    if aug:\n"
        "        q_buf[j].copy_(torch.randn((multiplicity, 4), **f32))\n"
        "        tr_chunk[j].copy_(torch.randn((multiplicity, 1, 3), **f32))\n"
        "    noise_chunk[j].copy_(torch.randn(shape, **f32))\n",
        "_foldjet_noise.fill(count, aug, q_buf, tr_chunk, noise_chunk)\n",
    ),
)

#: The sampler's own position in the run: the pipeline step (a ``Predict.run``) and the
#: call within it. Both are functions of the run, never of how many designs it asks for.
_sampler_position = {"step": -1, "call": 0}

#: Called (no arguments) when a sampler call starts drawing, i.e. its graph replays are about to fill the card: work another
#: lane process holds back so as not to compete with the design step's own start goes on the card from here.
SAMPLER_HOOKS: list[Any] = []


class _SamplerNoise:
    """One sampler call's noise: row ``j`` of sample ``call * multiplicity + j`` has its own generator.

    :func:`foldjet.runtime.utils.seed.sample_generator` of ``(derive(run seed, "boltzgen", step), index)``:
    a row is a function of the run's ``--seed``, the pipeline step and the sample's index in
    it, so design ``i`` draws the same noise whatever the design count. A chunk is one ``randn``
    per row (quaternion, translation and atom noise side by side), not three per step.
    """

    def __init__(self, multiplicity: int, shape: tuple[int, ...], device: Any) -> None:
        position = _sampler_position
        seed = seeding.derive(_run_seed(), "boltzgen", position["step"])
        first = position["call"] * multiplicity
        position["call"] += 1
        self.shape, self.multiplicity, self.device = shape, multiplicity, device
        self.rows = [
            seeding.sample_generator(seed, first + j, device) for j in range(shape[0])
        ]
        for hook in SAMPLER_HOOKS:
            hook()

    def initial(self) -> torch.Tensor:
        return torch.stack(
            [
                torch.randn(self.shape[1:], generator=g, device=self.device)
                for g in self.rows
            ]
        )

    def fill(
        self, count: int, aug: bool, q_buf: Any, tr_chunk: Any, noise_chunk: Any
    ) -> None:
        atoms = self.shape[1] * 3
        for j, generator in enumerate(self.rows):
            draw = torch.randn(
                (count, 7 + atoms), generator=generator, device=self.device
            )
            noise_chunk[:count, j] = draw[:, 7:].reshape(count, self.shape[1], 3)
            if aug and j < self.multiplicity:
                q_buf[:count, j] = draw[:, :4]
                tr_chunk[:count, j] = draw[:, 4:7].reshape(count, 1, 3)


@contextlib.contextmanager
def seeded_sampler_noise() -> Iterator[None]:
    """The sampler's noise from per-sample generators (:class:`_SamplerNoise`), drawn once per chunk.

    Upstream's ``AtomDiffusion._sample_fast_graph`` draws from the global generator, three
    ``randn`` launches per step between graph replays. Its method is re-compiled from its own
    source with those three places swapped (:data:`_NOISE_SWAPS`); a release in which any of
    them is not found is left alone. ``runtime.off=batchednoise`` leaves upstream's.
    """
    import inspect
    import textwrap

    from boltzgen.model.modules import diffusion as released
    from boltzgen.task.predict import predict as predicted
    from foldjet.models.design.generation.driver import switched_off

    cls = released.AtomDiffusion
    inner, run = cls._sample_fast_graph, predicted.Predict.run
    lines = textwrap.dedent(inspect.getsource(inner)).splitlines(keepends=True)
    text = "".join(lines)
    ok = not switched_off("batchednoise")
    for old, new in _NOISE_SWAPS:
        first = old.splitlines()[0]
        at = next((x for x in lines if x.strip() == first.strip()), None)
        if at is None:
            ok = False
            break
        pad = at[: len(at) - len(at.lstrip())]
        old_text = textwrap.indent(old, pad)
        if text.count(old_text) != 1:
            ok = False
            break
        text = text.replace(old_text, textwrap.indent(new, pad))
    if not ok:
        yield
        return
    scope = dict(released.__dict__)
    scope["_foldjet_sampler_noise"] = _SamplerNoise
    exec(compile(text, released.__file__, "exec"), scope)  # noqa: S102 -- upstream's own source, three draws swapped
    patched = scope["_sample_fast_graph"]

    def predict_run(self, *args, **kwargs):
        _sampler_position["step"] += 1
        _sampler_position["call"] = 0
        return run(self, *args, **kwargs)

    cls._sample_fast_graph = patched
    predicted.Predict.run = predict_run
    try:
        yield
    finally:
        cls._sample_fast_graph = inner
        predicted.Predict.run = run
        _sampler_position.update(step=-1, call=0)


@contextlib.contextmanager
def item_scoped_rng() -> Iterator[None]:
    """The featuriser's unseeded ``default_rng`` calls numbered per dataset item, not per process.

    The driver makes the featuriser's unseeded numpy generator a function of the seed by the call's
    ordinal in the process, and a run of 20 designs makes a different number of calls before
    item 1 than a run of 30, so item 1 -- its binder length, its crop -- was not the same
    design. Each item's ``__getitem__`` now runs in :func:`foldjet.runtime.utils.seed.rng_scope` of
    its index, so its draws are a function of the seed and the index only.
    Sample i is then the same design under a different design count only while it falls in the same
    stage of upstream's own schedules: the design config's step_scale / noise_scale periods and the
    checkpoint split are fractions of the item count (``total_samples``), so item i of 20 and of 30 meet
    different step scales. With ``--step_scale/--noise_scale`` fixed and one checkpoint, 20 vs 30 designs
    are byte-equal.
    ``runtime.off=itemrng`` leaves the process-wide ordinal.
    """
    from boltzgen.task.predict import data_from_generated as generated
    from boltzgen.task.predict import data_from_yaml as yaml_data
    from foldjet.models.design.generation.driver import switched_off

    if switched_off("itemrng"):
        yield
        return
    patched = []
    for cls in (yaml_data.PredictionDataset, generated.FromGeneratedDataset):
        inner = cls.__getitem__

        def getitem(self, idx, _inner=inner):
            import torch.utils.data as data

            from foldjet.models.design.models.boltzgen import lanes

            idx, scope = lanes.item_map(
                self, int(idx)
            )  # a stage-pipeline lane's item -> the command's own item
            seed = seeding.derive(_run_seed(), "item", scope)
            if (
                data.get_worker_info() is not None
            ):  # a worker's generators are its own: seed them for this item
                seeding.seed_all(seed)
                with seeding.rng_scope("item", scope):
                    return _inner(self, idx)
            with (
                seeding.seed_context(seed),
                seeding.rng_scope("item", scope),
            ):  # the parent's streams are put back
                return _inner(self, idx)

        patched.append((cls, inner))
        cls.__getitem__ = getitem
    try:
        yield
    finally:
        for cls, inner in patched:
            cls.__getitem__ = inner


def _step_checkpoints(output: Any, *, after_first: bool = False) -> list[str]:
    """The checkpoint files the steps of a configured run will load, in step order (from its ``steps.yaml``);
    ``after_first``: only those no step before the second reads.
    """
    import pathlib

    import yaml

    root = pathlib.Path(output)
    found: list[str] = []
    firsts: list[str] = []
    try:
        steps = yaml.safe_load((root / "steps.yaml").read_text())["steps"]
        for index, step in enumerate(steps):
            config = yaml.safe_load((root / step["config_file"]).read_text()) or {}
            listed = [config.get("checkpoint")]
            override = config.get("override") or {}
            for entry in (override.get("checkpoints") or {}).get(
                "checkpoint_list"
            ) or []:
                listed.append(((entry or {}).get("checkpoint") or {}).get("path"))
            here = [
                str(p)
                for p in listed
                if p
                and str(p).endswith((".ckpt", ".pt"))
                and pathlib.Path(str(p)).is_file()
            ]
            if after_first and index == 0:
                firsts += here
            else:
                found += here
        found = [p for p in found if p not in firsts]
    except Exception:  # noqa: BLE001 -- a read-ahead is a hint: no manifest, no read-ahead
        return []
    return list(dict.fromkeys(found))


@contextlib.contextmanager
def checkpoint_read_ahead() -> Iterator[None]:
    """Read every step's checkpoint file into the page cache while the first step runs.

    A step builds its model from a checkpoint it reads when it starts (3.2 s of the folding step's
    first seconds with the file cold, 100 designs), while the GPU waits. The command's later
    checkpoints are read here on a thread (plain reads: no GIL, no unpickling, nothing the model
    sees) during the earlier steps. ``runtime.off=readahead`` leaves it.
    """
    from boltzgen.cli import boltzgen as cli
    from foldjet.models.design.generation.driver import switched_off

    if switched_off("readahead") or not hasattr(cli, "execute_command"):
        yield
        return
    execute = cli.execute_command

    stage_on_card = (
        "gpuckpt" in get_config().design.boltzgen.opt_in
    )  # opt-in: no net gain measured (folding -1.3 s, design step +1-2 s)

    def read_all(paths: list[str]) -> None:
        for path in paths:
            if path in _STAGED:
                _stage_checkpoint(path)
                continue
            with open(path, "rb", buffering=0) as handle:
                while handle.read(16 << 20):
                    pass

    def execute_command(args: Any) -> Any:
        import threading

        paths = _step_checkpoints(args.output)
        if stage_on_card:  # the first step loads its own: it would wait for the thread, which is no faster than itself
            later = _step_checkpoints(args.output, after_first=True)
            for path in later:
                if path.endswith(".ckpt"):
                    _STAGED.setdefault(path, _StagedCheckpoint())
        else:
            later = []
        paths = [*(p for p in paths if p not in later), *later]
        if paths:
            threading.Thread(
                target=read_all, args=(paths,), daemon=True, name="foldjet-read-ahead"
            ).start()
        return execute(args)

    cli.execute_command = execute_command
    try:
        yield
    finally:
        cli.execute_command = execute
        _STAGED.clear()


class _StagedCheckpoint:
    """A checkpoint whose weights a thread is putting on the card (``ready`` is set when it is done, whatever came of it)."""

    def __init__(self) -> None:
        import threading

        self.ready = threading.Event()
        self.checkpoint: dict[str, Any] | None = None


#: Checkpoints being / done being put on the card by :func:`checkpoint_read_ahead`, by path.
_STAGED: dict[str, _StagedCheckpoint] = {}


def _stage_checkpoint(path: str) -> None:
    """Load ``path`` (memory-mapped) and copy its ``state_dict`` to the card on a side stream, for the step that will load it.

    A step builds its model from ``torch.load(path, mmap=True)`` and then moves it to the card (1.0-1.4 s of host copies out of
    the mapping per step, the card idle); the consumer (:func:`_fast_infer_io`) gets this checkpoint with the weights already
    there, as a copy, and the model upstream builds from it (``Boltz._try_fast_meta_load`` follows the device of the weights)
    never moves.
    """
    entry = _STAGED.setdefault(path, _StagedCheckpoint())
    try:
        raw = torch.serialization.load(
            path, map_location="cpu", mmap=True, weights_only=False
        )
        state = raw.get("state_dict") if isinstance(raw, dict) else None
        if isinstance(state, dict) and torch.cuda.is_available():
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                moved = {
                    k: v.to("cuda") if isinstance(v, torch.Tensor) else v
                    for k, v in state.items()
                }
            stream.synchronize()
            raw["state_dict"] = moved
            entry.checkpoint = raw
    except Exception:  # noqa: BLE001, S110 -- a staging is a hint: the step loads the file itself
        pass
    finally:
        entry.ready.set()


def _staged_copy(path: str) -> dict[str, Any] | None:
    """The checkpoint :func:`_stage_checkpoint` put on the card for ``path`` as a fresh copy (weights cloned on the card; the
    rest deep-copied, upstream edits it), waiting for a staging in progress; None when there is none.
    """
    import copy

    entry = _STAGED.get(path)
    if entry is None:
        return None
    entry.ready.wait()
    raw = entry.checkpoint
    if raw is None:
        return None
    out = {k: copy.deepcopy(v) for k, v in raw.items() if k != "state_dict"}
    out["state_dict"] = {
        k: v.clone() if isinstance(v, torch.Tensor) else v
        for k, v in raw["state_dict"].items()
    }
    return out


@contextlib.contextmanager
def _fast_infer_io() -> Iterator[None]:
    """Memoize ``load_canonicals`` across pipeline steps and enable ``mmap=True`` on checkpoint loads.

    BoltzGen's 5-step pipeline initializes ``FromGeneratedDataModule`` repeatedly
    (up to 5+ times across inverse_folding, folding, design_folding, and analysis),
    re-reading the canonical CCD molecule pickles from disk each time, and loads
    multi-GB checkpoints via ``torch.load(..., map_location="cpu")`` without ``mmap``.
    """
    from boltzgen.data import mol as mol_mod
    from boltzgen.task.predict import data_from_generated as gen_mod
    from boltzgen.task.predict import data_from_yaml as yaml_mod

    orig_canon = mol_mod.load_canonicals
    orig_gen_canon = getattr(gen_mod, "load_canonicals", None)
    orig_yaml_canon = getattr(yaml_mod, "load_canonicals", None)
    orig_load = torch.load
    canon_cache: dict[str, Any] = {}

    def cached_canonicals(moldir: Any) -> Any:
        key = str(moldir)
        hit = canon_cache.get(key)
        if hit is None:
            hit = orig_canon(moldir)
            canon_cache[key] = hit
        return hit

    def fast_load(f: Any, *args: Any, **kwargs: Any) -> Any:
        if _STAGED and isinstance(f, (str, os.PathLike)):
            staged = _staged_copy(os.fspath(f))
            if staged is not None:
                return staged
        if "mmap" not in kwargs and isinstance(f, (str, os.PathLike)):
            try:
                return orig_load(f, *args, mmap=True, **kwargs)
            except Exception:  # noqa: BLE001, S110
                pass
        return orig_load(f, *args, **kwargs)

    mol_mod.load_canonicals = cached_canonicals
    if orig_gen_canon is not None:
        gen_mod.load_canonicals = cached_canonicals
    if orig_yaml_canon is not None:
        yaml_mod.load_canonicals = cached_canonicals
    torch.load = fast_load
    try:
        yield
    finally:
        mol_mod.load_canonicals = orig_canon
        if orig_gen_canon is not None:
            gen_mod.load_canonicals = orig_gen_canon
        if orig_yaml_canon is not None:
            yaml_mod.load_canonicals = orig_yaml_canon
        torch.load = orig_load


@contextlib.contextmanager
def resident_models() -> Iterator[None]:
    """Leave a model on the card between the steps of one command.

    Lightning's strategy moves the module to the host when a step ends (``Strategy.teardown``: ``.cpu()``, 0.8-1.2 s of
    device-to-host copies with the card idle) and back at the start of the next (``model_to_device``: ``.to(cuda)``). Upstream's
    ``Boltz._apply`` drops every cached packed weight and CUDA graph on each of those moves, so the refold after the fold re-packed
    and re-captured everything it had just built. Here a module whose parameters are already on the strategy's device is not
    moved at either end; the weights are the same tensors the whole command, which is what upstream's own cross-step model cache
    assumes. ``runtime.off=residentmodels`` leaves upstream's.
    """
    from foldjet.models.design.generation.driver import switched_off

    if switched_off("residentmodels"):
        yield
        return
    from pytorch_lightning.strategies import single_device, strategy

    to_device = single_device.SingleDeviceStrategy.model_to_device
    teardown = strategy.Strategy.teardown

    def model_to_device(self) -> None:
        module = self.model
        root = self.root_device
        if module is not None and all(p.device == root for p in module.parameters()):
            return
        to_device(self)

    def kept_teardown(self) -> None:
        module = self.lightning_module
        on_card = module is not None and all(
            p.device.type == "cuda" for p in module.parameters()
        )
        if not on_card:
            teardown(self)
            return
        strategy._optimizers_to_device(self.optimizers, torch.device("cpu"))
        self.precision_plugin.teardown()
        # the accelerator's own teardown is the cuBLAS workspaces and ``torch.cuda.empty_cache()``: a ``cudaFree`` of every cached
        # block with the card waiting (0.4-0.5 s at the end of every step, measured); the next step reuses the cached blocks
        if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
            torch._C._cuda_clearCublasWorkspaces()
        self.checkpoint_io.teardown()

    single_device.SingleDeviceStrategy.model_to_device = model_to_device
    strategy.Strategy.teardown = kept_teardown
    try:
        yield
    finally:
        single_device.SingleDeviceStrategy.model_to_device = to_device
        strategy.Strategy.teardown = teardown


@contextlib.contextmanager
def connected_models(
    *,
    backend: str = "auto",
    parts: Sequence[str] | None = None,
    graphs: bool = True,
    workers: int | str = "auto",
) -> Iterator[list[dict[str, int]]]:
    """Connect (:func:`connect`) every BoltzGen model a run builds, as it is first used.

    Upstream's pipeline builds its ``Boltz`` modules itself (a design run loads two
    checkpoints), so there is no model to hand :func:`connect` before the run: this
    puts the engine's stacks on each one at its first call and takes them off again at
    the end. Yields the list the moves are appended to, one entry per model.

    ``workers``: :func:`chosen_workers` for the prediction dataloader (default
    ``"auto"``), ``"upstream"`` to leave upstream's ``--num_workers`` alone.
    """
    from foldjet.data.structure import compat
    from foldjet.models.design.models.boltzgen import handoff as stage_handoff
    from foldjet.models.design.models.boltzgen import lanes as stage_lanes

    compat.install("boltzgen")
    from boltzgen.model.models import boltz as released

    start = len(_PACKED)
    _RUN.clear()
    with (
        cached_artifacts(),
        stat_first_triton_cache(),
        _fast_infer_io(),
        warmed_imports(),
        chosen_workers(workers),
        background_writers(),
        item_scoped_rng(),
        checkpoint_read_ahead(),
        early_analysis(),
        resident_models(),
        seeded_sampler_noise(),
        stage_lanes.patches(),
        stage_handoff.patches(),
        batched_inverse_folding(),
        connector.on_first_use(
            released.Boltz,
            lambda model: sampler_base.announced(
                "boltzgen",
                connect(model, backend=backend, parts=parts, graphs=graphs),
                lambda: backend_for_this_gpu() if backend == "auto" else backend,
                detail="engine Pairformer blocks",
            ),
        ) as moved,
    ):
        try:
            yield moved
        finally:
            del _PACKED[start:]


# Running upstream's own CLI with these stacks connected is not BoltzGen's own
# statement -- PXDesign and RFD4-Proteina reduce to the same six -- so it is
# `foldjet.models.design.generation`, over the BOLTZGEN row of its spec.
