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
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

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


def _prefixed(prefix: str, leaves: Mapping[str, str], ours: str) -> dict[str, str]:
    return {f"{prefix}.{k}": f"{ours}.{v}" for k, v in leaves.items()}


#: A ``PairformerNoSeqLayer``'s leaves -> the engine ``PairformerBlock``'s.
PAIR_BLOCK: dict[str, str] = {
    **_prefixed("tri_mul_out", _TRIMUL, "tri_multi_outgoing"),
    **_prefixed("tri_mul_in", _TRIMUL, "tri_multi_incoming"),
    **_prefixed("tri_att_start", _TRIATTN, "tri_atten_starting"),
    **_prefixed("tri_att_end", _TRIATTN, "tri_atten_ending"),
    **_prefixed("transition_z", _TRANSITION, "transition_pair"),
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
    **_prefixed("transition_s", _TRANSITION, "single_transition"),
}

#: CUDA capability -> the engine backend of these blocks. The same table the PXDesign
#: and RFD4 connectors keep: the cards the blocks were measured on.
_BACKENDS = {(9, 0): "cuda", (12, 0): "triton"}

#: Tokens are padded up to a multiple of this before a kernel backend's blocks (the
#: H100 triangle attention runs whole tiles of 16 rows; the design bucket is 64).
BUCKET = 64

#: The engine backends whose kernels compute in bfloat16; on them the whole block is
#: bf16 and the outputs are cast back to the dtypes upstream handed in. The pair track
#: is bf16 upstream too (its trunk is a bf16 autocast region that keeps only the
#: residual in fp32), but the SINGLE track is not: upstream runs it under
#: ``autocast(enabled=False)`` in fp32, and the engine's H100 block has no mixed
#: schedule -- its triangle multiplications are bf16 by policy and its
#: ``AttentionPairBias`` takes bf16 activations or fp32 ones with fp32 parameters, not
#: one of each. So a kernel backend moves the single track to bf16 as well; see
#: ``docs/guides/DESIGN.md`` for what that costs.
_BF16_BACKENDS = ("cuda", "triton", "anthropic")


def backend_for_this_gpu() -> str:
    """The engine backend measured for the visible card (H100, RTX 5090)."""
    if not torch.cuda.is_available():
        msg = "the engine pairformer blocks need a CUDA GPU"
        raise ValueError(msg)
    capability = torch.cuda.get_device_capability()
    if capability not in _BACKENDS:
        msg = (
            f"no engine pairformer for CUDA capability {capability} "
            "(supported: H100, RTX 5090)"
        )
        raise ValueError(msg)
    return _BACKENDS[capability]


def _put(block: torch.nn.Module, name: str, source: torch.Tensor) -> None:
    """Hang ``source`` on ``block`` at the dotted parameter path ``name``."""
    owner, _, leaf = name.rpartition(".")
    target = block.get_parameter(name)
    if source.shape != target.shape:
        msg = (
            f"{name}: upstream's {tuple(source.shape)} against the engine's "
            f"{tuple(target.shape)}"
        )
        raise ValueError(msg)
    block.get_submodule(owner)._parameters[leaf] = source  # noqa: SLF001


def _tie(
    stack: torch.nn.Module,
    layers: Sequence[torch.nn.Module],
    leaves: Mapping[str, str],
    absorbed: Sequence[str],
    what: str,
) -> None:
    """Make every parameter of ``stack``'s blocks upstream's own (no copy).

    The stack comes from :func:`_on_meta`, so every one of its parameters is a meta
    tensor until this replaces it. The fused ``[left | right]`` projections become two
    contiguous views of upstream's weight, which share its storage.
    """
    for index, layer in enumerate(layers):
        theirs = dict(layer.named_parameters())
        ours = stack.pairformer_blocks[index]
        named = set(dict(ours.named_parameters()))
        known = set(leaves) | set(PAIR_BLOCK_FUSED) | set(absorbed)
        if set(theirs) != known:
            unknown = sorted(set(theirs) - known)
            missing = sorted(known - set(theirs))
            msg = (
                f"block {index} is not BoltzGen's {what} block: "
                f"unmapped {unknown}, absent {missing}"
            )
            raise KeyError(msg)
        wanted = set(leaves.values()) | {
            side for pair in PAIR_BLOCK_FUSED.values() for side in pair
        }
        if named != wanted:
            msg = (
                f"the engine {what} block has leaves the map does not name: "
                f"{sorted(named - wanted)}"
            )
            raise KeyError(msg)
        for their_name, our_name in leaves.items():
            _put(ours, our_name, theirs[their_name])
        for their_name, (left, right) in PAIR_BLOCK_FUSED.items():
            weight = theirs[their_name]
            half = weight.shape[0] // 2
            if 2 * half != weight.shape[0]:
                msg = f"block {index} {their_name} is not a fused [left | right]"
                raise ValueError(msg)
            _put(ours, left, weight[:half])
            _put(ours, right, weight[half:])


def _on_meta(build):  # noqa: ANN001, ANN202
    """Build a stack whose tensors are all meta, for :func:`_tie` to replace.

    The blocks are only a place to hang upstream's parameters; drawing 64 blocks of
    them to throw away costs seconds. Built on the meta device there is nothing to
    draw.
    """
    with torch.device("meta"):
        return build()


def _real(stack: torch.nn.Module, what: str) -> torch.nn.Module:
    """``stack`` once :func:`_tie` has run: nothing of it may be left on meta."""
    left = [
        name
        for name, tensor in (*stack.named_parameters(), *stack.named_buffers())
        if tensor.device.type == "meta"
    ]
    if left:
        msg = f"the engine {what} stack kept nothing for {left}"
        raise ValueError(msg)
    return stack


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
        p_drop=0.0,  # inference: upstream's eval path applies no dropout
        **widths,
    )
    if single:
        config.d_single = int(first.pre_norm_s.weight.shape[0])
        config.n_head_single = int(first.num_heads)
        config.single_transition_n = int(
            first.transition_s.fc1.weight.shape[0]
        ) // config.d_single
    what = "pairformer" if single else "pair-only pairformer"
    stack = _on_meta(
        lambda: Pairformer(
            config, backend=backend_for_this_gpu() if backend == "auto" else backend
        )
    )
    _tie(
        stack,
        layers,
        FULL_BLOCK if single else PAIR_BLOCK,
        ABSORBED if single else (),
        what,
    )
    # upstream's mode, not nn.Module's default: a training stack applies the engine's
    # dropout and is never replayed from a graph (:func:`_capturable`)
    stack.train(module.training)
    return _real(stack, what)


def _mask(pair_mask: torch.Tensor) -> torch.Tensor:
    """Upstream's ``[B, L, L]`` pair mask as the engine's ``[B, L]`` bool residue mask.

    Upstream builds it as the outer product of the token pad mask, so its diagonal is
    the residue mask; a pair mask that is not such an outer product is refused rather
    than squeezed.
    """
    residue = pair_mask.diagonal(dim1=-2, dim2=-1) > 0
    outer = residue[:, :, None] & residue[:, None, :]
    if not torch.equal(outer, pair_mask > 0):
        msg = (
            "the engine blocks take a [B, L] residue mask; this call's pair mask "
            f"{tuple(pair_mask.shape)} is not the outer product of one"
        )
        raise ValueError(msg)
    return residue


def _prepare(
    stack: torch.nn.Module, pair: torch.Tensor, residue: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """The pair and the residue mask as the stack's backend wants them, and the pad.

    A kernel backend takes a bf16 pair and whole tiles of rows, so the pair is cast
    and both are padded up to :data:`BUCKET`; the padding is masked out of every
    update's keys, as the folding path masks its buckets. The ``pytorch`` backend
    takes the call as it comes.
    """
    if stack.backend == "pytorch":
        return pair, residue, 0
    if stack.backend in _BF16_BACKENDS:
        pair = pair.to(torch.bfloat16)
    pad = -pair.shape[1] % BUCKET
    if pad:
        pair = torch.nn.functional.pad(pair, (0, 0, 0, pad, 0, pad))
        residue = torch.nn.functional.pad(residue, (0, pad))
    return pair, residue, pad


#: How many captured shapes a connected stack keeps (upstream keeps 2 of its own).
MAX_GRAPHS = 2

#: How often a shape must come round before it is worth the capture.
CAPTURE_AFTER = 2

#: Warm-up calls on the capture stream before the capture itself.
_WARMUPS = 3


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
        #: Why the graphs are off, once a capture has failed (falsy while they are on).
        self.off: str = ""
        self.stream: torch.cuda.Stream | None = None

    def __repr__(self) -> str:
        state = f"off ({self.off})" if self.off else f"{len(self.graphs)} captured"
        return f"<{type(self).__name__} {state}, {len(self.hits)} shapes seen>"

    @staticmethod
    def _key(args: Sequence[torch.Tensor]) -> tuple:
        return tuple((tuple(a.shape), a.dtype) for a in args)

    def __call__(self, *args: torch.Tensor):  # noqa: ANN204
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
        try:
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                for _ in range(_WARMUPS):
                    self.stack(*statics)
            torch.cuda.current_stream().wait_stream(self.stream)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.stream):
                out = self.stack(*statics)
        except (RuntimeError, torch.cuda.OutOfMemoryError) as exc:
            # eager from here: a replay is an optimisation, never the arithmetic
            self.off = f"{type(exc).__name__}: {exc}"
            return None
        while len(self.order) >= MAX_GRAPHS:
            self.graphs.pop(self.order.pop(0), None)
        entry = (graph, statics, out)
        self.graphs[key] = entry
        self.order.append(key)
        return entry


def _runner(stack: torch.nn.Module, *, graphs: bool):  # noqa: ANN202
    """The stack, or on a kernel backend with ``graphs`` a :class:`_Graphed` of it."""
    if graphs and stack.backend != "pytorch":
        return _Graphed(stack)
    return stack


def _engine_pair_forward(
    stack: torch.nn.Module, upstream: torch.nn.Module, *, graphs: bool = True
):
    """Upstream's ``PairformerNoSeqModule.forward(z, pair_mask, ...)`` on the stack."""
    run = _runner(stack, graphs=graphs)

    def forward(z, pair_mask, *args, **kwargs):  # noqa: ANN001, ANN202
        del args, kwargs  # the chunk size and the kernel flag are the torch path's
        length, dtype = z.shape[1], z.dtype
        pair, residue, _ = _prepare(stack, z, _mask(pair_mask))
        return run(pair.contiguous(), residue.contiguous())[
            :, :length, :length
        ].to(dtype)

    del upstream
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

    def forward(s, z, mask, pair_mask, *args, **kwargs):  # noqa: ANN001, ANN202
        del args, kwargs
        residue = _mask(pair_mask)
        if not torch.equal(residue, mask > 0):
            msg = "the single mask and the pair mask disagree"
            raise ValueError(msg)
        length, dtype = z.shape[1], z.dtype
        pair, residue, pad = _prepare(stack, z, residue)
        # upstream's single track is fp32; a kernel backend's is the pair's dtype
        single = s.to(torch.float32 if stack.backend == "pytorch" else pair.dtype)
        if pad:
            single = torch.nn.functional.pad(single, (0, 0, 0, pad))
        pair, single = run(
            pair.contiguous(), residue.contiguous(), single.contiguous()
        )
        return single[:, :length].float(), pair[:, :length, :length].to(dtype)

    del upstream
    # the stack and its graph cache, for a caller that wants to look at them
    forward.engine_stack, forward.engine_runner = stack, run
    return forward


#: The stacks :func:`connect` moves: ``name -> (the path under the model, the
#: forward)``.
_PARTS = (
    ("token_distance", ("token_distance_module", "pairformer"), _engine_pair_forward),
    ("trunk", ("pairformer_module",), _engine_forward),
)

#: The names :func:`connect` takes.
PARTS = tuple(name for name, *_ in _PARTS)


@contextlib.contextmanager
def connect(
    model: torch.nn.Module,
    *,
    backend: str = "auto",
    parts: Sequence[str] | None = None,
    graphs: bool = True,
) -> Iterator[dict[str, int]]:
    """Run ``model``'s Pairformer stacks on the engine for the duration.

    ``model``: BoltzGen's ``Boltz`` LightningModule. ``parts``: which of :data:`PARTS`
    to move (all of them by default). ``graphs``: replay a kernel backend's stack from
    a CUDA graph once a shape repeats (:class:`_Graphed`; most of the saving is there).
    Yields ``{part: blocks moved}``. The module objects stay upstream's (their
    parameters, their place in the model): only the ``forward`` the trunk calls is the
    engine's, so upstream's embedder, MSA module, recycling and diffusion sampler are
    untouched.
    """
    wanted = set(PARTS) if parts is None else set(parts)
    unknown = sorted(wanted - set(PARTS))
    if unknown:
        msg = f"BoltzGen has no part {unknown}; known: {list(PARTS)}"
        raise ValueError(msg)
    moved: dict[str, int] = {}
    restore: list[tuple[torch.nn.Module, object]] = []
    try:
        for name, path, wrap in _PARTS:
            if name not in wanted:
                continue
            module: torch.nn.Module | None = model
            for step in path:
                module = getattr(module, step, None)
                if module is None:
                    break
            if module is None or not list(getattr(module, "layers", ())):
                continue  # a release that does not build this stack
            stack = engine_pairformer(module, backend=backend)
            restore.append((module, module.forward))
            module.forward = wrap(stack, module, graphs=graphs)
            moved[name] = len(stack.pairformer_blocks)
        yield moved
    finally:
        for module, original in restore:
            module.forward = original


@contextlib.contextmanager
def connected_models(
    *,
    backend: str = "auto",
    parts: Sequence[str] | None = None,
    graphs: bool = True,
) -> Iterator[list[dict[str, int]]]:
    """Connect (:func:`connect`) every BoltzGen model a run builds, as it is first used.

    Upstream's pipeline builds its ``Boltz`` modules itself (a design run loads two
    checkpoints), so there is no model to hand :func:`connect` before the run: this
    puts the engine's stacks on each one at its first call and takes them off again at
    the end. Yields the list the moves are appended to, one entry per model.
    """
    from boltzgen.model.models import boltz as released

    inner = released.Boltz.forward
    moves: list[dict[str, int]] = []
    seen: set[int] = set()
    held = contextlib.ExitStack()

    def forward(self, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        if id(self) not in seen:
            seen.add(id(self))
            moves.append(
                held.enter_context(
                    connect(self, backend=backend, parts=parts, graphs=graphs)
                )
            )
        return inner(self, *args, **kwargs)

    released.Boltz.forward = forward
    try:
        with held:
            yield moves
    finally:
        released.Boltz.forward = inner


def design(argv: Sequence[str], *, backend: str = "auto") -> list[dict[str, int]]:
    """Run upstream's ``boltzgen`` CLI with ``argv``, its Pairformers on the engine.

    ``argv``: upstream's own arguments (``run``, ``--output``, ``--num_designs`` ...),
    which this neither reads nor rewrites, so a release's options stay its own.
    Returns what :func:`connected_models` moved.
    """
    import sys  # noqa: PLC0415

    from boltzgen.cli.boltzgen import main  # noqa: PLC0415

    held = sys.argv
    sys.argv = ["boltzgen", *argv]
    try:
        with connected_models(backend=backend) as moves:
            main()
    finally:
        sys.argv = held
    return moves
