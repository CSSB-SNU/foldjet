"""ef2inv (ESMFold2 binder design, the Biohub ``esm`` cookbook, MIT) on the engine.

ef2inv designs a binder by **gradient descent on a soft sequence**: every step folds
the target-plus-binder complex with ESMFold2-Experimental, reads a loss off the
distogram and back-propagates it into ``res_type_soft``. Upstream's own forward says
so -- ``torch.set_grad_enabled(res_type_soft is not None)`` opens the trunk region,
and ``FoldingTrunk.forward`` wraps every block in ``torch.utils.checkpoint`` exactly
when ``torch.is_grad_enabled()``. A connector with only a forward is useless here.

The trunk is the step. Measured on an H100 at a 210-token complex (a 150-residue
target and a 60-mer binder, the Fast family's 24 ``PairUpdateBlock`` at ``d_pair``
256), one design step is 358 ms on upstream's own best settings
(``set_chunk_size(None)`` + ``set_kernel_backend("cuequivariance")``), and the
trunk's forward and backward are about 90 % of it; the embedder, the one-step
diffusion sample and the confidence head are no-grad and together under 11 %.

ESMFold2's trunk block is a pair-only Pairformer block with **no triangle attention
and no single track** (``tri_mul_out``, ``tri_mul_in``, ``pair_transition``), which
the engine has as :class:`~foldjet_engine.modules.pairformer.PairformerBlock` with
``use_triangle_attention=False`` and ``d_single=0``:

* the two triangle multiplications on ``TriangleMultiplication(model="esmfold2")``
  at ``d_pair = d_hidden = 256`` -- upstream's ``latent_channels`` IS its
  ``input_channels``, not AF3's 128, and that width is what the H100 TriMul kernel
  has to take (:data:`GRANULE`);
* the pair transition on ``Transition(256, n=4)`` (LayerNorm + SwiGLU, no biases),
  upstream's packed ``w12`` split into the engine's ``expand_a`` / ``expand_b``.

Nothing is copied: every engine leaf is upstream's own ``Parameter``, or a contiguous
row view of one where upstream packs several projections into one matrix
(``proj_bundle``'s four quarters, ``w12``'s two halves), so the release's storage is
what runs. :func:`connect` only replaces ``FoldingTrunk.forward`` and restores it at
exit, so upstream's design loop, its loss, its sampler and its output files are
untouched.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

#: One triangle multiplication's leaves that map one-to-one (ESMFold2's
#: ``TriangleMultiplicativeBlock`` -> the engine's ``TriangleMultiplication``).
#: ``norm_start`` is the input LayerNorm, ``norm_mix`` the one over the contraction
#: (width ``latent_channels``), ``proj_emit`` the output projection and ``proj_gate``
#: the output gate.
_TRIMUL = {
    "norm_start.weight": "ln_pair.weight",
    "norm_start.bias": "ln_pair.bias",
    "norm_mix.weight": "ln_out.weight",
    "norm_mix.bias": "ln_out.bias",
    "proj_emit.weight": "to_out.weight",
    "proj_gate.weight": "to_gate.weight",
}

#: ESMFold2 packs the whole front of the triangle multiplication into one
#: ``Linear(c, 4c)``: ``bundled.split(2c)`` is ``(signal, gate_logits)`` and each of
#: those ``chunk(2)`` into the left and the right stream. So the four quarters of
#: ``proj_bundle``, in rows, are ``left``, ``right``, ``left_gate``, ``right_gate``
#: -- the engine's four separate ``Linear(c, c)``, each a contiguous row view of
#: upstream's weight.
_TRIMUL_QUARTERS = (
    "to_left.weight",
    "to_right.weight",
    "to_left_gate.weight",
    "to_right_gate.weight",
)

#: The pair transition's leaves. ``ffn.w12`` is the packed
#: ``[silu half | gate half]`` of upstream's SwiGLU (``silu(x1) * x2``), which is the
#: engine's ``expand_a`` / ``expand_b``.
_TRANSITION = {
    "norm.weight": "ln_in.weight",
    "norm.bias": "ln_in.bias",
    "ffn.w3.weight": "squeeze.weight",
}

_TRANSITION_HALVES = ("expand_a.weight", "expand_b.weight")


def _prefixed(prefix: str, leaves: Mapping[str, str], ours: str) -> dict[str, str]:
    return {f"{prefix}.{k}": f"{ours}.{v}" for k, v in leaves.items()}


#: A ``PairUpdateBlock``'s one-to-one leaves -> the engine ``PairformerBlock``'s. The
#: two triangle multiplications sit under the ``_engine`` attribute of upstream's thin
#: wrapper.
BLOCK: dict[str, str] = {
    **_prefixed("tri_mul_out._engine", _TRIMUL, "tri_multi_outgoing"),
    **_prefixed("tri_mul_in._engine", _TRIMUL, "tri_multi_incoming"),
    **_prefixed("pair_transition", _TRANSITION, "transition_pair"),
}

#: ``theirs -> (ours, ...)`` for the packed projections: the four quarters of each
#: ``proj_bundle`` and the two halves of ``w12``, in upstream's own order.
BLOCK_PACKED: dict[str, tuple[str, ...]] = {
    "tri_mul_out._engine.proj_bundle.weight": tuple(
        f"tri_multi_outgoing.{name}" for name in _TRIMUL_QUARTERS
    ),
    "tri_mul_in._engine.proj_bundle.weight": tuple(
        f"tri_multi_incoming.{name}" for name in _TRIMUL_QUARTERS
    ),
    "pair_transition.ffn.w12.weight": tuple(
        f"transition_pair.{name}" for name in _TRANSITION_HALVES
    ),
}

#: CUDA capability -> the engine backend of these blocks. The same table the PXDesign,
#: BoltzGen and RFD4 connectors keep: the cards the blocks were measured on.
_BACKENDS = {(9, 0): "cuda", (12, 0): "triton"}

#: The design bucket: tokens are padded up to a multiple of this before the blocks.
BUCKET = 64

#: What a GRAD-ENABLED call is padded to instead. The H100 TriMul training path at
#: ``d_pair = d_hidden = 256`` is the Hopper port of the B200 algorithm, whose
#: training lengths are the multiples of 128 (``trimul_h100.TRAINING_GRANULE``); at
#: 64, 192 or 320 tokens it refuses the call by name and the block raises rather than
#: quietly running something else. Inference has no such granule (any ``L >= 16`` is
#: served), so a no-grad call keeps the design bucket. Measured, not read:
#: ``tests/design/test_ef2inv.py::test_grad_route_needs_the_128_granule``.
GRANULE = 128

#: Tokens past which the H100 TriMul training path stops serving ``d_pair`` 256
#: (``trimul_h100._serves_one``: D256 beyond L 1024 is inference only).
MAX_GRAD_TOKENS = 1024

#: Engine backends whose kernels compute in bfloat16. On them the WHOLE block is
#: bf16, including the residual chain, where upstream's bf16 autocast region rounds
#: the updates but adds them into the pair in the dtype it was handed. See
#: ``docs/guides/DESIGN.md`` for what that costs.
_BF16_BACKENDS = ("cuda", "triton", "anthropic")


def backend_for_this_gpu() -> str:
    """Give the engine backend measured for the visible card (H100, RTX 5090)."""
    if not torch.cuda.is_available():
        msg = "the engine trunk blocks need a CUDA GPU"
        raise ValueError(msg)
    capability = torch.cuda.get_device_capability()
    if capability not in _BACKENDS:
        msg = (
            f"no engine trunk for CUDA capability {capability} "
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
    holder = block.get_submodule(owner) if owner else block
    holder._parameters[leaf] = source  # noqa: SLF001


def _tie(stack: torch.nn.Module, blocks: Sequence[torch.nn.Module], what: str) -> None:
    """Make every parameter of ``stack``'s blocks upstream's own (no copy).

    The stack comes from :func:`_on_meta`, so every one of its parameters is a meta
    tensor until this replaces it. A packed projection becomes as many contiguous row
    views of upstream's weight as the engine keeps separate matrices, which share its
    storage.
    """
    known = set(BLOCK) | set(BLOCK_PACKED)
    wanted = set(BLOCK.values()) | {n for names in BLOCK_PACKED.values() for n in names}
    for index, block in enumerate(blocks):
        theirs = dict(block.named_parameters())
        ours = stack.pairformer_blocks[index]
        if set(theirs) != known:
            unknown = sorted(set(theirs) - known)
            missing = sorted(known - set(theirs))
            msg = (
                f"block {index} is not an ESMFold2 {what} block: "
                f"unmapped {unknown}, absent {missing}"
            )
            raise KeyError(msg)
        named = set(dict(ours.named_parameters()))
        if named != wanted:
            msg = (
                f"the engine {what} block has leaves the map does not name: "
                f"{sorted(named - wanted)}"
            )
            raise KeyError(msg)
        for their_name, our_name in BLOCK.items():
            _put(ours, our_name, theirs[their_name])
        for their_name, our_names in BLOCK_PACKED.items():
            weight = theirs[their_name]
            parts = len(our_names)
            rows = weight.shape[0] // parts
            if rows * parts != weight.shape[0]:
                msg = (
                    f"block {index} {their_name} {tuple(weight.shape)} does not "
                    f"divide into {parts} equal parts"
                )
                raise ValueError(msg)
            for part, our_name in enumerate(our_names):
                _put(ours, our_name, weight[part * rows : (part + 1) * rows])


def _on_meta(build):  # noqa: ANN001, ANN202
    """Build a stack whose tensors are all meta, for :func:`_tie` to replace.

    The blocks are only a place to hang upstream's parameters; drawing 24 blocks of
    them to throw away costs seconds. Built on the meta device there is nothing to
    draw.
    """
    with torch.device("meta"):
        return build()


def _real(stack: torch.nn.Module, what: str) -> torch.nn.Module:
    """Give ``stack`` back once :func:`_tie` has run: nothing may be left on meta."""
    left = [
        name
        for name, tensor in (*stack.named_parameters(), *stack.named_buffers())
        if tensor.device.type == "meta"
    ]
    if left:
        msg = f"the engine {what} stack kept nothing for {left}"
        raise ValueError(msg)
    return stack


def _widths(block: torch.nn.Module) -> dict[str, int]:
    """Read the widths of one upstream ``PairUpdateBlock`` off its own parameters."""
    bundle = block.tri_mul_out._engine.proj_bundle.weight  # noqa: SLF001
    d_pair = int(bundle.shape[1])  # [4 * latent, d_pair]
    hidden = int(block.pair_transition.ffn.w12.weight.shape[0]) // 2
    return {
        "d_pair": d_pair,
        "d_hidden_tri_multi": int(bundle.shape[0]) // 4,
        "pair_transition_n": hidden // d_pair,
    }


def engine_trunk(module: torch.nn.Module, *, backend: str = "auto") -> torch.nn.Module:
    """Build the engine stack for one ESMFold2 ``FoldingTrunk``, sharing its weights.

    ``module``: a ``FoldingTrunk`` (the design trunk, or the confidence head's). Every
    parameter of the returned stack IS upstream's parameter object, or a contiguous
    view of one for the packed projections, so the release's weights are what runs. A
    leaf either module has and the other does not raises. ``backend``: ``"auto"`` is
    :func:`backend_for_this_gpu`, else an engine backend.
    """
    from foldjet_engine.modules.pairformer import Pairformer, PairformerConfig

    blocks = list(module.blocks)
    if not blocks:
        msg = "upstream's trunk has no blocks"
        raise ValueError(msg)
    first = blocks[0]
    for name in ("tri_mul_out", "tri_mul_in", "pair_transition"):
        if not hasattr(first, name):
            msg = (
                f"upstream's trunk block has no {name}: it is not an ESMFold2 "
                "PairUpdateBlock"
            )
            raise ValueError(msg)
    config = PairformerConfig(
        model="esmfold2",
        n_block=len(blocks),
        p_drop=0.0,  # ESMFold2's trunk is DropoutResidual(0.0): no dropout anywhere
        use_triangle_attention=False,  # ESMFold2's trunk has none
        d_single=0,  # nor a single track
        **_widths(first),
    )
    stack = _on_meta(
        lambda: Pairformer(
            config, backend=backend_for_this_gpu() if backend == "auto" else backend
        )
    )
    _tie(stack, blocks, "trunk")
    stack.train(module.training)  # upstream's mode, not nn.Module's default
    return _real(stack, "trunk")


def _residue_mask(
    pair_mask: torch.Tensor | None, pair: torch.Tensor
) -> torch.Tensor | None:
    """Read upstream's ``[B, L, L]`` pair mask as the engine's ``[B, L]`` bool mask.

    ESMFold2 builds it as the outer product of the token mask
    (``tok_mask[:, :, None] * tok_mask[:, None, :]``), so its diagonal is that mask; a
    pair mask that is not such an outer product is refused rather than squeezed.
    """
    if pair_mask is None:
        return None
    if pair_mask.dim() != pair.dim() - 1 or pair_mask.shape[:3] != pair.shape[:3]:
        msg = (
            f"the pair mask {tuple(pair_mask.shape)} does not go with the pair "
            f"{tuple(pair.shape)}"
        )
        raise ValueError(msg)
    residue = pair_mask.diagonal(dim1=-2, dim2=-1) > 0
    outer = residue[:, :, None] & residue[:, None, :]
    if not torch.equal(outer, pair_mask > 0):
        msg = (
            "the engine blocks take a [B, L] residue mask; this call's pair mask "
            f"{tuple(pair_mask.shape)} is not the outer product of one"
        )
        raise ValueError(msg)
    return residue


def _bucket(*, grad: bool) -> int:
    """Give the multiple this call's tokens are padded up to (bucket or granule)."""
    return GRANULE if grad else BUCKET


def _prepare(
    stack: torch.nn.Module,
    pair: torch.Tensor,
    residue: torch.Tensor | None,
    *,
    grad: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, int]:
    """Cast and pad the pair and the mask as the stack's backend wants them.

    A kernel backend takes a bf16 pair and whole tiles of rows, so the pair is cast
    and both are padded up to :func:`_bucket`; the padding is masked out of every
    update's keys, as the folding path masks its buckets. The ``pytorch`` backend
    takes the call as it comes.
    """
    if stack.backend == "pytorch":
        return pair, residue, 0
    if stack.backend in _BF16_BACKENDS:
        pair = pair.to(torch.bfloat16)
    length = pair.shape[1]
    pad = -length % _bucket(grad=grad)
    if pad:
        if residue is None:
            residue = torch.ones(
                pair.shape[0], length, dtype=torch.bool, device=pair.device
            )
        pair = torch.nn.functional.pad(pair, (0, 0, 0, pad, 0, pad))
        residue = torch.nn.functional.pad(residue, (0, pad))
    return pair.contiguous(), residue, pad


def _engine_forward(  # noqa: ANN202
    stack: torch.nn.Module,
    upstream: torch.nn.Module,
    *,
    recompute: bool = True,
):
    """Run upstream's ``FoldingTrunk.forward(pair, pair_attention_mask=...)`` here.

    ``recompute``: keep upstream's memory plan, which checkpoints every block and
    recomputes it in backward (``FoldingTrunk.forward``). ``False`` keeps the
    activations instead: the engine's blocks save less than upstream's statements do,
    so the trunk fits without the second forward. The pad and the dtype cast happen
    ONCE per trunk call, not once per block.
    """
    from torch.utils.checkpoint import checkpoint

    def forward(
        pair: torch.Tensor, pair_attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        out_dtype = pair.dtype
        grad = torch.is_grad_enabled()
        length = pair.shape[1]
        if grad and length > MAX_GRAD_TOKENS and stack.backend != "pytorch":
            msg = (
                f"{length} tokens with grad enabled: the H100 TriMul training path "
                f"serves d_pair 256 up to {MAX_GRAD_TOKENS} tokens "
                "(foldjet.design.ef2inv.MAX_GRAD_TOKENS); run it on the torch path"
            )
            raise ValueError(msg)
        residue = _residue_mask(pair_attention_mask, pair)
        pair, residue, pad = _prepare(stack, pair, residue, grad=grad)
        for block in stack.pairformer_blocks:
            if grad and recompute:
                pair = checkpoint(block, pair, residue, use_reentrant=False)
            else:
                pair = block(pair, residue)
        if pad:
            pair = pair[:, :length, :length]
        return pair if pair.dtype == out_dtype else pair.to(out_dtype)

    del upstream
    return forward


#: The trunks :func:`connect` moves: ``name -> where the module sits under the model``.
_PARTS = (
    ("trunk", ("folding_trunk",)),
    ("confidence", ("confidence_head", "folding_trunk")),
    # the released (non-experimental) model's two extra pair stacks
    ("lm_encoder", ("lm_encoder",)),
    ("coda", ("parcae_coda",)),
)

#: The names :func:`connect` takes.
PARTS = tuple(name for name, _ in _PARTS)


def _find(model: torch.nn.Module, path: Sequence[str]) -> torch.nn.Module | None:
    module: torch.nn.Module | None = model
    for step in path:
        module = getattr(module, step, None)
        if module is None:
            return None
    return module if hasattr(module, "blocks") else None


@contextlib.contextmanager
def connect(
    model: torch.nn.Module,
    *,
    backend: str = "auto",
    parts: Sequence[str] | None = None,
    recompute: bool = True,
) -> Iterator[dict[str, int]]:
    """Run ``model``'s folding trunks on the engine for the duration.

    ``model``: an ``ESMFold2ExperimentalModel`` (what ef2inv designs with) or an
    ``ESMFold2Model``. ``parts``: which of :data:`PARTS` to move (all the model has,
    by default); a part this model does not carry is skipped. ``recompute``: keep
    upstream's per-block checkpointing in backward (:func:`_engine_forward`). Yields
    ``{part: blocks moved}``. The module objects stay upstream's (their parameters,
    their place in the model): only the ``forward`` the loop calls is the engine's, so
    upstream's design loop, loss and sampler are untouched.
    """
    wanted = set(PARTS) if parts is None else set(parts)
    unknown = sorted(wanted - set(PARTS))
    if unknown:
        msg = f"ESMFold2 has no trunk {unknown}; known: {list(PARTS)}"
        raise ValueError(msg)
    moved: dict[str, int] = {}
    restore: list[tuple[torch.nn.Module, object]] = []
    try:
        for name, path in _PARTS:
            if name not in wanted:
                continue
            module = _find(model, path)
            if module is None:
                continue
            stack = engine_trunk(module, backend=backend)
            restore.append((module, module.forward))
            module.forward = _engine_forward(stack, module, recompute=recompute)
            moved[name] = len(stack.pairformer_blocks)
        if not moved:
            msg = f"this model carries none of the trunks {sorted(wanted)}"
            raise ValueError(msg)
        yield moved
    finally:
        for module, original in restore:
            module.forward = original
