"""The contract every design connector shares: upstream's weights on an engine stack.

The connectors in this package (:mod:`~foldjet.design.pxdesign`,
:mod:`~foldjet.design.boltzgen`, :mod:`~foldjet.design.hallucination.boltzdesign`,
:mod:`~foldjet.design.hallucination.ef2inv`) all do the same four things, and only their
declarations differ:

* they pick the engine backend measured for the visible card
  (:func:`backend_for_gpu`), from the table the model itself allows -- BoltzDesign1's
  blocks are the H100 ones, the others also run the portable Triton path on a 5090,
  so the table is a model's own data and not a constant;
* they build the engine stack on the meta device (:func:`on_meta`) and tie every one
  of its leaves to upstream's own ``Parameter`` (:func:`tie`), so the release's
  weights are what runs and nothing is copied. A leaf either side has and the other
  has not raises by name; an upstream leaf with no engine slot is taken only where
  the model declares it :attr:`Leaves.absorbed` and says why. Where upstream packs
  several of the engine's matrices into one (a fused ``Linear(c, 2c)`` read as
  ``[left | right]``), the halves are tied as contiguous row **views** of upstream's
  weight (:attr:`Leaves.packed`), which share its storage and carry a gradient back
  onto it;
* they pad a call's tokens up to the multiple the kernels want (:func:`bucket`,
  :func:`cast_and_pad`) and mask the padding out of the keys;
* they replace ``forward`` on the upstream modules they move for the duration of a
  context, and put upstream's own back afterwards (:class:`Part`, :func:`connected`).

A model file is then a declaration -- its leaf maps, its parts table -- plus the
forward wrappers that are genuinely its own: a sample axis to narrow, a CUDA graph
cache, a mask reading, a memory plan. Nothing here knows about any particular
upstream.

Adding a model: see ``docs/guides/DESIGN.md``.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import weakref
from typing import TYPE_CHECKING, Any, NamedTuple

import torch

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

    #: ``{part: blocks moved}``, what a connected context yields.
    Moves = dict[str, int]

    #: What :func:`on_first_use` connects one model with: a model's own ``connect``.
    Connecting = Callable[[torch.nn.Module], contextlib.AbstractContextManager[Moves]]

# --------------------------------------------------------------------- backend

#: CUDA capability -> the card it is, for the message a connector raises on a card
#: nothing was measured on. Only the cards a connector's table may name are here.
CARDS = {
    (8, 0): "A100",
    (8, 6): "A5000",
    (9, 0): "H100",
    (10, 0): "B200",
    (12, 0): "RTX 5090",
}


#: CUDA capability -> the engine backend of the diffusion models' blocks (BoltzGen, PXDesign, ef2inv trunk): the cards the
#: blocks were measured on. One table; each model's ``_BACKENDS`` is this object.
GENERATIVE_BACKENDS: Mapping[tuple[int, int], str] = {(9, 0): "cuda", (12, 0): "triton"}


def backend_for_gpu(
    table: Mapping[tuple[int, int], str], *, blocks: str, kind: str
) -> str:
    """The engine backend ``table`` holds for the visible card.

    ``table``: the model's own ``CUDA capability -> backend`` map, which is what makes
    the choice per model: a release whose blocks were only ever measured on an H100
    names only ``(9, 0)``, and an unmeasured card raises here rather than falling back
    to something slower or less accurate. ``blocks`` and ``kind`` name the model's
    blocks in the two messages ("the engine {blocks} need a CUDA GPU", "no engine
    {kind} for CUDA capability ...").
    """
    if not torch.cuda.is_available():
        msg = f"the engine {blocks} need a CUDA GPU"
        raise ValueError(msg)
    capability = torch.cuda.get_device_capability()
    if capability not in table:
        cards = ", ".join(CARDS.get(one, str(one)) for one in table)
        msg = f"no engine {kind} for CUDA capability {capability} (supported: {cards})"
        raise ValueError(msg)
    return table[capability]


#: The engine backends whose kernels compute in bfloat16. On them the whole block is
#: bf16 and the outputs are cast back to the dtypes upstream handed in; what that
#: costs each model is in ``docs/guides/DESIGN.md``.
BF16_BACKENDS = ("cuda", "triton", "anthropic")


def activation_dtype(backend: str) -> torch.dtype | None:
    """The activation dtype ``backend``'s kernels take; ``None`` is the caller's own."""
    return torch.bfloat16 if backend in BF16_BACKENDS else None


# ------------------------------------------------------------------ the tying


@dataclasses.dataclass(frozen=True)
class Leaves:
    """How one upstream block's parameters sit on one engine block's.

    ``whole``: ``theirs -> ours``, one whole tensor on both sides. The engine leaf
    becomes upstream's own ``Parameter`` object, so a checkpoint written into
    upstream's tensors is what the stack runs, without re-connecting.

    ``packed``: ``theirs -> (ours, ...)``, one upstream matrix read as the engine's
    several, **in row order**: Boltz's gated triangle projections are one
    ``Linear(c, 2c)`` whose output is the blocks ``[left | right]``, ESMFold2's
    ``proj_bundle`` is one ``Linear(c, 4c)``. Each part is tied as a contiguous row
    view, which shares upstream's storage and, under grad, carries each part's
    gradient back onto the one fused tensor.

    ``absorbed``: upstream leaves the engine block has no slot for **and provably does
    not need** -- the only exception to "a leaf either side has and the other has not
    raises". A model lists one here with the reason it cancels; anything else raises.

    ``as_parameter``: whether a packed part is hung in the engine module's
    ``_parameters`` (it is then one of the stack's ``named_parameters``, which is what
    a forward-only connector wants) or as a plain attribute. A view is not a leaf, so
    a stack whose gradients are descended keeps its parts off ``named_parameters``:
    an optimiser over the stack never sees a non-leaf, and autograd still writes
    through the slice onto upstream's fused ``Parameter``.
    """

    whole: Mapping[str, str]
    packed: Mapping[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)
    absorbed: Sequence[str] = ()
    as_parameter: bool = True

    @property
    def theirs(self) -> set[str]:
        """Every upstream leaf this map accounts for, absorbed ones included."""
        return set(self.whole) | set(self.packed) | set(self.absorbed)

    @property
    def ours(self) -> set[str]:
        """Every engine leaf this map fills."""
        packed = {name for names in self.packed.values() for name in names}
        return set(self.whole.values()) | packed


def under(prefix: str, leaves: Mapping[str, str], ours: str) -> dict[str, str]:
    """``leaves`` with upstream's sub-module ``prefix`` and the engine's ``ours``."""
    return {f"{prefix}.{theirs}": f"{ours}.{name}" for theirs, name in leaves.items()}


def _place(
    block: torch.nn.Module,
    name: str,
    source: torch.Tensor,
    *,
    as_parameter: bool,
    where: str,
) -> None:
    """Hang ``source`` on ``block`` at the dotted parameter path ``name``."""
    owner, _, leaf = name.rpartition(".")
    holder = block.get_submodule(owner) if owner else block
    target = holder._parameters[leaf]  # noqa: SLF001
    if source.shape != target.shape:
        msg = (
            f"{where} -> {name}: upstream's {tuple(source.shape)} against the "
            f"engine's {tuple(target.shape)}"
        )
        raise ValueError(msg)
    if as_parameter:
        holder._parameters[leaf] = source  # noqa: SLF001
        return
    del holder._parameters[leaf]  # noqa: SLF001
    setattr(holder, leaf, source)


def tie(
    blocks: Sequence[torch.nn.Module],
    upstream: Sequence[torch.nn.Module],
    leaves: Leaves,
    *,
    upstream_is: str,
    engine_is: str,
    unit: str = "block",
) -> None:
    """Make every parameter of the engine ``blocks`` upstream's own (no copy).

    The blocks come from :func:`on_meta`, so every one of their parameters is a meta
    tensor until this replaces it; what is left on meta afterwards would be a leaf the
    map does not name, which is why :func:`real` checks for one.

    ``upstream_is`` names the block a model expects ("PXDesign's token block") and
    ``engine_is`` the engine's ("token"), for the two refusals: an upstream block
    whose leaves are not the ones the map names, and an engine block with a leaf the
    map leaves unfilled.
    """
    known, wanted = leaves.theirs, leaves.ours
    for index, (block, layer) in enumerate(zip(blocks, upstream, strict=True)):
        theirs = dict(layer.named_parameters())
        if set(theirs) != known:
            unmapped = sorted(set(theirs) - known)
            absent = sorted(known - set(theirs))
            msg = (
                f"{unit} {index} is not {upstream_is}: "
                f"unmapped {unmapped}, absent {absent}"
            )
            raise KeyError(msg)
        slots = set(dict(block.named_parameters()))
        if slots != wanted:
            extra, missing = sorted(slots - wanted), sorted(wanted - slots)
            msg = (
                f"the engine {engine_is} block has leaves the map does not name: "
                f"{extra}"
                if extra
                else f"the engine {engine_is} block has no leaf for {missing}"
            )
            raise KeyError(msg)
        for their_name, our_name in leaves.whole.items():
            _place(
                block,
                our_name,
                theirs[their_name],
                as_parameter=True,
                where=f"{unit} {index} {their_name}",
            )
        for their_name, our_names in leaves.packed.items():
            _split(
                block,
                theirs[their_name],
                our_names,
                as_parameter=leaves.as_parameter,
                where=f"{unit} {index} {their_name}",
            )


def _split(
    block: torch.nn.Module,
    weight: torch.Tensor,
    names: Sequence[str],
    *,
    as_parameter: bool,
    where: str,
) -> None:
    """Tie ``weight``'s equal row blocks to the engine leaves ``names``, as views."""
    rows, over = divmod(weight.shape[0], len(names))
    if over:
        msg = (
            f"{where} {tuple(weight.shape)} is not {len(names)} equal blocks of rows: "
            "it is not the packed projection the map reads it as"
        )
        raise ValueError(msg)
    for part, name in enumerate(names):
        _place(
            block,
            name,
            weight[part * rows : (part + 1) * rows],
            as_parameter=as_parameter,
            where=where,
        )


def on_meta(build: Callable[[], torch.nn.Module]) -> torch.nn.Module:
    """Build a stack whose tensors are all meta, for :func:`tie` to replace.

    The blocks are only a place to hang upstream's parameters, and drawing a trunk's
    hundred million of them to throw away costs seconds (the engine's truncated normal
    is scipy's). Built on the meta device there is nothing to draw.
    """
    with torch.device("meta"):
        return build()


def _held(
    blocks: Sequence[torch.nn.Module], leaves: Leaves, prefix: str
) -> list[tuple[torch.nn.Module, str, str]]:
    """Where :func:`tie` hung a packed part that is not a parameter."""
    if leaves.as_parameter:
        return []
    views = [name for group in leaves.packed.values() for name in group]
    held = []
    for index, block in enumerate(blocks):
        for name in views:
            owner, _, leaf = name.rpartition(".")
            holder = block.get_submodule(owner) if owner else block
            held.append((holder, leaf, f"{prefix}{index}.{name}"))
    return held


def left_on_meta(
    stack: torch.nn.Module,
    *,
    blocks: Sequence[torch.nn.Module] = (),
    leaves: Leaves | None = None,
    prefix: str = "",
) -> list[str]:
    """Every tensor of ``stack`` still on meta, the attribute-held views included.

    ``blocks`` and ``leaves`` are needed only for a map tied with
    ``as_parameter=False``: those views are not parameters, so ``named_parameters``
    does not reach them.
    """
    left = [
        name
        for name, tensor in (*stack.named_parameters(), *stack.named_buffers())
        if tensor.device.type == "meta"
    ]
    if leaves is not None:
        for holder, leaf, name in _held(blocks, leaves, prefix):
            held = getattr(holder, leaf, None)
            if held is None or held.device.type == "meta":
                left.append(name)
    return sorted(left)


def real(
    stack: torch.nn.Module,
    what: str,
    *,
    blocks: Sequence[torch.nn.Module] = (),
    leaves: Leaves | None = None,
    prefix: str = "",
) -> torch.nn.Module:
    """``stack`` once :func:`tie` has run: nothing of it may be left on meta."""
    left = left_on_meta(stack, blocks=blocks, leaves=leaves, prefix=prefix)
    if left:
        msg = f"the engine {what} stack kept nothing for {left}"
        raise ValueError(msg)
    return stack


def blocks_of(stack: torch.nn.Module) -> Sequence[torch.nn.Module]:
    """The engine blocks of a stack: a ``Pairformer``'s, or a DiT stack's."""
    blocks = getattr(stack, "pairformer_blocks", None)
    return stack.blocks if blocks is None else blocks


# ------------------------------------------------------------ bucket and pad

#: Tokens are padded up to a multiple of this before a kernel backend's blocks: the
#: design bucket. A design job's lengths are short and its blocks run whole tiles (the
#: H100 triangle attention's are 16 rows), so the padding is cheap and the alternative
#: is a kernel that declines the call.
BUCKET = 64

#: What a call that records a backward is padded to instead. The H100 triangle
#: multiplication's training path takes whole granules of 128
#: (``trimul_h100.TRAINING_GRANULE``) and refuses the call by name at 64 or 192, where
#: inference serves any length: a hallucination step always records, so it buckets to
#: the granule.
GRANULE = 128


def bucket(*, grad: bool = False) -> int:
    """The multiple this call's tokens are padded up to (bucket, or granule if grad)."""
    return GRANULE if grad else BUCKET


def pad_to(length: int, multiple: int) -> int:
    """How many rows short of a whole ``multiple`` ``length`` is."""
    return -length % multiple


def round_up(length: int, multiple: int = BUCKET) -> int:
    """``length`` rounded up to a whole ``multiple`` (the design bucket by default): the one rounding every design model pads to."""
    return -(-length // multiple) * multiple


#: The finest row extent a forward whose kernels take any row count (a sequence transformer's GEMMs and attention: bf16 rows of 16 bytes)
#: runs at INSIDE its design bucket. The bucket still groups the designs into batches; only the rows a captured step computes shrink.
TIGHT = 8


#: Config ``design.tight_extent = false`` switches the token DiT's tight extent off (the connectors' spec-key equivalent where the command line is the release's own).


def tight_extent_on() -> bool:
    """Whether a connector whose kernels take a finer row extent than the bucket (:func:`tight_rows`) runs at it (config ``design.tight_extent``, default on)."""
    from foldjet.config import get_config  # noqa: PLC0415

    return bool(get_config().design.tight_extent)


def tight_rows(length: int, *, tight: bool = True, multiple: int = BUCKET, quantum: int = TIGHT) -> int:
    """The rows a step runs at for ``length`` real rows: the next multiple of ``quantum`` (never past the bucket's ``multiple``), or the
    whole bucket when ``tight`` is off (a model's ``tight_extent`` spec key). The rows past ``length`` are masked in every operation, so
    the valid positions do not depend on where the extent ends."""
    return round_up(length, quantum) if tight else round_up(length, multiple)


#: The row granule of the H100 triangle attention's granule-16 kernels (engine ``FJE_TRIATTN_FINE=1``): a length that is a multiple of 16
#: and not of 64 runs at its own extent instead of the next 64.
FINE_BUCKET = 16

#: The engine switch of those kernels; the design layer follows it (``design.tight_extent = false`` keeps the 64 bucket).
FINE_ENV = "FJE_TRIATTN_FINE"


def engine_switch(name: str, default: str = "") -> str:
    """The value of an engine behaviour switch (the ONE place FoldJet reads one).

    The engine owns its switches and keeps them in its process-local table (``foldjet_engine._switches``); set one with
    ``foldjet_engine._switches.override(NAME=value)`` (not the process environment).
    """
    from foldjet_engine import _switches

    return _switches.ENV.get(name, default)


def _hopper() -> bool:
    """The visible card is an H100 (sm_90): the card whose triangle attention / multiplication kernels take a 16-row extent."""
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


def af2_extent(bucket: int = BUCKET) -> int:
    """The multiple an AlphaFold 2 design (ColabDesign / BindCraft / BindCraft2: one trunk) pads its complex to: :data:`FINE_BUCKET` rows instead of the default
    64 bucket on an H100 (``design.tight_extent``, default on), else ``bucket`` -- or :func:`fine_bucket`'s answer where the engine's own switch is set. The padding
    is masked in every operation (the valid positions do not depend on where the extent ends); the engine's granule-16 triangle attention and its copy-free
    row-padded triangle multiplication (:func:`af2_fine_kernels`) serve the extent, so a 197-residue complex runs 208 rows, not 256."""
    if bucket == BUCKET and tight_extent_on() and _hopper():
        return FINE_BUCKET
    return fine_bucket(bucket)


@contextlib.contextmanager
def af2_fine_kernels(bucket: int = BUCKET):  # noqa: ANN201
    """For the duration: the engine's granule-16 triangle attention is on when :func:`af2_extent` runs the 16-row extent (``bucket`` the design bucket), so a graph
    captured inside runs it; nothing changes for any other bucket, card, or with ``design.tight_extent`` off."""
    if af2_extent(bucket) != FINE_BUCKET or bucket != BUCKET:
        yield
        return
    from foldjet_engine.kernels.triangle_attention.cuda import h100_up64  # noqa: PLC0415

    with h100_up64.fine_granule():
        yield


def boltz_extent(bucket: int = BUCKET) -> int:
    """The multiple a Boltz-family distogram design (Mosaic) pads its complex to: :data:`FINE_BUCKET` rows instead of the 64 bucket on an H100 (``design.tight_extent``,
    default on), else ``bucket``. Same rule as :func:`af2_extent`; the engine's granule-16 triangle attention and its copy-free row-padded D128 triangle
    multiplication (:func:`boltz_fine_kernels`) serve it. The rows past the length are masked in every operation."""
    return af2_extent(bucket)


@contextlib.contextmanager
def boltz_fine_kernels(bucket: int = BUCKET):  # noqa: ANN201
    """For the duration: the engine's granule-16 triangle attention (its LSE / delta padding rows pre-filled once per capture) and its D128 row-padded training triangle multiplication are on when :func:`boltz_extent` runs the
    16-row extent, so a graph captured inside runs them; nothing changes for any other bucket, card, or with ``design.tight_extent`` off."""
    if boltz_extent(bucket) != FINE_BUCKET or bucket != BUCKET:
        yield
        return
    from foldjet_engine import _switches  # noqa: PLC0415
    from foldjet_engine.kernels.integrations import trimul_h100  # noqa: PLC0415
    from foldjet_engine.kernels.triangle_attention.cuda import h100_up64  # noqa: PLC0415

    # KVSPLIT: the key-side backward runs the last key tile as a masked 128-key task and cuts the last partial wave into one-row tasks (bit-identical dK / dV; the engine default stays off)
    # NOFILL: the granule-16 attention takes its LSE / delta padding rows from chunks filled once per capture (no fill launch per call; bit-identical)
    with h100_up64.fine_granule(), trimul_h100.rowpad_d128_scope(), _switches.override(FJE_TRIATTN_NOFILL="1", FJE_TRIATTN_KVSPLIT="1"):
        yield


def fine_bucket(bucket: int = BUCKET) -> int:
    """The multiple a call's tokens are padded to: :data:`FINE_BUCKET` when the engine's granule-16 triangle attention is switched on
    (``FJE_TRIATTN_FINE=1``) and the design bucket is the default 64, else ``bucket`` itself. The rows past the length are masked in every
    operation, so the valid positions do not depend on where the extent ends."""
    if bucket == BUCKET and engine_switch(FINE_ENV, "0") == "1" and tight_extent_on():
        return FINE_BUCKET
    return bucket


class Padded(NamedTuple):
    """What :func:`cast_and_pad` gives back: the call, and the rows it grew by."""

    pair: torch.Tensor
    mask: torch.Tensor | None
    single: torch.Tensor | None
    pad: int


def cast_and_pad(
    pair: torch.Tensor,
    mask: torch.Tensor | None = None,
    single: torch.Tensor | None = None,
    *,
    dtype: torch.dtype | None = None,
    single_dtype: torch.dtype | None = None,
    multiple: int = 1,
) -> Padded:
    """The pair, the ``[B, L]`` mask and the single as the kernels want them.

    ``dtype`` casts them (:func:`activation_dtype`; ``None`` leaves the caller's own; ``single_dtype`` overrides it for the single),
    and both token axes of the pair are padded up to a whole ``multiple`` -- 1 for a
    backend that takes the call as it comes. The padding is masked out of every
    update's keys, as the folding path masks its buckets, so a call with no mask of
    its own is given one once it is padded.
    """
    pad = pad_to(pair.shape[1], multiple)
    if dtype is not None:
        pair = pair.to(dtype)
    if pad:
        if mask is None:
            mask = torch.ones(pair.shape[:2], dtype=torch.bool, device=pair.device)
        pair = torch.nn.functional.pad(pair, (0, 0, 0, pad, 0, pad))
        mask = torch.nn.functional.pad(mask, (0, pad))
    if single is not None:
        if (single_dtype or dtype) is not None:
            single = single.to(single_dtype or dtype)
        if pad:
            single = torch.nn.functional.pad(single, (0, 0, 0, pad))
        single = single.contiguous()
    return Padded(
        pair.contiguous(),
        None if mask is None else mask.contiguous(),
        single,
        pad,
    )


#: Mask disagreements found by calls that did not look (``defer``): one device flag per device, read by :func:`check_masks`.
_BAD: dict[torch.device, torch.Tensor] = {}


def _capturing() -> bool:
    """Whether this thread's CUDA stream is being captured (never on a host without a device)."""
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()



def _note(bad: torch.Tensor) -> None:
    """OR ``bad`` (a device scalar) into the pending flag: no host synchronisation."""
    held = _BAD.get(bad.device)
    _BAD[bad.device] = bad if held is None else held | bad


def check_masks() -> None:
    """Raise if a deferred mask check found a disagreement since the last call (one host read, at the end of a run)."""
    flags = list(_BAD.values())
    _BAD.clear()
    if any(bool(flag) for flag in flags):
        msg = "the engine blocks take a [B, L] residue mask; a call's pair mask was not the outer product of one (or disagreed with the single mask)"
        raise ValueError(msg)


def residue_mask(pair_mask: torch.Tensor, *, defer: bool = False) -> torch.Tensor:
    """Upstream's ``[B, L, L]`` pair mask as the engine's ``[B, L]`` bool mask.

    Upstream builds it as the outer product of the token pad mask, so its diagonal is
    the residue mask; a pair mask that is not such an outer product is refused rather
    than squeezed. ``defer``: do not read the answer on the host (``torch.equal`` is a
    synchronisation on every call, L^2 compared); the disagreement is raised by
    :func:`check_masks`, which :func:`connected` calls when it leaves.
    """
    residue = pair_mask.diagonal(dim1=-2, dim2=-1) > 0
    outer = residue[:, :, None] & residue[:, None, :]
    if defer:
        if not _capturing():
            _note((outer != (pair_mask > 0)).any())
        return residue
    # the check is a host synchronisation: not inside a CUDA graph capture (the shapes were checked on the eager calls before it)
    # one check per tensor (a recycling loop hands the same pair mask to every block of every pass)
    seen = _CHECKED_MASKS.get(id(pair_mask))
    verified = seen is not None and seen[0]() is pair_mask and seen[1] == pair_mask._version
    if not verified and not _capturing():
        if not torch.equal(outer, pair_mask > 0):
            msg = (
                "the engine blocks take a [B, L] residue mask; this call's pair mask "
                f"{tuple(pair_mask.shape)} is not the outer product of one"
            )
            raise ValueError(msg)
        if len(_CHECKED_MASKS) > 64:
            _CHECKED_MASKS.clear()
        _CHECKED_MASKS[id(pair_mask)] = (weakref.ref(pair_mask), pair_mask._version)
    return residue


#: id -> (weak reference, version) of the pair masks ``residue_mask`` already verified to be an outer product.
_CHECKED_MASKS: dict[int, tuple] = {}


# ------------------------------------------------------------------ the parts


@dataclasses.dataclass(frozen=True)
class Part:
    """One module a connector moves onto the engine.

    ``path``: where the module sits under the model (under :func:`connected`'s
    ``root``). ``build``: ``(module, backend=...) -> the engine stack``, or ``None``
    for a part that moves no blocks and only wraps upstream's own forward. ``wrap``:
    ``(stack, module, **options) -> the forward to install``, or ``(module,
    **options)`` when there is no stack; ``options`` are :func:`connected`'s, the
    model's own switches. ``needs``: other parts this one only works with.
    """

    name: str
    path: tuple[str, ...]
    build: Callable[..., torch.nn.Module] | None
    wrap: Callable[..., Callable]
    needs: tuple[str, ...] = ()


def names(table: Sequence[Part]) -> tuple[str, ...]:
    """The part names a connector's table takes."""
    return tuple(part.name for part in table)


def _walk(
    model: torch.nn.Module, path: Sequence[str], *, optional: bool
) -> torch.nn.Module | None:
    """The module at ``path`` under ``model``; ``None`` if a release has not got it."""
    module: torch.nn.Module | None = model
    for step in path:
        if not optional:
            module = getattr(module, step)
            continue
        module = getattr(module, step, None)
        if module is None:
            return None
    return module


def _wanted(
    table: Sequence[Part], parts: Sequence[str] | None, *, upstream: str, noun: str
) -> set[str]:
    """The names this call moves, refusing one the table has not got."""
    known = names(table)
    wanted = set(known) if parts is None else set(parts)
    unknown = sorted(wanted - set(known))
    if unknown:
        msg = f"{upstream} has no {noun} {unknown}; known: {list(known)}"
        raise ValueError(msg)
    for part in table:
        if part.name in wanted and not wanted.issuperset(part.needs):
            msg = (
                f"the {part.name} {noun} needs {list(part.needs)}, "
                "which this call does not move"
            )
            raise ValueError(msg)
    return wanted


@contextlib.contextmanager
def connected(
    model: torch.nn.Module,
    table: Sequence[Part],
    *,
    parts: Sequence[str] | None = None,
    backend: str = "auto",
    upstream: str,
    noun: str = "part",
    root: Sequence[str] = (),
    optional: bool = True,
    holds: Callable[[torch.nn.Module], bool] | None = None,
    require_one: str | None = None,
    **options: object,
) -> Iterator[dict[str, int]]:
    """Run ``model``'s parts on the engine for the duration, then give them back.

    ``parts``: which of ``table`` to move (all of them by default); an unknown name
    raises before anything is moved, naming ``upstream`` and ``noun`` ("BoltzGen has
    no part [...]", "ESMFold2 has no trunk [...]"). ``root``: where the parts' paths
    start under the model. ``optional``: skip a part this release has not got, rather
    than raising. ``holds``: what makes a module found at a path really that stack (it
    has layers, it has blocks); one that does not is skipped. ``require_one``: raise
    if the model carries none of them, naming them in the plural. ``options`` go to
    every ``wrap``.

    Yields ``{part: blocks moved}``, 0 for a part that moves no blocks. The module
    objects stay upstream's -- their parameters, their place in the model: only the
    ``forward`` their caller reaches is the engine's, and ``finally`` puts upstream's
    own back.
    """
    wanted = _wanted(table, parts, upstream=upstream, noun=noun)
    moved: dict[str, int] = {}
    restore: list[tuple[torch.nn.Module, object]] = []
    try:
        for part in table:
            if part.name not in wanted:
                continue
            module = _walk(model, (*root, *part.path), optional=optional)
            if module is None or (holds is not None and not holds(module)):
                continue
            stack = None if part.build is None else part.build(module, backend=backend)
            # a torch.compile wrapper keeps the module that owns the forward inside
            target = getattr(module, "_orig_mod", module)
            restore.append((target, target.forward))
            target.forward = (
                part.wrap(module, **options)
                if stack is None
                else part.wrap(stack, module, **options)
            )
            moved[part.name] = 0 if stack is None else len(blocks_of(stack))
        if require_one is not None and not moved:
            msg = f"this model carries none of the {require_one} {sorted(wanted)}"
            raise ValueError(msg)
        yield moved
    finally:
        for target, original in restore:
            target.forward = original
        check_masks()


#: The running :func:`on_first_use` contexts' "connect this model now" functions (a model built ahead of its first call,
#: the stage-pipeline lanes' refold model, is connected before its design files exist).
ENSURE: list[Callable[[Any], None]] = []


@contextlib.contextmanager
def on_first_use(cls: type, enter: Connecting) -> Iterator[list[dict[str, int]]]:
    """Connect every model a run builds, as it is first used.

    Upstream's runner builds its own models (a design run may load two checkpoints),
    so there is no model to hand :func:`connected` before the run: this enters
    ``enter(model)`` on each one at its first ``forward`` and leaves them all at the
    end. Yields the list the moves are appended to, one entry per model.
    """
    inner = cls.forward
    load_weights = getattr(cls, "load_checkpoint_weights", None)
    moves: list[dict[str, int]] = []
    seen: dict[int, tuple[contextlib.ExitStack, int]] = {}
    held = contextlib.ExitStack()

    def connect_model(model) -> None:  # noqa: ANN001
        old = seen.get(id(model))
        if old is not None:
            old[0].close()  # the old connection off first, then the new one over the weights now in the model
        own = contextlib.ExitStack()
        held.enter_context(own)
        moved = own.enter_context(enter(model))
        if old is not None:
            seen[id(model)] = (own, old[1])
            moves[old[1]] = moved
        else:
            seen[id(model)] = (own, len(moves))
            moves.append(moved)

    def ensure(model) -> None:  # noqa: ANN001
        if id(model) not in seen:
            connect_model(model)

    def forward(self, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        ensure(self)
        return inner(self, *args, **kwargs)

    def load_checkpoint_weights(self, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        # a checkpoint switch (a design run's second checkpoint) writes new weights into the parameters the connection
        # tied, but the engine's split copies (packed projections) and the graphs captured over them keep the old ones:
        # a connected model must be connected again over the new weights
        out = load_weights(self, *args, **kwargs)
        if id(self) in seen:
            connect_model(self)
        return out

    cls.forward = forward
    if load_weights is not None:
        cls.load_checkpoint_weights = load_checkpoint_weights
    ENSURE.append(ensure)
    try:
        with held:
            yield moves
    finally:
        ENSURE.remove(ensure)
        cls.forward = inner
        if load_weights is not None:
            cls.load_checkpoint_weights = load_weights
