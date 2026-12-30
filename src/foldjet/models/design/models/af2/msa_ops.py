"""The seam for AlphaFold2's MSA attentions, and how deep the MSA actually is.

The two MSA attentions sit next to the pair operations in every Evoformer and extra-MSA
block, under the names ``msa_att_row`` and ``msa_att_col``. :func:`replace_msa_ops`
swaps them the way :func:`~foldjet.models.design.models.af2.pair_ops.replace_pair_modules` swaps the
pair ones.

What is worth knowing before swapping anything is **how many rows the call has**, which
is what decides whether a kernel can help:

* ``msa_feat`` in a design run is one row -- ColabDesign's ``_prep_binder`` asks
  ``_prep_features(num_seq=1)`` -- and the extra-MSA stack is one masked row.
* The Evoformer nevertheless sees **two** rows, because AlphaFold-Multimer concatenates
  one row per template onto the MSA before the trunk (ColabDesign's
  ``modules_multimer.py`` line 408, OpenFold's ``model.py``
  ``template_single_embedding`` branch). :func:`msa_depths` returns both numbers for a
  feature dict.

At two rows the attention is launch-bound: the cost is the LayerNorms, the four
projections, the gate and the output projection, not the attention core, and the
engine's kernels measure within a few per cent of a plain PyTorch call (H100, L = 215,
forward + backward: 0.395 ms for AF2/XLA, 1.69 ms for either engine backend). The
engine's ``MSAColumnAttention`` ``cuda`` backend refuses an MSA shallower than 128 rows
outright, since its query tile is the MSA depth. :func:`msa_backend_for` is that rule,
written once, as a function of the depth rather than of the card.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._openfold.model.evoformer import EvoformerStack, ExtraMSAStack

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    import torch
    from torch import nn

#: The two MSA attentions, in the order a block runs them.
MSA_OPS = ("msa_att_row", "msa_att_col")

#: The block attribute holding the outer product mean (:func:`iter_opms`).
OPM_OP = "outer_product_mean"

#: Below this many rows the engine's MSA kernels are not worth reaching for, and its
#: MSAColumnAttention cuda backend refuses the call anyway (its query tile is the
#: MSA depth).
MSA_KERNEL_MIN_ROWS = 128

_STACK_TYPES = ((EvoformerStack, "evoformer"), (ExtraMSAStack, "extra_msa"))


#: the deepest MSA the engine's shallow row-attention route takes
#: (``MSARowAttentionWithPairBias.SHALLOW_ROWS``)
SHALLOW_ROW_MAX = 4


def _is_h100() -> bool:
    import torch

    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


def msa_depths(feats: Mapping[str, torch.Tensor]) -> dict[str, int]:
    """Return how many MSA rows each stack will see for these features.

    Args:
        feats: a feature dict as :mod:`foldjet.models.design.models.af2.features` builds it.

    Returns:
        ``{"msa_feat": rows in msa_feat, "evoformer": what the Evoformer sees,
        "extra_msa": rows in the extra-MSA stack}``. The Evoformer's count is
        ``msa_feat`` plus one row per template, which AlphaFold-Multimer concatenates
        onto the MSA before the trunk.

    """
    rows = int(feats["msa_feat"].shape[-3])
    templates = (
        int(feats["template_aatype"].shape[-2]) if "template_aatype" in feats else 0
    )
    return {
        "msa_feat": rows,
        "evoformer": rows + templates,
        "extra_msa": int(feats["extra_msa"].shape[-2]) if "extra_msa" in feats else 0,
    }


def msa_backend_for(rows: int, *, column: bool = False) -> str:
    """Pick an engine backend for an MSA attention of this depth.

    Args:
        rows: how many MSA rows the call has.
        column: whether this is the column attention, whose ``cuda`` backend has the
            hard floor; the row attention has no floor, only the launch-bound regime.

    Returns:
        ``"pytorch"`` or ``"cuda"``.

    """
    if rows < MSA_KERNEL_MIN_ROWS:
        # the row attention of a shallow MSA on an H100: the engine's fused pair-bias
        # pass (the pair-bound part of the call) with the
        # module's own attention statements; the column attention has no such part and
        # stays upstream
        return (
            "cuda"
            if (not column and rows <= SHALLOW_ROW_MAX and _is_h100())
            else "pytorch"
        )
    return "cuda" if column or rows >= MSA_KERNEL_MIN_ROWS else "pytorch"


def iter_msa_ops(module: nn.Module) -> Iterator[tuple[str, int, str, nn.Module]]:
    """Yield ``(kind, block_index, op_name, block)`` for every MSA attention.

    The fourth element is the block that holds the attention, so a caller can replace
    ``getattr(block, op_name)``.

    Args:
        module: the model, or any part of it.

    Yields:
        One tuple per attention, in the order the model runs them.

    """
    for sub in module.modules():
        kind = next((k for t, k in _STACK_TYPES if isinstance(sub, t)), None)
        if kind is None:
            continue
        for i, block in enumerate(sub.blocks):
            for name in MSA_OPS:
                if hasattr(block, name):
                    yield kind, i, name, block


def iter_msa_transitions(module: nn.Module) -> Iterator[tuple[str, int, nn.Module]]:
    """Yield ``(kind, block_index, block)`` for every block that holds an MSA transition (``block.msa_transition``)."""
    for sub in module.modules():
        kind = next((k for t, k in _STACK_TYPES if isinstance(sub, t)), None)
        if kind is None:
            continue
        for i, block in enumerate(sub.blocks):
            if hasattr(block, "msa_transition"):
                yield kind, i, block


def iter_opms(module: nn.Module) -> Iterator[tuple[str, int, nn.Module]]:
    """Yield ``(kind, block_index, block)`` for every block that holds an outer product.

    The outer product mean is the one operation that reads the MSA and writes the pair,
    so it sits in the block itself rather than in either stack: every Evoformer block
    and every extra-MSA block has one under ``outer_product_mean`` (52 in
    AlphaFold-Multimer v3), the template blocks none.

    Args:
        module: the model, or any part of it.

    Yields:
        One tuple per outer product, in the order the model runs them.

    """
    for sub in module.modules():
        kind = next((k for t, k in _STACK_TYPES if isinstance(sub, t)), None)
        if kind is None:
            continue
        for i, block in enumerate(sub.blocks):
            if hasattr(block, OPM_OP):
                yield kind, i, block


def replace_msa_ops(
    module: nn.Module,
    factory: Callable[[str, int, str, nn.Module], nn.Module | None],
) -> int:
    """Replace MSA attentions with ``factory(kind, index, name, old)``.

    Args:
        module: the model, or any part of it.
        factory: called once per attention; returning ``None`` leaves it alone.

    Returns:
        How many attentions were replaced.

    """
    replaced = 0
    for kind, index, name, block in list(iter_msa_ops(module)):
        new = factory(kind, index, name, getattr(block, name))
        if new is not None:
            setattr(block, name, new)
            replaced += 1
    return replaced
