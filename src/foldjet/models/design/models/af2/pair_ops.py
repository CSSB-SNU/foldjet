"""The seam where AlphaFold2's pair operations can be swapped for engine kernels.

Every pair operation of the network is one of five modules, held under the same five
names by every block that updates a pair representation::

    tri_mul_out  tri_mul_in  tri_att_start  tri_att_end  pair_transition

Three stacks hold such blocks -- the Evoformer (48), the extra-MSA stack (4) and the
template pair stack (2) -- and nothing else in the model touches a pair representation
except the embedders and the distogram/PAE heads.

In the Evoformer and extra-MSA blocks the five live together in one
:class:`~foldjet.models.design.models.af2._openfold.model.evoformer.PairStack`, which also owns the
dropout and the residual adds between them; a template block holds them directly.
So there are two grains to swap at:

* :func:`replace_pair_stacks` -- the whole five-operation block, for the 52 blocks that
  have a ``PairStack``. A replacement needs ``PairStack``'s signature::

      forward(z, mask=None, chunk_size=None, use_deepspeed_evo_attention=False,
              use_lma=False, inplace_safe=False, _mask_trans=True) -> z

  and the five submodule names above if it wants OpenFold's parameters to carry over by
  :meth:`torch.nn.Module.load_state_dict`.
* :func:`replace_pair_modules` -- one operation at a time, everywhere including the
  template stack.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._openfold.model.evoformer import EvoformerStack, ExtraMSAStack, PairStack
from ._openfold.model.template import TemplatePairStack

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from torch import nn

#: Which stack an owner belongs to. A backend may want to treat them differently: the
#: three run at different channel counts, block counts and sequence lengths.
STACK_KINDS = ("evoformer", "extra_msa", "template")

#: The five pair operations, in the order a block runs them.
PAIR_OPS = (
    "tri_mul_out",
    "tri_mul_in",
    "tri_att_start",
    "tri_att_end",
    "pair_transition",
)

_STACK_TYPES = (
    (EvoformerStack, "evoformer"),
    (ExtraMSAStack, "extra_msa"),
    (TemplatePairStack, "template"),
)


def iter_pair_owners(module: nn.Module) -> Iterator[tuple[str, int, nn.Module]]:
    """Yield ``(kind, block_index, owner)`` for every block that updates a pair.

    The owner is the module that holds the five :data:`PAIR_OPS` attributes: the
    block's ``pair_stack`` in the Evoformer and extra-MSA stacks, the block itself in
    the template pair stack.

    Args:
        module: the model, or any part of it.

    Yields:
        One triple per block, in the order the model runs them.

    """
    for sub in module.modules():
        kind = next((k for t, k in _STACK_TYPES if isinstance(sub, t)), None)
        if kind is None:
            continue
        for i, block in enumerate(sub.blocks):
            owner = getattr(block, "pair_stack", block)
            if all(hasattr(owner, name) for name in PAIR_OPS):
                yield kind, i, owner


def iter_pair_stacks(module: nn.Module) -> Iterator[tuple[str, int, nn.Module]]:
    """Yield ``(kind, block_index, block)`` for every block with a ``PairStack``.

    That is the Evoformer and extra-MSA blocks; a template block holds its pair
    operations directly and is not listed here. The third element is the *block*, so a
    caller can both read and replace ``block.pair_stack``.

    Args:
        module: the model, or any part of it.

    Yields:
        One triple per block, in the order the model runs them.

    """
    for sub in module.modules():
        kind = next((k for t, k in _STACK_TYPES if isinstance(sub, t)), None)
        if kind is None:
            continue
        for i, block in enumerate(sub.blocks):
            if isinstance(getattr(block, "pair_stack", None), PairStack):
                yield kind, i, block


def replace_pair_stacks(
    module: nn.Module,
    factory: Callable[[str, int, nn.Module], nn.Module],
) -> int:
    """Replace every ``PairStack`` in ``module`` with ``factory(kind, index, old)``.

    Args:
        module: the model, or any part of it.
        factory: called once per block, with its stack kind, its index within that
            stack, and the ``PairStack`` it replaces; it owns whatever weight transfer
            it needs.

    Returns:
        How many stacks were replaced.

    """
    blocks = list(iter_pair_stacks(module))
    for kind, index, block in blocks:
        block.pair_stack = factory(kind, index, block.pair_stack)
    return len(blocks)


def replace_pair_modules(
    module: nn.Module,
    factory: Callable[[str, int, str, nn.Module], nn.Module | None],
) -> int:
    """Replace single pair operations, in every stack including the template one.

    Args:
        module: the model, or any part of it.
        factory: called once per operation, with its stack kind, its block index, its
            name (one of :data:`PAIR_OPS`) and the module it replaces. Returning
            ``None`` leaves that operation alone.

    Returns:
        How many operations were replaced.

    """
    replaced = 0
    for kind, index, owner in list(iter_pair_owners(module)):
        for name in PAIR_OPS:
            new = factory(kind, index, name, getattr(owner, name))
            if new is not None:
                setattr(owner, name, new)
                replaced += 1
    return replaced


def pair_stack_shapes(module: nn.Module) -> dict[str, dict[str, int]]:
    """Return the channel counts a backend needs, per stack kind.

    Args:
        module: the model, or any part of it.

    Returns:
        One entry per stack kind present, with ``c_z``, the head count, and the hidden
        widths of the triangle operations and the pair transition.

    """
    out: dict[str, dict[str, int]] = {}
    for kind, _, owner in iter_pair_owners(module):
        if kind in out:
            continue
        out[kind] = {
            "c_z": owner.tri_att_start.c_in,
            "no_heads_pair": owner.tri_att_start.no_heads,
            "c_hidden_pair_att": owner.tri_att_start.c_hidden,
            "c_hidden_mul": owner.tri_mul_out.c_hidden,
            "transition_n": owner.pair_transition.n,
        }
    return out
