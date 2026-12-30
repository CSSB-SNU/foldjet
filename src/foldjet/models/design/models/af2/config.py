"""The AlphaFold2-Multimer configuration FoldJet's design path runs.

The starting point is OpenFold's released-parameter preset for a given multimer model
(`model_{1..5}_multimer_v3`); everything this module changes is listed in
:func:`design_config` and is either a determinism choice or a deliberate match with the
ColabDesign/BindCraft hallucination path, which is the reference this port is verified
against.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._openfold.config import model_config

if TYPE_CHECKING:
    import ml_collections

#: The five released AlphaFold-Multimer v3 models.
MODEL_NAMES = tuple(f"model_{i}_multimer_v3" for i in range(1, 6))


def design_config(
    model_name: str = "model_1_multimer_v3",
    *,
    mask_template_interchain: bool = False,
    stop_rot_gradient: bool = False,
    chunk_size: int | None = None,
) -> ml_collections.ConfigDict:
    """Return the config of an AF2-Multimer model as the design path runs it.

    Differences from OpenFold's own ``model_config(name)``:

    * ``globals.chunk_size = None`` -- chunked attention is a memory knob only, but it
      changes the summation order, so the port runs unchunked by default.
    * ``globals.use_lma / use_flash / use_deepspeed_evo_attention = False`` -- the
      attention kernels OpenFold can swap in are not what the released model was fitted
      with; the kernel swap for FoldJet happens through
      :mod:`foldjet.models.design.models.af2.pair_ops`.
    * no activation checkpointing anywhere (``blocks_per_ckpt = None``, extra-MSA
      ``ckpt = False``) -- the design loop needs a single plain autograd graph.
    * ``model.recycle_early_stop_tolerance = -1`` -- OpenFold's multimer preset stops
      recycling early once the structure settles. The design loop needs the number of
      trunk passes to be exactly what it asked for.
    * ``globals.mask_template_interchain`` (new key) -- AlphaFold-Multimer restricts the
      template embedder to intra-chain pairs. ColabDesign exposes that as
      ``rm_template_ic`` and BindCraft leaves it off, so the default here is ``False``
      (no restriction). Set it to ``True`` for the stock AlphaFold-Multimer behaviour.
    * ``globals.stop_rot_gradient`` (new key) -- AlphaFold cuts the gradient through the
      backbone rotation between structure-module layers. ColabDesign deliberately does
      not, and BindCraft descends that gradient, so the default here is ``False``. This
      changes no forward value, only the backward.

    Args:
        model_name: one of :data:`MODEL_NAMES`.
        mask_template_interchain: restrict the template embedder to intra-chain pairs.
        stop_rot_gradient: cut the gradient through the structure module's backbone
            rotations, as stock AlphaFold does.
        chunk_size: OpenFold's attention chunk size, ``None`` for unchunked.

    Returns:
        The config, ready for :class:`~foldjet.models.design.models.af2.model.AF2Multimer`.

    """
    if model_name not in MODEL_NAMES:
        msg = f"model_name must be one of {', '.join(MODEL_NAMES)}, got {model_name!r}"
        raise ValueError(msg)
    c = model_config(model_name, train=False, low_prec=False)

    c.globals.chunk_size = chunk_size
    c.globals.use_lma = False
    c.globals.use_flash = False
    c.globals.use_deepspeed_evo_attention = False
    c.globals.offload_inference = False
    c.globals.blocks_per_ckpt = None
    c.globals.mask_template_interchain = mask_template_interchain
    c.globals.stop_rot_gradient = stop_rot_gradient

    c.model.recycle_early_stop_tolerance = -1.0
    c.model.evoformer_stack.blocks_per_ckpt = None
    c.model.evoformer_stack.tune_chunk_size = False
    c.model.extra_msa.extra_msa_stack.blocks_per_ckpt = None
    c.model.extra_msa.extra_msa_stack.tune_chunk_size = False
    c.model.extra_msa.extra_msa_stack.ckpt = False
    c.model.template.template_pair_stack.blocks_per_ckpt = None
    c.model.template.template_pair_stack.tune_chunk_size = False
    c.model.template.offload_templates = False
    c.model.template.offload_inference = False

    return c
