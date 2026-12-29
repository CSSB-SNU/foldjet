"""Mol-1 (Molence Bio, Apache-2.0) release -> FoldJet's parameter blob.

Mol-1's code derives from Protenix (revision bd54a05d, the v2 line) and its
checkpoint carries Protenix's leaf names everywhere, so every module but the
trunk converts through :mod:`.protenix`. The trunk is Mol-1's own
(``PairformerStack`` in mol/model/modules/pairformer.py): 8 PairMixer blocks --
a pairformer block without its two triangle attentions -- at the 448-channel
resident pair, a bias-free projection to 320 channels
(``adapters.before_block_8``), 40 pairformer blocks at 320, and a projection
back to 448 (``adapters.after_blocks``). The release keeps all 48 under one
``pairformer_stack.blocks`` index; the blob splits them into a PairMixer and a
pairformer stack, each rectangular.

Only the base model (``mol-1-base.pt``) is released; the constraint-conditioned
fine-tune is served by Molence's web platform and has no public weights.
"""

# SPDX-License-Identifier: Apache-2.0
# Builds on af3-any-model (sokrypton/alphafold3, branch af3-any-model; now
# sokrypton/colabfold-jax). Notice: licenses/THIRD_PARTY_NOTICES.md.
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from foldjet.models.checkpoints.converters import blocks as b
from foldjet.models.checkpoints.converters import protenix, release
from foldjet.models.checkpoints.converters.records import Params, write_blob
from foldjet.models.checkpoints.converters.tensors import (
    State,
    get,
    stack,
    stacked_blocks,
    under,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

MODELS = ("mol1",)

NAMES = protenix.NAMES
EVOFORMER = protenix.EVOFORMER
TRUNK = "pairformer_stack"
#: The release's width adapters (``PairformerWidthAdapter.pair_adapter``).
ADAPTER_IN = f"{TRUNK}.adapters.before_block_{{first}}.pair_adapter"
ADAPTER_OUT = f"{TRUNK}.adapters.after_blocks.pair_adapter"


def dimensions(state: State) -> dict[str, int]:
    """Protenix's dimensions plus the PairMixer count and the narrow trunk width.

    A block is a PairMixer block when it has no ``tri_att_start``; the release
    puts all of them first.
    """
    dims = protenix.dimensions(state)
    total = dims.pop("n_pairformer")
    mixer = [
        f"{TRUNK}.blocks.{i}.tri_att_start.linear.weight" not in state
        for i in range(total)
    ]
    n_mixer = sum(mixer)
    if mixer != [True] * n_mixer + [False] * (total - n_mixer):
        message = "Mol-1 trunk: PairMixer blocks are not all ahead of the pairformer"
        raise ValueError(message)
    first = f"{TRUNK}.blocks.{n_mixer}"
    dims.update(
        n_pairmixer=n_mixer,
        n_pairformer=total - n_mixer,
        c_z_trunk=int(get(state, f"{first}.tri_mul_out.linear_a_p.weight").shape[0]),
        trunk_heads=int(get(state, f"{first}.tri_att_start.linear.weight").shape[0]),
        c_m=int(get(state, "msa_module.linear_no_bias_m.weight").shape[0]),
    )
    return dims


def check(model: str, dims: Mapping[str, int]) -> None:
    """Refuse a checkpoint whose shape is not FoldJet's ``model`` graph."""
    from foldjet.modules.dense.spec import SPECS  # noqa: PLC0415 - spec table

    spec = SPECS[model]
    release.check_dimensions(
        model,
        dims,
        {
            "n_pairmixer": spec.pairmixer_layers,
            "n_pairformer": spec.trunk_layers,
            "n_msa": spec.msa_layers,
            "n_diff_token": spec.diffusion_blocks,
            "c_z": spec.pair_channel,
            "c_z_trunk": spec.trunk_pair_channel or spec.pair_channel,
            "trunk_heads": spec.trunk_pair_heads or spec.pair_heads,
            "c_m": spec.msa_channel,
        },
    )


def convert(model: str, checkpoint: Path, output: Path) -> Path:
    """Convert the Mol-1 release ``checkpoint`` to ``output/<model>.bin.zst``."""
    state = protenix.load(checkpoint)
    check(model, dimensions(state))
    return write_blob(Path(output) / f"{model}.bin.zst", parameters(state))


def pairmixer_block(state: State, prefix: str) -> dict:
    """Map a PairMixer block: a pairformer block less its triangle attentions."""
    p = lambda leaf: f"{prefix}.{leaf}"
    tri, under_ = NAMES.triangle, b._nest  # noqa: SLF001 - the package's own scope helper
    return {
        **under_(
            "triangle_multiplication_outgoing",
            b.triangle_multiplication(state, p("tri_mul_out"), tri, outgoing=True),
        ),
        **under_(
            "triangle_multiplication_incoming",
            b.triangle_multiplication(state, p("tri_mul_in"), tri, outgoing=False),
        ),
        **under_(
            "pair_transition",
            b.transition(state, p("pair_transition"), NAMES.transition),
        ),
        **b.single_attention(state, p("attention_pair_bias"), NAMES.single),
        **under_(
            "single_transition",
            b.transition(state, p("single_transition"), NAMES.transition),
        ),
    }


def parameters(state: State) -> Params:
    """Every FoldJet record of a Mol-1 state dict.

    :func:`protenix.parameters` with its one trunk stack replaced by Mol-1's two
    and the adapters between them. Layer-stack scopes are positional: the MSA
    stack is the first in the evoformer scope, the PairMixer stack the second
    and the pairformer stack the third.
    """
    dims = dimensions(state)
    n_mixer, n_former = dims["n_pairmixer"], dims["n_pairformer"]
    e = EVOFORMER
    params: Params = {
        **protenix._embeddings(state),  # noqa: SLF001 - the family's own maps
        **under(
            f"{e}/__layer_stack_no_per_layer/msa_stack",
            stacked_blocks(
                "msa_module.blocks",
                dims["n_msa"],
                lambda p: protenix.msa_block(state, p, NAMES),
            ),
        ),
        **under(
            f"{e}/__layer_stack_no_per_layer_1/trunk_pairmixer",
            stack(
                pairmixer_block(state, f"{TRUNK}.blocks.{i}") for i in range(n_mixer)
            ),
        ),
        **b.dense(state, ADAPTER_IN.format(first=n_mixer), f"{e}/trunk_pair_down"),
        **under(
            f"{e}/__layer_stack_no_per_layer_2/trunk_pairformer",
            stack(
                b.pairformer_block(state, f"{TRUNK}.blocks.{i}", NAMES)
                for i in range(n_mixer, n_mixer + n_former)
            ),
        ),
        **b.dense(state, ADAPTER_OUT, f"{e}/trunk_pair_up"),
        **protenix._confidence(state, dims["n_confidence"]),  # noqa: SLF001
        **b.dense_bias(
            state, "distogram_head.linear", "diffuser/distogram_head/half_logits"
        ),
        **protenix._template(state, dims["n_template"]),  # noqa: SLF001
    }
    encoder = "input_embedder.atom_attention_encoder"
    params.update(
        protenix.atom_features(state, encoder, "diffuser/evoformer_conditioning_")
    )
    label = "evoformer_conditioning_atom_transformer_encoder"
    params.update(
        protenix.atom_transformer(
            state,
            f"{encoder}.{protenix.ATOM_BLOCKS}",
            dims["n_input_atom_enc"],
            f"diffuser/{label}",
            label,
        )
    )
    params.update(protenix.diffusion(state, dims))
    return params
