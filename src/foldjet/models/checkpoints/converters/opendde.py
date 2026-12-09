"""OpenDDE (Aureka AI Research, Apache-2.0) release -> FoldJet's parameter blob.

OpenDDE is a Protenix-lineage reimplementation: its blocks, atom encoders and
diffusion module carry Protenix's leaf names and convert through
:mod:`.protenix`. It differs in the trunk embedding (the pair init stays a
projection of the single init), a per-feature template embedder, a trunk-pair
input to the diffusion conditioning, its structural-token expander and
refiner, and the confidence head's record names.
"""

# SPDX-License-Identifier: Apache-2.0
# Builds on af3-any-model (sokrypton/alphafold3, branch af3-any-model; now
# sokrypton/colabfold-jax). Notice: licenses/THIRD_PARTY_NOTICES.md.
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from foldjet.models.checkpoints.converters import alphabets, protenix
from foldjet.models.checkpoints.converters import blocks as b
from foldjet.models.checkpoints.converters.records import Params, write_blob
from foldjet.models.checkpoints.converters.tensors import (
    State,
    count_blocks,
    get,
    linear,
    numpy_state,
    stacked_blocks,
    strip_prefix,
    under,
)

if TYPE_CHECKING:
    from collections.abc import Callable

MODELS = ("opendde",)

NAMES = protenix.NAMES
EVOFORMER = protenix.EVOFORMER
DIFFUSION = protenix.DIFFUSION
EXPANDER = "structural_token_expander"
#: Role-pair projections of the expander (7 roles x 7 roles).
ROLE_PAIRS = 49
#: Template feature columns of OpenDDE's fused ``linear_no_bias_a``, in its
#: order, as FoldJet's ``template_pair_embedding_<i>``: (first, last + 1, kind).
#: A scalar feature is one column; a residue one-hot reorders to FoldJet's
#: alphabet (column ``j`` is ``_2``, row ``i`` is ``_3``).
_TEMPLATE_COLUMNS = (
    (0, 39, "linear"),  # distogram
    (39, 40, "scalar"),  # pseudo-beta mask
    (40, 72, "restype"),  # restype of j
    (72, 104, "restype"),  # restype of i
    (104, 105, "scalar"),  # unit vector x
    (105, 106, "scalar"),  # unit vector y
    (106, 107, "scalar"),  # unit vector z
    (107, 108, "scalar"),  # backbone mask
)


def load(checkpoint: Path) -> dict[str, np.ndarray]:
    """Load the release's state dict as float32 arrays, ``module.`` dropped."""
    import torch  # noqa: PLC0415 - only conversion reads a PyTorch release

    loaded = torch.load(Path(checkpoint).expanduser(), map_location="cpu")
    return numpy_state(strip_prefix(loaded["model"]))


def convert(model: str, checkpoint: Path, output: Path) -> Path:
    """Convert the OpenDDE release ``checkpoint`` to ``output/opendde.bin.zst``."""
    state = load(checkpoint)
    protenix.check(model, protenix.dimensions(state))
    return write_blob(Path(output) / f"{model}.bin.zst", parameters(state))


def parameters(state: State) -> Params:
    """Every FoldJet record of an OpenDDE state dict."""
    dims = protenix.dimensions(state)
    pairformer = lambda p: b.pairformer_block(state, p, NAMES)
    template = f"{EVOFORMER}/template_embedding/single_template_embedding"
    encoder = "input_embedder.atom_attention_encoder"
    label = "evoformer_conditioning_atom_transformer_encoder"
    params: Params = {
        **_embeddings(state),
        **under(
            f"{EVOFORMER}/__layer_stack_no_per_layer_1/trunk_pairformer",
            stacked_blocks("pairformer_stack.blocks", dims["n_pairformer"], pairformer),
        ),
        **under(
            f"{EVOFORMER}/__layer_stack_no_per_layer/msa_stack",
            stacked_blocks(
                "msa_module.blocks",
                dims["n_msa"],
                lambda p: protenix.msa_block(state, p, NAMES),
            ),
        ),
        **under(
            f"{template}/__layer_stack_no_per_layer/template_embedding_iteration",
            stacked_blocks(
                "template_embedder.pairformer_stack.blocks",
                dims["n_template"],
                lambda p: b.pair_stack(state, p, NAMES),
            ),
        ),
        **_template(state),
        **protenix.atom_features(state, encoder, "diffuser/evoformer_conditioning_"),
        **protenix.atom_transformer(
            state,
            f"{encoder}.{protenix.ATOM_BLOCKS}",
            dims["n_input_atom_enc"],
            f"diffuser/{label}",
            label,
        ),
        **b.dense_bias(
            state, "distogram_head.linear", "diffuser/distogram_head/half_logits"
        ),
        **protenix.diffusion(state, dims),
        **_trunk_pair_condition(state),
    }
    if any(name.startswith(f"{EXPANDER}.") for name in state):
        params.update(_structural_tokens(state, pairformer))
    if any(name.startswith("confidence_head.") for name in state):
        params.update(_confidence(state, dims["n_confidence"], pairformer))
    return params


def _embeddings(state: State) -> Params:
    """Map the input, recycling, position, bond and MSA-input linears.

    Unlike Protenix, the pair init stays a projection of the single init
    (FoldJet's OpenDDE graph builds it that way), so it is not composed.
    """
    rows = alphabets.target_feat_rows
    e = EVOFORMER
    return {
        f"{e}/single_activations/weights": rows(
            linear(get(state, "linear_no_bias_sinit.weight"))
        ),
        **b.dense(state, "linear_no_bias_zinit1", f"{e}/left_single"),
        **b.dense(state, "linear_no_bias_zinit2", f"{e}/right_single"),
        **b.dense(state, "linear_no_bias_token_bond", f"{e}/bond_embedding"),
        **b.dense(state, "linear_no_bias_z_cycle", f"{e}/prev_embedding"),
        **b.dense(state, "linear_no_bias_s", f"{e}/prev_single_embedding"),
        **b.layer_norm(state, "layernorm_z_cycle", f"{e}/prev_embedding_layer_norm"),
        **b.layer_norm(state, "layernorm_s", f"{e}/prev_single_embedding_layer_norm"),
        **b.dense(
            state,
            "relative_position_encoding.linear_no_bias",
            f"{e}/~_relative_encoding/position_activations",
        ),
        f"{e}/msa_activations/weights": alphabets.msa_rows(
            linear(get(state, "msa_module.linear_no_bias_m.weight"))
        ),
        f"{e}/extra_msa_target_feat/weights": rows(
            linear(get(state, "msa_module.linear_no_bias_s.weight"))
        ),
    }


def _template(state: State) -> Params:
    """Split the fused template projection into FoldJet's per-feature records."""
    te = "template_embedder"
    t = f"{EVOFORMER}/template_embedding"
    single = f"{t}/single_template_embedding"
    fused = get(state, f"{te}.linear_no_bias_a.weight")  # [c_t, 108]
    out = {
        **b.dense(
            state, f"{te}.linear_no_bias_z", f"{single}/template_pair_embedding_8"
        ),
        **b.layer_norm(state, f"{te}.layernorm_z", f"{single}/query_embedding_norm"),
        **b.layer_norm(state, f"{te}.layernorm_v", f"{single}/output_layer_norm"),
        **b.dense(state, f"{te}.linear_no_bias_u", f"{t}/output_linear"),
    }
    for index, (first, last, kind) in enumerate(_TEMPLATE_COLUMNS):
        columns = fused[:, first:last]
        if kind == "scalar":
            value = columns[:, 0]
        elif kind == "restype":
            value = columns.T[alphabets.OPENFOLD_RESTYPE]
        else:
            value = columns.T
        out[f"{single}/template_pair_embedding_{index}/weights"] = value
    return out


def _trunk_pair_condition(state: State) -> Params:
    """Map the trunk-pair input of OpenDDE's diffusion conditioning."""
    dc = "diffusion_module.diffusion_conditioning"
    return {
        **b.layer_norm(
            state, f"{dc}.layernorm_z_trunk", f"{DIFFUSION}/z_trunk_norm", offset=False
        ),
        **b.dense(
            state, f"{dc}.linear_no_bias_z_trunk", f"{DIFFUSION}/z_trunk_projection"
        ),
    }


def _structural_tokens(state: State, pairformer: Callable[[str], dict]) -> Params:
    """Map the structural-token expander and its pairformer refiner."""
    p = lambda leaf: f"{EXPANDER}.{leaf}"
    scope = f"diffuser/{EXPANDER}"
    roles = get(state, p("single_input_role_embedding.weight"))  # [roles, 449]
    out = {
        f"{scope}/single_input_role_embedding": alphabets.target_feat_rows(roles.T).T,
        f"{scope}/pair_block_proj": np.stack(
            [
                linear(get(state, p(f"pair_block_proj.{k}.weight")))
                for k in range(ROLE_PAIRS)
            ]
        ),
        **b.layer_norm(state, p("single_split_mlp.0"), f"{scope}/single_split_norm"),
        **b.dense(state, p("single_split_mlp.1"), f"{scope}/single_split_1"),
        **b.dense(state, p("single_split_mlp.3"), f"{scope}/single_split_2"),
    }
    for table in (
        "single_role_embedding",
        "same_parent_embedding",
        "same_residue_twin_embedding",
        "prev_bb_chain_embedding",
        "next_bb_chain_embedding",
        "role_pair_type_embedding",
    ):
        out[f"{scope}/{table}"] = get(state, p(f"{table}.weight"))
    for bias in (
        "same_parent",
        "same_residue_twin",
        "prev_bb_chain",
        "next_bb_chain",
        "role_pair_type",
    ):
        out[f"{scope}/attn_bias_{bias}"] = get(state, p(f"attn_bias_{bias}"))
    refiner = "structural_token_refiner.blocks"
    out.update(
        under(
            "diffuser/structural_token_refiner/trunk_pairformer",
            stacked_blocks(refiner, count_blocks(state, refiner), pairformer),
        )
    )
    return out


def _confidence(state: State, layers: int, pairformer: Callable[[str], dict]) -> Params:
    """Map the confidence head; its records keep OpenDDE's module names."""
    head = "confidence_head"
    c = f"diffuser/{head}"
    rows = alphabets.target_feat_rows
    out = {
        f"{c}/plddt_weight": get(state, f"{head}.plddt_weight"),
        f"{c}/resolved_weight": get(state, f"{head}.resolved_weight"),
        f"{c}/linear_no_bias_s1/weights": rows(
            linear(get(state, f"{head}.linear_no_bias_s1.weight"))
        ),
        f"{c}/linear_no_bias_s2/weights": rows(
            linear(get(state, f"{head}.linear_no_bias_s2.weight"))
        ),
        **under(
            f"{c}/pairformer_stack/trunk_pairformer",
            stacked_blocks(f"{head}.pairformer_stack.blocks", layers, pairformer),
        ),
    }
    for norm in ("input_strunk_ln", "pae_ln", "pde_ln", "plddt_ln", "resolved_ln"):
        out.update(b.layer_norm(state, f"{head}.{norm}", f"{c}/{norm}"))
    for leaf in (
        "linear_no_bias_d",
        "linear_no_bias_d_wo_onehot",
        "linear_no_bias_pae",
        "linear_no_bias_pde",
    ):
        out.update(b.dense(state, f"{head}.{leaf}", f"{c}/{leaf}"))
    return out
