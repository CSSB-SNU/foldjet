"""IntelliFold-v2 (IntelliGen) release -> FoldJet's parameter blob.

IntelliFold-v2 keeps AF3's module tree at wider channels, so the map is AF3's
own record layout: fused gated projections, one pair norm per diffusion stack
(``__layer_stack_with_per_layer``), the trained Fourier noise embedding.
"""

# SPDX-License-Identifier: Apache-2.0
# Builds on af3-any-model (sokrypton/alphafold3, branch af3-any-model; now
# sokrypton/colabfold-jax). Notice: licenses/THIRD_PARTY_NOTICES.md.
from __future__ import annotations

from pathlib import Path

import numpy as np

from foldjet.models.checkpoints.converters import blocks as b
from foldjet.models.checkpoints.converters import release
from foldjet.models.checkpoints.converters.records import Params, write_blob
from foldjet.models.checkpoints.converters.tensors import (
    State,
    count_blocks,
    get,
    numpy_state,
    stack_grouped,
    stacked_blocks,
    under,
)

MODELS = ("intellifold2",)

#: Blocks per group of the token transformer's nested layer stack.
TRANSFORMER_GROUP = 4
PLDDT_BINS = 50
RESOLVED_BINS = 2

EVOFORMER = "diffuser/evoformer"
CONFIDENCE = "diffuser/confidence_head"
DIFFUSION = "diffuser/~/diffusion_head"
TRUNK = "backbone_trunk"

#: AF3's leaf names are the defaults of the ``blocks`` dataclasses.
NAMES = b.PairformerNames()
DIFFUSION_NAMES = b.DiffusionBlockNames()


def load(checkpoint: Path) -> dict[str, np.ndarray]:
    """Load the release's state dict as float32 arrays."""
    import torch  # noqa: PLC0415 - only conversion reads a PyTorch release

    state = torch.load(
        Path(checkpoint).expanduser(), map_location="cpu", weights_only=True
    )
    return numpy_state(state)


def dimensions(state: State) -> dict[str, int]:
    """Block counts and the pair width, read off the release."""
    return {
        "n_pairformer": count_blocks(state, f"{TRUNK}.pairformer.blocks"),
        "n_msa": count_blocks(state, f"{TRUNK}.msa_stack.blocks"),
        "n_template": count_blocks(
            state, f"{TRUNK}.template_embedder.pairformer_stack"
        ),
        "n_confidence": count_blocks(state, "confidence_head.pairformer_stack.blocks"),
        "n_diff_token": count_blocks(
            state, "diffusion_module.diffusion_transformer.blocks"
        ),
        "c_z": int(
            get(
                state,
                f"{TRUNK}.pairformer.blocks.0.pair_stack.tri_mul_out."
                "layer_norm_in.weight",
            ).shape[0]
        ),
    }


def check(model: str, dims: dict[str, int]) -> None:
    """Refuse a checkpoint whose shape is not FoldJet's ``model`` graph."""
    from foldjet.modules.dense.spec import SPECS  # noqa: PLC0415 - spec table

    spec = SPECS[model]
    release.check_dimensions(
        model,
        dims,
        {
            "n_pairformer": spec.trunk_layers,
            "n_msa": spec.msa_layers,
            "n_diff_token": spec.diffusion_blocks,
            "c_z": spec.pair_channel,
        },
    )


def convert(model: str, checkpoint: Path, output: Path) -> Path:
    """Convert the release ``checkpoint`` to ``output/intellifold2.bin.zst``."""
    state = load(checkpoint)
    check(model, dimensions(state))
    return write_blob(Path(output) / f"{model}.bin.zst", parameters(state))


def parameters(state: State) -> Params:
    """Every FoldJet record of an IntelliFold-v2 state dict."""
    dims = dimensions(state)
    params: Params = {
        **_embeddings(state),
        **under(
            f"{EVOFORMER}/__layer_stack_no_per_layer/msa_stack",
            stacked_blocks(
                f"{TRUNK}.msa_stack.blocks", dims["n_msa"], lambda p: _msa(state, p)
            ),
        ),
        **under(
            f"{EVOFORMER}/__layer_stack_no_per_layer_1/trunk_pairformer",
            stacked_blocks(
                f"{TRUNK}.pairformer.blocks",
                dims["n_pairformer"],
                lambda p: b.pairformer_block(state, p, NAMES, pair="pair_stack"),
            ),
        ),
        **_template(state, dims["n_template"]),
        **_confidence(state, dims["n_confidence"]),
    }
    encoder = f"{TRUNK}.input_embedder.atom_attention_encoder"
    params.update(atom_features(state, encoder, "diffuser/evoformer_conditioning_"))
    label = "evoformer_conditioning_atom_transformer_encoder"
    params.update(
        atom_transformer(
            state, f"{encoder}.atom_transformer", f"diffuser/{label}", label
        )
    )
    params.update(_diffusion(state, dims["n_diff_token"]))
    return params


def _msa(state: State, prefix: str) -> dict:
    """One MSA block; the last one carries only the outer product and pair stack."""
    out = {
        **b.pair_stack(state, f"{prefix}.pair_stack", NAMES),
        **under(
            "outer_product_mean",
            b.outer_product_mean(
                state, f"{prefix}.outer_product_mean", NAMES.outer_product
            ),
        ),
    }
    msa = f"{prefix}.msa_pair_weighted_averaging"
    if f"{msa}.{NAMES.msa.norm}.weight" in state:
        out.update(under("msa_attention1", b.msa_attention(state, msa, NAMES.msa)))
        out.update(
            under(
                "msa_transition",
                b.transition(state, f"{prefix}.msa_transition", NAMES.transition),
            )
        )
    return out


def _embeddings(state: State) -> Params:
    """Map the input, recycling, position, bond, MSA-input and distogram linears."""
    ie = f"{TRUNK}.input_embedder"
    re = f"{TRUNK}.recycling_embedder"
    msa = f"{TRUNK}.msa_embedder"
    e = EVOFORMER
    return {
        **b.dense(state, f"{ie}.linear_s_inputs", f"{e}/single_activations"),
        **b.dense(state, f"{ie}.linear_z_i", f"{e}/left_single"),
        **b.dense(state, f"{ie}.linear_z_j", f"{e}/right_single"),
        **b.dense(state, f"{ie}.linear_token_bonds", f"{e}/bond_embedding"),
        **b.dense(
            state,
            f"{ie}.relative_position_encoding.linear_relpos",
            f"{e}/~_relative_encoding/position_activations",
        ),
        **b.dense(state, f"{msa}.linear_mf", f"{e}/msa_activations"),
        **b.dense(state, f"{msa}.linear_s_inputs", f"{e}/extra_msa_target_feat"),
        **b.dense(state, f"{re}.linear_z", f"{e}/prev_embedding"),
        **b.layer_norm(state, f"{re}.layer_norm_z", f"{e}/prev_embedding_layer_norm"),
        **b.dense(state, f"{re}.linear_s", f"{e}/prev_single_embedding"),
        **b.layer_norm(
            state, f"{re}.layer_norm_s", f"{e}/prev_single_embedding_layer_norm"
        ),
        **b.dense(
            state,
            f"{TRUNK}.aux_heads.distogram.linear",
            "diffuser/distogram_head/half_logits",
        ),
    }


#: AF3's per-feature template projections ``template_pair_embedding_<i>``; the
#: scalar features (``True``) are stored as vectors.
_TEMPLATE_FEATURES = (
    ("linear_d", False),
    ("linear_d_mask", True),
    ("linear_aatype_col", False),
    ("linear_aatype_row", False),
    ("linear_unit_vec_x", True),
    ("linear_unit_vec_y", True),
    ("linear_unit_vec_z", True),
    ("linear_bb_mask", True),
    ("linear_z", False),
)


def _template(state: State, layers: int) -> Params:
    """Map the per-feature template embedder and its pair-only stack."""
    te = f"{TRUNK}.template_embedder"
    t = f"{EVOFORMER}/template_embedding"
    single = f"{t}/single_template_embedding"
    out = {
        **b.dense(state, f"{te}.linear_o", f"{t}/output_linear"),
        **b.layer_norm(state, f"{te}.layer_norm_z", f"{single}/query_embedding_norm"),
        **b.layer_norm(state, f"{te}.layer_norm_t", f"{single}/output_layer_norm"),
        **under(
            f"{single}/__layer_stack_no_per_layer/template_embedding_iteration",
            stacked_blocks(
                f"{te}.pairformer_stack",
                layers,
                lambda p: b.pair_stack(state, p, NAMES),
            ),
        ),
    }
    for index, (leaf, scalar) in enumerate(_TEMPLATE_FEATURES):
        scope = f"{single}/template_pair_embedding_{index}"
        if scalar:
            out[f"{scope}/weights"] = get(state, f"{te}.{leaf}.weight").squeeze(-1)
        else:
            out.update(b.dense(state, f"{te}.{leaf}", scope))
    return out


def _confidence(state: State, layers: int) -> Params:
    """Confidence head: its pairformer, input projections and logit heads."""
    cf = "confidence_head"
    c = CONFIDENCE
    features = f"{c}/~_embed_features"
    out = {
        **under(
            f"{c}/__layer_stack_no_per_layer/confidence_pairformer",
            stacked_blocks(
                f"{cf}.pairformer_stack.blocks",
                layers,
                lambda p: b.pairformer_block(state, p, NAMES, pair="pair_stack"),
            ),
        ),
        **b.dense(
            state, f"{cf}.linear_s_inputs_col", f"{features}/left_target_feat_project"
        ),
        **b.dense(
            state, f"{cf}.linear_s_inputs_row", f"{features}/right_target_feat_project"
        ),
        **b.dense(state, f"{cf}.linear_d", f"{features}/distogram_feat_project"),
        **b.layer_norm(state, f"{cf}.pae_head.layer_norm", f"{c}/pae_logits_ln"),
        **b.layer_norm(state, f"{cf}.pde_head.layer_norm", f"{c}/logits_ln"),
        **b.layer_norm(state, f"{cf}.plddt_head.layer_norm", f"{c}/plddt_logits_ln"),
        **b.layer_norm(
            state, f"{cf}.resolved_head.layer_norm", f"{c}/experimentally_resolved_ln"
        ),
        **b.dense(state, f"{cf}.pae_head.linear", f"{c}/pae_logits"),
        **b.dense(state, f"{cf}.pde_head.linear", f"{c}/left_half_distance_logits"),
    }
    for head, scope, bins in (
        ("plddt_head", "plddt_logits", PLDDT_BINS),
        ("resolved_head", "experimentally_resolved_logits", RESOLVED_BINS),
    ):
        w = get(state, f"{cf}.{head}.linear.weight")  # [atoms * bins, c_s]
        out[f"{c}/{scope}/weights"] = np.ascontiguousarray(w.T).reshape(
            w.shape[1], -1, bins
        )
    return out


#: AF3 atom-encoder record -> IntelliFold-v2 linear; the pair projections are
#: written under the base and the ``_1`` name.
_ATOM_FEATURES = {
    "embed_ref_pos": "linear_ref_pos",
    "embed_ref_mask": "linear_ref_mask",
    "embed_ref_element": "linear_ref_element",
    "embed_ref_charge": "linear_ref_charge",
    "embed_ref_atom_name": "linear_ref_atom_name_chars",
    "embed_pair_offsets_valid": "linear_v",
    "pair_mlp_1": "linear_mlp_p_1",
    "pair_mlp_2": "linear_mlp_p_2",
    "pair_mlp_3": "linear_mlp_p_3",
    "project_atom_features_for_aggr": "pool_q.linear_q",
}
_ATOM_PAIR_FEATURES = {
    "embed_pair_offsets": "linear_d",
    "embed_pair_distances": "linear_d_inv",
    "single_to_pair_cond_row": "linear_c_row",
    "single_to_pair_cond_col": "linear_c_col",
}


def atom_features(state: State, encoder: str, prefix: str) -> Params:
    """Reference-feature and atom-pair projections; ``prefix`` starts each scope."""
    out = {}
    for scope, leaf in _ATOM_FEATURES.items():
        out.update(b.dense(state, f"{encoder}.{leaf}", f"{prefix}{scope}"))
    for scope, leaf in _ATOM_PAIR_FEATURES.items():
        for name in (scope, f"{scope}_1"):
            out.update(b.dense(state, f"{encoder}.{leaf}", f"{prefix}{name}"))
    return out


def atom_transformer(state: State, prefix: str, scope: str, label: str) -> Params:
    """Map a cross-attention atom transformer with one pair norm for the stack."""
    count = count_blocks(state, f"{prefix}.blocks")
    return {
        **under(
            f"{scope}/__layer_stack_with_per_layer",
            stacked_blocks(
                f"{prefix}.blocks",
                count,
                lambda p: b.diffusion_block(
                    state, p, DIFFUSION_NAMES, label, cross=True
                ),
            ),
        ),
        **b.layer_norm(
            state,
            f"{prefix}.layer_norm_z",
            f"{scope}/pair_input_layer_norm",
            offset=False,
        ),
        f"{scope}/pair_logits_projection/weights": b.stacked_pair_bias(
            state, f"{prefix}.blocks", count, "attention_pair_bias.linear_z"
        ),
    }


def _diffusion(state: State, count: int) -> Params:
    """Diffusion conditioning, atom encoder / decoder, token transformer, Fourier."""
    dm = "diffusion_module"
    ae = f"{dm}.atom_attention_encoder"
    ad = f"{dm}.atom_attention_decoder"
    dc = f"{dm}.diffusion_conditioning"
    h = DIFFUSION
    scale = lambda prefix, scope: b.layer_norm(state, prefix, scope, offset=False)
    out: Params = {
        **atom_features(state, ae, f"{h}/diffusion_"),
        **b.dense(state, f"{ae}.linear_z", f"{h}/diffusion_embed_trunk_pair_cond"),
        **b.dense(state, f"{ae}.linear_s", f"{h}/diffusion_embed_trunk_single_cond"),
        **scale(f"{ae}.layer_norm_z", f"{h}/diffusion_lnorm_trunk_pair_cond"),
        **scale(f"{ae}.layer_norm_s", f"{h}/diffusion_lnorm_trunk_single_cond"),
        **b.dense(state, f"{ae}.linear_r", f"{h}/diffusion_atom_positions_to_features"),
        **scale(f"{ad}.layer_norm_q", f"{h}/diffusion_atom_features_layer_norm"),
        **b.dense(
            state, f"{ad}.linear_q", f"{h}/diffusion_atom_features_to_position_update"
        ),
        **b.dense(
            state,
            f"{ad}.linear_a",
            f"{h}/diffusion_project_token_features_for_broadcast",
        ),
        **scale(f"{dc}.layer_norm_z", f"{h}/pair_cond_initial_norm"),
        **b.dense(state, f"{dc}.linear_z", f"{h}/pair_cond_initial_projection"),
        **scale(f"{dc}.layer_norm_s", f"{h}/single_cond_initial_norm"),
        **b.dense(state, f"{dc}.linear_s", f"{h}/single_cond_initial_projection"),
        **scale(f"{dc}.layer_norm_f", f"{h}/noise_embedding_initial_norm"),
        **b.dense(state, f"{dc}.linear_f", f"{h}/noise_embedding_initial_projection"),
        **scale(f"{dm}.proj_s.0", f"{h}/single_cond_embedding_norm"),
        **b.dense(state, f"{dm}.proj_s.1", f"{h}/single_cond_embedding_projection"),
        **scale(f"{dm}.layer_norm_a", f"{h}/output_norm"),
        **fourier(state),
    }
    for side, encoder in (("encoder", ae), ("decoder", ad)):
        label = f"diffusion_atom_transformer_{side}"
        out.update(
            atom_transformer(
                state, f"{encoder}.atom_transformer", f"{h}/{label}", label
            )
        )
    for kind in ("pair", "single"):
        for i in (0, 1):
            source = f"{dc}.{kind}_transitions.{i}"
            label = f"{h}/{kind}_transition_{i}ffw_"
            out.update(
                b.layer_norm(state, f"{source}.layer_norm", f"{label}layer_norm")
            )
            out.update(b.dense(state, f"{source}.linear", f"{label}transition1"))
            out.update(b.dense(state, f"{source}.linear_o", f"{label}transition2"))
    out.update(_token_transformer(state, f"{dm}.diffusion_transformer", count))
    return out


def _token_transformer(state: State, prefix: str, count: int) -> Params:
    """Map the token transformer, nested ``[count // 4, 4]``, pair biases alike."""
    groups = max(1, count // TRANSFORMER_GROUP)
    stack = f"{DIFFUSION}/transformer/__layer_stack_with_per_layer"
    blocks = [
        b.diffusion_block(
            state, f"{prefix}.blocks.{i}", DIFFUSION_NAMES, "transformer", cross=False
        )
        for i in range(count)
    ]
    bias = b.stacked_pair_bias(
        state, f"{prefix}.blocks", count, "attention_pair_bias.linear_z"
    )  # [c, count, heads] -> [groups, c, count // groups, heads]
    bias = bias.reshape(bias.shape[0], groups, -1, bias.shape[2]).transpose(1, 0, 2, 3)
    return {
        **b.layer_norm(
            state,
            f"{prefix}.layer_norm_z",
            f"{DIFFUSION}/transformer/pair_input_layer_norm",
            offset=False,
        ),
        **under(f"{stack}/__layer_stack_with_per_layer", stack_grouped(blocks, groups)),
        f"{stack}/pair_logits_projection/weights": bias,
    }


def fourier(state: State) -> Params:
    """Map the trained Fourier noise embedding (one in the release)."""
    found = {}
    for leaf in ("weight", "bias"):
        names = [n for n in state if n.endswith(f"fourier_embedding.{leaf}")]
        if len(names) != 1:
            message = f"Expected one fourier_embedding.{leaf}, found {names}"
            raise KeyError(message)
        found[leaf] = np.ravel(get(state, names[0]))
    return {
        f"{DIFFUSION}/fourier_embedding_weight": found["weight"],
        f"{DIFFUSION}/fourier_embedding_bias": found["bias"],
    }
