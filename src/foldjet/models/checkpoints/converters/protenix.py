"""Protenix (ByteDance, Apache-2.0) releases -> FoldJet's parameter blob.

One map serves every Protenix model type: they differ only in block counts
and widths (v2 widens the trunk pair to 256 channels), which are read off the
checkpoint and then checked against FoldJet's spec of the model asked for. A
model whose graph does not match the release is refused before anything is
mapped, since a wrong pairing would load and be wrong everywhere.

OpenDDE reuses the leaf names and the atom-side maps of this module.
"""

# SPDX-License-Identifier: Apache-2.0
# Builds on af3-any-model (sokrypton/alphafold3, branch af3-any-model; now
# sokrypton/colabfold-jax). Notice: licenses/THIRD_PARTY_NOTICES.md.
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from foldjet.models.checkpoints.converters import alphabets, release
from foldjet.models.checkpoints.converters import blocks as b
from foldjet.models.checkpoints.converters.records import Params, write_blob
from foldjet.models.checkpoints.converters.tensors import (
    State,
    count_blocks,
    get,
    glu_concatenated,
    linear,
    per_atom_logits,
    shift_element_rows,
    stack_grouped,
    stacked_blocks,
    strip_prefix,
    under,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

MODELS = ("protenix1", "protenix2")

#: Atom slots per token of the per-atom confidence heads.
CONFIDENCE_ATOMS = 24
PLDDT_BINS = 50
RESOLVED_BINS = 2
#: Blocks per group of the token transformer's nested layer stack.
TRANSFORMER_GROUP = 4

EVOFORMER = "diffuser/evoformer"
CONFIDENCE = "diffuser/confidence_head"
DIFFUSION = "diffuser/~/diffusion_head"
ATOM_BLOCKS = "atom_transformer.diffusion_transformer.blocks"

NAMES = b.PairformerNames(
    transition=b.TransitionNames(
        norm="layernorm1",
        up=("linear_no_bias_a", "linear_no_bias_b"),
        down="linear_no_bias",
    ),
    triangle=b.TriangleNames(
        projection=("linear_a_p", "linear_b_p"), gate=("linear_a_g", "linear_b_g")
    ),
    single=b.SingleAttentionNames(
        norm="layernorm_a",
        pair_norm="layernorm_z",
        pair_bias="linear_nobias_z",
        attention=b.AttentionNames(module="attention"),
    ),
    msa=b.MsaAttentionNames(
        norm="layernorm_m",
        pair_norm="layernorm_z",
        pair_bias="linear_no_bias_z",
        v="linear_no_bias_mv",
        gate="linear_no_bias_mg",
        out="linear_no_bias_out",
    ),
    outer_product=b.OuterProductNames(out="linear_out"),
)

#: Protenix's diffusion and atom transformers normalise the pair input per block.
DIFFUSION_NAMES = b.DiffusionBlockNames(
    adaptive=b.AdaptiveNormNames(
        norm="layernorm_s", scale="linear_s", bias="linear_nobias_s"
    ),
    self_norm="layernorm_a",
    query_norm="layernorm_a",
    key_norm="layernorm_kv",
    attention=b.AttentionNames(module="attention"),
    output_gate="linear_a_last",
    transition="conditioned_transition_block",
    transition_norm="adaln",
    transition_up=("linear_nobias_a1", "linear_nobias_a2"),
    transition_down="linear_nobias_b",
    pair_norm="layernorm_z",
    pair_bias="linear_nobias_z",
)


def load(checkpoint: Path) -> dict:
    """Load the release's state dict, ``module.`` prefixes dropped."""
    import torch  # noqa: PLC0415 - only conversion reads a PyTorch release

    loaded = torch.load(Path(checkpoint).expanduser(), map_location="cpu")
    state = loaded.get("model", loaded) if isinstance(loaded, dict) else loaded
    return strip_prefix(state)


def dimensions(state: State) -> dict[str, int]:
    """Block counts and widths of a Protenix checkpoint, read off its tensors.

    The two atom encoders are counted separately: a model type may give the
    diffusion encoder fewer blocks than the input embedder's.
    """
    dm = "diffusion_module"
    return {
        "n_msa": count_blocks(state, "msa_module.blocks"),
        "n_pairformer": count_blocks(state, "pairformer_stack.blocks"),
        "n_template": count_blocks(state, "template_embedder.pairformer_stack.blocks"),
        "n_confidence": count_blocks(state, "confidence_head.pairformer_stack.blocks"),
        "n_diff_token": count_blocks(state, f"{dm}.diffusion_transformer.blocks"),
        "n_diff_atom_enc": count_blocks(
            state, f"{dm}.atom_attention_encoder.{ATOM_BLOCKS}"
        ),
        "n_diff_atom_dec": count_blocks(
            state, f"{dm}.atom_attention_decoder.{ATOM_BLOCKS}"
        ),
        "n_input_atom_enc": count_blocks(
            state, f"input_embedder.atom_attention_encoder.{ATOM_BLOCKS}"
        ),
        "c_z": int(
            get(state, "pairformer_stack.blocks.0.tri_mul_out.linear_a_p.weight").shape[
                0
            ]
        ),
        "c_s": int(get(state, "linear_no_bias_sinit.weight").shape[0]),
    }


def check(model: str, dims: Mapping[str, int]) -> None:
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
    """Convert the Protenix release ``checkpoint`` to ``output/<model>.bin.zst``."""
    state = load(checkpoint)
    check(model, dimensions(state))
    return write_blob(Path(output) / f"{model}.bin.zst", parameters(state))


def parameters(state: State) -> Params:
    """Every FoldJet record of a Protenix state dict."""
    dims = dimensions(state)
    params: Params = {
        **_embeddings(state),
        **under(
            f"{EVOFORMER}/__layer_stack_no_per_layer/msa_stack",
            stacked_blocks(
                "msa_module.blocks", dims["n_msa"], lambda p: msa_block(state, p, NAMES)
            ),
        ),
        **under(
            f"{EVOFORMER}/__layer_stack_no_per_layer_1/trunk_pairformer",
            stacked_blocks(
                "pairformer_stack.blocks",
                dims["n_pairformer"],
                lambda p: b.pairformer_block(state, p, NAMES),
            ),
        ),
        **_confidence(state, dims["n_confidence"]),
        **b.dense_bias(
            state, "distogram_head.linear", "diffuser/distogram_head/half_logits"
        ),
    }
    # A templateless release (the v0.5.0 lineage) still carries the fused
    # embedder but never runs it: map the template only where blocks exist.
    if dims["n_template"]:
        params.update(_template(state, dims["n_template"]))
    encoder = "input_embedder.atom_attention_encoder"
    params.update(atom_features(state, encoder, "diffuser/evoformer_conditioning_"))
    label = "evoformer_conditioning_atom_transformer_encoder"
    params.update(
        atom_transformer(
            state,
            f"{encoder}.{ATOM_BLOCKS}",
            dims["n_input_atom_enc"],
            f"diffuser/{label}",
            label,
        )
    )
    params.update(diffusion(state, dims))
    return params


def msa_block(state: State, prefix: str, names: b.PairformerNames) -> dict:
    """One MSA-module block; the last one of a release may lack the MSA update."""
    out = {}
    msa = f"{prefix}.msa_stack"
    if f"{msa}.msa_pair_weighted_averaging.{names.msa.norm}.weight" in state:
        out.update(
            under(
                "msa_attention1",
                b.msa_attention(state, f"{msa}.msa_pair_weighted_averaging", names.msa),
            )
        )
        out.update(
            under(
                "msa_transition",
                b.transition(state, f"{msa}.transition_m", names.transition),
            )
        )
    out.update(
        under(
            "outer_product_mean",
            b.outer_product_mean(
                state, f"{prefix}.outer_product_mean_msa", names.outer_product
            ),
        )
    )
    out.update(b.pair_stack(state, f"{prefix}.pair_stack", names))
    return out


def _embeddings(state: State) -> Params:
    """Input, recycling, relative-position, bond and MSA-input projections.

    Protenix builds the pair init from its single init, ``z = zinit(sinit(f))``;
    FoldJet's graph projects the target features straight to the pair, so
    ``left_single`` / ``right_single`` are the composed ``zinit @ sinit``.
    """
    rows = alphabets.target_feat_rows
    sinit = get(state, "linear_no_bias_sinit.weight")
    left = get(state, "linear_no_bias_zinit1.weight")
    right = get(state, "linear_no_bias_zinit2.weight")
    e = EVOFORMER
    return {
        **b.layer_norm(state, "layernorm_z_cycle", f"{e}/prev_embedding_layer_norm"),
        **b.dense(state, "linear_no_bias_z_cycle", f"{e}/prev_embedding"),
        **b.layer_norm(state, "layernorm_s", f"{e}/prev_single_embedding_layer_norm"),
        **b.dense(state, "linear_no_bias_s", f"{e}/prev_single_embedding"),
        f"{e}/single_activations/weights": rows(linear(sinit)),
        f"{e}/left_single/weights": rows((left @ sinit).T),
        f"{e}/right_single/weights": rows((right @ sinit).T),
        **b.dense(
            state,
            "relative_position_encoding.linear_no_bias",
            f"{e}/~_relative_encoding/position_activations",
        ),
        **b.dense(state, "linear_no_bias_token_bond", f"{e}/bond_embedding"),
        f"{e}/msa_activations/weights": alphabets.msa_rows(
            linear(get(state, "msa_module.linear_no_bias_m.weight"))
        ),
        f"{e}/extra_msa_target_feat/weights": rows(
            linear(get(state, "msa_module.linear_no_bias_s.weight"))
        ),
    }


def _confidence(state: State, layers: int) -> Params:
    """Confidence head: its pairformer, input projections and logit heads."""
    head = "confidence_head"
    c = CONFIDENCE
    features = f"{c}/~_embed_features"
    rows = alphabets.target_feat_rows
    return {
        **under(
            f"{c}/__layer_stack_no_per_layer/confidence_pairformer",
            stacked_blocks(
                f"{head}.pairformer_stack.blocks",
                layers,
                lambda p: b.pairformer_block(state, p, NAMES),
            ),
        ),
        f"{features}/left_target_feat_project/weights": rows(
            linear(get(state, f"{head}.linear_no_bias_s1.weight"))
        ),
        f"{features}/right_target_feat_project/weights": rows(
            linear(get(state, f"{head}.linear_no_bias_s2.weight"))
        ),
        **b.dense(
            state, f"{head}.linear_no_bias_d", f"{features}/distogram_feat_project"
        ),
        **b.dense(
            state,
            f"{head}.linear_no_bias_d_wo_onehot",
            f"{features}/distance_feat_project",
        ),
        **b.layer_norm(state, f"{head}.input_strunk_ln", f"{c}/input_single_norm"),
        **b.layer_norm(state, f"{head}.pde_ln", f"{c}/logits_ln"),
        **b.dense(
            state, f"{head}.linear_no_bias_pde", f"{c}/left_half_distance_logits"
        ),
        **b.layer_norm(state, f"{head}.pae_ln", f"{c}/pae_logits_ln"),
        **b.dense(state, f"{head}.linear_no_bias_pae", f"{c}/pae_logits"),
        **b.layer_norm(state, f"{head}.plddt_ln", f"{c}/plddt_logits_ln"),
        f"{c}/plddt_logits/weights": per_atom_logits(
            get(state, f"{head}.plddt_weight"), CONFIDENCE_ATOMS
        ),
        **b.layer_norm(state, f"{head}.resolved_ln", f"{c}/experimentally_resolved_ln"),
        f"{c}/experimentally_resolved_logits/weights": per_atom_logits(
            get(state, f"{head}.resolved_weight"), CONFIDENCE_ATOMS
        ),
    }


def _template(state: State, layers: int) -> Params:
    """Map the fused template embedder and its pair-only pairformer."""
    te = "template_embedder"
    t = f"{EVOFORMER}/template_embedding"
    return {
        **b.layer_norm(state, f"{te}.layernorm_z", f"{t}/z_norm"),
        **b.layer_norm(state, f"{te}.layernorm_v", f"{t}/v_norm"),
        **b.dense(state, f"{te}.linear_no_bias_z", f"{t}/z_proj"),
        **b.dense(state, f"{te}.linear_no_bias_a", f"{t}/a_proj"),
        **b.dense(state, f"{te}.linear_no_bias_u", f"{t}/u_proj"),
        **under(
            f"{t}/__layer_stack_no_per_layer/tmpl_pairformer",
            stacked_blocks(
                f"{te}.pairformer_stack.blocks",
                layers,
                lambda p: b.pair_stack(state, p, NAMES),
            ),
        ),
    }


def atom_features(state: State, encoder: str, prefix: str) -> Params:
    """Map the reference-feature and atom-pair projections of an atom encoder.

    ``prefix`` is prepended to each record scope (``.../evoformer_conditioning_``
    or ``.../diffusion_``). The fused ``linear_no_bias_f`` splits into
    ``[mask 1, element 128, atom name 256]``; elements are 0-based in the
    release. The pair projections go under both the base and the ``_1`` name.
    """
    fused = get(state, f"{encoder}.linear_no_bias_f.weight")
    w = lambda leaf: linear(get(state, f"{encoder}.{leaf}.weight"))
    out = {
        f"{prefix}embed_ref_mask/weights": fused[:, 0:1].T,
        f"{prefix}embed_ref_element/weights": shift_element_rows(fused[:, 1:129].T),
        f"{prefix}embed_ref_atom_name/weights": fused[:, 129:385].T,
        f"{prefix}embed_ref_pos/weights": w("linear_no_bias_ref_pos"),
        f"{prefix}embed_ref_charge/weights": w("linear_no_bias_ref_charge"),
        f"{prefix}embed_pair_offsets_valid/weights": w("linear_no_bias_v"),
        f"{prefix}pair_mlp_1/weights": w("small_mlp.1"),
        f"{prefix}pair_mlp_2/weights": w("small_mlp.3"),
        f"{prefix}pair_mlp_3/weights": w("small_mlp.5"),
        f"{prefix}project_atom_features_for_aggr/weights": w("linear_no_bias_q"),
    }
    for scope, leaf in (
        ("embed_pair_offsets", "linear_no_bias_d"),
        ("embed_pair_distances", "linear_no_bias_invd"),
        ("single_to_pair_cond_row", "linear_no_bias_cl"),
        ("single_to_pair_cond_col", "linear_no_bias_cm"),
    ):
        out[f"{prefix}{scope}/weights"] = out[f"{prefix}{scope}_1/weights"] = w(leaf)
    return out


def atom_transformer(
    state: State, prefix: str, count: int, scope: str, label: str
) -> Params:
    """Map a cross-attention atom transformer with per-block pair input."""
    return under(
        f"{scope}/__layer_stack_no_per_layer",
        stacked_blocks(
            prefix,
            count,
            lambda p: b.diffusion_block(state, p, DIFFUSION_NAMES, label, cross=True),
        ),
    )


def swiglu_transition(state: State, prefix: str, label: str) -> Params:
    """Map a conditioning transition to ``{label}ffw_{layer_norm,transition1,2}``."""
    p = lambda leaf: f"{prefix}.{leaf}"
    return {
        **b.layer_norm(state, p("layernorm1"), f"{label}ffw_layer_norm"),
        f"{label}ffw_transition1/weights": glu_concatenated(
            get(state, p("linear_no_bias_a.weight")),
            get(state, p("linear_no_bias_b.weight")),
        ),
        **b.dense(state, p("linear_no_bias"), f"{label}ffw_transition2"),
    }


def diffusion(state: State, dims: Mapping[str, int]) -> Params:
    """Diffusion conditioning, atom encoder / decoder and token transformer."""
    dm = "diffusion_module"
    dc = f"{dm}.diffusion_conditioning"
    ae = f"{dm}.atom_attention_encoder"
    ad = f"{dm}.atom_attention_decoder"
    h = DIFFUSION
    single = alphabets.single_condition_rows
    c_s = dims["c_s"]
    out: Params = {
        **b.dense(state, f"{dc}.relpe.linear_no_bias", f"{h}/relpe_projection"),
        **b.layer_norm(
            state, f"{dc}.layernorm_z", f"{h}/pair_cond_initial_norm", offset=False
        ),
        **b.dense(state, f"{dc}.linear_no_bias_z", f"{h}/pair_cond_initial_projection"),
        **swiglu_transition(state, f"{dc}.transition_z1", f"{h}/pair_transition_0"),
        **swiglu_transition(state, f"{dc}.transition_z2", f"{h}/pair_transition_1"),
        f"{h}/single_cond_initial_norm/scale": single(
            get(state, f"{dc}.layernorm_s.weight"), c_s
        ),
        f"{h}/single_cond_initial_projection/weights": single(
            linear(get(state, f"{dc}.linear_no_bias_s.weight")), c_s
        ),
        **b.layer_norm(
            state,
            f"{dc}.layernorm_n",
            f"{h}/noise_embedding_initial_norm",
            offset=False,
        ),
        **b.dense(
            state, f"{dc}.linear_no_bias_n", f"{h}/noise_embedding_initial_projection"
        ),
        f"{h}/fourier_embedding_weight": get(state, f"{dc}.fourier_embedding.w"),
        f"{h}/fourier_embedding_bias": get(state, f"{dc}.fourier_embedding.b"),
        **swiglu_transition(state, f"{dc}.transition_s1", f"{h}/single_transition_0"),
        **swiglu_transition(state, f"{dc}.transition_s2", f"{h}/single_transition_1"),
        **atom_features(state, ae, f"{h}/diffusion_"),
        **b.dense(
            state, f"{ae}.linear_no_bias_s", f"{h}/diffusion_embed_trunk_single_cond"
        ),
        **b.layer_norm(
            state,
            f"{ae}.layernorm_s",
            f"{h}/diffusion_lnorm_trunk_single_cond",
            offset=False,
        ),
        **b.dense(
            state, f"{ae}.linear_no_bias_z", f"{h}/diffusion_embed_trunk_pair_cond"
        ),
        **b.layer_norm(
            state,
            f"{ae}.layernorm_z",
            f"{h}/diffusion_lnorm_trunk_pair_cond",
            offset=False,
        ),
        **b.dense(
            state, f"{ae}.linear_no_bias_r", f"{h}/diffusion_atom_positions_to_features"
        ),
        **b.dense(
            state,
            f"{ad}.linear_no_bias_a",
            f"{h}/diffusion_project_token_features_for_broadcast",
        ),
        **b.layer_norm(
            state,
            f"{ad}.layernorm_q",
            f"{h}/diffusion_atom_features_layer_norm",
            offset=False,
        ),
        **b.dense(
            state,
            f"{ad}.linear_no_bias_out",
            f"{h}/diffusion_atom_features_to_position_update",
        ),
        **b.layer_norm(
            state, f"{dm}.layernorm_s", f"{h}/single_cond_embedding_norm", offset=False
        ),
        **b.dense(
            state, f"{dm}.linear_no_bias_s", f"{h}/single_cond_embedding_projection"
        ),
        **b.layer_norm(state, f"{dm}.layernorm_a", f"{h}/output_norm", offset=False),
    }
    for side, block_count in (
        ("encoder", dims["n_diff_atom_enc"]),
        ("decoder", dims["n_diff_atom_dec"]),
    ):
        label = f"diffusion_atom_transformer_{side}"
        out.update(
            atom_transformer(
                state,
                f"{dm}.atom_attention_{side}.{ATOM_BLOCKS}",
                block_count,
                f"{h}/{label}",
                label,
            )
        )
    out.update(
        token_transformer(
            state, f"{dm}.diffusion_transformer.blocks", dims["n_diff_token"]
        )
    )
    return out


def token_transformer(state: State, prefix: str, count: int) -> Params:
    """Map the token transformer, nested ``[count // 4, 4]`` (one group if shorter)."""
    groups = max(1, count // TRANSFORMER_GROUP)
    blocks = [
        b.diffusion_block(
            state, f"{prefix}.{i}", DIFFUSION_NAMES, "transformer", cross=False
        )
        for i in range(count)
    ]
    return under(
        f"{DIFFUSION}/transformer/__layer_stack_no_per_layer/__layer_stack_no_per_layer",
        stack_grouped(blocks, groups),
    )
