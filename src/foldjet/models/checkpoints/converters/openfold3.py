"""OpenFold3 (AlQuraishi Lab, Apache-2.0) releases -> FoldJet's parameter blob.

Two releases, one map. ``openfold3`` is preview-2 (FoldJet's public
``openfold3-preview2``), ``openbind0`` is v0.5.0 "OpenBind" (FoldJet's public
``openfold3``). They differ in one family of tensors: OpenBind normalises the
diffusion transformer's pair input once for the whole stack (AF3's layout,
``__layer_stack_with_per_layer``), preview-2 once per block
(``__layer_stack_no_per_layer``). The release is told apart by that tensor,
never by its file name, and a release converted under the other's name is
refused.

The rest is the OpenFold lineage: split SwiGLU and triangle halves, the
32-class residue alphabet (:mod:`.alphabets`), 0-based elements over 119
classes (padded to 128), and per-atom confidence logits for 23 atoms padded
to 24. The release carries the diffusion module twice (also under
``sample_diffusion.``); the un-prefixed copy is read.
"""

# SPDX-License-Identifier: Apache-2.0
# Builds on af3-any-model (sokrypton/alphafold3, branch af3-any-model; now
# sokrypton/colabfold-jax). Notice: licenses/THIRD_PARTY_NOTICES.md.
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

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
    under,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

MODELS = ("openfold3", "openbind0")

#: Blocks per group of the token transformer's nested layer stack.
TRANSFORMER_GROUP = 4
#: Element classes of FoldJet's reference-element one-hot.
ELEMENTS = 128
CONFIDENCE_ATOMS = 24
PLDDT_BINS = 50
RESOLVED_BINS = 2

EVOFORMER = "diffuser/evoformer"
CONFIDENCE = "diffuser/confidence_head"
DIFFUSION = "diffuser/~/diffusion_head"
DM = "diffusion_module"
TOKEN_TRANSFORMER = f"{DM}.diffusion_transformer"

#: Present only in a release whose diffusion transformer shares one pair norm.
SHARED_PAIR_NORM = f"{TOKEN_TRANSFORMER}.layer_norm_z.weight"

_TRANSITION = b.TransitionNames(
    norm="layer_norm", up=("swiglu.linear_a", "swiglu.linear_b"), down="linear_out"
)

NAMES = b.PairformerNames(
    transition=_TRANSITION,
    triangle=b.TriangleNames(
        projection=("linear_a_p", "linear_b_p"), gate=("linear_a_g", "linear_b_g")
    ),
    grid=b.GridAttentionNames(pair_bias="linear_z"),
    single=b.SingleAttentionNames(norm="layer_norm_a"),
    msa=b.MsaAttentionNames(v="linear_v", gate="linear_g", out="linear_o"),
    outer_product=b.OuterProductNames(out="linear_out"),
)

#: Atom transformers (both releases) and OpenBind's token transformer: one
#: pair norm for the stack, so no per-block pair input.
DIFFUSION_NAMES = b.DiffusionBlockNames(
    adaptive=b.AdaptiveNormNames(
        norm="layer_norm_s", scale="linear_g", bias="linear_s"
    ),
    self_norm="layer_norm_a",
    query_norm="layer_norm_a_q",
    key_norm="layer_norm_a_k",
    output_gate="linear_ada_out",
    transition="conditioned_transition",
    transition_norm="layer_norm",
    transition_up=("swiglu.linear_a", "swiglu.linear_b"),
    transition_down="linear_out",
    transition_gate="linear_g",
)

#: Preview-2's token transformer: the pair norm and bias projection per block.
PER_BLOCK_NAMES = replace(DIFFUSION_NAMES, pair_norm="layer_norm_z")


def load(checkpoint: Path) -> dict:
    """Load the release's state dict (its EMA weights where it carries them).

    A released inference checkpoint is the bare state dict; a training
    checkpoint keeps the EMA copy under ``ema/params``, a DeepSpeed or Lightning
    one under ``module`` / ``state_dict`` with a ``model.`` prefix.
    """
    import torch  # noqa: PLC0415 - only conversion reads a PyTorch release

    loaded = torch.load(
        Path(checkpoint).expanduser(), map_location="cpu", weights_only=True
    )
    if "ema" in loaded:
        return dict(loaded["ema"]["params"])
    for key in ("module", "state_dict"):
        if key in loaded:
            return {
                name.removeprefix("model."): value
                for name, value in loaded[key].items()
            }
    return dict(loaded)


def release_model(state: State) -> str:
    """Which model name this checkpoint is, by the tensors it carries."""
    return "openbind0" if SHARED_PAIR_NORM in state else "openfold3"


def dimensions(state: State) -> dict[str, int]:
    """Block counts and widths of an OpenFold3 checkpoint, read off its tensors."""
    return {
        "n_pairformer": count_blocks(state, "pairformer_stack.blocks"),
        "n_msa": count_blocks(state, "msa_module.blocks"),
        "n_template": count_blocks(
            state, "template_embedder.template_pair_stack.blocks"
        ),
        "n_confidence": count_blocks(
            state, "aux_heads.pairformer_embedding.pairformer_stack.blocks"
        ),
        "n_diff_token": count_blocks(state, f"{TOKEN_TRANSFORMER}.blocks"),
        "c_z": int(get(state, "layer_norm_z.weight").shape[0]),
        "c_s": int(get(state, "layer_norm_s.weight").shape[0]),
    }


def check(model: str, state: State, dims: Mapping[str, int]) -> None:
    """Refuse the other release, or a checkpoint that is not ``model``'s graph."""
    from foldjet.modules.dense.spec import SPECS  # noqa: PLC0415 - spec table

    found = release_model(state)
    if found != model:
        message = (
            f"Checkpoint is {found}, not {model}: OpenBind carries one shared "
            f"{SHARED_PAIR_NORM!r}, preview-2 one per block"
        )
        raise ValueError(message)
    spec = SPECS[model]
    release.check_dimensions(
        model,
        dims,
        {
            "n_pairformer": spec.trunk_layers,
            "n_msa": spec.msa_layers,
            "n_template": spec.template_layers,
            "n_confidence": spec.confidence_layers,
            "n_diff_token": spec.diffusion_blocks,
            "c_z": spec.pair_channel,
        },
    )


def convert(model: str, checkpoint: Path, output: Path) -> Path:
    """Convert the OpenFold3 release ``checkpoint`` to ``output/<model>.bin.zst``."""
    state = load(checkpoint)
    check(model, state, dimensions(state))
    return write_blob(Path(output) / f"{model}.bin.zst", parameters(state))


def parameters(state: State) -> Params:
    """Every FoldJet record of an OpenFold3 state dict."""
    dims = dimensions(state)
    pairformer = lambda p: b.pairformer_block(
        state, p, NAMES, pair="pair_stack", single="attn_pair_bias"
    )
    encoder = "input_embedder.atom_attn_enc"
    label = "evoformer_conditioning_atom_transformer_encoder"
    return {
        **_embeddings(state),
        **under(
            f"{EVOFORMER}/__layer_stack_no_per_layer/msa_stack",
            stacked_blocks(
                "msa_module.blocks", dims["n_msa"], lambda p: _msa(state, p)
            ),
        ),
        **under(
            f"{EVOFORMER}/__layer_stack_no_per_layer_1/trunk_pairformer",
            stacked_blocks("pairformer_stack.blocks", dims["n_pairformer"], pairformer),
        ),
        **_template(state, dims["n_template"]),
        **_confidence(state, dims["n_confidence"], pairformer),
        **b.dense(
            state, "aux_heads.distogram.linear", "diffuser/distogram_head/half_logits"
        ),
        **atom_features(state, encoder, "diffuser/evoformer_conditioning_"),
        **atom_transformer(
            state, f"{encoder}.atom_transformer", f"diffuser/{label}", label
        ),
        **_diffusion(state, dims),
    }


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
    row = f"{prefix}.msa_att_row"
    if f"{row}.{NAMES.msa.norm}.weight" in state:
        out.update(under("msa_attention1", b.msa_attention(state, row, NAMES.msa)))
    transition = f"{prefix}.msa_transition"
    if f"{transition}.{_TRANSITION.norm}.weight" in state:
        out.update(
            under("msa_transition", b.transition(state, transition, _TRANSITION))
        )
    return out


def _embeddings(state: State) -> Params:
    """Recycling, input, relative-position, bond and MSA-input projections."""
    rows = lambda name: alphabets.target_feat_rows(linear(get(state, name)))
    e = EVOFORMER
    return {
        **b.layer_norm(state, "layer_norm_z", f"{e}/prev_embedding_layer_norm"),
        **b.dense(state, "linear_z", f"{e}/prev_embedding"),
        **b.layer_norm(state, "layer_norm_s", f"{e}/prev_single_embedding_layer_norm"),
        **b.dense(state, "linear_s", f"{e}/prev_single_embedding"),
        f"{e}/single_activations/weights": rows("input_embedder.linear_s.weight"),
        f"{e}/left_single/weights": rows("input_embedder.linear_z_i.weight"),
        f"{e}/right_single/weights": rows("input_embedder.linear_z_j.weight"),
        **b.dense(
            state,
            "input_embedder.linear_relpos",
            f"{e}/~_relative_encoding/position_activations",
        ),
        **b.dense(state, "input_embedder.linear_token_bonds", f"{e}/bond_embedding"),
        f"{e}/msa_activations/weights": alphabets.msa_rows(
            linear(get(state, "msa_module_embedder.linear_m.weight"))
        ),
        f"{e}/extra_msa_target_feat/weights": rows(
            "msa_module_embedder.linear_s_input.weight"
        ),
    }


#: FoldJet's ``template_pair_embedding_<i>`` -> OpenFold3 linear and its kind.
#: The restype projections cross: ``aatype_linear_1`` embeds row ``i``
#: (FoldJet's index 3), ``aatype_linear_2`` column ``j`` (index 2).
_TEMPLATE_FEATURES = (
    ("dgram_linear", "linear"),
    ("pseudo_beta_mask_linear", "scalar"),
    ("aatype_linear_2", "restype"),
    ("aatype_linear_1", "restype"),
    ("x_linear", "scalar"),
    ("y_linear", "scalar"),
    ("z_linear", "scalar"),
    ("backbone_mask_linear", "scalar"),
    ("linear_z", "linear"),
)


def _template(state: State, layers: int) -> Params:
    """Map the per-feature template embedder and its pair-only stack."""
    te = "template_embedder"
    embedder = f"{te}.template_pair_embedder"
    pair_stack = f"{te}.template_pair_stack"
    t = f"{EVOFORMER}/template_embedding"
    single = f"{t}/single_template_embedding"
    out = {
        **b.dense(state, f"{te}.linear_t", f"{t}/output_linear"),
        **b.layer_norm(
            state, f"{embedder}.layer_norm_z", f"{single}/query_embedding_norm"
        ),
        **b.layer_norm(
            state, f"{pair_stack}.layer_norm", f"{single}/output_layer_norm"
        ),
        **under(
            f"{single}/__layer_stack_no_per_layer/template_embedding_iteration",
            stacked_blocks(
                f"{pair_stack}.blocks",
                layers,
                lambda p: b.pair_stack(state, p, NAMES),
            ),
        ),
    }
    for index, (leaf, kind) in enumerate(_TEMPLATE_FEATURES):
        weight = get(state, f"{embedder}.{leaf}.weight")
        if kind == "scalar":
            value = weight.squeeze(-1)
        elif kind == "restype":
            value = linear(weight)[alphabets.OPENFOLD_RESTYPE]
        else:
            value = linear(weight)
        out[f"{single}/template_pair_embedding_{index}/weights"] = value
    return out


def _per_atom(state: State, name: str, bins: int) -> np.ndarray:
    """``[atoms * bins, c_s]`` logits -> ``[c_s, CONFIDENCE_ATOMS, bins]``."""
    w = get(state, name)
    by_atom = w.reshape(-1, bins, w.shape[1]).transpose(0, 2, 1)
    return per_atom_logits(by_atom, CONFIDENCE_ATOMS)


def _confidence(state: State, layers: int, pairformer: Callable[[str], dict]) -> Params:
    """Confidence head: its pairformer, input projections and logit heads.

    OpenFold3 embeds ``linear_i`` along rows and ``linear_j`` along columns;
    FoldJet's confidence embedding is the other way round (``left`` indexes
    columns), so ``linear_i`` is the right projection here.
    """
    heads = "aux_heads"
    pe = f"{heads}.pairformer_embedding"
    c = CONFIDENCE
    features = f"{c}/~_embed_features"
    rows = lambda name: alphabets.target_feat_rows(linear(get(state, name)))
    return {
        **under(
            f"{c}/__layer_stack_no_per_layer/confidence_pairformer",
            stacked_blocks(f"{pe}.pairformer_stack.blocks", layers, pairformer),
        ),
        f"{features}/right_target_feat_project/weights": rows(f"{pe}.linear_i.weight"),
        f"{features}/left_target_feat_project/weights": rows(f"{pe}.linear_j.weight"),
        **b.dense(state, f"{pe}.linear_distance", f"{features}/distogram_feat_project"),
        **b.layer_norm(state, f"{heads}.pde.layer_norm", f"{c}/logits_ln"),
        **b.dense(state, f"{heads}.pde.linear", f"{c}/left_half_distance_logits"),
        **b.layer_norm(state, f"{heads}.pae.layer_norm", f"{c}/pae_logits_ln"),
        **b.dense(state, f"{heads}.pae.linear", f"{c}/pae_logits"),
        **b.layer_norm(state, f"{heads}.plddt.layer_norm", f"{c}/plddt_logits_ln"),
        f"{c}/plddt_logits/weights": _per_atom(
            state, f"{heads}.plddt.linear.weight", PLDDT_BINS
        ),
        **b.layer_norm(
            state,
            f"{heads}.experimentally_resolved.layer_norm",
            f"{c}/experimentally_resolved_ln",
        ),
        f"{c}/experimentally_resolved_logits/weights": _per_atom(
            state, f"{heads}.experimentally_resolved.linear.weight", RESOLVED_BINS
        ),
    }


def element_rows(weight: np.ndarray) -> np.ndarray:
    """``[119, c]`` 0-based element rows -> FoldJet's 128 1-based rows."""
    pad = np.zeros((ELEMENTS - weight.shape[0], *weight.shape[1:]), weight.dtype)
    return shift_element_rows(np.concatenate([weight, pad]))


#: Atom-encoder record -> OpenFold3 linear (under the encoder); the pair
#: projections (``True``) are also written under the ``_1`` name.
_ATOM_FEATURES = (
    ("embed_ref_pos", "ref_atom_feature_embedder.linear_ref_pos", False),
    ("embed_ref_mask", "ref_atom_feature_embedder.linear_ref_mask", False),
    ("embed_ref_charge", "ref_atom_feature_embedder.linear_ref_charge", False),
    ("embed_ref_atom_name", "ref_atom_feature_embedder.linear_ref_atom_chars", False),
    ("embed_pair_offsets", "ref_atom_feature_embedder.linear_ref_offset", True),
    ("embed_pair_distances", "ref_atom_feature_embedder.linear_inv_sq_dists", True),
    ("embed_pair_offsets_valid", "ref_atom_feature_embedder.linear_valid_mask", False),
    ("single_to_pair_cond_row", "linear_l", True),
    ("single_to_pair_cond_col", "linear_m", True),
    ("pair_mlp_1", "pair_mlp.1", False),
    ("pair_mlp_2", "pair_mlp.3", False),
    ("pair_mlp_3", "pair_mlp.5", False),
    ("project_atom_features_for_aggr", "linear_q.0", False),
)


def atom_features(state: State, encoder: str, prefix: str) -> Params:
    """Reference-feature and atom-pair projections; ``prefix`` starts each scope."""
    out = {}
    for scope, leaf, twin in _ATOM_FEATURES:
        names = (scope, f"{scope}_1") if twin else (scope,)
        for name in names:
            out.update(b.dense(state, f"{encoder}.{leaf}", f"{prefix}{name}"))
    element = linear(
        get(state, f"{encoder}.ref_atom_feature_embedder.linear_ref_element.weight")
    )
    out[f"{prefix}embed_ref_element/weights"] = element_rows(element)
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


def swiglu_transition(state: State, prefix: str, label: str) -> Params:
    """Map a conditioning transition to ``{label}ffw_{layer_norm,transition1,2}``."""
    return {
        **b.layer_norm(state, f"{prefix}.layer_norm", f"{label}ffw_layer_norm"),
        f"{label}ffw_transition1/weights": glu_concatenated(
            get(state, f"{prefix}.swiglu.linear_a.weight"),
            get(state, f"{prefix}.swiglu.linear_b.weight"),
        ),
        **b.dense(state, f"{prefix}.linear_out", f"{label}ffw_transition2"),
    }


def _diffusion(state: State, dims: Mapping[str, int]) -> Params:
    """Diffusion conditioning, atom encoder / decoder and token transformer."""
    dc = f"{DM}.diffusion_conditioning"
    ae = f"{DM}.atom_attn_enc"
    ad = f"{DM}.atom_attn_dec"
    noisy = f"{ae}.noisy_position_embedder"
    h = DIFFUSION
    scale = lambda prefix, scope: b.layer_norm(state, prefix, scope, offset=False)
    single = lambda values: alphabets.single_condition_rows(values, dims["c_s"])
    out: Params = {
        **scale(f"{dc}.layer_norm_z", f"{h}/pair_cond_initial_norm"),
        **b.dense(state, f"{dc}.linear_z", f"{h}/pair_cond_initial_projection"),
        **swiglu_transition(state, f"{dc}.transition_z.0", f"{h}/pair_transition_0"),
        **swiglu_transition(state, f"{dc}.transition_z.1", f"{h}/pair_transition_1"),
        f"{h}/single_cond_initial_norm/scale": single(
            get(state, f"{dc}.layer_norm_s.weight")
        ),
        f"{h}/single_cond_initial_projection/weights": single(
            linear(get(state, f"{dc}.linear_s.weight"))
        ),
        **scale(f"{dc}.layer_norm_n", f"{h}/noise_embedding_initial_norm"),
        **b.dense(state, f"{dc}.linear_n", f"{h}/noise_embedding_initial_projection"),
        f"{h}/fourier_embedding_weight": get(state, f"{dc}.fourier_emb.w"),
        f"{h}/fourier_embedding_bias": get(state, f"{dc}.fourier_emb.b"),
        **swiglu_transition(state, f"{dc}.transition_s.0", f"{h}/single_transition_0"),
        **swiglu_transition(state, f"{dc}.transition_s.1", f"{h}/single_transition_1"),
        **atom_features(state, ae, f"{h}/diffusion_"),
        **b.dense(state, f"{noisy}.linear_s", f"{h}/diffusion_embed_trunk_single_cond"),
        **scale(f"{noisy}.layer_norm_s", f"{h}/diffusion_lnorm_trunk_single_cond"),
        **b.dense(state, f"{noisy}.linear_z", f"{h}/diffusion_embed_trunk_pair_cond"),
        **scale(f"{noisy}.layer_norm_z", f"{h}/diffusion_lnorm_trunk_pair_cond"),
        **b.dense(
            state, f"{noisy}.linear_r", f"{h}/diffusion_atom_positions_to_features"
        ),
        **b.dense(
            state,
            f"{ad}.linear_q_in",
            f"{h}/diffusion_project_token_features_for_broadcast",
        ),
        **scale(f"{ad}.layer_norm", f"{h}/diffusion_atom_features_layer_norm"),
        **b.dense(
            state,
            f"{ad}.linear_q_out",
            f"{h}/diffusion_atom_features_to_position_update",
        ),
        **scale(f"{DM}.layer_norm_s", f"{h}/single_cond_embedding_norm"),
        **b.dense(state, f"{DM}.linear_s", f"{h}/single_cond_embedding_projection"),
        **scale(f"{DM}.layer_norm_a", f"{h}/output_norm"),
    }
    for side, module in (("encoder", ae), ("decoder", ad)):
        label = f"diffusion_atom_transformer_{side}"
        out.update(
            atom_transformer(state, f"{module}.atom_transformer", f"{h}/{label}", label)
        )
    out.update(token_transformer(state, dims["n_diff_token"]))
    return out


def token_transformer(state: State, count: int) -> Params:
    """Map the token transformer, nested ``[count // 4, 4]``.

    With a shared pair norm (OpenBind) the norm sits at the transformer scope
    and the per-block bias projections are grouped like the blocks,
    ``[groups, c_z, count // groups, heads]``; with per-block norms
    (preview-2) both live inside every block.
    """
    groups = max(1, count // TRANSFORMER_GROUP)
    shared = SHARED_PAIR_NORM in state
    names = DIFFUSION_NAMES if shared else PER_BLOCK_NAMES
    blocks = stack_grouped(
        (
            b.diffusion_block(
                state,
                f"{TOKEN_TRANSFORMER}.blocks.{i}",
                names,
                "transformer",
                cross=False,
            )
            for i in range(count)
        ),
        groups,
    )
    scope = f"{DIFFUSION}/transformer"
    if not shared:
        stack = f"{scope}/__layer_stack_no_per_layer"
        return under(f"{stack}/__layer_stack_no_per_layer", blocks)
    stack = f"{scope}/__layer_stack_with_per_layer"
    bias = b.stacked_pair_bias(
        state, f"{TOKEN_TRANSFORMER}.blocks", count, "attention_pair_bias.linear_z"
    )  # [c_z, count, heads] -> [groups, c_z, count // groups, heads]
    bias = bias.reshape(bias.shape[0], groups, -1, bias.shape[2]).transpose(1, 0, 2, 3)
    return {
        **b.layer_norm(
            state,
            f"{TOKEN_TRANSFORMER}.layer_norm_z",
            f"{scope}/pair_input_layer_norm",
            offset=False,
        ),
        **under(f"{stack}/__layer_stack_with_per_layer", blocks),
        f"{stack}/pair_logits_projection/weights": bias,
    }
