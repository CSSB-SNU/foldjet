"""RoseTTAFold3 (RosettaCommons foundry) release -> FoldJet's parameter blob.

RF3 is an AF3-architecture model (pairformer trunk, AF3 diffusion module,
standard AF3 widths) with its own module names and a few details the other
families lack, all kept in this module:

* its residue alphabet transposes G/C and DG/DC against the OpenFold one
  (:data:`RESTYPE`), so every residue-indexed weight goes through it;
* each triangle multiplication fuses the a / b halves of its projection and
  gate into one ``[2 hidden, in]`` linear, split in block order;
* its MSA module is ONE block run ``msa_layers`` times: the same weights are
  written under every ``msa_stack`` layer;
* the outer product mean's left / right projections carry biases;
* diffusion and atom attentions norm their queries and keys
  (``query_layer_norm`` / ``key_layer_norm``) and have no query bias;
* the atom encoders take every reference feature through one fused linear
  (:data:`ATOM_FEATURE_COLUMNS`) and add a conformer embedding whose input is
  always zero here, written as the constant it evaluates to
  (:func:`conformer_embedding_bias`);
* the distogram symmetrises the pair BEFORE its linear, so FoldJet (which sums
  the two orientations after it) reads half the released bias.

The two evaluated records (conformer constant, halved distogram bias) are the
only arithmetic; everything else is a re-indexing of released tensors.
"""

# SPDX-License-Identifier: Apache-2.0
# Builds on af3-any-model (sokrypton/alphafold3, branch af3-any-model; now
# sokrypton/colabfold-jax). Notice: licenses/THIRD_PARTY_NOTICES.md.
from __future__ import annotations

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
    glu_interleaved,
    heads_last,
    join,
    linear,
    numpy_state,
    per_atom_logits,
    stack,
    stack_grouped,
    stacked_blocks,
    strip_prefix,
    under,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

MODELS = ("rosettafold3",)

#: ``RESTYPE[i]`` is RF3's residue class of FoldJet class ``i``. RF3 (atomworks)
#: orders the nucleic classes A, C, G, U, N / DA, DC, DG, DT, DN; the OpenFold
#: lineage A, G, C, U, N / DA, DG, DC, DT, DN. Protein, gap and unknown agree.
RESTYPE = np.array([*range(21), 31, 21, 23, 22, 24, 26, 28, 27, 29, 25], dtype=np.int32)
#: The 32-class MSA one-hot: FoldJet's extra class is RF3's unknown DNA.
MSA_CLASSES = np.array([*RESTYPE, alphabets.OPENFOLD_UNKNOWN_DNA], dtype=np.int32)

#: Atom slots per token of the per-atom confidence heads.
CONFIDENCE_ATOMS = 24
PLDDT_BINS = 50
RESOLVED_BINS = 2
#: Blocks per group of the token transformer's nested layer stack.
TRANSFORMER_GROUP = 4

EVOFORMER = "diffuser/evoformer"
CONFIDENCE = "diffuser/confidence_head"
DIFFUSION = "diffuser/~/diffusion_head"
MSA = "recycler.msa_module"
ATOM_BLOCKS = "atom_transformer.diffusion_transformer.blocks"
INPUT_ENCODER = "feature_initializer.input_feature_embedder.atom_attention_encoder"

#: Columns of an atom encoder's fused ``process_input_features`` (393 wide), as
#: ``(record, first, last + 1)``. The last four columns (ground-truth position,
#: atom-level-embedding flag) have no FoldJet input and are not mapped. RF3's
#: element index is 1-based like FoldJet's: no row shift.
ATOM_FEATURE_COLUMNS = (
    ("embed_ref_pos", 0, 3),
    ("embed_ref_charge", 3, 4),
    ("embed_ref_mask", 4, 5),
    ("embed_ref_element", 5, 133),
    ("embed_ref_atom_name", 133, 389),
)

TRANSITION = b.TransitionNames(
    norm="layer_norm_1", up=("linear_1", "linear_2"), down="linear_3"
)
#: RF3 attentions keep their linears flat on the module (no ``mha`` nesting).
_FLAT = {"module": "", "q": "to_q", "k": "to_k", "v": "to_v"}
GRID = b.GridAttentionNames(
    norm="norm",
    pair_bias="to_b",
    attention=b.AttentionNames(**_FLAT, gate="to_g", out="to_out"),
)
SINGLE = b.SingleAttentionNames(
    norm="ln_1",
    pair_norm="ln_0",
    pair_bias="to_b",
    attention=b.AttentionNames(**_FLAT, gate="to_g.0", out="to_a"),
)
MSA_ATTENTION = b.MsaAttentionNames(
    norm="norm_msa",
    pair_norm="norm_pair",
    pair_bias="to_bias",
    v="to_v",
    gate="to_gate",
    out="to_out",
)
OUTER_PRODUCT = b.OuterProductNames(
    norm="norm", left="proj_left", right="proj_right", out="proj_out"
)
#: The conditioned transition (and adaptive norms) of diffusion / atom blocks.
DIFFUSION_NAMES = b.DiffusionBlockNames(
    adaptive=b.AdaptiveNormNames(norm="ln_s", scale="to_gain.0", bias="to_bias"),
    transition="conditioned_transition_block",
    transition_norm="ada_ln",
    transition_up=("linear_1", "linear_2"),
    transition_down="linear_3",
    transition_gate="linear_output_project.0",
)


def load(checkpoint: Path) -> dict[str, np.ndarray]:
    """Load the release's EMA (``shadow.``) weights as float32 arrays.

    A checkpoint without an EMA copy falls back to its ``model.`` weights.
    """
    import torch  # noqa: PLC0415 - only conversion reads a PyTorch release

    # The Lightning checkpoint carries its training config objects.
    loaded = torch.load(
        Path(checkpoint).expanduser(), map_location="cpu", weights_only=False
    )
    raw = loaded["model"]
    prefix = "shadow." if any(k.startswith("shadow.") for k in raw) else "model."
    kept = {name: value for name, value in raw.items() if name.startswith(prefix)}
    return numpy_state(strip_prefix(kept, prefix))


def dimensions(state: State) -> dict[str, int]:
    """Block counts and widths of an RF3 checkpoint, read off its tensors."""
    dm = "diffusion_module"
    return {
        "n_pairformer": count_blocks(state, "recycler.pairformer_stack"),
        "msa_shared": int(f"{MSA}.outer_product.norm.weight" in state),
        "n_template": count_blocks(state, "recycler.template_embedder.pairformer"),
        "n_confidence": count_blocks(state, "confidence_head.pairformer"),
        "n_diff_token": count_blocks(state, f"{dm}.diffusion_transformer.blocks"),
        "n_diff_atom_enc": count_blocks(
            state, f"{dm}.atom_attention_encoder.{ATOM_BLOCKS}"
        ),
        "n_diff_atom_dec": count_blocks(
            state, f"{dm}.atom_attention_decoder.{ATOM_BLOCKS}"
        ),
        "n_input_atom_enc": count_blocks(state, f"{INPUT_ENCODER}.{ATOM_BLOCKS}"),
        "c_z": int(get(state, "recycler.process_zh.1.weight").shape[0]),
        "c_s": int(get(state, "feature_initializer.to_s_init.weight").shape[0]),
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
            "msa_shared": int(spec.msa_shared_block),
            "n_diff_token": spec.diffusion_blocks,
            "c_z": spec.pair_channel,
        },
    )


def convert(model: str, checkpoint: Path, output: Path) -> Path:
    """Convert the RF3 release ``checkpoint`` to ``output/<model>.bin.zst``."""
    from foldjet.modules.dense.spec import SPECS  # noqa: PLC0415 - spec table

    state = load(checkpoint)
    check(model, dimensions(state))
    params = parameters(state, msa_layers=SPECS[model].msa_layers)
    return write_blob(Path(output) / f"{model}.bin.zst", params)


def parameters(state: State, *, msa_layers: int) -> Params:
    """Every FoldJet record of an RF3 state dict (``msa_layers`` MSA copies)."""
    dims = dimensions(state)
    label = "evoformer_conditioning_atom_transformer_encoder"
    params: Params = {
        **_embeddings(state),
        **under(
            f"{EVOFORMER}/__layer_stack_no_per_layer/msa_stack",
            stack([msa_block(state)] * msa_layers),
        ),
        **under(
            f"{EVOFORMER}/__layer_stack_no_per_layer_1/trunk_pairformer",
            stacked_blocks(
                "recycler.pairformer_stack",
                dims["n_pairformer"],
                lambda p: pairformer_block(state, p),
            ),
        ),
        **_template(state, dims["n_template"]),
        **_confidence(state, dims["n_confidence"]),
        **b.dense(
            state, "distogram_head.predictor", "diffuser/distogram_head/half_logits"
        ),
        "diffuser/distogram_head/half_logits/bias": 0.5
        * get(state, "distogram_head.predictor.bias"),
        **atom_features(state, INPUT_ENCODER, "diffuser/evoformer_conditioning_"),
        **atom_transformer(
            state,
            f"{INPUT_ENCODER}.{ATOM_BLOCKS}",
            dims["n_input_atom_enc"],
            f"diffuser/{label}",
            label,
        ),
        **_diffusion(state, dims),
    }
    for encoder, key in (
        (INPUT_ENCODER, "diffuser/evoformer_conditioning_conformer_embedding_bias"),
        (
            "diffusion_module.atom_attention_encoder",
            f"{DIFFUSION}/diffusion_conformer_embedding_bias",
        ),
    ):
        bias = conformer_embedding_bias(state, encoder)
        if bias is not None:
            params[key] = bias
    return params


# --- trunk ------------------------------------------------------------------


def triangle_multiplication(state: State, prefix: str, *, outgoing: bool) -> dict:
    """Triangle multiplication with block-fused ``p_in`` / ``g_in`` (a, then b)."""
    p = lambda leaf: join(prefix, leaf)
    out = {
        **b.layer_norm(state, p("norm_in"), "left_norm_input"),
        **b.layer_norm(state, p("norm_out"), "center_norm"),
        **b.dense(state, p("g_out"), "gating_linear"),
        **b.dense(state, p("p_out"), "output_projection"),
    }
    for scope, leaf in (("projection", "p_in"), ("gate", "g_in")):
        w = get(state, p(f"{leaf}.weight"))
        a, c = np.split(w, 2)
        if not outgoing:
            a, c = c, a
        out[f"{scope}/weights"] = glu_interleaved(a, c)
    return out


def pair_stack(
    state: State, prefix: str, *, triangle: str = "tri_mul", transition: str
) -> dict:
    """Map the pair updates of a pairformer, template or MSA block.

    The MSA module spells its triangles ``tri_mult_*`` and its pair transition
    ``pair_transition``; the pairformers ``tri_mul_*`` and ``z_transition``.
    """
    p = lambda leaf: join(prefix, leaf)
    return {
        **under(
            "triangle_multiplication_outgoing",
            triangle_multiplication(state, p(f"{triangle}_outgoing"), outgoing=True),
        ),
        **under(
            "triangle_multiplication_incoming",
            triangle_multiplication(state, p(f"{triangle}_incoming"), outgoing=False),
        ),
        **under("pair_attention1", b.grid_attention(state, p("tri_attn_start"), GRID)),
        **under("pair_attention2", b.grid_attention(state, p("tri_attn_end"), GRID)),
        **under("pair_transition", b.transition(state, p(transition), TRANSITION)),
    }


def pairformer_block(state: State, prefix: str) -> dict:
    """Map a trunk or confidence pairformer block (no single-query bias)."""
    single = join(prefix, "attention_pair_bias")
    out = {
        **pair_stack(state, prefix, transition="z_transition"),
        **b.single_attention(state, single, SINGLE),
        **under(
            "single_transition",
            b.transition(state, join(prefix, "s_transition"), TRANSITION),
        ),
    }
    q = out["single_attention_q_projection/weights"]
    out["single_attention_q_projection/bias"] = np.zeros(q.shape[1:], np.float32)
    return out


def msa_block(state: State) -> dict:
    """RF3's one MSA block: averaging, transition, outer product, pair stack."""
    opm = f"{MSA}.outer_product"
    return {
        **under(
            "msa_attention1",
            b.msa_attention(state, f"{MSA}.msa_pair_weighted_averaging", MSA_ATTENTION),
        ),
        **under(
            "msa_transition",
            b.transition(state, f"{MSA}.msa_transition", TRANSITION),
        ),
        **under(
            "outer_product_mean",
            {
                **b.outer_product_mean(state, opm, OUTER_PRODUCT),
                "left_projection/bias": get(state, f"{opm}.proj_left.bias"),
                "right_projection/bias": get(state, f"{opm}.proj_right.bias"),
            },
        ),
        **pair_stack(state, MSA, triangle="tri_mult", transition="pair_transition"),
    }


def _embeddings(state: State) -> Params:
    """Recycling, single / pair init, relative position, bond and MSA inputs.

    RF3's pair init is ``z[i, j] = to_z_init_i(s)[j] + to_z_init_j(s)[i]``:
    ``to_z_init_j`` is FoldJet's row (``left_single``) projection.
    """
    rows = lambda leaf: alphabets.target_feat_rows(
        linear(get(state, f"{leaf}.weight")), RESTYPE
    )
    fi = "feature_initializer"
    subsampler = f"{MSA}.msa_subsampler"
    e = EVOFORMER
    return {
        **b.layer_norm(
            state, "recycler.process_zh.0", f"{e}/prev_embedding_layer_norm"
        ),
        **b.dense(state, "recycler.process_zh.1", f"{e}/prev_embedding"),
        **b.layer_norm(
            state, "recycler.process_sh.0", f"{e}/prev_single_embedding_layer_norm"
        ),
        **b.dense(state, "recycler.process_sh.1", f"{e}/prev_single_embedding"),
        f"{e}/single_activations/weights": rows(f"{fi}.to_s_init"),
        f"{e}/left_single/weights": rows(f"{fi}.to_z_init_j"),
        f"{e}/right_single/weights": rows(f"{fi}.to_z_init_i"),
        **b.dense(
            state,
            f"{fi}.relative_position_encoding.linear",
            f"{e}/~_relative_encoding/position_activations",
        ),
        **b.dense(state, f"{fi}.process_token_bonds", f"{e}/bond_embedding"),
        f"{e}/msa_activations/weights": alphabets.msa_rows(
            linear(get(state, f"{subsampler}.emb_msa.weight")), MSA_CLASSES
        ),
        f"{e}/extra_msa_target_feat/weights": rows(f"{subsampler}.emb_S_inputs"),
    }


def _template(state: State, layers: int) -> Params:
    """Map the template embedder's norms, projections and pairformer."""
    te = "recycler.template_embedder"
    t = f"{EVOFORMER}/template_embedding"
    return {
        **b.layer_norm(state, f"{te}.norm_pair_before_pairformer", f"{t}/z_norm"),
        **b.layer_norm(state, f"{te}.norm_after_pairformer", f"{t}/v_norm"),
        **b.dense(state, f"{te}.emb_pair", f"{t}/z_proj"),
        **b.dense(state, f"{te}.emb_templ", f"{t}/a_proj"),
        **b.dense(state, f"{te}.agg_emb", f"{t}/u_proj"),
        **under(
            f"{t}/__layer_stack_no_per_layer/tmpl_pairformer",
            stacked_blocks(
                f"{te}.pairformer",
                layers,
                lambda p: pair_stack(state, p, transition="z_transition"),
            ),
        ),
    }


def _atom_logits(weight: np.ndarray, bins: int) -> np.ndarray:
    """``[atoms * bins, c]`` (atom-major) -> ``[c, CONFIDENCE_ATOMS, bins]``."""
    atoms = weight.shape[0] // bins
    per_atom = weight.reshape(atoms, bins, weight.shape[1]).transpose(0, 2, 1)
    return per_atom_logits(per_atom, CONFIDENCE_ATOMS)


def _confidence(state: State, layers: int) -> Params:
    """Confidence head: its pairformer, input projections and logit heads."""
    head = "confidence_head"
    c = CONFIDENCE
    features = f"{c}/~_embed_features"
    rows = lambda leaf: alphabets.target_feat_rows(
        linear(get(state, f"{head}.{leaf}.weight")), RESTYPE
    )
    return {
        **under(
            f"{c}/__layer_stack_no_per_layer/confidence_pairformer",
            stacked_blocks(
                f"{head}.pairformer", layers, lambda p: pairformer_block(state, p)
            ),
        ),
        f"{features}/left_target_feat_project/weights": rows("process_s_inputs_left"),
        f"{features}/right_target_feat_project/weights": rows("process_s_inputs_right"),
        # RF3's distance feature is a 40-bin one-hot; all 40 rows are kept.
        **b.dense(
            state,
            f"{head}.process_pred_distances",
            f"{features}/distogram_feat_project",
        ),
        **b.layer_norm(state, f"{head}.layernorm_pde", f"{c}/logits_ln"),
        **b.dense(state, f"{head}.predict_pde", f"{c}/left_half_distance_logits"),
        **b.layer_norm(state, f"{head}.layernorm_pae", f"{c}/pae_logits_ln"),
        **b.dense(state, f"{head}.predict_pae", f"{c}/pae_logits"),
        **b.layer_norm(state, f"{head}.layernorm_plddt", f"{c}/plddt_logits_ln"),
        f"{c}/plddt_logits/weights": _atom_logits(
            get(state, f"{head}.predict_plddt.weight"), PLDDT_BINS
        ),
        **b.layer_norm(
            state, f"{head}.layernorm_exp_resolved", f"{c}/experimentally_resolved_ln"
        ),
        f"{c}/experimentally_resolved_logits/weights": _atom_logits(
            get(state, f"{head}.predict_exp_resolved.weight"), RESOLVED_BINS
        ),
    }


# --- atom encoders and diffusion --------------------------------------------


def atom_features(state: State, encoder: str, prefix: str) -> Params:
    """Reference-feature and atom-pair projections of an atom encoder.

    ``prefix`` is prepended to each record scope. The pair projections the
    graph builds twice go under both the base and the ``_1`` name.
    """
    fused = get(state, f"{encoder}.process_input_features.weight")
    w = lambda leaf: linear(get(state, f"{encoder}.{leaf}.weight"))
    out = {
        f"{prefix}{record}/weights": fused[:, first:last].T
        for record, first, last in ATOM_FEATURE_COLUMNS
    }
    out.update(
        {
            f"{prefix}embed_pair_offsets_valid/weights": w("process_valid_mask"),
            f"{prefix}pair_mlp_1/weights": w("pair_mlp.1"),
            f"{prefix}pair_mlp_2/weights": w("pair_mlp.3"),
            f"{prefix}pair_mlp_3/weights": w("pair_mlp.5"),
            f"{prefix}project_atom_features_for_aggr/weights": w("process_q.0"),
        }
    )
    for scope, leaf in (
        ("embed_pair_offsets", "process_d"),
        ("embed_pair_distances", "process_inverse_dist"),
        ("single_to_pair_cond_row", "process_single_l.1"),
        ("single_to_pair_cond_col", "process_single_m.1"),
    ):
        out[f"{prefix}{scope}/weights"] = out[f"{prefix}{scope}_1/weights"] = w(leaf)
    return out


def conformer_embedding_bias(state: State, encoder: str) -> np.ndarray | None:
    """Return the constant the conformer embedding adds to each atom of ``encoder``.

    ``process_atom_level_embedding`` embeds per-conformer features that are all
    zero without conformer embeddings; its MLP has biases and a LayerNorm tail,
    so it emits one fixed nonzero vector. Evaluated on zeros: four
    ``Linear`` (ReLU between them), the per-conformer outputs concatenated, the
    bias-free mixing ``Linear``, then the LayerNorm. None if the release has
    no such subtree.
    """
    root = f"{encoder}.process_atom_level_embedding"
    mlp = f"{root}.process_atom_level_embedding"
    head = f"{root}.conformers_to_atom_single_embedding"
    if f"{head}.0.weight" not in state:
        return None
    layers = (0, 3, 6, 9)
    x = np.zeros(get(state, f"{mlp}.0.weight").shape[1], np.float32)
    for layer in layers:
        x = get(state, f"{mlp}.{layer}.weight") @ x + get(state, f"{mlp}.{layer}.bias")
        if layer != layers[-1]:
            x = np.maximum(x, 0.0)
    mix = get(state, f"{head}.0.weight")
    x = mix @ np.tile(x, mix.shape[1] // x.shape[0])
    if f"{head}.1.weight" in state:
        x = (x - x.mean()) / np.sqrt(x.var() + 1e-5)
        x = x * get(state, f"{head}.1.weight") + get(state, f"{head}.1.bias")
    return x.astype(np.float32)


def diffusion_block(state: State, prefix: str, label: str, *, cross: bool) -> dict:
    """One RF3 diffusion / atom transformer block.

    The attention norms its queries and keys and has no query bias (written
    as zeros). Its single adaptive norm ``ada_ln_1`` serves both the query and
    the key-value norm of FoldJet's cross-attention form.
    """
    block = join(prefix, "attention_pair_bias")
    p = lambda leaf: join(block, leaf)
    heads = int(get(state, p("to_b.weight")).shape[0])
    norm = lambda suffix: b.adaptive_norm(
        state, p("ada_ln_1"), DIFFUSION_NAMES.adaptive, f"{label}{suffix}"
    )
    out = {
        **b.layer_norm(state, p("ln_0"), "pair_input_layer_norm", offset=False),
        **b.dense(state, p("to_b"), "pair_logits_projection"),
        **({**norm("q"), **norm("k")} if cross else norm("")),
        f"{label}q_projection/weights": heads_last(get(state, p("to_q.weight")), heads),
        f"{label}k_projection/weights": heads_last(get(state, p("to_k.weight")), heads),
        f"{label}v_projection/weights": heads_last(get(state, p("to_v.weight")), heads),
        f"{label}gating_query/weights": linear(get(state, p("to_g.0.weight"))),
        f"{label}transition2/weights": linear(get(state, p("to_a.weight"))),
        **b.dense_bias(
            state, p("linear_output_project.0"), f"{label}adaptive_zero_cond"
        ),
        **b.layer_norm(state, p("query_layer_norm"), f"{label}query_layer_norm"),
        **b.layer_norm(state, p("key_layer_norm"), f"{label}key_layer_norm"),
        **b.conditioned_transition(
            state, join(prefix, DIFFUSION_NAMES.transition), DIFFUSION_NAMES, label
        ),
    }
    q = out[f"{label}q_projection/weights"]
    out[f"{label}q_projection/bias"] = np.zeros(q.shape[1:], np.float32)
    return out


def atom_transformer(
    state: State, prefix: str, count: int, scope: str, label: str
) -> Params:
    """Map an atom transformer to FoldJet's cross-attention form."""
    return under(
        f"{scope}/__layer_stack_no_per_layer",
        stacked_blocks(
            prefix, count, lambda p: diffusion_block(state, p, label, cross=True)
        ),
    )


def swiglu_transition(state: State, prefix: str, label: str) -> Params:
    """Map a conditioning transition to ``{label}ffw_{layer_norm,transition1,2}``."""
    p = lambda leaf: f"{prefix}.{leaf}"
    return {
        **b.layer_norm(state, p("layer_norm_1"), f"{label}ffw_layer_norm"),
        f"{label}ffw_transition1/weights": glu_concatenated(
            get(state, p("linear_1.weight")), get(state, p("linear_2.weight"))
        ),
        **b.dense(state, p("linear_3"), f"{label}ffw_transition2"),
    }


def _diffusion(state: State, dims: Mapping[str, int]) -> Params:
    """Diffusion conditioning, atom encoder / decoder and token transformer.

    Every norm here is affine in RF3, so each carries its offset.
    """
    dm = "diffusion_module"
    dc = f"{dm}.diffusion_conditioning"
    ae = f"{dm}.atom_attention_encoder"
    ad = f"{dm}.atom_attention_decoder"
    h = DIFFUSION
    single = lambda values: alphabets.single_condition_rows(
        values, dims["c_s"], RESTYPE
    )
    out: Params = {
        **b.dense(
            state, f"{dc}.relative_position_encoding.linear", f"{h}/relpe_projection"
        ),
        **b.layer_norm(state, f"{dc}.to_zii.0", f"{h}/pair_cond_initial_norm"),
        **b.dense(state, f"{dc}.to_zii.1", f"{h}/pair_cond_initial_projection"),
        **swiglu_transition(state, f"{dc}.transition_1.0", f"{h}/pair_transition_0"),
        **swiglu_transition(state, f"{dc}.transition_1.1", f"{h}/pair_transition_1"),
        f"{h}/single_cond_initial_norm/scale": single(
            get(state, f"{dc}.to_si.0.weight")
        ),
        f"{h}/single_cond_initial_norm/offset": single(
            get(state, f"{dc}.to_si.0.bias")
        ),
        f"{h}/single_cond_initial_projection/weights": single(
            linear(get(state, f"{dc}.to_si.1.weight"))
        ),
        **b.layer_norm(state, f"{dc}.process_n.0", f"{h}/noise_embedding_initial_norm"),
        **b.dense(
            state, f"{dc}.process_n.1", f"{h}/noise_embedding_initial_projection"
        ),
        f"{h}/fourier_embedding_weight": get(state, f"{dc}.fourier_embedding.w"),
        f"{h}/fourier_embedding_bias": get(state, f"{dc}.fourier_embedding.b"),
        **swiglu_transition(state, f"{dc}.transition_2.0", f"{h}/single_transition_0"),
        **swiglu_transition(state, f"{dc}.transition_2.1", f"{h}/single_transition_1"),
        **atom_features(state, ae, f"{h}/diffusion_"),
        **b.dense(
            state, f"{ae}.process_s_trunk.1", f"{h}/diffusion_embed_trunk_single_cond"
        ),
        **b.layer_norm(
            state, f"{ae}.process_s_trunk.0", f"{h}/diffusion_lnorm_trunk_single_cond"
        ),
        **b.dense(state, f"{ae}.process_z.1", f"{h}/diffusion_embed_trunk_pair_cond"),
        **b.layer_norm(
            state, f"{ae}.process_z.0", f"{h}/diffusion_lnorm_trunk_pair_cond"
        ),
        **b.dense(
            state, f"{ae}.process_r", f"{h}/diffusion_atom_positions_to_features"
        ),
        **b.dense(
            state,
            f"{ad}.linear_1",
            f"{h}/diffusion_project_token_features_for_broadcast",
        ),
        **b.layer_norm(
            state, f"{ad}.to_r_update.0", f"{h}/diffusion_atom_features_layer_norm"
        ),
        **b.dense(
            state,
            f"{ad}.to_r_update.1",
            f"{h}/diffusion_atom_features_to_position_update",
        ),
        **b.layer_norm(state, f"{dm}.process_s.0", f"{h}/single_cond_embedding_norm"),
        **b.dense(state, f"{dm}.process_s.1", f"{h}/single_cond_embedding_projection"),
        **b.layer_norm(state, f"{dm}.layer_norm_1", f"{h}/output_norm"),
    }
    # The chirality-gradient embedder (RF3's chiral features), where released.
    if f"{ae}.process_ch.weight" in state:
        out.update(
            b.dense(state, f"{ae}.process_ch", f"{h}/diffusion_atom_chiral_to_features")
        )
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
    count = dims["n_diff_token"]
    blocks = [
        diffusion_block(
            state, f"{dm}.diffusion_transformer.blocks.{i}", "transformer", cross=False
        )
        for i in range(count)
    ]
    out.update(
        under(
            f"{h}/transformer/__layer_stack_no_per_layer/__layer_stack_no_per_layer",
            stack_grouped(blocks, max(1, count // TRANSFORMER_GROUP)),
        )
    )
    return out
