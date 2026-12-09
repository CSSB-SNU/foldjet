"""Boltz-2 (jwohlwend/boltz, MIT) confidence release -> FoldJet's parameter blob.

Boltz-2 is its own PyTorch implementation of the AF3 module tree. Its trunk
blocks map through :mod:`.blocks` with Boltz's leaf names, except where its
layout is its own, which this module handles locally:

* the triangle multiplication fuses each gated projection as one
  ``Linear(c, 2c)`` read as the blocks ``[a | b]``; FoldJet reads it
  interleaved, so it is split and re-packed;
* a pairformer block holds its pair modules and the single attention's norm at
  the block scope (``transition_z``, ``pre_norm_s``), not under sub-modules;
* a diffusion-transformer block has one adaptive norm (the cross-attention
  atom transformers read it as both the query and the key norm) and a gated
  transition with an extra ``a_to_b`` projection whose SwiGLU gates on the
  second half;
* the atom-pair offset is ``keys - queries`` (FoldJet: ``queries - keys``), so
  its projection is negated;
* the diffusion atom transformers norm the pair input per block; FoldJet's
  graph has one shared norm, so it is unit-scaled and each block's scale moves
  into that block's pair-bias projection (the norm's offset is a constant per
  head on every logit and cancels in the softmax);
* Boltz's 33-token residue alphabet is permuted to FoldJet's 31 classes.

The affinity head (a separate checkpoint) and the B-factor head are not mapped.
"""

# SPDX-License-Identifier: Apache-2.0
# Builds on af3-any-model (sokrypton/alphafold3, branch af3-any-model; now
# sokrypton/colabfold-jax). Notice: licenses/THIRD_PARTY_NOTICES.md.
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from foldjet.models.checkpoints.converters import blocks as b
from foldjet.models.checkpoints.converters import release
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
    stack_grouped,
    stacked_blocks,
    under,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

MODELS = ("boltz2",)

EVOFORMER = "diffuser/evoformer"
CONFIDENCE = "diffuser/confidence_head"
DIFFUSION = "diffuser/~/diffusion_head"
TEMPLATE = f"{EVOFORMER}/template_embedding"
REEMBED = f"{CONFIDENCE}/~_boltz2_reembed"

SCORE = "structure_module.score_model"
CONDITIONING = "diffusion_conditioning"
TRUNK_BLOCKS = "pairformer_module.layers"
MSA_BLOCKS = "msa_module.layers"
TEMPLATE_BLOCKS = "template_module.pairformer.layers"
CONFIDENCE_BLOCKS = "confidence_module.pairformer_stack.layers"
TOKEN_BLOCKS = f"{SCORE}.token_transformer.layers"
#: The layers of an atom transformer, under its encoder / decoder module.
ATOM_LAYERS = "diffusion_transformer.layers"

#: Blocks per group of the token transformer's nested layer stack.
TRANSFORMER_GROUP = 4
#: Atom slots per token of FoldJet's per-atom confidence heads.
CONFIDENCE_ATOMS = 24

#: Boltz's ``const.tokens``: pad, gap, 20 amino acids, UNK, RNA A/G/C/U/N,
#: DNA A/G/C/T/N (33). ``RESTYPE[i]`` is Boltz's index of FoldJet class ``i``
#: (20 amino acids, UNK, gap, RNA A/G/C/U, DNA A/G/C/T, unknown nucleic);
#: pad and unknown DNA have no FoldJet class.
BOLTZ_TOKENS = 33
_BOLTZ_GAP, _BOLTZ_UNK, _BOLTZ_RNA_N = 1, 22, 27
RESTYPE = np.array(
    [
        *range(2, 22),
        _BOLTZ_UNK,
        _BOLTZ_GAP,
        *range(23, 27),
        *range(28, 32),
        _BOLTZ_RNA_N,
    ],
    dtype=np.int64,
)

#: Columns of the fused per-atom feature projection ``embed_atom_features``,
#: as FoldJet's per-feature records: (first, last + 1).
_ATOM_FEATURE_COLUMNS = {
    "embed_ref_pos": (0, 3),
    "embed_ref_charge": (3, 4),
    "embed_ref_element": (4, 132),
    "embed_ref_atom_name": (132, 388),
}

TRANSITION = b.TransitionNames(norm="norm", up=("fc1", "fc2"), down="fc3")
GRID = b.GridAttentionNames()
SINGLE = b.SingleAttentionNames(
    norm="pre_norm_s",
    pair_norm="attention.proj_z.0",
    pair_bias="attention.proj_z.1",
    attention=b.AttentionNames(
        module="attention",
        q="proj_q",
        k="proj_k",
        v="proj_v",
        gate="proj_g",
        out="proj_o",
    ),
)
MSA = b.MsaAttentionNames(
    norm="norm_m",
    pair_norm="norm_z",
    pair_bias="proj_z",
    v="proj_m",
    gate="proj_g",
    out="proj_o",
)
OUTER_PRODUCT = b.OuterProductNames(
    norm="norm", left="proj_a", right="proj_b", out="proj_o"
)
ADAPTIVE = b.AdaptiveNormNames(norm="s_norm", scale="s_scale", bias="s_bias")


def load(checkpoint: Path) -> dict[str, np.ndarray]:
    """Load the release's Lightning ``state_dict`` as float32 arrays."""
    import torch  # noqa: PLC0415 - only conversion reads a PyTorch release

    # The Lightning checkpoint pickles its hyper-parameters next to the weights.
    loaded = torch.load(
        Path(checkpoint).expanduser(), map_location="cpu", weights_only=False
    )
    return numpy_state(loaded["state_dict"])


def dimensions(state: State) -> dict[str, int]:
    """Block counts and the pair width, read off the release."""
    return {
        "n_pairformer": count_blocks(state, TRUNK_BLOCKS),
        "n_msa": count_blocks(state, MSA_BLOCKS),
        "n_template": count_blocks(state, TEMPLATE_BLOCKS),
        "n_confidence": count_blocks(state, CONFIDENCE_BLOCKS),
        "n_diff_token": count_blocks(state, TOKEN_BLOCKS),
        "n_diff_atom_enc": count_blocks(
            state, f"{SCORE}.atom_attention_encoder.atom_encoder.{ATOM_LAYERS}"
        ),
        "n_diff_atom_dec": count_blocks(
            state, f"{SCORE}.atom_attention_decoder.atom_decoder.{ATOM_LAYERS}"
        ),
        "n_input_atom_enc": count_blocks(
            state,
            f"input_embedder.atom_attention_encoder.atom_encoder.{ATOM_LAYERS}",
        ),
        "c_z": int(get(state, "z_init_1.weight").shape[0]),
        "c_s": int(get(state, "s_init.weight").shape[0]),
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
            "n_template": spec.template_layers,
            "n_confidence": spec.confidence_layers,
            "n_diff_token": spec.diffusion_blocks,
            "c_z": spec.pair_channel,
        },
    )


def convert(model: str, checkpoint: Path, output: Path) -> Path:
    """Convert the Boltz-2 release ``checkpoint`` to ``output/boltz2.bin.zst``."""
    state = load(checkpoint)
    check(model, dimensions(state))
    return write_blob(Path(output) / f"{model}.bin.zst", parameters(state))


def parameters(state: State) -> Params:
    """Every FoldJet record of a Boltz-2 state dict."""
    dims = dimensions(state)
    pairformer = lambda p: pairformer_block(state, p)
    encoder = "input_embedder.atom_attention_encoder"
    label = "evoformer_conditioning_atom_transformer_encoder"
    return {
        **_embeddings(state),
        **under(
            f"{EVOFORMER}/__layer_stack_no_per_layer_1/trunk_pairformer",
            stacked_blocks(TRUNK_BLOCKS, dims["n_pairformer"], pairformer),
        ),
        **under(
            f"{EVOFORMER}/__layer_stack_no_per_layer/msa_stack",
            stacked_blocks(MSA_BLOCKS, dims["n_msa"], lambda p: msa_block(state, p)),
        ),
        **_template(state, dims["n_template"]),
        **atom_features(
            state, "input_embedder.atom_encoder", "diffuser/evoformer_conditioning_"
        ),
        **b.dense(
            state,
            f"{encoder}.atom_to_token_trans.0",
            "diffuser/evoformer_conditioning_project_atom_features_for_aggr",
        ),
        **_input_atom_transformer(
            state, f"{encoder}.atom_encoder.{ATOM_LAYERS}", dims, label
        ),
        **_diffusion(state, dims),
        **_confidence(state, dims["n_confidence"]),
    }


# --- trunk blocks -------------------------------------------------------------


def triangle_multiplication(state: State, prefix: str, *, outgoing: bool) -> dict:
    """Triangle multiplication with block-fused ``[a | b]`` gated projections."""
    p = lambda leaf: join(prefix, leaf)
    out = {
        **b.layer_norm(state, p("norm_in"), "left_norm_input"),
        **b.layer_norm(state, p("norm_out"), "center_norm"),
        **b.dense(state, p("g_out"), "gating_linear"),
        **b.dense(state, p("p_out"), "output_projection"),
    }
    for scope, leaf in (("projection", "p_in"), ("gate", "g_in")):
        a, c = np.split(get(state, p(f"{leaf}.weight")), 2)
        if not outgoing:
            a, c = c, a
        out[f"{scope}/weights"] = glu_interleaved(a, c)
    return out


def pair_stack(state: State, prefix: str) -> dict:
    """Map the pair updates of a pairformer, MSA or template block."""
    p = lambda leaf: join(prefix, leaf)
    return {
        **under(
            "triangle_multiplication_outgoing",
            triangle_multiplication(state, p("tri_mul_out"), outgoing=True),
        ),
        **under(
            "triangle_multiplication_incoming",
            triangle_multiplication(state, p("tri_mul_in"), outgoing=False),
        ),
        **under("pair_attention1", b.grid_attention(state, p("tri_att_start"), GRID)),
        **under("pair_attention2", b.grid_attention(state, p("tri_att_end"), GRID)),
        **under("pair_transition", b.transition(state, p("transition_z"), TRANSITION)),
    }


def pairformer_block(state: State, prefix: str) -> dict:
    """Map a full pairformer layer: the pair stack, then the single track."""
    return {
        **pair_stack(state, prefix),
        **b.single_attention(state, prefix, SINGLE),
        **under(
            "single_transition",
            b.transition(state, join(prefix, "transition_s"), TRANSITION),
        ),
    }


def msa_block(state: State, prefix: str) -> dict:
    """One MSA layer: pair-weighted averaging, transition, outer product, pair."""
    p = lambda leaf: join(prefix, leaf)
    return {
        **under(
            "msa_attention1", b.msa_attention(state, p("pair_weighted_averaging"), MSA)
        ),
        **under("msa_transition", b.transition(state, p("msa_transition"), TRANSITION)),
        **under(
            "outer_product_mean",
            b.outer_product_mean(state, p("outer_product_mean"), OUTER_PRODUCT),
        ),
        **pair_stack(state, p("pairformer_layer")),
    }


# --- embeddings -----------------------------------------------------------------


def restype_columns(weight: np.ndarray, extra: int = 0) -> np.ndarray:
    """Columns ``[Boltz one-hot 33, extra...]`` -> ``[FoldJet 31, extra...]``."""
    return np.concatenate(
        [weight[:, RESTYPE], weight[:, BOLTZ_TOKENS : BOLTZ_TOKENS + extra]], axis=1
    )


def _msa_rows(weight: np.ndarray) -> np.ndarray:
    """``[64, one-hot 33 + has / value of deletion + paired]`` -> ``[35, 64]``.

    FoldJet's MSA one-hot has a 32nd class (the MSA mask) that Boltz does not
    see: its row is zero.
    """
    zero = np.zeros((weight.shape[0], 1), dtype=weight.dtype)
    return np.concatenate([weight[:, RESTYPE], zero, weight[:, BOLTZ_TOKENS:]], 1).T


def _contact(state: State, prefix: str, scope: str, codes: str) -> Params:
    """Map the contact conditioning; its two learned codes go at ``codes``."""
    p = lambda leaf: f"{prefix}.{leaf}"
    return {
        **b.dense_bias(state, p("encoder"), f"{scope}/contact_encoder"),
        **b.dense_bias(state, p("fourier_embedding.proj"), f"{scope}/contact_fourier"),
        f"{codes}/contact_encoding_unspecified": get(state, p("encoding_unspecified")),
        f"{codes}/contact_encoding_unselected": get(state, p("encoding_unselected")),
    }


def _embeddings(state: State) -> Params:
    """Input embedder, pair init, recycling, distogram and MSA-input projections.

    An ``nn.Embedding`` table is already ``[classes, out]``: not transposed.
    """
    e = EVOFORMER
    ie = "input_embedder"
    distogram = "distogram_module.distogram"
    return {
        "diffuser/boltz2_res_type_encoding/weights": restype_columns(
            get(state, f"{ie}.res_type_encoding.weight")
        ).T,
        "diffuser/boltz2_msa_profile_encoding/weights": restype_columns(
            get(state, f"{ie}.msa_profile_encoding.weight"), extra=1
        ).T,
        **{
            f"diffuser/boltz2_{name}_conditioning/weights": get(
                state, f"{ie}.{name}_conditioning_init.weight"
            )
            for name in ("mol_type", "method", "modified")
        },
        **b.dense(
            state,
            f"{ie}.cyclic_conditioning_init",
            "diffuser/boltz2_cyclic_conditioning",
        ),
        **b.dense(state, "s_init", f"{e}/single_activations"),
        **b.dense(state, "z_init_1", f"{e}/left_single"),
        **b.dense(state, "z_init_2", f"{e}/right_single"),
        **b.dense(state, "token_bonds", f"{e}/bond_embedding"),
        f"{e}/token_bonds_type_embed/weights": get(state, "token_bonds_type.weight"),
        **_contact(state, "contact_conditioning", e, e),
        **b.dense(
            state,
            "rel_pos.linear_layer",
            f"{e}/~_relative_encoding/position_activations",
        ),
        **b.dense(state, "msa_module.s_proj", f"{e}/extra_msa_target_feat"),
        f"{e}/msa_activations/weights": _msa_rows(
            get(state, "msa_module.msa_proj.weight")
        ),
        **b.dense(state, "z_recycle", f"{e}/prev_embedding"),
        **b.layer_norm(state, "z_norm", f"{e}/prev_embedding_layer_norm"),
        **b.dense(state, "s_recycle", f"{e}/prev_single_embedding"),
        **b.layer_norm(state, "s_norm", f"{e}/prev_single_embedding_layer_norm"),
        # Boltz symmetrises the pair before the projection, so its bias lands
        # once; FoldJet projects both orientations and sums them.
        "diffuser/distogram_head/half_logits/weights": linear(
            get(state, f"{distogram}.weight")
        ),
        "diffuser/distogram_head/half_logits/bias": 0.5
        * get(state, f"{distogram}.bias"),
    }


def _template(state: State, layers: int) -> Params:
    """Map the template module and its pair-only pairformer."""
    tm = "template_module"
    t = TEMPLATE
    return {
        **b.layer_norm(state, f"{tm}.z_norm", f"{t}/z_norm"),
        **b.layer_norm(state, f"{tm}.v_norm", f"{t}/v_norm"),
        **b.dense(state, f"{tm}.z_proj", f"{t}/z_proj"),
        **b.dense(state, f"{tm}.a_proj", f"{t}/a_proj"),
        **b.dense(state, f"{tm}.u_proj", f"{t}/u_proj"),
        **under(
            f"{t}/__layer_stack_no_per_layer/tmpl_pairformer",
            stacked_blocks(TEMPLATE_BLOCKS, layers, lambda p: pair_stack(state, p)),
        ),
    }


# --- atom side ----------------------------------------------------------------


def atom_features(state: State, encoder: str, prefix: str) -> Params:
    """Per-atom and atom-pair feature projections of an atom encoder.

    The fused ``embed_atom_features`` (with bias) splits into FoldJet's
    bias-free per-feature records plus ``{prefix}embed_atom_features_bias`` at
    the enclosing scope; Boltz has no reference-mask feature (zero record) and
    embeds elements 1-based like FoldJet. The pair projections go under both
    the base and the ``_1`` name.
    """
    p = lambda leaf: f"{encoder}.{leaf}"
    fused = get(state, p("embed_atom_features.weight"))  # [c_atom, 388]
    out = {
        f"{prefix}{name}/weights": fused[:, first:last].T
        for name, (first, last) in _ATOM_FEATURE_COLUMNS.items()
    }
    out[f"{prefix}embed_ref_mask/weights"] = np.zeros(
        (1, fused.shape[0]), dtype=fused.dtype
    )
    out[f"{prefix}embed_atom_features_bias"] = get(state, p("embed_atom_features.bias"))
    shared = {
        # d = keys - queries in Boltz: W(-d) == (-W)(d).
        "embed_pair_offsets": -linear(get(state, p("embed_atompair_ref_pos.weight"))),
        "embed_pair_distances": linear(get(state, p("embed_atompair_ref_dist.weight"))),
        "single_to_pair_cond_row": linear(get(state, p("c_to_p_trans_q.1.weight"))),
        "single_to_pair_cond_col": linear(get(state, p("c_to_p_trans_k.1.weight"))),
    }
    for name, value in shared.items():
        out[f"{prefix}{name}/weights"] = out[f"{prefix}{name}_1/weights"] = value
    out.update(
        b.dense(state, p("embed_atompair_mask"), f"{prefix}embed_pair_offsets_valid")
    )
    for index, leaf in enumerate(("p_mlp.1", "p_mlp.3", "p_mlp.5"), start=1):
        out.update(b.dense(state, p(leaf), f"{prefix}pair_mlp_{index}"))
    return out


def conditioned_transition(state: State, prefix: str, label: str) -> dict:
    """Boltz's gated transition -> ``{label}ffw_*``.

    ``b = silu(gates) * x`` with ``[x | gates] = swish_gate(a)``, times
    ``a_to_b(a)``; FoldJet gates on the first half, so the halves swap.
    """
    p = lambda leaf: join(prefix, leaf)
    ffw = f"{label}ffw_"
    x, gates = np.split(get(state, p("swish_gate.0.weight")), 2)
    return {
        **b.adaptive_norm(state, p("adaln"), ADAPTIVE, ffw),
        f"{ffw}transition1/weights": glu_concatenated(gates, x),
        **b.dense(state, p("a_to_b"), f"{ffw}a_to_b"),
        **b.dense(state, p("b_to_a"), f"{ffw}transition2"),
        **b.dense_bias(state, p("output_projection.0"), f"{ffw}adaptive_zero_cond"),
    }


def diffusion_block(
    state: State, prefix: str, label: str, heads: int, *, cross: bool
) -> dict:
    """One diffusion-transformer layer; ``cross`` reads its one norm as q and k."""
    attention = join(prefix, "pair_bias_attn")
    w = lambda leaf: get(state, f"{attention}.{leaf}.weight")
    norm = lambda tag: b.adaptive_norm(
        state, join(prefix, "adaln"), ADAPTIVE, f"{label}{tag}"
    )
    out = {**norm("q"), **norm("k")} if cross else norm("")
    out.update(
        {
            f"{label}q_projection/weights": heads_last(w("proj_q"), heads),
            f"{label}q_projection/bias": get(state, f"{attention}.proj_q.bias").reshape(
                heads, -1
            ),
            f"{label}k_projection/weights": heads_last(w("proj_k"), heads),
            f"{label}v_projection/weights": heads_last(w("proj_v"), heads),
            f"{label}gating_query/weights": linear(w("proj_g")),
            f"{label}transition2/weights": linear(w("proj_o")),
            **b.dense_bias(
                state,
                join(prefix, "output_projection_linear"),
                f"{label}adaptive_zero_cond",
            ),
            **conditioned_transition(state, join(prefix, "transition"), label),
        }
    )
    return out


def _atom_blocks(
    state: State, prefix: str, count: int, label: str, heads: int
) -> dict[str, np.ndarray]:
    return stacked_blocks(
        prefix,
        count,
        lambda p: diffusion_block(state, p, label, heads, cross=True),
    )


def _input_atom_transformer(
    state: State, prefix: str, dims: Mapping[str, int], label: str
) -> Params:
    """Map the input embedder's atom transformer, which has one shared pair norm.

    Its pair-bias projection is one ``Linear(c, blocks * heads)``.
    """
    proj = "input_embedder.atom_enc_proj_z"
    count = dims["n_input_atom_enc"]
    weight = get(state, f"{proj}.1.weight")  # [blocks * heads, c]
    heads = weight.shape[0] // count
    scope = f"diffuser/{label}"
    return {
        f"{scope}/pair_input_layer_norm/scale": get(state, f"{proj}.0.weight"),
        f"{scope}/pair_logits_projection/weights": weight.reshape(
            count, heads, -1
        ).transpose(2, 0, 1),
        **under(
            f"{scope}/__layer_stack_with_per_layer",
            _atom_blocks(state, prefix, count, label, heads),
        ),
    }


def folded_pair_bias(state: State, proj: str, count: int) -> dict[str, np.ndarray]:
    """Per-block ``proj.<i>`` = (LayerNorm, Linear) as one shared, unit-scale norm.

    Each block's norm scale is folded into its projection:
    ``pair_logits_projection`` is ``[c, blocks, heads]``.
    """
    projections = [
        get(state, f"{proj}.{i}.1.weight") * get(state, f"{proj}.{i}.0.weight")
        for i in range(count)
    ]  # [heads, c] each
    width = projections[0].shape[1]
    return {
        "pair_input_layer_norm/scale": np.ones(width, dtype=np.float32),
        "pair_logits_projection/weights": np.stack([w.T for w in projections], 1),
    }


def _diffusion_atom_transformer(
    state: State, side: str, count: int, proj: str
) -> Params:
    """Map a diffusion atom transformer whose pair input is normed per block."""
    label = f"diffusion_atom_transformer_{side}"
    scope = f"{DIFFUSION}/{label}"
    pair = folded_pair_bias(state, proj, count)
    heads = pair["pair_logits_projection/weights"].shape[2]
    prefix = f"{SCORE}.atom_attention_{side}.atom_{side}.{ATOM_LAYERS}"
    return {
        **under(scope, pair),
        **under(
            f"{scope}/__layer_stack_with_per_layer",
            _atom_blocks(state, prefix, count, label, heads),
        ),
    }


def _token_transformer(state: State, count: int) -> Params:
    """Map the token transformer: per-block pair norm and bias, nested groups."""
    proj = f"{CONDITIONING}.token_trans_proj_z"

    def block(i: int) -> dict:
        heads = int(get(state, f"{proj}.{i}.1.weight").shape[0])
        return {
            **diffusion_block(
                state, f"{TOKEN_BLOCKS}.{i}", "transformer", heads, cross=False
            ),
            "pair_input_layer_norm/scale": get(state, f"{proj}.{i}.0.weight"),
            **b.dense(state, f"{proj}.{i}.1", "pair_logits_projection"),
        }

    groups = max(1, count // TRANSFORMER_GROUP)
    return under(
        f"{DIFFUSION}/transformer/__layer_stack_no_per_layer/__layer_stack_no_per_layer",
        stack_grouped([block(i) for i in range(count)], groups),
    )


def plain_transition(state: State, prefix: str, label: str) -> Params:
    """Map a conditioner's SwiGLU transition to ``{label}ffw_*`` (affine norm)."""
    p = lambda leaf: f"{prefix}.{leaf}"
    return {
        **b.layer_norm(state, p("norm"), f"{label}ffw_layer_norm"),
        f"{label}ffw_transition1/weights": glu_concatenated(
            get(state, p("fc1.weight")), get(state, p("fc2.weight"))
        ),
        **b.dense(state, p("fc3"), f"{label}ffw_transition2"),
    }


def _diffusion(state: State, dims: Mapping[str, int]) -> Params:
    """Diffusion conditioning, atom encoder / decoder and token transformer."""
    h = DIFFUSION
    sc = f"{SCORE}.single_conditioner"
    pw = f"{CONDITIONING}.pairwise_conditioner"
    ac = f"{CONDITIONING}.atom_encoder"
    ae = f"{SCORE}.atom_attention_encoder"
    ad = f"{SCORE}.atom_attention_decoder"
    out: Params = {
        **b.layer_norm(state, f"{sc}.norm_single", f"{h}/single_cond_initial_norm"),
        **b.dense_bias(
            state, f"{sc}.single_embed", f"{h}/single_cond_initial_projection"
        ),
        f"{h}/fourier_embedding_weight": get(state, f"{sc}.fourier_embed.proj.weight")[
            :, 0
        ],
        f"{h}/fourier_embedding_bias": get(state, f"{sc}.fourier_embed.proj.bias"),
        **b.layer_norm(
            state, f"{sc}.norm_fourier", f"{h}/noise_embedding_initial_norm"
        ),
        **b.dense(
            state, f"{sc}.fourier_to_single", f"{h}/noise_embedding_initial_projection"
        ),
        **b.dense(state, "rel_pos.linear_layer", f"{h}/relpe_projection"),
        **b.layer_norm(
            state, f"{pw}.dim_pairwise_init_proj.0", f"{h}/pair_cond_initial_norm"
        ),
        **b.dense(
            state, f"{pw}.dim_pairwise_init_proj.1", f"{h}/pair_cond_initial_projection"
        ),
        **b.layer_norm(
            state, f"{SCORE}.s_to_a_linear.0", f"{h}/single_cond_embedding_norm"
        ),
        **b.dense(
            state, f"{SCORE}.s_to_a_linear.1", f"{h}/single_cond_embedding_projection"
        ),
        **b.layer_norm(state, f"{SCORE}.a_norm", f"{h}/output_norm"),
        **atom_features(state, ac, f"{h}/diffusion_"),
        **b.layer_norm(
            state, f"{ac}.s_to_c_trans.0", f"{h}/diffusion_lnorm_trunk_single_cond"
        ),
        **b.dense(
            state, f"{ac}.s_to_c_trans.1", f"{h}/diffusion_embed_trunk_single_cond"
        ),
        **b.layer_norm(
            state, f"{ac}.z_to_p_trans.0", f"{h}/diffusion_lnorm_trunk_pair_cond"
        ),
        **b.dense(
            state, f"{ac}.z_to_p_trans.1", f"{h}/diffusion_embed_trunk_pair_cond"
        ),
        **b.dense(
            state, f"{ae}.r_to_q_trans", f"{h}/diffusion_atom_positions_to_features"
        ),
        **b.dense(
            state,
            f"{ae}.atom_to_token_trans.0",
            f"{h}/diffusion_project_atom_features_for_aggr",
        ),
        **b.dense(
            state,
            f"{ad}.a_to_q_trans",
            f"{h}/diffusion_project_token_features_for_broadcast",
        ),
        **b.layer_norm(
            state,
            f"{ad}.atom_feat_to_atom_pos_update.0",
            f"{h}/diffusion_atom_features_layer_norm",
        ),
        **b.dense(
            state,
            f"{ad}.atom_feat_to_atom_pos_update.1",
            f"{h}/diffusion_atom_features_to_position_update",
        ),
        **_diffusion_atom_transformer(
            state,
            "encoder",
            dims["n_diff_atom_enc"],
            f"{CONDITIONING}.atom_enc_proj_z",
        ),
        **_diffusion_atom_transformer(
            state,
            "decoder",
            dims["n_diff_atom_dec"],
            f"{CONDITIONING}.atom_dec_proj_z",
        ),
        **_token_transformer(state, dims["n_diff_token"]),
    }
    for i in range(2):
        out.update(
            plain_transition(
                state, f"{sc}.transitions.{i}", f"{h}/single_transition_{i}"
            )
        )
        out.update(
            plain_transition(state, f"{pw}.transitions.{i}", f"{h}/pair_transition_{i}")
        )
    return out


# --- confidence -----------------------------------------------------------------


def _token_logits(weight: np.ndarray) -> np.ndarray:
    """Tile a per-token head ``[bins, c]`` to per-atom ``[c, atoms, bins]``.

    Every atom slot of a token reads the token's logits.
    """
    return np.repeat(linear(weight)[:, None, :], CONFIDENCE_ATOMS, axis=1)


def _confidence(state: State, layers: int) -> Params:
    """Map the confidence pairformer, the pair re-embedding and the logit heads."""
    cm = "confidence_module"
    heads = f"{cm}.confidence_heads"
    c = CONFIDENCE
    r = REEMBED
    out: Params = {
        **under(
            f"{c}/__layer_stack_no_per_layer/confidence_pairformer",
            stacked_blocks(
                CONFIDENCE_BLOCKS, layers, lambda p: pairformer_block(state, p)
            ),
        ),
        # Boltz broadcasts s_to_z along j (indexed by i): FoldJet's right side.
        **b.dense(state, f"{cm}.s_to_z", f"{r}/right_target_feat_project"),
        **b.dense(state, f"{cm}.s_to_z_transpose", f"{r}/left_target_feat_project"),
        **b.dense(state, f"{cm}.rel_pos.linear_layer", f"{r}/rel_pos_project"),
        **b.dense(state, f"{cm}.token_bonds", f"{r}/token_bonds_project"),
        **b.dense(state, f"{cm}.s_input_to_s", f"{r}/s_input_to_s"),
        f"{r}/token_bonds_type_embed/weights": get(
            state, f"{cm}.token_bonds_type.weight"
        ),
        f"{r}/distogram_feat_project/weights": get(
            state, f"{cm}.dist_bin_pairwise_embed.weight"
        ),
        **_contact(state, f"{cm}.contact_conditioning", r, c),
        **b.dense(state, f"{heads}.to_pae_intra_logits", f"{c}/pae_logits"),
        **b.dense(state, f"{heads}.to_pae_inter_logits", f"{c}/pae_inter_logits"),
        **b.dense(
            state, f"{heads}.to_pde_intra_logits", f"{c}/left_half_distance_logits"
        ),
        **b.dense(
            state, f"{heads}.to_pde_inter_logits", f"{c}/inter_half_distance_logits"
        ),
        f"{c}/plddt_logits/weights": _token_logits(
            get(state, f"{heads}.to_plddt_logits.weight")
        ),
        f"{c}/experimentally_resolved_logits/weights": _token_logits(
            get(state, f"{heads}.to_resolved_logits.weight")
        ),
    }
    for leaf in ("s_to_z_prod_in1", "s_to_z_prod_in2", "s_to_z_prod_out"):
        out.update(b.dense(state, f"{cm}.{leaf}", f"{r}/{leaf}"))
    for norm in ("z_norm", "s_norm", "s_inputs_norm"):
        out.update(b.layer_norm(state, f"{cm}.{norm}", f"{r}/{norm}"))
    return out
