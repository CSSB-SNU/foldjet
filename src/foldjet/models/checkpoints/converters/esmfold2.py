"""ESMFold2 and ESMFold2-Fast (biohub, safetensors) -> FoldJet's parameter blob.

ESMFold2 folds from ESM-C hidden states. Its trunk is pair-only (triangle
multiplications and a transition, no triangle attention, no single track),
and it recycles through a diagonal state-space step instead of an addition.
FoldJet runs it on the AF3 graph, so this module maps the release onto AF3's
records and fills the AF3 pieces ESMFold2 lacks with their neutral values
(zero weights where a residual branch is absent, unit norm scales where a
norm is an identity). ESMFold2-Fast is the same family with fewer trunk
blocks and no MSA encoder; every block count is read off the checkpoint.

A conversion writes two files: ``<model>.bin.zst`` and ``<model>.lm.npz``, the
model's own language-model shim (it turns the ESM-C hidden states into the
pair injection, runs as its own graph and is trained per release).

Release conventions folded here, not in the graph:

* a triangle multiplication packs both projections and both gates into one
  ``proj_bundle`` linear ``[left | right | left gate | right gate]``;
* the residue alphabet puts the gap at class 1 and the residues from class 2
  (``ESM_RESTYPE``), a permutation of FoldJet's, not a shift (blob
  convention 1);
* ``s_inputs`` is ``[atom 384 | restype 33 | profile 33 | deletion 1]``;
* the recycle constants ``a`` and ``b`` depend on no input and are folded;
* the token transformer's per-block pair norm scale folds into its pair-bias
  projection (its offset adds one constant per head and cancels in the
  softmax), and the distogram bias is halved because FoldJet adds the
  head's output to its transpose.
"""

# SPDX-License-Identifier: Apache-2.0
# Builds on af3-any-model (sokrypton/alphafold3, branch af3-any-model; now
# sokrypton/colabfold-jax). Notice: licenses/THIRD_PARTY_NOTICES.md.
from __future__ import annotations

import json
from collections import ChainMap
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from foldjet.models.checkpoints.converters import blocks as b
from foldjet.models.checkpoints.converters import release
from foldjet.models.checkpoints.converters.records import Params, write_blob
from foldjet.models.checkpoints.converters.tensors import (
    State,
    count_blocks,
    get,
    heads_last,
    linear,
    per_atom_logits,
    stack,
    stack_grouped,
    stacked_blocks,
    under,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from foldjet.modules.dense.spec import DenseSpec

MODELS = ("esmfold2", "esmfold2_fast")

EVOFORMER = "diffuser/evoformer"
DIFFUSION = "diffuser/~/diffusion_head"
CONFIDENCE = "diffuser/confidence_head"
STRUCTURE = "structure_head.diffusion_module"

#: ESMFold2 class of FoldJet's MSA class ``i`` (32 classes). FoldJet: 0-19
#: residues, 20 UNK, 21 gap, 22- nucleic; ESMFold2: 0 unused, 1 gap, 2-21
#: residues, 22 UNK, 23- nucleic. The first 31 serve restype and profile,
#: which drop ESMFold2's last class (unknown DNA).
ESM_RESTYPE = np.array([*range(2, 23), 1, *range(23, 33)], dtype=np.int32)
#: Classes of ESMFold2's residue one-hots (restype, profile, MSA).
ESM_CLASSES = 33
#: Width of the per-atom features at the head of ``s_inputs``.
ATOM_FEATURES = 384
#: Columns of the fused ``atom_linear`` input, in order, as FoldJet's
#: per-feature embedders.
ATOM_INPUTS = (
    ("embed_ref_pos", 3),
    ("embed_ref_charge", 1),
    ("embed_ref_mask", 1),
    ("embed_ref_element", 128),
    ("embed_ref_atom_name", 256),
)
#: AF3's atom-pair conditioning embedders, which ESMFold2 has none of, by
#: input: a feature width, or the atom-pair ("pair") or atom ("atom") width.
ATOM_PAIR_INPUTS: tuple[tuple[str, int | str], ...] = (
    ("embed_pair_offsets", 3),
    ("embed_pair_offsets_1", 3),
    ("embed_pair_distances", 1),
    ("embed_pair_distances_1", 1),
    ("embed_pair_offsets_valid", 1),
    ("pair_mlp_1", "pair"),
    ("pair_mlp_2", "pair"),
    ("pair_mlp_3", "pair"),
    ("single_to_pair_cond_row", "atom"),
    ("single_to_pair_cond_row_1", "atom"),
    ("single_to_pair_cond_col", "atom"),
    ("single_to_pair_cond_col_1", "atom"),
)
#: Width of AF3's atom-pair channel.
ATOM_PAIR_CHANNELS = 16
ATOM_HEADS = 4
TOKEN_HEADS = 16
#: Blocks per group of AF3's nested token-transformer stack.
TRANSFORMER_GROUP = 4
#: AF3's single width and the single attention of its confidence pairformer.
SINGLE_CHANNELS = 384
SINGLE_HEADS = 16
#: AF3's per-token atom slots of the pLDDT / resolved heads (ESMFold2: 23).
ATOM_SLOTS = 24
#: AF3's contact conditioning of the confidence re-embedding (absent here).
CONTACT_FEATURES = 260
BOND_TYPES = 7
#: Sampler steps of the release profiles FoldJet supports.
INFERENCE_STEPS = 14

TRANSITION = b.TransitionNames(norm="norm", up="ffn.w12", down="ffn.w3")
CONDITIONING_TRANSITION = b.TransitionNames(
    norm="norm", up=("a_proj", "b_proj"), down="out_proj"
)
#: The four row blocks of ``proj_bundle``, as split tensors of a triangle view.
BUNDLE = "_engine.proj_bundle"
_BUNDLE_PARTS = ("left", "right", "left_gate", "right_gate")
TRIANGLE = b.TriangleNames(
    norm_in="_engine.norm_start",
    norm_out="_engine.norm_mix",
    gate_out="_engine.proj_gate",
    out="_engine.proj_emit",
    projection=(f"{BUNDLE}.left", f"{BUNDLE}.right"),
    gate=(f"{BUNDLE}.left_gate", f"{BUNDLE}.right_gate"),
)
MSA_ATTENTION = b.MsaAttentionNames(
    norm="norm_single",
    pair_norm="compute_bias.0",
    pair_bias="compute_bias.1",
    v="Wv",
    gate="Wgate",
    out="Wout",
)


# --- loading and checks -------------------------------------------------------


def load(checkpoint: Path) -> dict[str, np.ndarray]:
    """Read the release: a ``.safetensors`` file or a directory of them."""
    from safetensors.numpy import load_file  # noqa: PLC0415 - conversion only

    path = Path(checkpoint).expanduser()
    files = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
    if not files:
        message = f"No .safetensors under {path}"
        raise FileNotFoundError(message)
    state: dict[str, np.ndarray] = {}
    for file in files:
        state.update(load_file(file))
    return state


def dimensions(state: State) -> dict[str, int]:
    """Block counts and widths of an ESMFold2 checkpoint, read off its tensors."""
    wv = "msa_encoder.blocks.0.msa_pair_weighted_averaging.Wv.weight"
    msa_heads = "msa_encoder.blocks.0.msa_pair_weighted_averaging.compute_bias.1.weight"
    z_init = get(state, "z_init_1.weight")
    dims = {
        "c_z": int(z_init.shape[0]),
        "n_trunk": count_blocks(state, "folding_trunk.blocks"),
        "n_msa": count_blocks(state, "msa_encoder.blocks"),
        "n_coda": count_blocks(state, "parcae_coda.blocks"),
        "n_lm_encoder": count_blocks(state, "lm_encoder.blocks"),
        "n_confidence": count_blocks(state, "confidence_head.folding_trunk.blocks"),
        "n_diff_token": count_blocks(
            state, f"{STRUCTURE}.token_transformer.attn_blocks"
        ),
        "n_input_atom": count_blocks(
            state, "inputs_embedder.atom_attention_encoder.atom_transformer.blocks"
        ),
        "n_diff_atom": count_blocks(
            state, f"{STRUCTURE}.atom_encoder.atom_transformer.blocks"
        ),
        "c_atom": int(
            get(
                state, "inputs_embedder.atom_attention_encoder.atom_linear.weight"
            ).shape[0]
        ),
        "num_bins": int(get(state, "distogram_head.weight").shape[0]),
        "msa_head_width": (
            int(get(state, wv).shape[0] // get(state, msa_heads).shape[0])
            if wv in state
            else 0
        ),
    }
    if "confidence_head.boundaries" in state:
        dims["conf_bins"] = int(get(state, "confidence_head.boundaries").shape[0]) + 1
    return dims


def _spec(model: str) -> DenseSpec:
    from foldjet.modules.dense.spec import SPECS  # noqa: PLC0415 - spec table

    return SPECS[model.replace("_fast", "-fast")]


def check(model: str, dims: Mapping[str, int]) -> None:
    """Refuse a checkpoint whose shape is not FoldJet's ``model`` graph."""
    spec = _spec(model)
    expected: dict[str, object] = {
        "c_z": spec.pair_channel,
        "n_trunk": spec.trunk_layers,
        "n_msa": spec.msa_layers,
        "n_coda": spec.coda_layers,
        "n_lm_encoder": spec.lm_encoder_layers,
        "n_diff_token": spec.diffusion_blocks,
        "msa_head_width": (
            (spec.msa_value_dim or spec.msa_channel // 8) if spec.msa_layers else 0
        ),
        "num_bins": spec.distogram_bins,
    }
    if "conf_bins" in dims:
        expected["conf_bins"] = spec.confidence_learned_bins
    release.check_dimensions(model, dims, expected)


def check_config(model: str, checkpoint: Path) -> dict | None:
    """Refuse a release ``config.json`` whose sampler is not FoldJet's.

    The sampler changes no parameter, so only the release's own settings show
    a mismatch. A checkpoint without ``config.json`` beside it is not checked.
    """
    path = Path(checkpoint).expanduser()
    config = path / "config.json"
    if not path.is_dir() or not config.is_file():
        return None
    data = json.loads(config.read_text())
    spec = _spec(model)
    release.check_sampler(
        model,
        data.get("structure_head", {}),
        {
            "inference_num_steps": INFERENCE_STEPS,
            "gamma_0": spec.gamma_0,
            "gamma_min": spec.gamma_min,
            "noise_scale": spec.noise_scale,
            "step_scale": spec.step_scale,
            "inference_s_min": spec.sigma_min,
            "inference_s_max": spec.sigma_max,
            "inference_p": spec.rho,
            "max_inference_sigma": spec.max_inference_sigma,
        },
    )
    return data


def convert(model: str, checkpoint: Path, output: Path) -> Path:
    """Write ``output/<model>.bin.zst`` and ``output/<model>.lm.npz``."""
    state = load(checkpoint)
    check(model, dimensions(state))
    check_config(model, checkpoint)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    np.savez(output / f"{model}.lm.npz", **language_model(state))
    return write_blob(output / f"{model}.bin.zst", parameters(state))


# --- alphabets and s_inputs ---------------------------------------------------


def s_input_rows(weight: np.ndarray) -> np.ndarray:
    """Rows over ``s_inputs`` (451) as FoldJet's ``target_feat`` (447).

    ``[restype 31, profile 31, deletion 1, atom 384]``; ESMFold2's unknown-DNA
    and unused class 0 rows have no FoldJet input and are dropped.
    """
    restype, profile, deletion = _s_input_blocks(weight)
    classes = ESM_RESTYPE[:31]
    return np.concatenate(
        [restype[classes], profile[classes], deletion, weight[:ATOM_FEATURES]]
    )


def s_input_order(weight: np.ndarray) -> np.ndarray:
    """Rows over ``s_inputs`` in FoldJet's block order at ESMFold2's widths (451).

    For a weight behind a LayerNorm over ``s_inputs``: the norm runs over all
    451 channels, so no row may be dropped; FoldJet widens its features to
    this layout for those consumers.
    """
    restype, profile, deletion = _s_input_blocks(weight)
    return np.concatenate([restype, profile, deletion, weight[:ATOM_FEATURES]])


def _s_input_blocks(weight: np.ndarray) -> tuple[np.ndarray, ...]:
    restype = ATOM_FEATURES
    profile = restype + ESM_CLASSES
    deletion = profile + ESM_CLASSES
    return weight[restype:profile], weight[profile:deletion], weight[deletion:]


def msa_rows(weight: np.ndarray) -> np.ndarray:
    """Rows of the MSA embedding ``[one-hot 33, deletions]`` in FoldJet order."""
    return np.concatenate([weight[ESM_RESTYPE], weight[ESM_CLASSES:]])


def _vector(order: Any, value: np.ndarray) -> np.ndarray:
    """Apply a row reorder to a 1-D vector."""
    return order(value[:, None])[:, 0]


# --- pair-only blocks ---------------------------------------------------------


def _unbundled(state: State, prefix: str) -> Mapping[str, Any]:
    """``state`` plus the four row blocks of ``prefix``'s ``proj_bundle``."""
    parts = np.split(get(state, f"{prefix}.{BUNDLE}.weight"), len(_BUNDLE_PARTS))
    split = {
        f"{prefix}.{BUNDLE}.{part}.weight": value
        for part, value in zip(_BUNDLE_PARTS, parts, strict=True)
    }
    return ChainMap(split, state)  # type: ignore[arg-type]  # read-only view


def triangle(state: State, prefix: str, *, outgoing: bool) -> dict:
    """Triangle multiplication with a bundled projection."""
    return b.triangle_multiplication(
        _unbundled(state, prefix), prefix, TRIANGLE, outgoing=outgoing
    )


def pair_block(state: State, prefix: str) -> dict:
    """One pair-only block: outgoing and incoming triangles, transition."""
    return {
        **under(
            "triangle_multiplication_outgoing",
            triangle(state, f"{prefix}.tri_mul_out", outgoing=True),
        ),
        **under(
            "triangle_multiplication_incoming",
            triangle(state, f"{prefix}.tri_mul_in", outgoing=False),
        ),
        **under(
            "pair_transition",
            b.transition(state, f"{prefix}.pair_transition", TRANSITION),
        ),
    }


def _pair_stack(state: State, prefix: str, count: int) -> dict:
    return stacked_blocks(prefix, count, lambda p: pair_block(state, p))


def outer_product_mean(state: State, prefix: str) -> dict:
    """Outer product mean whose left / right projections are one linear."""
    w = get(state, f"{prefix}.W.weight")
    hidden = w.shape[0] // 2
    out_w = get(state, f"{prefix}.Wout.weight")  # [c_z, hidden * hidden]
    return {
        **b.layer_norm(state, f"{prefix}.norm", "layer_norm_input"),
        "left_projection/weights": linear(w[:hidden]),
        "right_projection/weights": linear(w[hidden:]),
        "output_w": out_w.T.reshape(hidden, hidden, out_w.shape[0]),
        "output_b": get(state, f"{prefix}.Wout.bias"),
    }


def msa_block(state: State, prefix: str) -> dict:
    """One MSA block: OPM, the MSA update (absent from the last), pair block.

    A block without the MSA update gets zeros in its stack slot, which is
    exactly a skipped residual branch.
    """
    attention = f"{prefix}.msa_pair_weighted_averaging"
    out = under(
        "outer_product_mean", outer_product_mean(state, f"{prefix}.outer_product_mean")
    )
    if f"{attention}.Wv.weight" in state:
        out.update(
            under("msa_attention1", b.msa_attention(state, attention, MSA_ATTENTION))
        )
        out.update(
            under(
                "msa_transition",
                b.transition(state, f"{prefix}.msa_transition", TRANSITION),
            )
        )
    out.update(pair_block(state, prefix))
    return out


def zero_single_track(c_z: int) -> dict:
    """Return the single-track records of an AF3 pairformer block, all inactive."""
    c = SINGLE_CHANNELS
    width = c // SINGLE_HEADS
    shapes: dict[str, tuple[int, ...]] = {
        "single_attention_layer_norm/scale": (c,),
        "single_attention_layer_norm/offset": (c,),
        "single_attention_q_projection/weights": (c, SINGLE_HEADS, width),
        "single_attention_q_projection/bias": (SINGLE_HEADS, width),
        "single_attention_k_projection/weights": (c, SINGLE_HEADS, width),
        "single_attention_v_projection/weights": (c, SINGLE_HEADS, width),
        "single_attention_gating_query/weights": (c, c),
        "single_attention_transition2/weights": (c, c),
        "single_pair_logits_norm/scale": (c_z,),
        "single_pair_logits_norm/offset": (c_z,),
        "single_pair_logits_projection/weights": (c_z, SINGLE_HEADS),
        "single_transition/input_layer_norm/scale": (c,),
        "single_transition/input_layer_norm/offset": (c,),
        "single_transition/transition1/weights": (c, 8 * c),
        "single_transition/transition2/weights": (4 * c, c),
    }
    return {key: np.zeros(shape, np.float32) for key, shape in shapes.items()}


# --- trunk --------------------------------------------------------------------


def recycle_dynamics(state: State) -> tuple[np.ndarray, np.ndarray]:
    """Fold the recycle step: decay ``a`` ``[c]``, input map ``[c_in, c_out]``.

    ``delta = softplus(log_delta)``, ``a = exp(-delta * exp(log_a))``,
    ``b = delta[:, None] * b_cont``; the forward applies ``x @ b.T``.
    Evaluated in float64, stored as float32.
    """
    log_delta = get(state, "parcae_log_delta").astype(np.float64)
    log_a = get(state, "parcae_log_a").astype(np.float64)
    b_cont = get(state, "parcae_b_cont").astype(np.float64)
    delta = np.logaddexp(0.0, log_delta)
    decay = np.exp(-delta * np.exp(log_a))
    b_map = delta[:, None] * b_cont
    return decay.astype(np.float32), b_map.T.astype(np.float32).copy()


def _stack_scope(index: int) -> str:
    """AF3's evoformer layer stacks are numbered in construction order."""
    return "__layer_stack_no_per_layer" + (f"_{index}" if index else "")


def trunk(state: State, dims: Mapping[str, int]) -> Params:
    """Map the inputs, recycle, distogram and every pair stack of the evoformer."""
    e = EVOFORMER
    decay, b_map = recycle_dynamics(state)
    out: Params = {
        f"{e}/left_single/weights": s_input_rows(linear(get(state, "z_init_1.weight"))),
        f"{e}/right_single/weights": s_input_rows(
            linear(get(state, "z_init_2.weight"))
        ),
        **b.dense(state, "token_bonds", f"{e}/bond_embedding"),
        f"{e}/prev_embedding/weights": b_map,
        **b.layer_norm(state, "parcae_input_norm", f"{e}/prev_embedding_layer_norm"),
        f"{e}/recycle_decay": decay,
        **b.dense(
            state, "rel_pos.embed", f"{e}/~_relative_encoding/position_activations"
        ),
        "diffuser/distogram_head/half_logits/weights": linear(
            get(state, "distogram_head.weight")
        ),
        "diffuser/distogram_head/half_logits/bias": get(state, "distogram_head.bias")
        / 2.0,
        # The graph builds AF3's single embedding and its recycle; this
        # family reads neither.
        f"{e}/single_activations/weights": np.zeros(
            (2 * 31 + 1 + ATOM_FEATURES, SINGLE_CHANNELS), np.float32
        ),
        f"{e}/prev_single_embedding/weights": np.zeros(
            (SINGLE_CHANNELS, SINGLE_CHANNELS), np.float32
        ),
        f"{e}/prev_single_embedding_layer_norm/scale": np.ones(
            SINGLE_CHANNELS, np.float32
        ),
        f"{e}/prev_single_embedding_layer_norm/offset": np.zeros(
            SINGLE_CHANNELS, np.float32
        ),
    }
    if dims["n_lm_encoder"]:
        # Inside its own method scope, so it does not renumber the stacks below.
        out.update(
            under(
                f"{e}/~_embed_lm_pair/__layer_stack_no_per_layer/lm_encoder",
                _pair_stack(state, "lm_encoder.blocks", dims["n_lm_encoder"]),
            )
        )
    msa = dims["n_msa"]
    if msa:
        out[f"{e}/msa_activations/weights"] = msa_rows(
            linear(get(state, "msa_encoder.embed.weight"))
        )
        out[f"{e}/extra_msa_target_feat/weights"] = s_input_rows(
            linear(get(state, "msa_encoder.project_inputs.weight"))
        )
        out.update(
            under(
                f"{e}/{_stack_scope(0)}/msa_stack",
                stacked_blocks(
                    "msa_encoder.blocks", msa, lambda p: msa_block(state, p)
                ),
            )
        )
    first = 1 if msa else 0
    out.update(
        under(
            f"{e}/{_stack_scope(first)}/trunk_pairformer",
            _pair_stack(state, "folding_trunk.blocks", dims["n_trunk"]),
        )
    )
    if dims["n_coda"]:
        out.update(b.dense(state, "parcae_readout", f"{e}/parcae_readout"))
        out.update(
            under(
                f"{e}/{_stack_scope(first + 1)}/trunk_coda",
                _pair_stack(state, "parcae_coda.blocks", dims["n_coda"]),
            )
        )
    return out


# --- language-model shim ------------------------------------------------------


def language_model(state: State) -> dict[str, np.ndarray]:
    """Return the ``<model>.lm.npz`` arrays, in the file's order.

    The layer mix ``softmax(base_z_combine)`` is constant, so it is stored
    folded (evaluated in float64). ``base_z_mlp.0`` is the single-to-pair
    projection (down projection, then Linear-GELU-Linear), ``.1`` its norm.
    """
    lm = "language_model"
    logits = get(state, f"{lm}.base_z_combine").astype(np.float64)
    mix = np.exp(logits - logits.max())
    mix /= mix.sum()
    mlp = f"{lm}.base_z_mlp.0"
    entries = {
        "combine": mix.astype(np.float32),
        **b.layer_norm(state, f"{lm}.base_z_linear.0", "lm_norm"),
        **b.dense(state, f"{lm}.base_z_linear.1", "lm_projection"),
        **b.dense_bias(state, f"{mlp}.downproject", "downproject"),
        **b.dense_bias(state, f"{mlp}.output_mlp.0", "pair_mlp_1"),
        **b.dense_bias(state, f"{mlp}.output_mlp.2", "pair_mlp_2"),
        **b.layer_norm(state, f"{lm}.base_z_mlp.1", "pair_norm"),
    }
    return {key.replace("/", "."): value for key, value in entries.items()}


# --- atom transformers --------------------------------------------------------


def atom_block(state: State, prefix: str, label: str) -> dict:
    """One sliding-window atom block as an AF3 atom-transformer block.

    One ``Linear(c, 6c)`` holds the whole modulation, ``[shift, scale, gate]``
    for the attention then the feed-forward; the attention's queries and keys
    share it. The gates are taken raw, so they carry no bias.
    """
    modulation = linear(get(state, f"{prefix}.adaln_modulation.1.weight"))
    shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = np.split(modulation, 6, axis=1)
    qkv = get(state, f"{prefix}.attn.Wqkv.weight")
    c = qkv.shape[1]
    q, k, v = qkv[:c], qkv[c : 2 * c], qkv[2 * c :]
    out = {
        "qsingle_cond_bias/weights": shift_a,
        "qsingle_cond_scale/weights": scale_a,
        "ksingle_cond_bias/weights": shift_a,
        "ksingle_cond_scale/weights": scale_a,
        "adaptive_zero_cond/weights": gate_a,
        "ffw_single_cond_bias/weights": shift_f,
        "ffw_single_cond_scale/weights": scale_f,
        "ffw_adaptive_zero_cond/weights": gate_f,
        "q_projection/weights": heads_last(q, ATOM_HEADS),
        "q_projection/bias": np.zeros((ATOM_HEADS, c // ATOM_HEADS), np.float32),
        "k_projection/weights": heads_last(k, ATOM_HEADS),
        "v_projection/weights": heads_last(v, ATOM_HEADS),
        **b.dense(state, f"{prefix}.attn.gate_proj", "gating_query"),
        **b.dense(state, f"{prefix}.attn.out_proj", "transition2"),
        **b.dense(state, f"{prefix}.ffn.w_up", "ffw_transition1"),
        **b.dense(state, f"{prefix}.ffn.w_down", "ffw_transition2"),
    }
    return {f"{label}{key}": value for key, value in out.items()}


def atom_transformer(
    state: State, prefix: str, count: int, label: str, scope: str
) -> Params:
    """Map a stack of atom blocks plus the pair input it has none of."""
    blocks = stacked_blocks(prefix, count, lambda p: atom_block(state, p, label))
    return {
        **under(f"{scope}/__layer_stack_with_per_layer", blocks),
        f"{scope}/pair_input_layer_norm/scale": np.ones(ATOM_PAIR_CHANNELS, np.float32),
        f"{scope}/pair_logits_projection/weights": np.zeros(
            (ATOM_PAIR_CHANNELS, count, ATOM_HEADS), np.float32
        ),
    }


def atom_encoder(state: State, prefix: str, name: str, root: str, count: int) -> Params:
    """Map an atom encoder onto AF3's per-feature embedders and ``{name}_*``.

    The fused ``atom_linear`` splits by input columns (a linear over a
    concatenation is the sum of its column blocks).
    """
    w = linear(get(state, f"{prefix}.atom_linear.weight"))  # [inputs, c_atom]
    c_atom = w.shape[1]
    out: Params = {}
    first = 0
    for leaf, width in ATOM_INPUTS:
        out[f"{root}/{name}_{leaf}/weights"] = w[first : first + width]
        first += width
    if first != w.shape[0]:
        message = f"{prefix}.atom_linear has {w.shape[0]} inputs, expected {first}"
        raise ValueError(message)
    out.update(
        b.layer_norm(state, f"{prefix}.atom_norm", f"{root}/{name}_atom_features_norm")
    )
    out.update(
        b.dense(
            state,
            f"{prefix}.atom_to_token_linear",
            f"{root}/{name}_project_atom_features_for_aggr",
        )
    )
    for leaf, width in ATOM_PAIR_INPUTS:
        widths = {"pair": ATOM_PAIR_CHANNELS, "atom": c_atom}
        rows = width if isinstance(width, int) else widths[width]
        out[f"{root}/{name}_{leaf}/weights"] = np.zeros(
            (rows, ATOM_PAIR_CHANNELS), np.float32
        )
    label = f"{name}_atom_transformer_encoder"
    out.update(
        atom_transformer(
            state, f"{prefix}.atom_transformer.blocks", count, label, f"{root}/{label}"
        )
    )
    return out


# --- diffusion ----------------------------------------------------------------


def _conditioning_transition(state: State, prefix: str, label: str) -> dict:
    """Map a conditioning transition to ``{label}ffw_*`` (no ``/`` after label)."""
    t = b.transition(state, prefix, CONDITIONING_TRANSITION)
    return {
        f"{label}ffw_layer_norm/scale": t["input_layer_norm/scale"],
        f"{label}ffw_layer_norm/offset": t["input_layer_norm/offset"],
        f"{label}ffw_transition1/weights": t["transition1/weights"],
        f"{label}ffw_transition2/weights": t["transition2/weights"],
    }


def _adaptive_norm(state: State, prefix: str, label: str) -> dict:
    """``sigmoid(gate(norm(s))) * norm(a) + shift(norm(s))``; norm has a scale only."""
    return {
        f"{label}single_cond_layer_norm/scale": get(state, f"{prefix}.s_scale"),
        **b.dense_bias(state, f"{prefix}.s_gate", f"{label}single_cond_scale"),
        **b.dense(state, f"{prefix}.s_shift", f"{label}single_cond_bias"),
    }


def token_block(state: State, attention: str, transition: str, label: str) -> dict:
    """One token-transformer block (its pair bias is stacked separately)."""
    kv = get(state, f"{attention}.kv_proj.weight")  # [k | v]
    c = kv.shape[0] // 2
    q_bias = get(state, f"{attention}.q_proj.bias")
    out = {
        **_adaptive_norm(state, f"{attention}.adaln", ""),
        "q_projection/weights": heads_last(
            get(state, f"{attention}.q_proj.weight"), TOKEN_HEADS
        ),
        "q_projection/bias": q_bias.reshape(TOKEN_HEADS, -1),
        "k_projection/weights": heads_last(kv[:c], TOKEN_HEADS),
        "v_projection/weights": heads_last(kv[c:], TOKEN_HEADS),
        **b.dense(state, f"{attention}.g_proj", "gating_query"),
        **b.dense(state, f"{attention}.out_proj", "transition2"),
        **b.dense_bias(state, f"{attention}.out_gate", "adaptive_zero_cond"),
        **_adaptive_norm(state, f"{transition}.adaln", "ffw_"),
        **b.dense(state, f"{transition}.lin_swish", "ffw_transition1"),
        **b.dense(state, f"{transition}.lin_out", "ffw_transition2"),
        **b.dense_bias(state, f"{transition}.output_gate", "ffw_adaptive_zero_cond"),
    }
    return {f"{label}{key}": value for key, value in out.items()}


def token_pair_bias(state: State, attention: str) -> np.ndarray:
    """Return the pair-bias projection with the pair-norm scale folded in."""
    scale = get(state, f"{attention}.pair_norm.weight")
    return linear(get(state, f"{attention}.pair_bias_proj.weight")) * scale[:, None]


def token_transformer(state: State, count: int, c_z: int) -> Params:
    """Map the token transformer, nested ``[count // 4, 4]``, one shared pair norm."""
    prefix = f"{STRUCTURE}.token_transformer"
    groups = count // TRANSFORMER_GROUP
    attention = lambda i: f"{prefix}.attn_blocks.{i}"
    blocks = [
        token_block(
            state, attention(i), f"{prefix}.transition_blocks.{i}", "transformer"
        )
        for i in range(count)
    ]
    pair = np.stack([token_pair_bias(state, attention(i)) for i in range(count)])
    heads = pair.shape[-1]
    scope = f"{DIFFUSION}/transformer"
    # [groups, c_z, blocks per group, heads]
    pair = pair.reshape(groups, count // groups, c_z, heads).transpose(0, 2, 1, 3)
    return {
        **under(
            f"{scope}/__layer_stack_with_per_layer/__layer_stack_with_per_layer",
            stack_grouped(blocks, groups),
        ),
        f"{scope}/__layer_stack_with_per_layer/pair_logits_projection/weights": pair,
        f"{scope}/pair_input_layer_norm/scale": np.ones(c_z, np.float32),
    }


def diffusion(state: State, dims: Mapping[str, int]) -> Params:
    """Conditioning, atom encoder / decoder, token transformer of the diffusion head."""
    h = DIFFUSION
    dc = f"{STRUCTURE}.conditioning"
    ad = f"{STRUCTURE}.atom_decoder"
    c_z, c_atom = dims["c_z"], dims["c_atom"]
    out: Params = {
        **b.layer_norm(state, f"{dc}.z_input_norm", f"{h}/pair_cond_initial_norm"),
        **b.dense(state, f"{dc}.z_proj", f"{h}/pair_cond_initial_projection"),
        f"{h}/single_cond_initial_norm/scale": _vector(
            s_input_order, get(state, f"{dc}.s_input_norm.weight")
        ),
        f"{h}/single_cond_initial_norm/offset": _vector(
            s_input_order, get(state, f"{dc}.s_input_norm.bias")
        ),
        f"{h}/single_cond_initial_projection/weights": s_input_order(
            linear(get(state, f"{dc}.s_proj.weight"))
        ),
        f"{h}/fourier_embedding_weight": get(state, f"{dc}.fourier.w"),
        f"{h}/fourier_embedding_bias": get(state, f"{dc}.fourier.b"),
        **b.layer_norm(state, f"{dc}.noise_norm", f"{h}/noise_embedding_initial_norm"),
        **b.dense(state, f"{dc}.noise_proj", f"{h}/noise_embedding_initial_projection"),
        # The trunk's relative-position embedding, reused on the diffusion pair.
        **b.dense(state, "rel_pos.embed", f"{h}/relpe_projection"),
        f"{h}/diffusion_atom_positions_to_features/weights": linear(
            get(state, f"{STRUCTURE}.atom_encoder.coords_linear.weight")
        )[:3],  # [r | predicted r]; the prediction is zero at inference
        **b.dense(
            state,
            f"{ad}.output_linear",
            f"{h}/diffusion_atom_features_to_position_update",
        ),
        **b.layer_norm(state, f"{ad}.norm", f"{h}/diffusion_atom_features_layer_norm"),
        **b.dense(
            state,
            f"{ad}.token_to_atom_linear",
            f"{h}/diffusion_project_token_features_for_broadcast",
        ),
        # No trunk single and no atom-pair conditioning in this family.
        f"{h}/diffusion_embed_trunk_single_cond/weights": np.zeros(
            (SINGLE_CHANNELS, c_atom), np.float32
        ),
        f"{h}/diffusion_lnorm_trunk_single_cond/scale": np.ones(
            SINGLE_CHANNELS, np.float32
        ),
        f"{h}/diffusion_embed_trunk_pair_cond/weights": np.zeros(
            (c_z, ATOM_PAIR_CHANNELS), np.float32
        ),
        f"{h}/diffusion_lnorm_trunk_pair_cond/scale": np.ones(c_z, np.float32),
        **b.layer_norm(state, f"{STRUCTURE}.token_norm", f"{h}/output_norm"),
        **b.layer_norm(
            state, f"{STRUCTURE}.s_step_norm", f"{h}/single_cond_embedding_norm"
        ),
        **b.dense(
            state, f"{STRUCTURE}.s_to_token", f"{h}/single_cond_embedding_projection"
        ),
    }
    for side, source in (("pair", "z"), ("single", "s")):
        transitions = f"{dc}.{source}_transitions"
        for i in range(count_blocks(state, transitions)):
            out.update(
                _conditioning_transition(
                    state, f"{transitions}.{i}", f"{h}/{side}_transition_{i}"
                )
            )
    out.update(
        atom_encoder(
            state, f"{STRUCTURE}.atom_encoder", "diffusion", h, dims["n_diff_atom"]
        )
    )
    label = "diffusion_atom_transformer_decoder"
    out.update(
        atom_transformer(
            state,
            f"{ad}.atom_transformer.blocks",
            dims["n_diff_atom"],
            label,
            f"{h}/{label}",
        )
    )
    out.update(token_transformer(state, dims["n_diff_token"], c_z))
    return out


# --- confidence ---------------------------------------------------------------


def confidence(state: State, dims: Mapping[str, int]) -> Params:
    """Map the confidence head onto AF3's re-embedding (boltz2's) and logits.

    ``s_inputs`` enters behind a LayerNorm here too, so its weights keep all
    451 rows. ``s_to_z`` is added on the row and ``s_to_z_transpose`` on the
    column, which are FoldJet's right and left projections.
    """
    ch = "confidence_head"
    re = f"{CONFIDENCE}/~_boltz2_reembed"
    c = CONFIDENCE
    c_z = dims["c_z"]
    order = lambda leaf: s_input_order(linear(get(state, f"{ch}.{leaf}.weight")))
    out: Params = {
        f"{re}/s_inputs_norm/scale": _vector(
            s_input_order, get(state, f"{ch}.s_inputs_norm.weight")
        ),
        f"{re}/s_inputs_norm/offset": _vector(
            s_input_order, get(state, f"{ch}.s_inputs_norm.bias")
        ),
        **b.layer_norm(state, f"{ch}.s_norm", f"{re}/s_norm"),
        f"{re}/s_input_to_s/weights": order("s_input_to_s"),
        **b.layer_norm(state, f"{ch}.z_norm", f"{re}/z_norm"),
        f"{re}/s_to_z_prod_in1/weights": order("s_to_z_prod_in1"),
        f"{re}/s_to_z_prod_in2/weights": order("s_to_z_prod_in2"),
        **b.dense(state, f"{ch}.s_to_z_prod_out", f"{re}/s_to_z_prod_out"),
        f"{re}/right_target_feat_project/weights": order("s_to_z"),
        f"{re}/left_target_feat_project/weights": order("s_to_z_transpose"),
        **b.dense(state, "rel_pos.embed", f"{re}/rel_pos_project"),
        f"{re}/token_bonds_project/weights": linear(get(state, "token_bonds.weight"))[
            :1
        ],
        # The distance-bin embedding is stored [bins, c_z] already.
        f"{re}/distogram_feat_project/weights": get(
            state, f"{ch}.dist_bin_pairwise_embed.weight"
        ),
        f"{re}/contact_encoder/weights": np.zeros((CONTACT_FEATURES, c_z), np.float32),
        f"{re}/contact_encoder/bias": np.zeros(c_z, np.float32),
        f"{re}/contact_fourier/weights": np.zeros((1, c_z), np.float32),
        f"{re}/contact_fourier/bias": np.zeros(c_z, np.float32),
        f"{re}/token_bonds_type_embed/weights": np.zeros((BOND_TYPES, c_z), np.float32),
        f"{c}/distogram_boundaries": get(state, f"{ch}.boundaries"),
        f"{c}/contact_encoding_unselected": np.zeros(c_z, np.float32),
        f"{c}/contact_encoding_unspecified": np.zeros(c_z, np.float32),
        **b.dense(state, f"{ch}.row_attention_pooling.attn_proj", f"{c}/row_pool_attn"),
        **b.dense(state, f"{ch}.row_attention_pooling.out_proj", f"{c}/row_pool_out"),
        **b.dense(state, f"{ch}.pae_head", f"{c}/pae_logits"),
        **b.layer_norm(state, f"{ch}.pae_ln", f"{c}/pae_logits_ln"),
        **b.layer_norm(state, f"{ch}.plddt_ln", f"{c}/plddt_logits_ln"),
        f"{c}/plddt_logits/weights": per_atom_logits(
            get(state, f"{ch}.plddt_weight"), ATOM_SLOTS
        ),
        **b.layer_norm(state, f"{ch}.pde_ln", f"{c}/logits_ln"),
        **b.dense(state, f"{ch}.pde_head", f"{c}/left_half_distance_logits"),
        **b.layer_norm(state, f"{ch}.resolved_ln", f"{c}/experimentally_resolved_ln"),
        f"{c}/experimentally_resolved_logits/weights": per_atom_logits(
            get(state, f"{ch}.resolved_weight"), ATOM_SLOTS
        ),
    }
    single = zero_single_track(c_z)
    prefix = f"{ch}.folding_trunk.blocks"
    out.update(
        under(
            f"{c}/__layer_stack_no_per_layer/confidence_pairformer",
            stack(
                {**pair_block(state, f"{prefix}.{i}"), **single}
                for i in range(dims["n_confidence"])
            ),
        )
    )
    return out


# --- the whole blob -----------------------------------------------------------


def parameters(state: State) -> Params:
    """Every FoldJet record of an ESMFold2 state dict (the shim excluded)."""
    dims = dimensions(state)
    params: Params = {
        **trunk(state, dims),
        **atom_encoder(
            state,
            "inputs_embedder.atom_attention_encoder",
            "evoformer_conditioning",
            "diffuser",
            dims["n_input_atom"],
        ),
        **diffusion(state, dims),
    }
    if "confidence_head.boundaries" in state:
        params.update(confidence(state, dims))
    return params
