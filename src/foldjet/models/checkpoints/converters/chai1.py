"""Chai-1 (chaidiscovery, Apache-2.0) release -> FoldJet's parameter blob.

chai-lab publishes no model source: the release is five frozen TorchScript
archives (``models_v2/{trunk, token_embedder, diffusion_module,
confidence_head, feature_embedding}.pt``) plus the declared-bond projection
``bond_loss_input_proj.pt``. The maps below follow the archives' tensor names
and the traced graphs; the checkpoint path is the release DIRECTORY.

Where chai fuses what FoldJet keeps apart, the fused tensor is split; where a
chai stage is linear and FoldJet has no counterpart for it, it is composed
into the adjacent FoldJet weight:

* the merged two-direction triangle multiplication shares one input norm, one
  output projection and one output gate, so both FoldJet directions get them;
* the trunk's fused two-direction triangle attention holds one ``q|k|v|g``
  projection per direction; ``out_scalers`` scales the rows of the shared
  output projection, so it is folded in before the input axis is split;
* the confidence head's triangle attention fuses both directions into one
  projection, ROLE-major, and its ``[2 c_z, 2 c_z]`` output feeds both the kept
  and the transposed output of each direction (``dual_output``);
* the feature embedder's per-stream projections are split by their
  alphabetically concatenated feature columns, and the token-pair projection
  ``W_p`` that follows the trunk's pair sum distributes over its terms.
"""

from __future__ import annotations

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
    glu_interleaved,
    heads_last,
    linear,
    numpy_state,
    stack,
    stack_grouped,
    stacked_blocks,
    under,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

MODELS = ("chai1",)

#: The release's TorchScript archives, one state dict each.
ARCHIVES = (
    "trunk",
    "token_embedder",
    "diffusion_module",
    "confidence_head",
    "feature_embedding",
)
#: chai-lab's declared-covalent-bond projection, a release file of its own.
BOND_FILE = "bond_loss_input_proj.pt"
#: An optional post-hoc distogram head (a plain state dict, sokrypton/chai-lab@dgram).
DISTOGRAM_FILE = "distogram_head.pt"

EVOFORMER = "diffuser/evoformer"
CONFIDENCE = "diffuser/confidence_head"
DIFFUSION = "diffuser/~/diffusion_head"
TEMPLATE = f"{EVOFORMER}/template_embedding"
SINGLE_TEMPLATE = f"{TEMPLATE}/single_template_embedding"

#: AlphaFold 3's diffusion sigma_data: FoldJet scales the noise level by it
#: before the Fourier embedding, chai does not.
SIGMA_DATA = 16.0
#: Blocks per group of the diffusion token transformer's nested stack.
TRANSFORMER_GROUP = 4
#: chai's per-atom pLDDT projection covers the 37 ATOM37 slots.
PLDDT_SLOTS = 37

#: ``CHAI_RESTYPE[i]`` is chai's class (of its 33) for FoldJet class ``i``:
#: protein and UNK coincide, FoldJet's gap is chai's 31, chai orders RNA
#: A/C/G/U and DNA A/C/G/T, and FoldJet's single unknown nucleic is chai's RX.
CHAI_RESTYPE = [*range(21), 31, 21, 23, 22, 24, 26, 28, 27, 29, 25]

#: Feature columns of the feature embedder's streams: chai concatenates each
#: stream's generators alphabetically.
TOKEN_COLUMNS = {
    "ChainIsCropped": (0, 1),
    "ESMEmbeddings": (1, 2561),
    "IsDistillation": (2561, 2563),
    "MSADeletionMean": (2563, 2564),
    "MSAProfile": (2564, 2597),
    "MissingChainContact": (2597, 2598),
    "ResidueType": (2598, 2631),
    "TokenBFactor": (2631, 2634),
    "TokenPLDDT": (2634, 2638),
}
PAIR_COLUMNS = {
    "DockingConstraintGenerator": (0, 6),
    "RelativeChain": (6, 12),
    "RelativeEntity": (12, 15),
    "RelativeSequenceSeparation": (15, 82),
    "RelativeTokenSeparation": (82, 149),
    "TokenDistanceRestraint": (149, 156),
    "TokenPairPocketRestraint": (156, 163),
}
ATOM_COLUMNS = {
    "AtomNameOneHot": (0, 260),
    "AtomRefCharge": (260, 261),
    "AtomRefElement": (261, 391),
    "AtomRefMask": (391, 392),
    "AtomRefPos": (392, 395),
}
#: The MSA stream's one-hot starts after its 9 scalar / data-source columns.
MSA_ONEHOT_AT = 9
#: The TEMPLATES stream: distogram 39, mask 2, residue type, unit vector 3.
TEMPLATE_DGRAM = 39
#: The relative-encoding columns in FoldJet's order
#: (``featurization.chai_relative_encoding``): 67 + 67 + 6 + 3 = 143.
RELATIVE_ORDER = (
    "RelativeSequenceSeparation",
    "RelativeTokenSeparation",
    "RelativeChain",
    "RelativeEntity",
)
#: Members of the token-pair stream that are constant for a fold: docking "no
#: constraint" (its last class) and both restraints' no-restraint mask column.
PAIR_CONSTANT_CLASSES = (
    PAIR_COLUMNS["DockingConstraintGenerator"][1] - 1,
    PAIR_COLUMNS["TokenDistanceRestraint"][1] - 1,
    PAIR_COLUMNS["TokenPairPocketRestraint"][1] - 1,
)
#: The single-chain values of the chain and entity features (same chain, same
#: entity), which chai's relative encoding has at the middle classes.
SAME_CHAIN = PAIR_COLUMNS["RelativeChain"][0] + 2
SAME_ENTITY = PAIR_COLUMNS["RelativeEntity"][0] + 1
#: chai one-hots each of the four atom-name characters into 65 classes and the
#: element into 130; FoldJet uses 64 and 128 (the extra classes never occur).
ATOM_NAME_CHARS, CHAI_NAME_CLASSES, NAME_CLASSES, ELEMENTS = 4, 65, 64, 128
#: chai divides reference positions by 10; FoldJet feeds them in Angstrom.
REF_POS_SCALE = 10.0


# --- loading ---------------------------------------------------------------


def release_dir(path: Path) -> Path:
    """chai-lab's model directory: ``path`` or its ``models_v2``."""
    path = Path(path).expanduser()
    return path / "models_v2" if (path / "models_v2").is_dir() else path


def load(checkpoint: Path) -> dict[str, dict[str, np.ndarray]]:
    """``{archive: state dict}`` of the release directory, the bond file included.

    A missing bond file is refused: without it a declared covalent bond (a
    glycosylation, a covalent ligand) would never reach the network.
    """
    import torch  # noqa: PLC0415 - only conversion reads the TorchScript release

    base = release_dir(checkpoint)

    def archive(name: str) -> dict[str, np.ndarray]:
        module = torch.jit.load(str(base / name), map_location="cpu")
        return numpy_state(module.state_dict())

    if not (base / BOND_FILE).is_file():
        message = (
            f"{base / BOND_FILE} is missing: chai-lab's bond projection is required"
        )
        raise FileNotFoundError(message)
    states = {name: archive(f"{name}.pt") for name in ARCHIVES}
    states["bond_loss_input_proj"] = archive(BOND_FILE)
    if (base / DISTOGRAM_FILE).is_file():
        states["distogram_head"] = numpy_state(
            torch.load(base / DISTOGRAM_FILE, map_location="cpu", weights_only=True)
        )
    return states


def dimensions(states: Mapping[str, State]) -> dict[str, int]:
    """Block counts and the pair width, read off the release."""
    trunk = states["trunk"]
    return {
        "n_pairformer": count_blocks(trunk, "pairformer_stack.blocks"),
        "n_msa": count_blocks(trunk, "msa_module.outer_product_mean"),
        "n_diff_token": count_blocks(
            states["diffusion_module"], "diffusion_transformer.blocks"
        ),
        "c_z": int(get(trunk, "token_pair_recycle_proj.0.weight").shape[0]),
    }


def check(model: str, dims: Mapping[str, int]) -> None:
    """Refuse a release whose shape is not FoldJet's ``model`` graph."""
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
    """Convert the chai-lab release directory ``checkpoint`` into ``output``."""
    states = load(checkpoint)
    check(model, dimensions(states))
    return write_blob(Path(output) / f"{model}.bin.zst", parameters(states))


def parameters(states: Mapping[str, State]) -> Params:
    """Every FoldJet record of the release."""
    trunk, fe = states["trunk"], states["feature_embedding"]
    te, dm = states["token_embedder"], states["diffusion_module"]
    params: Params = {
        **_trunk(trunk),
        **_msa_module(trunk),
        **msa_input(fe),
        **_recycling(trunk),
        **_templates(trunk, fe),
        **_diffusion(dm),
        **input_embedder(fe, te),
        **pair_init(fe, te),
        **_flat(
            bond_and_structure_pair(
                fe["input_projs.TOKEN_PAIR.0.weight"],
                fe["input_projs.TOKEN_PAIR.0.bias"],
                states["bond_loss_input_proj"]["weight"],
                te["token_pair_proj_in_trunk.weight"],
            )
        ),
        **atom_conditioning(
            fe,
            te,
            "token_single_input_emb.atom_encoder",
            "diffuser/evoformer_conditioning_",
            "trunk",
        ),
        **atom_conditioning(
            fe, dm, "atom_attention_encoder", f"{DIFFUSION}/diffusion_", "structure"
        ),
        **atom_transformer(
            te,
            "token_single_input_emb.atom_encoder",
            "diffuser/evoformer_conditioning_atom_transformer_encoder",
        ),
        **_confidence(states["confidence_head"]),
    }
    if "distogram_head" in states:
        params.update(_distogram(states["distogram_head"]))
    return params


# --- small pieces ----------------------------------------------------------


def _identity_norm(scope: str, width: int) -> Params:
    """Write an affine-free LayerNorm as FoldJet's affine one (scale 1, offset 0)."""
    return {
        f"{scope}/scale": np.ones(width, np.float32),
        f"{scope}/offset": np.zeros(width, np.float32),
    }


#: chai's SwiGLU transitions: one fused ``[a | b]`` projection.
TRANSITION = b.TransitionNames(
    norm="layer_norm", up="linear_no_bias_ab", down="linear_out"
)


def _transition(state: State, prefix: str, scope: str) -> Params:
    return under(scope, b.transition(state, prefix, TRANSITION))


def _adaptive_pair(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split ``lin_s_merged`` ``[2 c, in]`` (scale, then shift) into two ``[in, c]``."""
    c = weight.shape[0] // 2
    return linear(weight[:c]), linear(weight[c:])


# --- pairformer ------------------------------------------------------------


def triangle_multiplication(state: State, prefix: str) -> Params:
    """Map chai's merged two-direction triangle multiplication -> both FoldJet scopes.

    ``merged_linear_p`` ``[4c, c]`` is ``[a_out | b_out | a_in | b_in]``,
    ``merged_linear_g`` ``[5c, c]`` the matching gates and, last, the shared
    output gate. FoldJet's incoming direction reads a and b swapped. The
    product norm is affine-free.
    """
    p = get(state, f"{prefix}.merged_linear_p.weight")
    g = get(state, f"{prefix}.merged_linear_g.weight")
    c = p.shape[0] // 4
    shared = {
        **b.layer_norm(state, f"{prefix}.layernorm_z_in", "left_norm_input"),
        **_identity_norm("center_norm", c),
        "gating_linear/weights": linear(g[4 * c :]),
        **b.dense(state, f"{prefix}.linear_z_out", "output_projection"),
    }
    out: Params = {}
    for scope, first, incoming in (
        ("triangle_multiplication_outgoing", 0, False),
        ("triangle_multiplication_incoming", 2 * c, True),
    ):
        halves = [(w[first : first + c], w[first + c : first + 2 * c]) for w in (p, g)]
        if incoming:
            halves = [(right, left) for left, right in halves]
        (pa, pb), (ga, gb) = halves
        out.update(
            under(
                scope,
                {
                    **shared,
                    "projection/weights": glu_interleaved(pa, pb),
                    "gate/weights": glu_interleaved(ga, gb),
                },
            )
        )
    return out


def _grid_projections(qkvg: np.ndarray, heads: int) -> Params:
    """One direction's ``[4 roles, heads, dim, in]`` -> q / k / v / gate records."""
    q, k, v, gate = qkvg
    return {
        "q_projection/weights": q,
        "k_projection/weights": k,
        "v_projection/weights": heads_last(v.reshape(-1, v.shape[-1]), heads),
        "gating_query/weights": gate.reshape(-1, gate.shape[-1]),
    }


def triangle_attention(state: State, prefix: str) -> Params:
    """Map the trunk's fused two-direction triangle attention -> ``pair_attention1/2``.

    ``pair2qkvg{1,2}`` are HEAD-major ``[heads, 4, dim, in]``; ``pair2b`` holds
    both directions' pair biases; the act norm is affine-free.
    """
    w = get(state, f"{prefix}.linear_out.weight")  # [c_z, 2 c_z]
    if f"{prefix}.out_scalers" in state:
        w = w * get(state, f"{prefix}.out_scalers")[:, None]
    bias = get(state, f"{prefix}.pair2b.weight")  # [2 heads, c_z]
    heads, c_z = bias.shape[0] // 2, bias.shape[1]
    half = w.shape[1] // 2
    out: Params = {}
    for d in (0, 1):
        fused = get(state, f"{prefix}.pair2qkvg{d + 1}.weight")
        grid = fused.reshape(heads, 4, -1, fused.shape[1]).transpose(1, 0, 2, 3)
        out.update(
            under(
                f"pair_attention{d + 1}",
                {
                    **_identity_norm("act_norm", c_z),
                    "pair_bias_projection/weights": bias[d * heads : (d + 1) * heads].T,
                    **_grid_projections(grid, heads),
                    "output_projection/weights": w[:, d * half : (d + 1) * half].T,
                },
            )
        )
    return out


def joint_triangle_attention(state: State, prefix: str) -> Params:
    """Map the confidence head's triangle attention to two dual-output directions.

    ``pair2qkvgb`` fuses both directions, ROLE-major ``[4, heads, dim]`` per
    direction, followed by both pair biases. ``linear_out`` is ``[2 c_z, 2 c_z]``:
    the first ``c_z`` outputs are kept, the last ``c_z`` transposed, and each
    reads both directions' heads (input axis direction-major), so every
    direction owns a kept and a transposed output projection. The norm is affine.
    """
    fused = get(state, f"{prefix}.pair2qkvgb.weight")
    c_z = fused.shape[1]
    per = 4 * c_z
    bias = fused[2 * per :]
    heads = bias.shape[0] // 2
    w = get(state, f"{prefix}.linear_out.weight")
    norm = b.layer_norm(state, f"{prefix}.pair_layer_norm", "act_norm")
    out: Params = {}
    for d in (0, 1):
        block = fused[d * per : (d + 1) * per]
        grid = block.reshape(4, heads, block.shape[0] // (4 * heads), block.shape[1])
        columns = slice(d * c_z, (d + 1) * c_z)
        out.update(
            under(
                f"pair_attention{d + 1}",
                {
                    **norm,
                    "pair_bias_projection/weights": bias[d * heads : (d + 1) * heads].T,
                    **_grid_projections(grid, heads),
                    "output_projection/weights": w[:c_z, columns].T,
                    "output_projection_transposed/weights": w[c_z:, columns].T,
                },
            )
        )
    return out


def single_attention(state: State, prefix: str) -> Params:
    """Map chai's AttentionPairBias -> FoldJet's ``single_*`` records.

    ``input2qkvg`` is already ``[in, 4, heads, dim]``; ``output_proj`` is
    ``[heads, dim, c_s]``.
    """
    qkvg = get(state, f"{prefix}.attention.input2qkvg.weight")
    q, k, v, gate = (qkvg[:, i] for i in range(4))
    o = get(state, f"{prefix}.attention.output_proj.weight")
    return {
        **b.layer_norm(state, f"{prefix}.pair_layer_norm", "single_pair_logits_norm"),
        **b.dense(state, f"{prefix}.pair_linear", "single_pair_logits_projection"),
        **b.layer_norm(
            state, f"{prefix}.single_layer_norm", "single_attention_layer_norm"
        ),
        "single_attention_q_projection/weights": q,
        "single_attention_q_projection/bias": get(
            state, f"{prefix}.attention.query_bias"
        ),
        "single_attention_k_projection/weights": k,
        "single_attention_v_projection/weights": v,
        "single_attention_gating_query/weights": gate.reshape(gate.shape[0], -1),
        "single_attention_transition2/weights": o.reshape(-1, o.shape[-1]),
    }


def pairformer_block(
    state: State, prefix: str, *, attention: str = "split", single: bool = True
) -> Params:
    """One chai PairformerBlock (trunk, template or confidence).

    ``attention``: ``"split"`` (trunk and template) or ``"joint"`` (confidence).
    """
    attend = joint_triangle_attention if attention == "joint" else triangle_attention
    out = {
        **triangle_multiplication(state, f"{prefix}.triangle_multiplication"),
        **attend(state, f"{prefix}.triangle_attention"),
        **_transition(state, f"{prefix}.transition_pair", "pair_transition"),
    }
    if single:
        out.update(single_attention(state, f"{prefix}.attention_pair_bias"))
        out.update(
            _transition(state, f"{prefix}.transition_single", "single_transition")
        )
    return out


def _trunk(trunk: State) -> Params:
    count = count_blocks(trunk, "pairformer_stack.blocks")
    return under(
        f"{EVOFORMER}/__layer_stack_no_per_layer_1/trunk_pairformer",
        stacked_blocks(
            "pairformer_stack.blocks", count, lambda p: pairformer_block(trunk, p)
        ),
    )


# --- MSA module ------------------------------------------------------------


def pair_weighted_averaging(state: State, prefix: str) -> Params:
    """Map chai's MSAPairWeightedAveraging -> FoldJet's MSA attention.

    ``linear_msa2vg`` is ``[v | g]`` as contiguous halves (the trace reshapes
    the output to ``[..., 2, heads, dim]``); the head count is the pair-logit
    projection's output width.
    """
    vg = get(state, f"{prefix}.linear_msa2vg.weight")
    half = vg.shape[0] // 2
    heads = int(get(state, f"{prefix}.linear_pair.weight").shape[0])
    return {
        **b.layer_norm(state, f"{prefix}.layernorm_msa", "act_norm"),
        **b.layer_norm(state, f"{prefix}.layernorm_pair", "pair_norm"),
        **b.dense(state, f"{prefix}.linear_pair", "pair_logits"),
        "v_projection/weights": heads_last(vg[:half], heads),
        "gating_query/weights": vg[half:].T,
        **b.dense(state, f"{prefix}.linear_out_no_bias", "output_projection"),
    }


def grouped_outer_product(state: State, prefix: str) -> Params:
    """Map chai's grouped outer product mean -> FoldJet's ``opm_groups`` records.

    ``weight_ab`` ``[2, groups, k, c_m]`` is the left / right projection of
    ``groups`` independent ``k x k`` outer products (only the MSA depth is
    contracted), ``groups * k * k`` output channels. The input norm is
    affine-free; the product norm is learned.
    """
    ab = get(state, f"{prefix}.weight_ab")
    groups, k, c_m = ab.shape[1:]
    w_out = get(state, f"{prefix}.linear_out.weight")  # [c_z, groups k k]
    side = lambda i: ab[i].transpose(2, 0, 1).reshape(c_m, groups * k)
    return {
        **_identity_norm("layer_norm_input", c_m),
        "left_projection/weights": side(0),
        "right_projection/weights": side(1),
        **b.layer_norm(state, f"{prefix}.ln_out", "product_norm"),
        "output_w": w_out.T.reshape(groups, k, k, w_out.shape[0]),
        "output_b": get(state, f"{prefix}.linear_out.bias"),
    }


def msa_block(state: State, i: int) -> Params:
    """Map one MSA-module block (the last lacks the MSA-side update)."""
    m = "msa_module"
    out = under(
        "outer_product_mean",
        grouped_outer_product(state, f"{m}.outer_product_mean.{i}"),
    )
    averaging = f"{m}.msa_pair_weighted_averaging.{i}"
    if f"{averaging}.linear_msa2vg.weight" in state:
        out.update(under("msa_attention1", pair_weighted_averaging(state, averaging)))
        out.update(_transition(state, f"{m}.msa_transition.{i}", "msa_transition"))
    out.update(triangle_multiplication(state, f"{m}.triangular_multiplication.{i}"))
    out.update(triangle_attention(state, f"{m}.triangular_attention.{i}"))
    out.update(_transition(state, f"{m}.pair_transition.{i}", "pair_transition"))
    return out


def _msa_module(trunk: State) -> Params:
    count = count_blocks(trunk, "msa_module.outer_product_mean")
    return {
        **under(
            f"{EVOFORMER}/__layer_stack_no_per_layer/msa_stack",
            stack(msa_block(trunk, i) for i in range(count)),
        ),
        # chai's single-to-MSA term lives inside msa_module
        **b.dense(trunk, "msa_module.linear_s2m", f"{EVOFORMER}/extra_msa_target_feat"),
    }


def msa_input(fe: State) -> Params:
    """Map chai's MSA stream projection (with bias) -> ``msa_activations``.

    Columns: ``IsPairedMSA 1 | MSADataSource 6 | MSADeletionValue 1 |
    MSAHasDeletion 1 | MSAOneHot 33``. FoldJet keeps the order and its own
    32-class one-hot: its 31 classes through :data:`CHAI_RESTYPE`, its 32nd onto
    chai's last (mask) class.
    """
    w = get(fe, "input_projs.MSA.0.weight")  # [c_m, 42]
    onehot = w[:, MSA_ONEHOT_AT:]
    ours = onehot[:, [*CHAI_RESTYPE, onehot.shape[1] - 1]]
    stacked = np.concatenate([w[:, :MSA_ONEHOT_AT], ours], axis=1)
    return {
        f"{EVOFORMER}/msa_activations/weights": stacked.T,
        f"{EVOFORMER}/msa_activations/bias": get(fe, "input_projs.MSA.0.bias"),
    }


def _recycling(trunk: State) -> Params:
    """Map the recycle projections (affine LayerNorm, bias-free Linear) one to one."""
    out: Params = {}
    for prefix, scope in (
        ("token_pair_recycle_proj", "prev_embedding"),
        ("token_single_recycle_proj", "prev_single_embedding"),
    ):
        out.update(
            b.layer_norm(trunk, f"{prefix}.0", f"{EVOFORMER}/{scope}_layer_norm")
        )
        out.update(b.dense(trunk, f"{prefix}.1", f"{EVOFORMER}/{scope}"))
    return out


# --- templates -------------------------------------------------------------


def _templates(trunk: State, fe: State) -> Params:
    """Map the template embedder (trunk) and its feature stream (feature embedder).

    Two pair-only pairformer blocks. The 76-column TEMPLATES projection is
    ``Distogram 39 | Mask 2 | ResType 32 | UnitVector 3``; the mask columns are
    backbone then pseudo-beta (FoldJet: pseudo-beta at 1, backbone at 7).
    chai SUMS one residue-type embedding over rows and columns, so both FoldJet
    restype projections get the composed embedding. The projection's bias has
    no per-feature home and is its own record.
    """
    te = "template_embedder"
    count = count_blocks(trunk, f"{te}.pairformer.blocks")
    out: Params = {
        **under(
            f"{SINGLE_TEMPLATE}/__layer_stack_no_per_layer/template_embedding_iteration",
            stacked_blocks(
                f"{te}.pairformer.blocks",
                count,
                lambda p: pairformer_block(trunk, p, single=False),
            ),
        ),
        **b.layer_norm(
            trunk, f"{te}.proj_in.0", f"{SINGLE_TEMPLATE}/query_embedding_norm"
        ),
        **b.layer_norm(
            trunk, f"{te}.template_layernorm", f"{SINGLE_TEMPLATE}/output_layer_norm"
        ),
        **b.dense(trunk, f"{te}.proj_out.1", f"{TEMPLATE}/output_linear"),
        **b.dense(
            trunk, f"{te}.proj_in.1", f"{SINGLE_TEMPLATE}/template_pair_embedding_8"
        ),
    }
    w = get(fe, "input_projs.TEMPLATES.0.weight")  # [c_t, 76]
    embedding = get(fe, "feature_embeddings.TEMPLATES.TemplateResType.embedding.weight")
    dgram = mask_at = TEMPLATE_DGRAM
    restype_at = mask_at + 2
    unit_at = restype_at + embedding.shape[1]
    mask = w[:, mask_at:restype_at]
    restype = (embedding @ w[:, restype_at:unit_at].T)[CHAI_RESTYPE]
    unit = w[:, unit_at : unit_at + 3]
    features = (
        w[:, :dgram].T,  # distogram
        mask[:, 1],  # pseudo-beta
        restype,  # column side
        restype,  # row side
        unit[:, 0],
        unit[:, 1],
        unit[:, 2],
        mask[:, 0],  # backbone
    )
    for index, value in enumerate(features):
        out[f"{SINGLE_TEMPLATE}/template_pair_embedding_{index}/weights"] = value
    out[f"{SINGLE_TEMPLATE}/template_feature_bias"] = get(
        fe, "input_projs.TEMPLATES.0.bias"
    )
    return out


# --- input embedder and pair init -------------------------------------------


def input_embedder(fe: State, te: State) -> Params:
    """Map chai's TOKEN stream projection and the token embedder's single projections.

    For FoldJet's token features the 2638-wide stream splits into the residue
    type (permuted to FoldJet's classes), the ESM embedding and the MSA profile
    plus deletion mean (each its own projection), and constant members
    (IsDistillation no, B-factor and pLDDT "not included") folded into the bias;
    the rest is zero for every fold. chai's ``s_init`` is FoldJet's single track,
    so ``single_activations`` is the identity.
    """
    w = get(fe, "input_projs.TOKEN.0.weight")  # [c_s, 2638]
    column = lambda name: w[:, slice(*TOKEN_COLUMNS[name])]
    constant = (
        get(fe, "input_projs.TOKEN.0.bias")
        + column("IsDistillation")[:, 0]
        + column("TokenBFactor")[:, 2]
        + column("TokenPLDDT")[:, 3]
    )
    profile = column("MSAProfile")[:, CHAI_RESTYPE]
    trunk = get(te, "token_single_proj_in_trunk.weight")
    out: Params = {
        "diffuser/chai1_esm_embedding/weights": column("ESMEmbeddings").T,
        "diffuser/chai1_msa_profile_embedding/weights": np.concatenate(
            [profile, column("MSADeletionMean")], axis=1
        ).T,
        "diffuser/chai1_token_feature_embedding/weights": linear(
            column("ResidueType")[:, CHAI_RESTYPE]
        ),
        "diffuser/chai1_token_feature_embedding/bias": constant,
        "diffuser/chai1_single_proj_in_trunk/weights": linear(trunk),
        # the diffusion's s_inputs is a second, separately trained projection
        **b.dense(
            te,
            "token_single_proj_in_structure",
            "diffuser/chai1_single_proj_in_structure",
        ),
        f"{EVOFORMER}/single_activations/weights": np.eye(
            trunk.shape[0], dtype=np.float32
        ),
    }
    encoder = "token_single_input_emb.atom_encoder"
    out.update(
        b.dense(
            te,
            f"{encoder}.to_token_single.0",
            "diffuser/evoformer_conditioning_project_atom_features_for_aggr",
        )
    )
    out.update(
        _single_to_pair_cond(
            te, f"{encoder}.pair_update_block", "diffuser/evoformer_conditioning_"
        )
    )
    return out


def _single_to_pair_cond(state: State, prefix: str, label: str) -> Params:
    """Map the atom-pair row / column projections to both FoldJet copies (``_1``)."""
    out: Params = {}
    for scope, leaf in (
        ("single_to_pair_cond_row", "atom_single_to_atom_pair_proj_h"),
        ("single_to_pair_cond_col", "atom_single_to_atom_pair_proj_w"),
    ):
        weight = linear(get(state, f"{prefix}.{leaf}.1.weight"))
        out[f"{label}{scope}/weights"] = weight
        out[f"{label}{scope}_1/weights"] = weight
    return out


def pair_init(fe: State, te: State) -> Params:
    """Map chai's trunk pair init -> ``left/right_single`` and the relative encoding.

    chai computes ``z_init = W_p (P x + b + outer_sum(s_init))`` with ``P``, ``b``
    the trunk half of the TOKEN_PAIR projection; ``W_p`` is folded into every
    term. The relative encoding reads FoldJet's 143 columns
    (:data:`RELATIVE_ORDER`); the constant members go into the bias. The chain
    and entity features are first folded at their single-chain values and then
    taken back out of the bias (the bias this yields is the one released blobs
    carry).

    Arrays keep their dtype (the release's float32).
    """
    wp = np.asarray(te["token_pair_proj_in_trunk.weight"])  # [c_z, c_z]
    outer = np.asarray(te["token_single_to_token_pair_outer_sum_proj.weight"])
    half = outer.shape[0] // 2
    p = np.asarray(fe["input_projs.TOKEN_PAIR.0.weight"])[:half]
    bias = np.asarray(fe["input_projs.TOKEN_PAIR.0.bias"])[:half]
    relative = lambda names: np.concatenate(
        [p[:, slice(*PAIR_COLUMNS[name])] for name in names], axis=1
    )
    constant = np.zeros((p.shape[1],), np.float32)
    constant[[SAME_CHAIN, SAME_ENTITY, *PAIR_CONSTANT_CLASSES]] = 1.0
    folded = p[:, SAME_CHAIN] + p[:, SAME_ENTITY]
    scope = f"{EVOFORMER}/~_relative_encoding/position_activations"
    return {
        f"{EVOFORMER}/left_single/weights": (wp @ outer[:half]).T,
        f"{EVOFORMER}/right_single/weights": (wp @ outer[half:]).T,
        f"{scope}/weights": np.concatenate(
            [
                (wp @ relative(RELATIVE_ORDER[:2])).T,
                (wp @ relative(RELATIVE_ORDER[2:])).T,
            ],
            axis=0,
        ),
        f"{scope}/bias": wp @ (p @ constant + bias) - wp @ folded,
    }


def bond_and_structure_pair(
    token_pair_weight: Any, token_pair_bias: Any, bond: Any, pair_proj: Any
) -> dict[str, dict[str, Any]]:
    """Return the declared-bond records and the diffusion's own token-pair input.

    ``token_pair_weight`` / ``token_pair_bias`` are the release's ``[2 c_z, 163]``
    TOKEN_PAIR projection, ``bond`` its ``[2 c_z, 1]`` bond projection, both
    trunk half first and structure half second; ``pair_proj`` is the token
    embedder's ``token_pair_proj_in_trunk`` (``[c_z, c_z]``). Returned as
    ``{scope: {name: array}}`` (the miniworld upgrade reads it so too).

    * ``bond_embedding``: the trunk half of the bond projection joins the
      other token-pair inputs before ``pair_proj``, so it folds through it.
    * ``chai1_structure_pair`` / ``chai1_structure_bond``: the structure halves,
      which ARE the diffusion module's token-pair input (no outer sum, no
      ``pair_proj``). The relative columns are in FoldJet's order; the constant
      members move into the bias. Computed in float64, stored as float32.
    """
    weight = np.asarray(token_pair_weight, dtype=np.float64)
    bias = np.asarray(token_pair_bias, dtype=np.float64)
    bond = np.asarray(bond, dtype=np.float64)
    pair_proj = np.asarray(pair_proj, dtype=np.float64)
    c_z = pair_proj.shape[1]
    structure, structure_bias = weight[c_z:], bias[c_z:]
    columns = np.concatenate(
        [structure[:, slice(*PAIR_COLUMNS[name])] for name in RELATIVE_ORDER], axis=1
    )
    constant = np.zeros(weight.shape[1])
    constant[list(PAIR_CONSTANT_CLASSES)] = 1.0
    stored = lambda x: np.ascontiguousarray(x, dtype=np.float32)
    return {
        f"{EVOFORMER}/bond_embedding": {"weights": stored((pair_proj @ bond[:c_z]).T)},
        f"{EVOFORMER}/chai1_structure_pair": {
            "weights": stored(columns.T),
            "bias": stored(structure_bias + structure @ constant),
        },
        f"{EVOFORMER}/chai1_structure_bond": {"weights": stored(bond[c_z:].T)},
    }


def _flat(records: Mapping[str, Mapping[str, Any]]) -> Params:
    """``{scope: {name: array}}`` -> ``{"scope/name": array}``."""
    return {
        f"{scope}/{name}": value
        for scope, fields in records.items()
        for name, value in fields.items()
    }


def atom_conditioning(
    fe: State, encoder_state: State, encoder: str, label: str, half: str
) -> Params:
    """Map chai's atom feature projection, composed with the encoder's ``to_atom_cond``.

    Both are linear over the concatenated reference features, so their product
    splits into FoldJet's five per-feature embeddings: positions rescaled from
    chai's nm/10 convention, the extra name / element classes dropped, the
    projection bias folded into ``embed_ref_mask`` (1 for every real atom).
    ``half`` picks the trunk or the structure half of the 2x-wide projections.
    The atom-pair feature maps straight across; chai's pair MLP has two layers.
    """
    to_cond = get(encoder_state, f"{encoder}.to_atom_cond.weight")
    p = get(fe, "input_projs.ATOM.0.weight")  # [2 c, 395]
    c = p.shape[0] // 2
    rows = slice(0, c) if half == "trunk" else slice(c, 2 * c)
    w = to_cond @ p[rows]
    bias = to_cond @ get(fe, "input_projs.ATOM.0.bias")[rows]
    column = lambda name: w[:, slice(*ATOM_COLUMNS[name])]
    name = np.concatenate(
        [
            column("AtomNameOneHot")[
                :, i * CHAI_NAME_CLASSES : i * CHAI_NAME_CLASSES + NAME_CLASSES
            ]
            for i in range(ATOM_NAME_CHARS)
        ],
        axis=1,
    )
    pair = get(fe, "input_projs.ATOM_PAIR.0.weight")
    pair_bias = get(fe, "input_projs.ATOM_PAIR.0.bias")
    c_pair = pair.shape[0] // 2
    pair_rows = slice(0, c_pair) if half == "trunk" else slice(c_pair, 2 * c_pair)
    update = f"{encoder}.pair_update_block.atom_pair_mlp"
    return {
        f"{label}embed_ref_pos/weights": linear(column("AtomRefPos") / REF_POS_SCALE),
        f"{label}embed_ref_element/weights": linear(
            column("AtomRefElement")[:, :ELEMENTS]
        ),
        f"{label}embed_ref_charge/weights": linear(column("AtomRefCharge")),
        f"{label}embed_ref_atom_name/weights": linear(name),
        f"{label}embed_ref_mask/weights": linear(column("AtomRefMask") + bias[:, None]),
        f"{label}embed_atom_pair_feat/weights": linear(pair[pair_rows]),
        f"{label}embed_atom_pair_feat/bias": pair_bias[pair_rows],
        **b.dense(encoder_state, f"{update}.0", f"{label}pair_mlp_1"),
        **b.dense(encoder_state, f"{update}.2", f"{label}pair_mlp_2"),
    }


# --- diffusion -------------------------------------------------------------


def _adaptive_transition(state: State, prefix: str, label: str) -> Params:
    """Map a conditioned SwiGLU transition (adaLN, a/b, gated output) to ``ffw_*``."""
    scale, shift = _adaptive_pair(get(state, f"{prefix}.ada_ln.lin_s_merged.weight"))
    return {
        f"{label}ffw_single_cond_scale/weights": scale,
        f"{label}ffw_single_cond_bias/weights": shift,
        **b.dense(state, f"{prefix}.linear_a_nobias_double", f"{label}ffw_transition1"),
        **b.dense(state, f"{prefix}.linear_b_nobias", f"{label}ffw_transition2"),
        **b.dense_bias(
            state, f"{prefix}.linear_s_biasinit_m2", f"{label}ffw_adaptive_zero_cond"
        ),
    }


def atom_block(state: State, prefix: str, label: str, i: int) -> Params:
    """One block of a chai local atom transformer.

    ``to_qkv`` is ``[3, heads, dim, in]`` (role first). chai adaLNs the single
    representation once for queries and keys, so both FoldJet sides share it.
    """
    attention = f"{prefix}.local_attentions.{i}"
    qkv = get(state, f"{attention}.to_qkv.weight")
    out: Params = {
        f"{label}{role}_projection/weights": np.transpose(qkv[j], (2, 0, 1))
        for j, role in enumerate("qkv")
    }
    out[f"{label}q_projection/bias"] = get(state, f"{attention}.q_bias")
    scale, shift = _adaptive_pair(
        get(state, f"{attention}.single_layer_norm.lin_s_merged.weight")
    )
    for side in "qk":
        out[f"{label}{side}single_cond_scale/weights"] = scale
        out[f"{label}{side}single_cond_bias/weights"] = shift
    out.update(
        b.dense_bias(state, f"{attention}.out_proj", f"{label}adaptive_zero_cond")
    )
    out.update(_adaptive_transition(state, f"{prefix}.transitions.{i}", label))
    return out


def atom_transformer(state: State, encoder: str, scope: str) -> Params:
    """Map a chai atom transformer to one FoldJet cross-attention transformer scope.

    The pair-bias LayerNorm is shared by the stack (affine); its projection is
    ``[blocks, heads, c_pair]`` -> FoldJet's ``[c_pair, blocks, heads]``.
    """
    prefix = f"{encoder}.atom_transformer.local_diffn_transformer"
    label = scope.rsplit("/", 1)[1]
    count = count_blocks(state, f"{prefix}.local_attentions")
    bias = f"{prefix}.blocked_pairs2blocked_bias"
    return {
        **under(
            f"{scope}/__layer_stack_with_per_layer",
            stack(atom_block(state, prefix, label, i) for i in range(count)),
        ),
        **b.layer_norm(state, f"{bias}.0", f"{scope}/pair_input_layer_norm"),
        f"{scope}/pair_logits_projection/weights": np.transpose(
            get(state, f"{bias}.1.weight"), (2, 0, 1)
        ),
    }


def _fused_qkv(weight: np.ndarray, heads: int) -> list[np.ndarray]:
    """Split ``[heads * 3 dim, in]`` (q|k|v within each head) into three."""
    per_head = weight.shape[0] // heads
    dim = per_head // 3
    grouped = weight.reshape(heads, per_head, weight.shape[1])
    return [
        np.transpose(grouped[:, i * dim : (i + 1) * dim], (2, 0, 1)) for i in range(3)
    ]


def token_block(state: State, prefix: str) -> Params:
    """One block of the diffusion token transformer (per-block affine pair norm)."""
    label = "transformer"
    heads = int(get(state, f"{prefix}.pair_linear.weight").shape[0])
    q, k, v = _fused_qkv(get(state, f"{prefix}.to_qkv.weight"), heads)
    scale, shift = _adaptive_pair(get(state, f"{prefix}.norm_in.lin_s_merged.weight"))
    return {
        f"{label}q_projection/weights": q,
        f"{label}k_projection/weights": k,
        f"{label}v_projection/weights": v,
        f"{label}q_projection/bias": get(state, f"{prefix}.q_bias"),
        f"{label}single_cond_scale/weights": scale,
        f"{label}single_cond_bias/weights": shift,
        **b.dense(state, f"{prefix}.to_out", f"{label}transition2"),
        **b.dense_bias(state, f"{prefix}.gate_proj.0", f"{label}adaptive_zero_cond"),
        **_adaptive_transition(state, f"{prefix}.transition", label),
        **b.layer_norm(state, f"{prefix}.pair_layer_norm", "pair_input_layer_norm"),
        **b.dense(state, f"{prefix}.pair_linear", "pair_logits_projection"),
    }


def _swap_halves(value: np.ndarray, axis: int) -> np.ndarray:
    """Swap the two halves of ``axis`` (chai's ``[s_init, s_trunk]`` -> FoldJet's)."""
    h = value.shape[axis] // 2
    first, second = np.split(value, [h], axis=axis)
    return np.concatenate([second, first], axis=axis)


def _diffusion(dm: State) -> Params:
    """Diffusion conditioning, Fourier embedding, atom stacks and token transformer.

    The single conditioning concatenates ``[s_init, s_trunk]`` where FoldJet
    puts the trunk first, so its norm and projection inputs are swapped; the
    pair conditioning is trunk-first in both. chai's Fourier embedding is
    trained on the unscaled noise level; FoldJet feeds ``sigma / sigma_data``,
    so ``0.25 log(sigma_data) * weight`` moves into the bias.
    """
    h, dc = DIFFUSION, "diffusion_conditioning"
    enc, dec = "atom_attention_encoder", "atom_attention_decoder"
    out: Params = {}
    for i, which in enumerate("12"):
        for kind in ("pair", "single"):
            source = f"{dc}.{kind}_trans{which}"
            label = f"{h}/{kind}_transition_{i}ffw_"
            out.update(b.layer_norm(dm, f"{source}.layer_norm", f"{label}layer_norm"))
            out.update(
                b.dense(dm, f"{source}.linear_no_bias_ab", f"{label}transition1")
            )
            out.update(b.dense(dm, f"{source}.linear_out", f"{label}transition2"))
    single_w = get(dm, f"{dc}.token_in_proj.1.weight")
    out[f"{h}/single_cond_initial_norm/scale"] = _swap_halves(
        get(dm, f"{dc}.token_in_proj.0.weight"), 0
    )
    out[f"{h}/single_cond_initial_norm/offset"] = _swap_halves(
        get(dm, f"{dc}.token_in_proj.0.bias"), 0
    )
    out[f"{h}/single_cond_initial_projection/weights"] = linear(
        _swap_halves(single_w, 1)
    )
    out.update(
        b.layer_norm(dm, f"{dc}.token_pair_proj.0", f"{h}/pair_cond_initial_norm")
    )
    out.update(
        b.dense(dm, f"{dc}.token_pair_proj.1", f"{h}/pair_cond_initial_projection")
    )
    weight = get(dm, f"{dc}.fourier_embedding.weights")
    out[f"{h}/fourier_embedding_weight"] = weight
    out[f"{h}/fourier_embedding_bias"] = get(
        dm, f"{dc}.fourier_embedding.bias"
    ) + weight * 0.25 * np.log(SIGMA_DATA)
    norms = {
        "single_cond_final_norm": f"{dc}.single_ln",
        "pair_cond_final_norm": f"{dc}.pair_ln",
        "noise_embedding_initial_norm": f"{dc}.fourier_proj.0",
        "output_norm": "post_attn_layernorm",
        "diffusion_atom_features_layer_norm": f"{dec}.to_pos_updates.0",
        "diffusion_post_atom_cond_layer_norm": "post_atom_cond_layernorm",
        "diffusion_lnorm_trunk_single_cond": f"{enc}.token_to_atom_single.0",
        "diffusion_lnorm_trunk_pair_cond": f"{enc}.token_pair_to_atom_pair.0",
    }
    for scope, prefix in norms.items():
        out.update(b.layer_norm(dm, prefix, f"{h}/{scope}"))
    projections = {
        "noise_embedding_initial_projection": f"{dc}.fourier_proj.1",
        "diffusion_atom_positions_to_features": f"{enc}.prev_pos_embed",
        "diffusion_project_atom_features_for_aggr": f"{enc}.to_token_single.0",
        "diffusion_project_token_features_for_broadcast": f"{dec}.token_to_atom",
        "diffusion_atom_features_to_position_update": f"{dec}.to_pos_updates.1",
        "single_cond_embedding_projection": "structure_cond_to_token_structure_proj",
        "diffusion_embed_trunk_single_cond": f"{enc}.token_to_atom_single.1",
        "diffusion_embed_trunk_pair_cond": f"{enc}.token_pair_to_atom_pair.1",
    }
    for scope, prefix in projections.items():
        out.update(b.dense(dm, prefix, f"{h}/{scope}"))
    out.update(_single_to_pair_cond(dm, f"{enc}.pair_update_block", f"{h}/diffusion_"))
    for side, encoder in (("encoder", enc), ("decoder", dec)):
        out.update(
            atom_transformer(dm, encoder, f"{h}/diffusion_atom_transformer_{side}")
        )
    count = count_blocks(dm, "diffusion_transformer.blocks")
    blocks = [
        token_block(dm, f"diffusion_transformer.blocks.{i}") for i in range(count)
    ]
    out.update(
        under(
            f"{h}/transformer/__layer_stack_no_per_layer/__layer_stack_no_per_layer",
            stack_grouped(blocks, count // TRANSFORMER_GROUP),
        )
    )
    return out


# --- heads -----------------------------------------------------------------


def _confidence(state: State) -> Params:
    """Map chai's confidence head: four pairformer blocks, pair init, three logit heads.

    The head's LayerNorms are affine-free (identity records). The pair init
    adds ``s_inputs`` row and column terms and a reference distogram term; the
    pLDDT projection covers all 37 ATOM37 slots.
    """
    count = count_blocks(state, "blocks")
    s2p = get(state, "single_to_pair_proj.weight")  # [2 c_z, c_s]
    half = s2p.shape[0] // 2
    pae = get(state, "pae_projection.weight")
    plddt = get(state, "plddt_projection.weight")  # [slots * bins, c_s]
    c_z, c_s = pae.shape[1], plddt.shape[1]
    embed = f"{CONFIDENCE}/~_embed_features"
    return {
        **under(
            f"{CONFIDENCE}/__layer_stack_no_per_layer/confidence_pairformer",
            stacked_blocks(
                "blocks", count, lambda p: pairformer_block(state, p, attention="joint")
            ),
        ),
        f"{embed}/left_target_feat_project/weights": s2p[:half].T,
        f"{embed}/right_target_feat_project/weights": s2p[half:].T,
        **b.dense(
            state, "atom_distance_bins_projection", f"{embed}/distogram_feat_project"
        ),
        f"{CONFIDENCE}/pae_logits/weights": pae.T,
        **_identity_norm(f"{CONFIDENCE}/pae_logits_ln", c_z),
        **b.dense(state, "pde_projection", f"{CONFIDENCE}/left_half_distance_logits"),
        **_identity_norm(f"{CONFIDENCE}/logits_ln", c_z),
        f"{CONFIDENCE}/plddt_logits/weights": plddt.T.reshape(
            c_s, PLDDT_SLOTS, plddt.shape[0] // PLDDT_SLOTS
        ),
        **_identity_norm(f"{CONFIDENCE}/plddt_logits_ln", c_s),
    }


def _distogram(state: State) -> Params:
    """Map the optional post-hoc distogram head (``LN, Linear, GELU, Linear``)."""
    scope = "diffuser/distogram_head"
    return {
        **b.layer_norm(state, "m.0", f"{scope}/input_layer_norm"),
        **b.dense_bias(state, "m.1", f"{scope}/hidden"),
        **b.dense_bias(state, "m.3", f"{scope}/half_logits"),
    }
