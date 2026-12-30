# A released tower loads the vendored ESM-C (foldjet.models.modules.esmc); import it only
# where one is actually asked for.
"""Protein language models: their alphabets, their towers, and what reads them.

Three predictors here read one. Two take residue embeddings as part of their
token stream; the third conditions on a PAIR built from every hidden layer, and
the shim that builds it is at the bottom of this file.

The two
alphabets are the same thirty-three tokens in the same order and differ in
exactly one slot -- index 31 is ESM2's ``<null_1>`` and ESM-C's chain separator
-- so they are written out separately rather than shared. Neither token appears
in a single-chain input, and a silent one-token drift is precisely the failure
that would survive every shape check.

The models themselves are not reimplemented. Anything that maps a token tensor
to per-token hidden states will do; :func:`load_traced` wraps a released
TorchScript trace.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import numpy as np
import torch
import torch.nn.functional as F
from foldjet_engine.modules import LayerNorm
from jaxtyping import Bool, Float, Int
from torch import nn

from foldjet.data.constants import residue_names
from foldjet.models.diffusion._typecheck import typecheck

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

_COMMON = (
    "<cls> <pad> <eos> <unk> L A G V S E R T I D P K Q N F Y M H W C X B U Z O . -"
)
#: ESM2's alphabet.
ESM2_VOCAB: tuple[str, ...] = tuple((_COMMON + " <null_1> <mask>").split())
#: ESM-C's alphabet; slot 31 is a chain separator where ESM2 has a spare.
ESMC_VOCAB: tuple[str, ...] = tuple((_COMMON + " | <mask>").split())

BOS, PAD, EOS, MASK = 0, 1, 2, 32

#: One-letter code of each protein residue type, indexed as the structure side
#: numbers them; everything past the protein types has no residue letter.
_ONE_LETTER = residue_names.PROTEIN_TYPES_ONE_LETTER_WITH_UNKNOWN_AND_GAP


class TokenEmbedder(Protocol):
    """A model mapping a token tensor to per-token hidden states."""

    def __call__(self, tokens: torch.Tensor) -> torch.Tensor:
        """Return ``[batch, length, channels]`` for ``[batch, length]`` tokens."""
        ...


def residue_tokens(
    aatype: torch.Tensor, vocab: tuple[str, ...] = ESM2_VOCAB
) -> torch.Tensor:
    """Map structure-side residue types onto ``vocab``'s ids.

    A token with no residue letter -- a nucleotide or a ligand -- takes the
    unknown-residue id, which is what the alphabet has for "not one of these".
    """
    lookup = torch.full((len(residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP),), 3)
    for index, letter in enumerate(_ONE_LETTER):
        if letter in vocab:
            lookup[index] = vocab.index(letter)
    return lookup.to(aatype.device)[aatype.to(torch.int64).clamp(0, len(lookup) - 1)]


def embed_chains(
    model: TokenEmbedder,
    aatype: torch.Tensor,
    asym_id: torch.Tensor,
    mask: torch.Tensor,
    is_protein: torch.Tensor,
    vocab: tuple[str, ...] = ESM2_VOCAB,
) -> torch.Tensor:
    """Return one embedding per token, each protein chain wrapped and run on its own.

    Every tower wraps a chain as ``[BOS, ids..., EOS]``. Running the chains
    separately rather than packed keeps attention inside a chain without needing
    the tower to honour a sequence id, and the rows come back in token order.

    Only protein chains are embedded; every other token keeps a zero row, as the
    release gives it. Run on everything, a ligand's atoms went in as a string of
    unknown residues and came back as a protein's embedding.
    """
    tokens = residue_tokens(aatype, vocab)
    real = mask.to(torch.bool)
    protein = is_protein.to(torch.bool)
    out: torch.Tensor | None = None
    for chain in torch.unique(asym_id[real]):
        where = real & (asym_id == chain)
        if not protein[where].any():
            continue
        ids = tokens[where]
        wrapped = torch.cat(
            [
                ids.new_full((1,), BOS),
                ids,
                ids.new_full((1,), EOS),
            ]
        )[None]
        # Drop the wrapper rows: they are the tower's, not the structure's.
        hidden = model(wrapped)[0, 1:-1]
        if out is None:
            out = hidden.new_zeros((aatype.shape[0], hidden.shape[-1]))
        out[where] = hidden.to(out.dtype)
    if out is None:
        if not real.any():
            message = "No real token to embed; the mask is empty"
            raise ValueError(message)
        # No protein chain at all: nothing for the tower to read, and only
        # its width to learn, from an empty wrapped sequence.
        width = model(tokens.new_tensor([[BOS, EOS]])).shape[-1]
        out = torch.zeros((aatype.shape[0], width), device=aatype.device)
    return out


class _UnfusedTower(nn.Module):
    """Run a TorchScript tower with the JIT fusers off, so every call is its first.

    The profiling executor runs a traced graph as written on its first call per
    shape, then swaps in a fused graph whose fp16 elementwise kernels round
    differently (up to 0.023 on the ESM2 3B tower's hidden states). A tower kept
    across folds would then give a later fold other embeddings than the same fold
    alone, and the diffusion turns that into different structures. With fusion off
    every call reproduces the first-call numbers.
    """

    def __init__(self, tower: torch.jit.ScriptModule) -> None:
        super().__init__()
        self.tower = tower

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        with torch.jit.fuser("none"):
            return self.tower(tokens)


def load_traced(path: str | Path, device: torch.device | None = None) -> TokenEmbedder:
    """Load a released TorchScript tower, frozen, in eval mode and unfused."""
    model = torch.jit.load(str(path), map_location=device or "cpu")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(requires_grad=False)
    return _UnfusedTower(model).eval()


class PairShim(torch.nn.Module):
    """Turn a protein language model's hidden states into a pair representation.

    A SEPARATE graph from the folding trunk: the last few layers of a tower, not
    part of AF3's. Its weights ride beside the blob rather than inside it -- 40
    MB against 800 -- and a fold that skips the tower never loads them. What the
    trunk then does with the result, the per-pass dropout and the encoder
    blocks, is ordinary pair work and stays there.

    The layer mix arrives already softmaxed: it is a constant, so it folds to a
    plain (num_layers,) array. It peaks on the LAST layers -- for ESM-C, 79, 80
    and 78 hold 58% of the mass -- so the tower cannot be truncated from the
    top.
    """

    # Declared so the type checker can see what `register_buffer` installs.
    combine: torch.Tensor
    lm_norm_scale: torch.Tensor
    lm_norm_offset: torch.Tensor
    lm_projection_weights: torch.Tensor
    downproject_weights: torch.Tensor
    downproject_bias: torch.Tensor
    pair_mlp_1_weights: torch.Tensor
    pair_mlp_1_bias: torch.Tensor
    pair_mlp_2_weights: torch.Tensor
    pair_mlp_2_bias: torch.Tensor
    pair_norm_scale: torch.Tensor
    pair_norm_offset: torch.Tensor

    #: Every weight the shim needs, by the name the converter writes.
    RECORDS = (
        "combine",
        "lm_norm.scale",
        "lm_norm.offset",
        "lm_projection.weights",
        "downproject.weights",
        "downproject.bias",
        "pair_mlp_1.weights",
        "pair_mlp_1.bias",
        "pair_mlp_2.weights",
        "pair_mlp_2.bias",
        "pair_norm.scale",
        "pair_norm.offset",
    )

    def __init__(self, weights: dict[str, torch.Tensor]) -> None:
        super().__init__()
        missing = [name for name in self.RECORDS if name not in weights]
        if missing:
            message = f"Language-model shim is missing {', '.join(missing)}"
            raise ValueError(message)
        for name in self.RECORDS:
            self.register_buffer(name.replace(".", "_"), weights[name])

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Map (num_tokens, num_layers, width) to (num_tokens, num_tokens, c_pair).

        In float32 throughout: the trunk amplifies an injection error by around
        fifty, so TF32 matmuls here land at the same magnitude as a featurisation
        bug. The precision costs nothing measurable at this size.
        """
        return self.pair(self.tokens(hidden))

    def tokens(self, hidden: torch.Tensor) -> torch.Tensor:
        """Map (num_tokens, num_layers, width) to the per-token features (num_tokens, c): a function of each token's own rows, so a caller that holds some
        tokens' hidden states fixed can run this on the others only."""
        x = F.layer_norm(
            hidden.float(), hidden.shape[-1:], self.lm_norm_scale, self.lm_norm_offset
        )
        # The mix is applied BEFORE the projection: the projection is linear and
        # shared across layers, so the two orders agree exactly, and this does
        # one matmul where the other does one per layer.
        x = torch.einsum("k,lkc->lc", self.combine, x) @ self.lm_projection_weights
        x = x @ self.downproject_weights + self.downproject_bias
        return x

    def pair(self, x: torch.Tensor) -> torch.Tensor:
        """Map the per-token features (num_tokens, c) of :meth:`tokens` to the pair representation (num_tokens, num_tokens, c_pair)."""
        # The outer product carries BOTH a product and a difference, so the pair
        # sees magnitude and direction rather than only agreement.
        z = torch.concatenate(
            [x[:, None] * x[None, :], x[:, None] - x[None, :]], dim=-1
        )
        z = z @ self.pair_mlp_1_weights + self.pair_mlp_1_bias
        z = F.gelu(z, approximate="none") @ self.pair_mlp_2_weights
        z = z + self.pair_mlp_2_bias
        return F.layer_norm(
            z, z.shape[-1:], self.pair_norm_scale, self.pair_norm_offset
        )


def load_pair_shim(path: Path) -> PairShim:
    """Build the shim from the `.lm.npz` the converter writes beside the blob.

    The variants of a family share the TOWER; they do not share this. Each
    trains its own, and feeding one variant another's reads correlation 0.03
    against native -- which is exactly the mistake one shared filename invites,
    so the file is named per MODEL.
    """
    with np.load(path) as blob:
        return PairShim({name: torch.from_numpy(blob[name]) for name in blob})


class LanguageModelOutput(Protocol):
    """Hidden representations returned when the language model exposes its layers."""

    @property
    def hidden_states(self) -> Sequence[torch.Tensor] | None:
        """Return representations ordered from embedding to final layer."""
        ...


class NormLinearParameters(Protocol):
    """Parameter contract of the Biohub fused norm-linear module."""

    @property
    def d_in(self) -> int:
        """Return the original module d in."""
        ...

    @property
    def eps(self) -> float:
        """Return the original module eps."""
        ...

    @property
    def layer_norm_weight(self) -> torch.Tensor:
        """Return the original module layer norm weight."""
        ...

    @property
    def layer_norm_bias(self) -> torch.Tensor | None:
        """Return the original module layer norm bias."""
        ...

    @property
    def weight(self) -> torch.Tensor:
        """Return the original module weight."""
        ...


class NormMLPParameters(Protocol):
    """Parameter contract of the Biohub fused norm-SwiGLU module."""

    @property
    def hidden_size(self) -> int:
        """Return the original module hidden size."""
        ...

    @property
    def eps(self) -> float:
        """Return the original module eps."""
        ...

    @property
    def layer_norm_weight(self) -> torch.Tensor:
        """Return the original module layer norm weight."""
        ...

    @property
    def layer_norm_bias(self) -> torch.Tensor | None:
        """Return the original module layer norm bias."""
        ...

    @property
    def fc1_weight(self) -> torch.Tensor:
        """Return the original module fc1 weight."""
        ...

    @property
    def fc2_weight(self) -> torch.Tensor:
        """Return the original module fc2 weight."""
        ...


class LanguageModel(Protocol):
    """Minimal interface ESMFold2 needs from a protein language model."""

    def __call__(
        self,
        input_ids: torch.Tensor,
        sequence_id: torch.Tensor,
        *,
        output_hidden_states: bool = True,
    ) -> LanguageModelOutput:
        """Return an object exposing ``hidden_states`` as ``[layers, B, L, D]``."""
        ...


@typecheck
def build_lm_inputs(
    input_ids: Int[torch.Tensor, "B L"],
    asym_id: Int[torch.Tensor, "B L"],
    residue_index: Int[torch.Tensor, "B L"],
    is_protein: Bool[torch.Tensor, "B L"],
    mask: Bool[torch.Tensor, "B L"],
    pad_to_multiple: int | None = None,
) -> tuple[
    Int[torch.Tensor, "B M"], Int[torch.Tensor, "B M"], Int[torch.Tensor, "B L"]
]:
    """Collapse structure tokens to residues and pack chains for the LM.

    Parameters
    ----------
    input_ids : Tensor
        Per-token residue ids.
    asym_id, residue_index : Tensor
        Chain id and residue number; together they identify a residue.
    is_protein : Tensor
        True on the protein tokens; only those reach a tower.

        A BOOLEAN, not a molecule-type class. It was a class, compared
        against ``PROTEIN_MOL_TYPE == 0``, and every caller had the boolean --
        so ``mol_type == 0`` selected exactly the tokens it meant to drop. On
        an all-protein input that left nothing to pack, and the tower returned
        zeros that the shim turned into one constant vector repeated at every
        pair position. The fold still ran, and looked like a fold.
    mask : Tensor
        Token validity.
    pad_to_multiple : int or None
        Round the packed length up to this multiple. fp8 attention kernels
        require the flattened token count to be divisible by 8.

    Returns
    -------
    tuple[Tensor, Tensor, Tensor]
        Packed ``input_ids``, the matching ``sequence_id`` (``-1`` on padding),
        and a ``[B, L]`` map from structure token to packed position, ``-1``
        where a token has no LM counterpart.
    """
    batch, length = input_ids.shape
    device = input_ids.device
    protein = is_protein.bool() & mask
    if not bool(protein.any()):
        # Silence here is what hid the class-versus-flag mix-up above: an empty
        # pack gives zero hidden states, a constant pair, and a fold.
        message = "No protein token reached the language model"
        raise ValueError(message)

    packed: list[torch.Tensor] = []
    position_maps: list[torch.Tensor] = []
    for index in range(batch):
        keep = protein[index]
        ids = input_ids[index][keep]
        chains = asym_id[index][keep]
        residues = residue_index[index][keep]

        residue_of_token, first_token = _collapse_to_residues(chains, residues)
        residue_ids = ids[first_token]
        residue_chains = chains[first_token]

        sequence, residue_positions = _pack_chains(residue_ids, residue_chains, device)
        packed.append(sequence)

        position_map = torch.full((length,), -1, device=device, dtype=torch.long)
        position_map[keep.nonzero(as_tuple=True)[0]] = residue_positions[
            residue_of_token
        ]
        position_maps.append(position_map)

    width = max(int(sequence.numel()) for sequence in packed)
    if pad_to_multiple:
        width = -(-width // pad_to_multiple) * pad_to_multiple
    lm_input_ids = torch.full((batch, width), PAD, device=device, dtype=input_ids.dtype)
    for index, sequence in enumerate(packed):
        lm_input_ids[index, : sequence.numel()] = sequence

    # One id per chain, so attention stays inside a chain. Padding gets -1.
    sequence_id = (lm_input_ids == BOS).cumsum(dim=1) - 1
    sequence_id = sequence_id.masked_fill(lm_input_ids == PAD, -1)
    return lm_input_ids, sequence_id, torch.stack(position_maps)


def _collapse_to_residues(
    chains: torch.Tensor, residues: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map each token to a residue index, keeping first-appearance order."""
    device = chains.device
    keys = torch.stack((chains, residues), dim=1)
    unique, inverse = torch.unique(keys, dim=0, return_inverse=True)
    positions = torch.arange(keys.shape[0], device=device, dtype=torch.long)
    first = torch.full(
        (unique.shape[0],), keys.shape[0], device=device, dtype=torch.long
    )
    first.scatter_reduce_(0, inverse, positions, reduce="amin", include_self=True)
    # torch.unique sorts by key; re-order so residues follow the input order.
    order = torch.argsort(first)
    relabel = torch.empty_like(order)
    relabel[order] = torch.arange(unique.shape[0], device=device, dtype=torch.long)
    return relabel[inverse], first[order]


def _pack_chains(
    residue_ids: torch.Tensor, residue_chains: torch.Tensor, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Join chains as ``[BOS] c1 [EOS] [BOS] c2 ... [EOS]``."""
    parts = [torch.tensor([BOS], device=device, dtype=residue_ids.dtype)]
    positions = torch.empty(residue_ids.shape[0], device=device, dtype=torch.long)
    cursor = 1  # position 0 is the leading BOS
    chain_ids = residue_chains.unique(sorted=True)
    for order, chain in enumerate(chain_ids):
        members = (residue_chains == chain).nonzero(as_tuple=True)[0]
        parts.append(residue_ids[members])
        positions[members] = torch.arange(
            cursor, cursor + members.shape[0], device=device, dtype=torch.long
        )
        cursor += members.shape[0]
        if order < len(chain_ids) - 1:
            parts.append(
                torch.tensor([EOS, BOS], device=device, dtype=residue_ids.dtype)
            )
            cursor += 2
    parts.append(torch.tensor([EOS], device=device, dtype=residue_ids.dtype))
    return torch.cat(parts), positions


@typecheck
def scatter_lm_hidden_states(
    hidden_states: Float[torch.Tensor, "n_lm B M D"],
    position_map: Int[torch.Tensor, "B L"],
) -> Float[torch.Tensor, "B L n_lm D"]:
    """Spread packed LM hidden states back onto the structure tokens.

    Parameters
    ----------
    hidden_states : Tensor
        Per-layer LM outputs over the packed sequence.
    position_map : Tensor
        Structure token to packed position, ``-1`` where there is none.

    Returns
    -------
    Tensor
        Per-token, per-layer hidden states; zero for tokens the LM never saw.
    """
    n_layers, batch, _, width = hidden_states.shape
    length = position_map.shape[1]
    out = hidden_states.new_zeros(batch, length, n_layers, width)
    for index in range(batch):
        present = position_map[index] >= 0
        if not bool(present.any()):
            continue
        taken = hidden_states[:, index, position_map[index][present], :]
        out[index, present.nonzero(as_tuple=True)[0]] = taken.permute(1, 0, 2)
    return out


def mask_lm_inputs(
    input_ids: torch.Tensor,
    fraction: float,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Randomly replace residues with the mask token, as at training time.

    BOS/EOS/PAD are never masked, so the chain structure survives.

    Parameters
    ----------
    input_ids : Tensor
        Packed LM input ids.
    fraction : float
        Probability of masking each residue.
    generator : torch.Generator or None
        Source of randomness.

    Returns
    -------
    Tensor
        Input ids with some residues replaced.
    """
    if fraction <= 0.0:
        return input_ids
    special = (input_ids == BOS) | (input_ids == PAD) | (input_ids == EOS)
    draw = torch.rand(input_ids.shape, device=input_ids.device, generator=generator)
    return input_ids.masked_fill((draw < fraction) & ~special, MASK)


@torch.no_grad()
def compute_lm_hidden_states(
    language_model: LanguageModel,
    input_ids: torch.Tensor,
    asym_id: torch.Tensor,
    residue_index: torch.Tensor,
    is_protein: torch.Tensor,
    mask: torch.Tensor,
    *,
    mask_fraction: float = 0.0,
    pad_to_multiple: int | None = None,
    generator: torch.Generator | None = None,
    allow_no_protein: bool = False,
) -> torch.Tensor:
    """Run the language model and return per-structure-token hidden states.

    With ``allow_no_protein`` an input without any protein token (RNA, DNA or ligand only) is served instead of refused: no protein
    residue exists for a protein language model to read, so every token gets what a non-protein token of a mixed input gets, zero
    hidden states (:func:`scatter_lm_hidden_states`); a minimal BOS/EOS sequence supplies the layer count and width. It is off by
    default because the refusal below caught a real defect (a class passed where the boolean ``is_protein`` was meant), and it
    warns when taken. Only a caller that derives ``is_protein`` from the input's molecule types should turn it on.

    Parameters
    ----------
    language_model : LanguageModel
        Anything matching the :class:`LanguageModel` protocol.
    input_ids, asym_id, residue_index, is_protein, mask : Tensor
        Structure-token features; see :func:`build_lm_inputs`.
    mask_fraction : float
        Residue masking probability applied before the LM runs.
    pad_to_multiple : int or None
        Pad the packed length to this multiple.
    generator : torch.Generator or None
        Source of randomness for masking.

    Returns
    -------
    Tensor
        ``[B, L, n_layers + 1, d_model]`` hidden states, detached.
    """
    if allow_no_protein and not bool((is_protein.bool() & mask).any()):
        import logging

        logging.getLogger(__name__).warning(
            "No protein token in the input: the language model sees nothing; every token gets zero hidden states"
        )
        batch = input_ids.shape[0]
        width = -(-2 // pad_to_multiple) * pad_to_multiple if pad_to_multiple else 2
        minimal = torch.full(
            (batch, width), PAD, device=input_ids.device, dtype=input_ids.dtype
        )
        minimal[:, 0], minimal[:, 1] = BOS, EOS
        minimal_sequence_id = ((minimal == BOS).cumsum(dim=1) - 1).masked_fill(
            minimal == PAD, -1
        )
        output = language_model(
            minimal, sequence_id=minimal_sequence_id, output_hidden_states=True
        )
        if output.hidden_states is None:
            message = "Language model did not return requested hidden states"
            raise ValueError(message)
        hidden = torch.stack(list(output.hidden_states))
        return scatter_lm_hidden_states(
            hidden,
            torch.full(input_ids.shape, -1, device=input_ids.device, dtype=torch.long),
        ).detach()
    lm_input_ids, sequence_id, position_map = build_lm_inputs(
        input_ids, asym_id, residue_index, is_protein, mask, pad_to_multiple
    )
    lm_input_ids = mask_lm_inputs(lm_input_ids, mask_fraction, generator=generator)
    output = language_model(
        lm_input_ids, sequence_id=sequence_id, output_hidden_states=True
    )
    if output.hidden_states is None:
        message = "Language model did not return requested hidden states"
        raise ValueError(message)
    hidden = torch.stack(list(output.hidden_states))
    return scatter_lm_hidden_states(hidden, position_map).detach()


class _FP32NormLinear(torch.nn.Module):
    """ESMC's PyTorch fallback with explicit FP32 norm and native-dtype GEMM."""

    def __init__(self, original: NormLinearParameters) -> None:
        super().__init__()
        self.d_in, self.eps = original.d_in, original.eps
        self.layer_norm_weight = original.layer_norm_weight
        self.layer_norm_bias = original.layer_norm_bias
        self.weight = original.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the module output."""
        normalized = torch.nn.functional.layer_norm(
            x.float(),
            (self.d_in,),
            self.layer_norm_weight,
            self.layer_norm_bias,
            self.eps,
        ).to(x.dtype)
        return torch.nn.functional.linear(normalized, self.weight)


class _FP32NormMLP(torch.nn.Module):
    """ESMC's SwiGLU fallback with explicit FP32 normalization."""

    def __init__(self, original: NormMLPParameters) -> None:
        super().__init__()
        self.hidden_size, self.eps = original.hidden_size, original.eps
        self.layer_norm_weight = original.layer_norm_weight
        self.layer_norm_bias = original.layer_norm_bias
        self.fc1_weight, self.fc2_weight = original.fc1_weight, original.fc2_weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the module output."""
        normalized = torch.nn.functional.layer_norm(
            x.float(),
            (self.hidden_size,),
            self.layer_norm_weight,
            self.layer_norm_bias,
            self.eps,
        ).to(x.dtype)
        from foldjet.models.modules.esmc.modeling import swiglu_halves

        hidden = swiglu_halves(torch.nn.functional.linear(normalized, self.fc1_weight))
        return torch.nn.functional.linear(hidden, self.fc2_weight)


def _prepare_esmc_norms(model: torch.nn.Module) -> None:
    from foldjet.models.modules.esmc.modeling import (
        _PyTorchLayerNormLinear,
        _PyTorchLayerNormMLP,
    )

    for name, child in list(model.named_children()):
        if isinstance(child, _PyTorchLayerNormLinear):
            setattr(model, name, _FP32NormLinear(child))
        elif isinstance(child, _PyTorchLayerNormMLP):
            setattr(model, name, _FP32NormMLP(child))
        else:
            _prepare_esmc_norms(child)


def _esmc_from_port(
    state: dict[str, torch.Tensor], *, head: bool = False
) -> dict[str, torch.Tensor]:
    """The Transformers-port layout (``esmc.layers.{i}.self_attn.q_proj`` ...: the ``biohub/ESMC-*`` repos since transformers 5.x) in the
    vendored model's names (``transformer.blocks.{i}.attn.layernorm_qkv`` ...): q / k / v stack into the fused qkv projection and
    gate / up into ``fc1`` (the order the model's ``chunk`` reads them back). Other entries (the masked-LM head) are dropped."""
    out = {
        "embed.weight": state["esmc.embed_tokens.weight"],
        "transformer.norm.weight": state["esmc.norm.weight"],
    }
    i = 0
    while f"esmc.layers.{i}.self_attn.q_proj.weight" in state:
        src, dst = f"esmc.layers.{i}.", f"transformer.blocks.{i}."
        out[dst + "attn.layernorm_qkv.layer_norm_weight"] = state[
            src + "input_layernorm.weight"
        ]
        out[dst + "attn.layernorm_qkv.layer_norm_bias"] = state[
            src + "input_layernorm.bias"
        ]
        out[dst + "attn.layernorm_qkv.weight"] = torch.cat(
            [state[src + f"self_attn.{x}_proj.weight"] for x in "qkv"]
        )
        out[dst + "attn.out_proj.weight"] = state[src + "self_attn.o_proj.weight"]
        out[dst + "attn.q_ln.weight"] = state[src + "self_attn.q_norm.weight"]
        out[dst + "attn.k_ln.weight"] = state[src + "self_attn.k_norm.weight"]
        out[dst + "ffn.layer_norm_weight"] = state[
            src + "post_attention_layernorm.weight"
        ]
        out[dst + "ffn.layer_norm_bias"] = state[src + "post_attention_layernorm.bias"]
        out[dst + "ffn.fc1_weight"] = torch.cat(
            [state[src + "mlp.gate_proj.weight"], state[src + "mlp.up_proj.weight"]]
        )
        out[dst + "ffn.fc2_weight"] = state[src + "mlp.down_proj.weight"]
        i += 1
    if head:
        # the masked-LM head: dense / layer_norm / decoder are the Sequential's Linear, LayerNorm, Linear (indices 0, 2, 3)
        for port, ours in (("dense", "0"), ("layer_norm", "2"), ("decoder", "3")):
            for kind in ("weight", "bias"):
                out[f"lm_head.{ours}.{kind}"] = state[f"lm_head.{port}.{kind}"]
        out = {
            (k if k.startswith("lm_head.") else "esmc." + k): v for k, v in out.items()
        }
    return out


def _load_esmc_weights(
    model_class: type, path: str, *, head: bool = False
) -> nn.Module:
    """``model_class`` with the released weights of ``path`` (a local checkpoint directory), whichever layout its safetensors carry.

    Single-file and sharded safetensors, in the layout of the retired Biohub Transformers fork (the vendored model's names) or
    in that of the Transformers port the published repos carry now. Every parameter is accounted for (strict): one left at its
    initial value is a fold full of NaN. Parameters come back on the CPU in float32; :func:`inference_precision` casts them."""
    from pathlib import Path

    from safetensors.torch import load_file

    shards = sorted(Path(path).glob("*.safetensors"))
    if not shards:
        message = f"no ESM-C weights (*.safetensors) in {path}"
        raise FileNotFoundError(message)
    state: dict[str, torch.Tensor] = {}
    for shard in shards:
        state.update(load_file(str(shard)))
    if "esmc.embed_tokens.weight" in state:
        state = _esmc_from_port(state, head=head)
    elif not head:
        prefix = model_class.base_model_prefix + "."
        state = {
            k.removeprefix(prefix): v
            for k, v in state.items()
            if not k.startswith("lm_head.")
        }
    state = {k: v for k, v in state.items() if not k.endswith("._extra_state")}

    from contextlib import nullcontext

    from foldjet.models.modules.esmc.modeling import _te_available

    # Built on the meta device: the parameters below are the checkpoint's own, so
    # nothing is allocated or randomly initialised first (Transformer Engine's
    # modules, where installed, are built as usual).
    with nullcontext() if _te_available else torch.device("meta"):
        model = model_class(model_class.config_class.from_pretrained(path))
    expected = dict(model.named_parameters())
    missing = sorted(expected.keys() - state.keys())
    unexpected = sorted(state.keys() - expected.keys())
    mismatched = [
        (key, tuple(state[key].shape), tuple(value.shape))
        for key, value in expected.items()
        if key in state and state[key].shape != value.shape
    ]
    if missing or unexpected or mismatched:
        message = (
            f"ESM-C weights at {path} do not match the model: missing {missing[:5]}, unexpected {unexpected[:5]}, "
            f"mismatched {mismatched[:5]}"
        )
        raise ValueError(message)
    # One tensor at a time, each replacing its source, so the float32 copy and the
    # file's copy of the whole model never coexist.
    for key in expected:
        state[key] = state[key].to(dtype=torch.float32, copy=True)
    # strict=False: every parameter is checked above; TE adds `_extra_state` keys.
    model.load_state_dict(state, strict=False, assign=True)
    for module in model.modules():
        inv_freq = getattr(module, "inv_freq", None)
        if isinstance(inv_freq, torch.Tensor) and inv_freq.is_meta:
            module.reset_parameters(device="cpu")
    return model.eval()


def _load_esmc_weights_on(
    model_class: type,
    path: str,
    device: torch.device,
    dtype: torch.dtype,
    *,
    head: bool = False,
) -> nn.Module | None:
    """:func:`_load_esmc_weights` straight onto ``device`` in ``dtype``: the shards are read to the card, the fused projections are stacked there,
    and the model is built on the meta device with those tensors assigned (no random initialisation of 6 B parameters, no host copy).
    ``None`` when the checkpoint is not the Transformers-port layout (the caller takes the host path)."""
    from pathlib import Path

    from safetensors import safe_open

    shards = sorted(Path(path).glob("*.safetensors"))
    if not shards:
        return None

    class _Lazy:
        """The shards' tensors read to the card one by one when asked for (so the stacked projections never coexist with all their sources)."""

        def __init__(self) -> None:
            self.handles = [
                safe_open(str(s), framework="pt", device=str(device)) for s in shards
            ]
            self.where = {k: h for h in self.handles for k in h.keys()}  # noqa: SIM118

        def __contains__(self, key: str) -> bool:
            return key in self.where

        def __getitem__(self, key: str) -> torch.Tensor:
            value = self.where[key].get_tensor(key)
            return value.to(dtype) if value.is_floating_point() else value

    state = _Lazy()
    if "esmc.embed_tokens.weight" not in state:
        return None
    state = _esmc_from_port(state, head=head)
    config = model_class.config_class.from_pretrained(path)
    with torch.device("meta"):
        model = model_class(config)
    result = model.load_state_dict(state, strict=False, assign=True)
    missing = [k for k in result.missing_keys if not k.endswith("inv_freq")]
    if missing or result.unexpected_keys:
        message = f"ESM-C weights at {path} do not match the model: missing {missing[:5]}, unexpected {result.unexpected_keys[:5]}"
        raise ValueError(message)
    from foldjet.models.modules.esmc.modeling import RotaryEmbedding

    for module in model.modules():
        if isinstance(module, RotaryEmbedding):
            module.reset_parameters(device=device)
    return model.eval()


def load_esmc_masked_lm(
    path: str, device: torch.device | None = None, dtype: torch.dtype = torch.bfloat16
) -> nn.Module:
    """The vendored ``ESMCForMaskedLM`` with the released weights of ``path`` (tower and masked-LM head, strict), eval mode."""
    from foldjet.models.modules.esmc.modeling import ESMCForMaskedLM

    model = None
    if device is not None and torch.device(device).type == "cuda":
        model = _load_esmc_weights_on(
            ESMCForMaskedLM, path, torch.device(device), dtype, head=True
        )
        torch.cuda.empty_cache()  # the shards and the stacked copies were transient: hand their blocks back before the first fold
    if model is None:
        model = _load_esmc_weights(ESMCForMaskedLM, path, head=True)
    model = (
        model.to(device=device, dtype=dtype) if device is not None else model.to(dtype)
    )
    return model.eval().requires_grad_(False)


def load_esmc(
    path: str, device: torch.device | None = None, dtype: torch.dtype = torch.bfloat16
) -> LanguageModel:
    """Load the released ESMC model.

    FoldJet vendors the ESM-C implementation (``foldjet.models.modules.esmc``); import it
    lazily when a language model is requested.

    Parameters
    ----------
    path : str
        Local checkpoint directory (``config.json`` and safetensors).
    device : torch.device or None
        Device to place the model on.
    dtype : torch.dtype
        Weight dtype; the reference uses bfloat16.

    Returns
    -------
    LanguageModel
        The loaded model, frozen and in eval mode.
    """
    from foldjet.models.modules.esmc import ESMCModel

    model = _load_esmc_weights(ESMCModel, path)
    _prepare_esmc_norms(model)
    inference_precision(model, device or torch.device("cpu"), dtype)
    for parameter in model.parameters():
        parameter.requires_grad_(requires_grad=False)
    return model


def _explicit_fp32_norms(model: nn.Module) -> None:
    # Plain PyTorch CUDA LayerNorm does not support every mixed-affine shape.
    # The shared reference norm explicitly reduces in FP32 and restores x.dtype.
    for name, child in list(model.named_children()):
        if type(child) is nn.LayerNorm:
            norm = LayerNorm(
                list(child.normalized_shape),
                eps=child.eps,
                elementwise_affine=child.elementwise_affine,
                bias=child.bias is not None,
            )
            norm.weight, norm.bias = child.weight, child.bias
            setattr(model, name, norm)
        else:
            _explicit_fp32_norms(child)


def inference_precision(
    model: nn.Module, device: torch.device, dtype: torch.dtype
) -> nn.Module:
    """Keep norm values exact and respect upstream device/buffer hooks."""
    _explicit_fp32_norms(model)
    norm_values = []
    for module in model.modules():
        is_norm = isinstance(module, (nn.LayerNorm, nn.RMSNorm))
        for name, parameter in module.named_parameters(recurse=False):
            if is_norm or name in {"layer_norm_weight", "layer_norm_bias"}:
                norm_values.append((module, name, parameter.detach().float().clone()))
    # ESMC RoPE's _apply materializes meta buffers and regenerates FP32 inv_freq.
    model.to(device=device, dtype=dtype)
    with torch.no_grad():
        for module, name, value in norm_values:
            getattr(module, name).data = value.to(device=device)
    model.requires_grad_(requires_grad=False)
    return model.eval()


def _esmc_norm_values(path: str | Path) -> dict[str, torch.Tensor]:
    """The LayerNorm tensors of the checkpoint at ``path`` under the vendored model's names, read from the safetensors as stored (the shards are
    opened lazily: only these few small tensors are read, never the weight matrices)."""
    from pathlib import Path

    from safetensors import safe_open

    wanted = {"esmc.norm.weight": "transformer.norm.weight"}
    out: dict[str, torch.Tensor] = {}
    legacy = {}
    for shard in sorted(Path(path).glob("*.safetensors")):
        with safe_open(str(shard), framework="pt") as handle:
            for key in handle.keys():  # noqa: SIM118
                if key.startswith("transformer.") and (
                    "norm" in key or "_ln" in key or "layer_norm" in key
                ):
                    legacy[key] = handle.get_tensor(key)
                    continue
                name = wanted.get(key)
                if name is None and key.startswith("esmc.layers."):
                    _, _, i, rest = key.split(".", 3)
                    dst = f"transformer.blocks.{i}."
                    name = {
                        "input_layernorm.weight": "attn.layernorm_qkv.layer_norm_weight",
                        "input_layernorm.bias": "attn.layernorm_qkv.layer_norm_bias",
                        "self_attn.q_norm.weight": "attn.q_ln.weight",
                        "self_attn.k_norm.weight": "attn.k_ln.weight",
                        "post_attention_layernorm.weight": "ffn.layer_norm_weight",
                        "post_attention_layernorm.bias": "ffn.layer_norm_bias",
                    }.get(rest)
                    name = None if name is None else dst + name
                if name is not None:
                    out[name] = handle.get_tensor(key)
    return out or legacy


def same_esmc_weights(left: str | Path, right: str | Path) -> bool:
    """Whether two ESM-C checkpoint directories hold the same weight files (names and sizes of their safetensors shards)."""
    from pathlib import Path

    def shards(path: str | Path) -> list[tuple[str, int]]:
        return [
            (p.name, p.stat().st_size) for p in sorted(Path(path).glob("*.safetensors"))
        ]

    one = shards(left)
    return bool(one) and one == shards(right)


def load_esmc_sharing(
    masked_lm: nn.Module,
    path: str | Path,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> LanguageModel:
    """The folding tower (:func:`load_esmc`) built on the weights of an already loaded masked LM (:func:`load_esmc_masked_lm`).

    Every parameter of the tower is a new ``Parameter`` over the *same storage* as the LM's (the checkpoint is read and held once, 12.7 GB less);
    the LayerNorm values the tower keeps in fp32 (:func:`inference_precision`) are replaced by tensors of the tower's own, so the LM's bf16
    norms are untouched.
    """
    from foldjet.models.modules.esmc.modeling import ESMCModel, RotaryEmbedding

    core = masked_lm.esmc
    with torch.device("meta"):
        model = ESMCModel(core.config)
    state = {key: value.detach() for key, value in core.state_dict().items()}
    model.load_state_dict(state, assign=True)
    for module in model.modules():
        if isinstance(module, RotaryEmbedding):
            module.reset_parameters(device=device)
    # the tower's own LayerNorm values, as the checkpoint stores them (the LM's were rounded to ``dtype``)
    for name, value in _esmc_norm_values(path).items():
        model.get_parameter(name).data = value.to(device)
    _prepare_esmc_norms(model)
    inference_precision(model, device, dtype)
    for parameter in model.parameters():
        parameter.requires_grad_(requires_grad=False)
    return model
