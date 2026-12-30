"""The ESM3 trunk: tokens of five tracks in, per-track logits out.

Parameter names are those of the released ``esm.models.esm3.ESM3`` (``encoder.*``,
``transformer.blocks.N.*``, ``output_heads.*``), so ``esm3_sm_open_v1.pth`` loads with
``strict=True``. The forward is written for the one thing a design run does -- the same
prompt shape through 48 layers for every decoding step -- and differs from the release's
in where it costs nothing to differ:

* a function or residue-annotation track that is not prompted is one constant row (``padding_idx`` 0 / an
  empty bag), added once; a prompted one is the sum of its embeddings; only the head of the decoded track runs;
* only the head of the track being decoded is run;
* the geometric-attention block runs only when the prompt carries coordinates: with none,
  every query is frameless and the release zeroes that block's output, so skipping it is
  exact;
* a residual is one ``add(alpha=1/scale)`` (the release divides, rounds, adds, rounds), fused with the LayerNorm that follows it (engine
  ``AddLayerNorm``), and the q / k LayerNorms with the rotary embedding of the packed projection (``QKNormRotary``);
  rotary is computed in fp32 and rounded once;
* a batch is padded to the bucket with a key mask (an attention mask, and the geometric
  block's ``affine_mask``), never by attending to pads.
"""

from __future__ import annotations

import contextlib
import math
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from foldjet_engine.modules import (
    AddLayerNorm,
    GeometricAttentionCore,
    LayerNorm,
    QKNormRotary,
    RotaryQK,
    SwiGLUGate,
)
from torch import nn

from foldjet.models.design.models.esm3 import constants as C
from foldjet.models.design.models.esm3.frames import frames_from_backbone
from foldjet.models.design.shared.loading import meta_build, read_state

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

_HEAD_OUT = {
    "sequence": 64,
    "structure": C.CODEBOOK,
    "secondary_structure": C.SS8_TOKENS,
    "sasa": C.SASA_TOKENS,
}
_HEAD_NAME = {
    "sequence": "sequence_head",
    "structure": "structure_head",
    "secondary_structure": "ss8_head",
    "sasa": "sasa_head",
    "function": "function_head",
    "residue_annotations": "residue_head",
}


#: the decoders' fp32 GEMMs on TF32 tensor cores (off = IEEE fp32; the measurement
#: scripts flip it for same-process A/B)
TF32_DECODERS = True
_TF32_LOCK = threading.Lock()
_TF32_STATE = {"depth": 0, "saved": False}


@contextlib.contextmanager
def tf32_matmul() -> Iterator[None]:
    """Run fp32 matmuls on the TF32 tensor cores inside the block.

    These are the structure and function decoders (fp32 FFMA GEMMs otherwise).

    The flag is process-wide, so the block counts its users: it is restored when the
    last one leaves. Graph replays and bf16 GEMMs are not affected.
    """
    if not TF32_DECODERS:
        yield
        return
    with _TF32_LOCK:
        if _TF32_STATE["depth"] == 0:
            _TF32_STATE["saved"] = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = True
        _TF32_STATE["depth"] += 1
    try:
        yield
    finally:
        with _TF32_LOCK:
            _TF32_STATE["depth"] -= 1
            if _TF32_STATE["depth"] == 0:
                torch.backends.cuda.matmul.allow_tf32 = _TF32_STATE["saved"]


def swiglu_hidden(expansion_ratio: float, d_model: int) -> int:
    """The release's FFN width: ``expansion_ratio * d_model`` rounded up to a multiple of 256."""
    return int(((expansion_ratio * d_model) + 255) // 256 * 256)


def rotary_tables(
    length: int, head_dim: int, device: torch.device, base: float = 10000.0
):
    """``(cos, sin)`` of shape ``[length, head_dim]`` (fp32), the half-split layout of the release."""
    inv_freq = 1.0 / (
        base
        ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    freqs = torch.outer(
        torch.arange(length, device=device, dtype=torch.float32), inv_freq
    )
    cos, sin = freqs.cos(), freqs.sin()
    return torch.cat([cos, cos], -1), torch.cat([sin, sin], -1)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate ``x [B, L, H, D]`` by the tables ``[L, D]``: computed in fp32, rounded once."""
    first, second = x.chunk(2, dim=-1)
    rotated = torch.cat([-second, first], dim=-1)
    out = x.float() * cos[:, None, :] + rotated.float() * sin[:, None, :]
    return out.to(x.dtype)


class Attention(nn.Module):
    """Rotary multi-head attention with LayerNorm'd q and k (parameter names of ``esm.layers.attention``).

    With the q / k LayerNorms (the trunk) the LayerNorms and the rotary embedding are one engine op on the packed projection (``QKNormRotary``: no copy
    of a column block, one launch); without them (the function decoder) the rotary embedding is ``RotaryQK`` on the columns of the projection.
    """

    def __init__(
        self, d_model: int, n_heads: int, bias: bool = False, qk_layernorm: bool = True
    ) -> None:
        super().__init__()
        self.d_model, self.n_heads = d_model, n_heads
        self.d_head = d_model // n_heads
        self.layernorm_qkv = nn.Sequential(
            LayerNorm(d_model), nn.Linear(d_model, d_model * 3, bias=bias)
        )
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)
        if qk_layernorm:
            self.q_ln = LayerNorm(
                d_model, bias=bias
            )  # parameter holders: the op below takes their weights
            self.k_ln = LayerNorm(d_model, bias=bias)
            self.qk = QKNormRotary(n_heads, self.d_head)
        else:
            self.rotary = RotaryQK(
                n_heads, self.d_head
            )  # no parameters: the rotary embedding of q and k as one engine op

    def forward(
        self,
        x: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        key_mask: torch.Tensor | None,
        normed: torch.Tensor | None = None,
    ):
        """``normed``: ``layernorm_qkv[0](x)`` when the caller already has it (a fused residual add + LayerNorm)."""
        batch, length, _ = x.shape
        norm, project = self.layernorm_qkv
        qkv = project(norm(x) if normed is None else normed)
        d = self.d_model
        if hasattr(self, "qk"):
            query, key = self.qk(
                qkv, self.q_ln.weight, self.k_ln.weight, *rope
            )  # [B, L, H, D]
            value = qkv[..., 2 * d :]
        else:
            query, key, value = qkv.chunk(3, dim=-1)
            query, key = self.rotary(query, key, *rope)
        context = F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.reshape(batch, length, self.n_heads, self.d_head).transpose(1, 2),
            attn_mask=key_mask,
        )
        return self.out_proj(context.transpose(1, 2).reshape(batch, length, d))


class GeometricReasoning(nn.Module):
    """Attention over residues from their backbone frames (``esm.layers.geom_attention``).

    Scores are ``rotation_term * softplus(r_h) - distance_term * softplus(d_h)`` per head,
    values are 3-vectors rotated into the global frame and back. fp32 throughout; heads are
    taken in chunks so the ``[B, H, L, L]`` fp32 score tensor never exists whole.
    """

    def __init__(
        self, c_s: int, v_heads: int, bias: bool = False, head_chunk: int = 64
    ) -> None:
        super().__init__()
        self.c_s, self.v_heads, self.head_chunk = c_s, v_heads, head_chunk
        self.core = GeometricAttentionCore(
            v_heads, head_chunk
        )  # no parameters: the score / softmax / value core as one engine op
        self.s_norm = LayerNorm(c_s, bias=bias)
        self.proj = nn.Linear(c_s, 4 * v_heads * 3 + v_heads * 3, bias=bias)
        self.out_proj = nn.Linear(v_heads * 3, c_s, bias=bias)
        self.distance_scale_per_head = nn.Parameter(torch.zeros(v_heads))
        self.rotation_scale_per_head = nn.Parameter(torch.zeros(v_heads))

    def forward(
        self,
        s: torch.Tensor,
        rot: torch.Tensor,
        trans: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        batch, length, _ = s.shape
        v = self.v_heads
        vec_rot, vec_dist = (
            self.proj(self.s_norm(s)).float().split([v * 9, v * 6], dim=-1)
        )
        rotated = torch.einsum(
            "bsij,bshj->bshi", rot, vec_rot.reshape(batch, length, 3 * v, 3)
        )
        query_rot, key_rot, value = rotated.split([v, v, v], dim=2)
        placed = (
            torch.einsum(
                "bsij,bshj->bshi", rot, vec_dist.reshape(batch, length, 2 * v, 3)
            )
            + trans[:, :, None, :]
        )
        query_dist, key_dist = placed.split([v, v], dim=2)

        rotation_weight = F.softplus(self.rotation_scale_per_head.float())
        distance_weight = F.softplus(self.distance_scale_per_head.float())
        out = self.core(
            query_dist,
            key_dist,
            query_rot,
            key_rot,
            value,
            rotation_weight,
            distance_weight,
            valid.contiguous(),
        )  # [B, L, v, 3], engine op
        out = torch.einsum(
            "bsji,bshj->bshi", rot, out
        )  # back into each residue's own frame
        out = out.reshape(batch, length, 3 * v).masked_fill(~valid[..., None], 0.0)
        return self.out_proj(out.to(s.dtype))


class Block(nn.Module):
    """``UnifiedTransformerBlock``: attention, optional geometric attention, SwiGLU FFN; residuals scaled by ``1/scaling``."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        use_geom_attn: bool,
        v_heads: int | None,
        scaling: float,
        expansion_ratio: float = 8 / 3,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.attn = Attention(d_model, n_heads, bias)
        self.use_geom_attn = use_geom_attn
        if use_geom_attn:
            self.geom_attn = GeometricReasoning(d_model, v_heads or 0, bias)
        hidden = swiglu_hidden(expansion_ratio, d_model)
        self.ffn = nn.Sequential(
            LayerNorm(d_model),
            nn.Linear(d_model, hidden * 2, bias=bias),
            SwiGLUGate(hidden),
            nn.Linear(hidden, d_model, bias=bias),
        )
        self.alpha = 1.0 / scaling
        self.add_norm = AddLayerNorm(
            d_model, self.alpha
        )  # no parameters: the scaled residual add and the LayerNorm after it as one engine op

    def feed_forward(self, normed: torch.Tensor) -> torch.Tensor:
        """The FFN of ``normed = ffn[0](x)``."""
        for layer in list(self.ffn)[1:]:
            normed = layer(normed)
        return normed

    def forward(self, x, normed, rope, key_mask, frames, next_norm: LayerNorm):
        """Return ``(x', next_norm(x'))``, ``x'`` the output of the block.

        ``normed`` is the LayerNorm of ``x`` before the attention (``attn.layernorm_qkv[0]``), computed by the caller; every residual add is fused with the
        LayerNorm that follows it.
        """
        ffn_norm = self.ffn[0]
        attended = self.attn(x, rope, key_mask, normed)
        if self.use_geom_attn and frames is not None:
            x = torch.add(x, attended, alpha=self.alpha)
            x, normed = self.add_norm(
                x, self.geom_attn(x, *frames), ffn_norm.weight, ffn_norm.bias
            )
        else:
            x, normed = self.add_norm(x, attended, ffn_norm.weight, ffn_norm.bias)
        return self.add_norm(
            x, self.feed_forward(normed), next_norm.weight, next_norm.bias
        )


class Transformer(nn.Module):
    """``TransformerStack`` with the first ``n_layers_geom`` blocks geometric."""

    def __init__(
        self, d_model: int, n_heads: int, v_heads: int | None, n_layers: int, n_layers_geom: int = 1,
        scale_residue: bool = True, expansion_ratio: float = 8 / 3,
    ) -> None:  # fmt: skip
        super().__init__()
        scaling = math.sqrt(n_layers / 36) if scale_residue else 1.0
        self.blocks = nn.ModuleList(
            Block(
                d_model,
                n_heads,
                use_geom_attn=i < n_layers_geom,
                v_heads=v_heads,
                scaling=scaling,
                expansion_ratio=expansion_ratio,
            )
            for i in range(n_layers)
        )
        self.norm = LayerNorm(d_model, bias=False)

    def forward(self, x, rope, key_mask, frames) -> torch.Tensor:
        # each block hands the LayerNorm of the next consumer (the next block's attention, the final norm) on with its output
        norms = [block.attn.layernorm_qkv[0] for block in self.blocks[1:]] + [self.norm]
        normed = self.blocks[0].attn.layernorm_qkv[0](x)
        for block, next_norm in zip(self.blocks, norms, strict=True):
            x, normed = block(x, normed, rope, key_mask, frames, next_norm)
        return normed


class EncodeInputs(nn.Module):
    """The input embeddings (parameter names of ``esm.models.esm3.EncodeInputs``)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.sequence_embed = nn.Embedding(64, d_model)
        self.plddt_projection = nn.Linear(16, d_model)
        self.structure_per_res_plddt_projection = nn.Linear(16, d_model)
        self.structure_tokens_embed = nn.Embedding(C.CODEBOOK + 5, d_model)
        self.ss8_embed = nn.Embedding(C.SS8_TOKENS, d_model)
        self.sasa_embed = nn.Embedding(C.SASA_TOKENS, d_model)
        self.function_embed = nn.ModuleList(
            [nn.Embedding(260, d_model // 8, padding_idx=0) for _ in range(8)]
        )
        self.residue_embed = nn.EmbeddingBag(1478, d_model, mode="sum", padding_idx=0)


class OutputHeads(nn.Module):
    """The six heads; a run calls one."""

    def __init__(self, d_model: int) -> None:
        super().__init__()

        def head(out: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                LayerNorm(d_model),
                nn.Linear(d_model, out),
            )

        self.sequence_head = head(64)
        self.structure_head = head(C.CODEBOOK)
        self.ss8_head = head(C.SS8_TOKENS)
        self.sasa_head = head(C.SASA_TOKENS)
        self.function_head = head(260 * 8)
        self.residue_head = head(1478)


def _rbf16(values: torch.Tensor) -> torch.Tensor:
    centers = torch.linspace(0.0, 1.0, 16, device=values.device, dtype=values.dtype)
    return torch.exp(-(((values.unsqueeze(-1) - centers) / (1.0 / 16)) ** 2))


@dataclass
class Prompt:
    """The tensors one forward reads, all ``[B, L]`` unless noted (``L`` the padded length)."""

    sequence: torch.Tensor
    structure: torch.Tensor
    secondary_structure: torch.Tensor
    sasa: torch.Tensor
    #: 1 where the residue has a coordinate (the release's ``per_res_plddt``), else 0
    confidence: torch.Tensor
    #: ``[B, L]`` True for real tokens (BOS .. EOS), False for bucket padding; None: no padding
    real: torch.Tensor | None = None
    #: ``(rot [B, L, 3, 3], trans [B, L, 3], valid [B, L])`` or None for a prompt without coordinates
    frames: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    #: ``[B, L, 8]`` function tokens, or None: the track is not prompted (all pad)
    function: torch.Tensor | None = None
    #: ``[B, L, 16]`` residue-annotation tokens, or None: not prompted
    residue: torch.Tensor | None = None


class ESM3(nn.Module):
    """The open small model's trunk."""

    def __init__(self, d_model: int, n_heads: int, v_heads: int, n_layers: int) -> None:
        super().__init__()
        self.d_model, self.n_heads = d_model, n_heads
        self.encoder = EncodeInputs(d_model)
        self.transformer = Transformer(d_model, n_heads, v_heads, n_layers)
        self.output_heads = OutputHeads(d_model)
        self._constant: torch.Tensor | None = None
        self._function_pad: torch.Tensor | None = None
        self._rope: dict[
            tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor]
        ] = {}

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @torch.no_grad()
    def prepare(self) -> None:
        """Fold the prompt-independent embeddings (mean pLDDT 1.0, no function / residue annotation) into constants."""
        enc, dtype = self.encoder, self.encoder.sequence_embed.weight.dtype
        one = torch.ones(1, device=self.device, dtype=torch.float32)
        confidence = torch.stack([_rbf16(torch.zeros_like(one)), _rbf16(one)])[
            :, 0
        ]  # [2, 16]
        per_res = F.linear(
            confidence.to(dtype),
            enc.structure_per_res_plddt_projection.weight,
            enc.structure_per_res_plddt_projection.bias,
        )
        average = F.linear(
            _rbf16(one).to(dtype),
            enc.plddt_projection.weight,
            enc.plddt_projection.bias,
        )[0]
        function = torch.cat([e.weight[0] for e in enc.function_embed], dim=-1)
        # the table indexed by "residue has coordinates": everything that does not depend on a token
        self._constant = (
            per_res.float() + (average.float() + function.float())[None]
        ).contiguous()
        self._function_pad = function.float()

    def rope(self, length: int) -> tuple[torch.Tensor, torch.Tensor]:
        key = (length, self.device)
        if key not in self._rope:
            self._rope[key] = rotary_tables(
                length, self.d_model // self.n_heads, self.device
            )
        return self._rope[key]

    def embed(self, prompt: Prompt) -> torch.Tensor:
        if self._constant is None:
            self.prepare()
        enc = self.encoder
        total = (
            enc.sequence_embed(prompt.sequence).float()
            + enc.structure_tokens_embed(prompt.structure).float()
            + enc.ss8_embed(prompt.secondary_structure).float()
            + enc.sasa_embed(prompt.sasa).float()
        )
        assert self._constant is not None
        total = total + self._constant[prompt.confidence.long()]
        if (
            prompt.function is not None
        ):  # the 8 depth embeddings side by side; the constant already holds the pad row
            assert self._function_pad is not None
            function = torch.cat(
                [
                    embed(ids)
                    for embed, ids in zip(
                        enc.function_embed, prompt.function.unbind(-1), strict=True
                    )
                ],
                dim=-1,
            )
            total = total + function.float() - self._function_pad
        if (
            prompt.residue is not None
        ):  # a bag of up to 16 ids per position, pad (0) ignored
            batch, length, bag = prompt.residue.shape
            bags = F.embedding_bag(
                prompt.residue.reshape(batch * length, bag),
                enc.residue_embed.weight,
                mode="sum",
                padding_idx=0,
            )
            total = total + bags.reshape(batch, length, -1).float()
        return total.to(enc.sequence_embed.weight.dtype)

    def hidden(self, prompt: Prompt) -> torch.Tensor:
        length = prompt.sequence.shape[1]
        key_mask = None if prompt.real is None else prompt.real[:, None, None, :]
        return self.transformer(
            self.embed(prompt), self.rope(length), key_mask, prompt.frames
        )

    def logits(self, prompt: Prompt, track: str) -> torch.Tensor:
        """fp32 logits ``[B, L, vocabulary]`` of ``track``."""
        head = getattr(self.output_heads, _HEAD_NAME[track])
        out = head(self.hidden(prompt)).float()
        return out.unflatten(-1, (8, 260)) if track == "function" else out

    def all_logits(self, prompt: Prompt) -> dict[str, torch.Tensor]:
        hidden = self.hidden(prompt)
        return {
            track: getattr(self.output_heads, name)(hidden).float()
            for track, name in _HEAD_NAME.items()
        }


def build_prompt(
    sequence: torch.Tensor,
    structure: torch.Tensor,
    secondary_structure: torch.Tensor,
    sasa: torch.Tensor,
    coordinates: torch.Tensor | None,
    *,
    real: torch.Tensor | None = None,
    function: torch.Tensor | None = None,
    residue: torch.Tensor | None = None,
) -> Prompt:
    """A :class:`Prompt` from token tensors and (optionally) ``[B, L, 3, 3]`` N / CA / C coordinates (inf / NaN where unknown).

    The release overrides the structure track at the special positions from the sequence track
    (BOS / EOS / pad / chain break), which is done here.
    """
    structure = structure.masked_fill(structure == -1, C.STRUCTURE_MASK)
    for sequence_id, structure_id in (
        (C.SEQUENCE_BOS, C.STRUCTURE_BOS),
        (C.SEQUENCE_PAD, C.STRUCTURE_PAD),
        (C.SEQUENCE_EOS, C.STRUCTURE_EOS),
        (C.SEQUENCE_CHAINBREAK, C.STRUCTURE_CHAINBREAK),
    ):
        structure = structure.masked_fill(sequence == sequence_id, structure_id)
    if coordinates is None:
        confidence = torch.zeros_like(sequence)
        frames = None
    else:
        rot, trans, valid = frames_from_backbone(coordinates[..., :3, :])
        # the release's per_res_plddt: 1 where ANY of N / CA / C is finite (a frame needs all three)
        confidence = torch.isfinite(coordinates[..., :3, :]).all(-1).any(-1).long()
        frames = (rot, trans, valid)
    return Prompt(
        sequence,
        structure,
        secondary_structure,
        sasa,
        confidence,
        real,
        frames,
        function,
        residue,
    )


def parameter_names(model: nn.Module) -> Sequence[str]:
    return [name for name, _ in model.named_parameters()]


def load_trunk(
    path: str, device: torch.device | str, dtype: torch.dtype = torch.bfloat16
) -> ESM3:
    """Build the open small model and read ``esm3_sm_open_v1.pth`` (a state dict) into it, ``strict``."""
    with meta_build():
        model = ESM3(**C.TRUNK_CONFIG)
    # memory-mapped: the pages go straight to the card (no second host copy of 2.8 GB)
    state = read_state(path)
    model.load_state_dict(state, assign=True, strict=True)
    model = model.to(device=device, dtype=dtype)
    model.eval().requires_grad_(False)
    return model
