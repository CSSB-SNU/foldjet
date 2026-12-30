# Copyright 2026 Biohub. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified for FoldJet (2026): no dependency on Hugging Face Transformers (nn.Module
# base classes, a plain output dataclass, stdlib logging); the task heads, the SAE
# hooks and the flash_attention_2 varlen path are removed. The encoder's arithmetic
# is unchanged.
# Source: Biohub/transformers b435f1f92dd5b4a653be57157d4f4f5ddba4f145,
# src/transformers/models/esmc/.
"""PyTorch ESMC model."""

import functools
import logging
import math
from dataclasses import dataclass
from importlib import metadata
from typing import Optional

import torch
import torch.nn as nn
from torch.nn import functional as F

from foldjet.config import get_config

from .configuration import ESMCConfig


def _is_flash_attn_2_available() -> bool:
    """FlashAttention >= 2.1 is installed and a CUDA device is visible."""
    if not torch.cuda.is_available():
        return False
    try:
        version = metadata.version("flash_attn")
    except metadata.PackageNotFoundError:
        return False
    major, minor = (int(part) for part in version.split(".")[:2])
    return (major, minor) >= (2, 1)


logger = logging.getLogger(__name__)

# Optional accelerated kernels. Pure-PyTorch fallbacks below if absent.
_flash_attn_available = _is_flash_attn_2_available()
try:
    from flash_attn.ops.triton.rotary import apply_rotary as apply_triton_rotary

    _flash_attn_rotary_available = torch.cuda.is_available()
except ImportError:
    apply_triton_rotary = None  # type: ignore[assignment]
    _flash_attn_rotary_available = False

# Transformer Engine: fused LayerNorm+Linear / LayerNorm+MLP kernels with
# fp32 reduction inside the LayerNorm. Recommended on GPU for accurate bf16
# inference; without it the pure-PyTorch fallback drifts ~O(10) in fp32 and
# ~O(100) in bf16 on the unnormalized residual stream (perplexity stays
# within rounding noise).
try:
    import transformer_engine.pytorch as te  # type: ignore[import-untyped]

    _te_available = True
except ImportError:
    te = None  # type: ignore[assignment]
    _te_available = False

# xformers: preferred SDPA implementation on GPU. Provides a fused
# bf16 attention kernel with deterministic reduction order. Flash
# Attention 2 and PyTorch's ``F.scaled_dot_product_attention`` are
# progressively-less-preferred fallbacks.
try:
    import xformers.ops as xops  # type: ignore[import-untyped]

    _xformers_available = True
except ImportError:
    xops = None  # type: ignore[assignment]
    _xformers_available = False

# Flash Attention 2: secondary SDPA fallback. Used when xformers is not
# installed; fp16 / bf16 only.
if _flash_attn_available:
    from flash_attn import flash_attn_func
else:
    flash_attn_func = None  # type: ignore[assignment]

# info, not warning: FoldJet installs none of these, so this is every user's normal run
if not _te_available:
    logger.info(
        "ESMC: transformer_engine is not installed; falling back to "
        "pure-PyTorch LayerNorm+Linear / LayerNorm+MLP. Outputs will differ "
        "numerically — measured on the unnormalized residual stream (before "
        "the final LayerNorm), ~O(10) max-diff in fp32 and ~O(100) in bf16; "
        "after the final LayerNorm these shrink to a few ULP and perplexity "
        "stays within rounding noise. Install with "
        "`pip install transformer-engine[pytorch]` to enable fused fp32-"
        "reduction LayerNorm."
    )

# info, not warning: FoldJet installs none of these, so this is every user's normal run
if not _xformers_available and not _flash_attn_available:
    logger.info(
        "ESMC: neither xformers nor flash-attn is installed; falling back "
        "to PyTorch ``F.scaled_dot_product_attention``. The attention "
        "reduction order in bf16 differs from a fused kernel by ~1 bf16 "
        "ULP per attention block; compounded across the 80-block stack "
        "this reaches ~O(100) max-diff on the unnormalized residual stream. "
        "Install xformers (preferred) with `pip install xformers` for a "
        "fused attention kernel."
    )

# info, not warning: FoldJet installs none of these, so this is every user's normal run
if torch.cuda.is_available() and not _flash_attn_rotary_available:
    logger.info(
        "ESMC: flash-attn rotary kernel not installed; falling back to "
        "pure-PyTorch RoPE. For faster GPU inference run `pip install flash-attn`."
    )


# ---------------------------------------------------------------------------
# Output dataclass
# ---------------------------------------------------------------------------


@dataclass
class ESMCOutput:
    """
    Args:
        last_hidden_state: ``(batch_size, sequence_length, d_model)``, after the
            final layer normalisation.
        hidden_states: ``(n_layers + 1, batch_size, sequence_length, d_model)``,
            returned when ``output_hidden_states=True``.
        attentions: Per-layer attention weights of shape
            ``(batch_size, num_heads, sequence_length, sequence_length)``,
            returned when ``output_attentions=True``.
    """

    last_hidden_state: torch.Tensor | None = None
    hidden_states: torch.Tensor | None = None
    attentions: tuple[torch.Tensor, ...] | None = None


# ---------------------------------------------------------------------------
# Rotary position embedding helpers
# ---------------------------------------------------------------------------


def _rotate_half(x: torch.Tensor, interleaved: bool = False) -> torch.Tensor:
    if not interleaved:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2, -1)


def _apply_rotary_emb_torch(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, interleaved: bool = False
) -> torch.Tensor:
    """Apply rotary position embeddings (pure PyTorch, no Triton dependency).

    Args:
        x: ``(batch, seqlen, n_heads, head_dim)``
        cos: ``(seqlen, rotary_dim / 2)``
        sin: ``(seqlen, rotary_dim / 2)``
    """
    ro_dim = cos.shape[-1] * 2
    seqlen = x.size(1)
    cos = cos[:seqlen].unsqueeze(1).repeat(1, 1, 2)
    sin = sin[:seqlen].unsqueeze(1).repeat(1, 1, 2)
    return torch.cat(
        [
            x[..., :ro_dim] * cos + _rotate_half(x[..., :ro_dim], interleaved) * sin,
            x[..., ro_dim:],
        ],
        dim=-1,
    )


#: ``False``: the torch statements (a same-process A/B switch; the engine launch is bit-equal); ``runtime.off=esmcrope``
#: (``esmcswiglu`` for the SwiGLU) switches them for a process.
FUSED_ROPE = "esmcrope" not in get_config().runtime.off
FUSED_SWIGLU = "esmcswiglu" not in get_config().runtime.off


def _fused_rope_serves(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, interleaved: bool) -> bool:
    """Whether the engine's one-launch rotary serves this call: bf16 CUDA q / k of the full head width, half-split layout, the engine importable."""
    if not FUSED_ROPE or interleaved or q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or cos.dtype != torch.bfloat16:
        return False
    if q.dim() != 4 or q.shape != k.shape or cos.shape[-1] * 2 != q.shape[-1] or not q.is_cuda:
        return False
    try:
        from foldjet_engine.kernels import design_glue
    except ImportError:
        return False
    return design_glue.supported(q) and design_glue.supported(k)


class RotaryEmbedding(nn.Module):
    """Rotary position embeddings (RoPE) as described in `RoFormer`_.

    .. _RoFormer: https://arxiv.org/abs/2104.09864

    Args:
        dim: Size of a single attention head.
        base: Frequency base for the sinusoidal positions.
        interleaved: If ``True`` rotate adjacent pairs (GPT-J style) instead of
            splitting the head dimension in half (GPT-NeoX style).
        scaling_factor: Linear scaling factor applied to position indices.
        pos_idx_in_fp32: Compute position indices in float32 to avoid bf16
            rounding errors at large sequence lengths.
    """

    def __init__(
        self,
        dim: int,
        base: float = 10000.0,
        interleaved: bool = False,
        scale_base: float | None = None,
        scaling_factor: float = 1.0,
        pos_idx_in_fp32: bool = True,
        device=None,
    ):
        super().__init__()
        self.dim = dim
        self.base = base
        self.interleaved = interleaved
        self.scale_base = scale_base
        self.scaling_factor = scaling_factor
        self.pos_idx_in_fp32 = pos_idx_in_fp32

        self._seq_len_cached = 0
        self._cos_cached: torch.Tensor | None = None
        self._sin_cached: torch.Tensor | None = None
        self._cos_k_cached: torch.Tensor | None = None
        self._sin_k_cached: torch.Tensor | None = None

        self.reset_parameters(device=device)

    def reset_parameters(self, device=None):
        inv_freq = self._compute_inv_freq(device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        arange = torch.arange(0, self.dim, 2, device=device, dtype=torch.float32)
        scale = (
            (arange + 0.4 * self.dim) / (1.4 * self.dim)
            if self.scale_base is not None
            else None
        )
        self.register_buffer("scale", scale, persistent=False)

    def _compute_inv_freq(self, device=None) -> torch.Tensor:
        return 1.0 / (
            self.base
            ** (
                torch.arange(0, self.dim, 2, device=device, dtype=torch.float32)
                / self.dim
            )
        )

    def _update_cos_sin_cache(self, seqlen: int, device=None, dtype=None):
        if self.inv_freq.is_meta:
            self.reset_parameters(device=device)
        if (
            seqlen > self._seq_len_cached
            or self._cos_cached is None
            or self._cos_cached.device != device
            or self._cos_cached.dtype != dtype
            or (self.training and self._cos_cached.is_inference())
        ):
            self._seq_len_cached = seqlen
            if self.pos_idx_in_fp32:
                t = (
                    torch.arange(seqlen, device=device, dtype=torch.float32)
                    / self.scaling_factor
                )
                inv_freq = (
                    self.inv_freq.to(torch.float32)
                    if self.inv_freq.dtype != torch.float32
                    else self.inv_freq
                )
            else:
                t = (
                    torch.arange(seqlen, device=device, dtype=self.inv_freq.dtype)  # type: ignore[call-overload]
                    / self.scaling_factor
                )
                inv_freq = self.inv_freq
            freqs = torch.outer(t, inv_freq)  # type: ignore[arg-type]

            if self.scale is None:
                self._cos_cached = torch.cos(freqs).to(dtype)
                self._sin_cached = torch.sin(freqs).to(dtype)
            else:
                _scale: torch.Tensor = self.scale  # type: ignore[assignment]
                power = (
                    torch.arange(seqlen, dtype=_scale.dtype, device=_scale.device)
                    - seqlen // 2
                ) / self.scale_base  # type: ignore[operator]
                scale = _scale.to(device=power.device) ** power.unsqueeze(-1)
                self._cos_cached = (torch.cos(freqs) * scale).to(dtype)
                self._sin_cached = (torch.sin(freqs) * scale).to(dtype)
                self._cos_k_cached = (torch.cos(freqs) / scale).to(dtype)
                self._sin_k_cached = (torch.sin(freqs) / scale).to(dtype)

    def _apply(self, fn, recurse=True):
        if self.inv_freq.is_meta:
            self.reset_parameters(device="cpu")
        result = super()._apply(fn, recurse=recurse)
        # Recompute inv_freq on the new device: CPU vs CUDA ``pow`` differ by
        # ~1 fp32 ULP, which compounds across attention layers. Keep this
        # buffer fp32 even when the module is cast to bf16/fp16; otherwise the
        # rounded RoPE frequencies drift from the internal ESMC path.
        new_inv_freq = self._compute_inv_freq(device=self.inv_freq.device)
        self.register_buffer("inv_freq", new_inv_freq, persistent=False)
        self._seq_len_cached = 0
        self._cos_cached = None
        self._sin_cached = None
        self._cos_k_cached = None
        self._sin_k_cached = None
        return result

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, seqlen_offset: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply RoPE to query and key tensors.

        Args:
            q: ``(batch, seqlen, n_heads, head_dim)``
            k: ``(batch, seqlen, n_heads, head_dim)``
            seqlen_offset: Offset used in incremental decoding.

        Returns:
            Tuple of rotated ``(q, k)`` tensors with the same shape as the inputs.
        """
        self._update_cos_sin_cache(
            q.shape[1] + seqlen_offset, device=q.device, dtype=q.dtype
        )
        assert self._cos_cached is not None and self._sin_cached is not None

        if self.scale is not None:
            raise NotImplementedError("XPos scaling is not supported in this path.")

        cos = self._cos_cached[seqlen_offset:]
        sin = self._sin_cached[seqlen_offset:]

        if _flash_attn_rotary_available and q.device.type == "cuda":
            q_rot = apply_triton_rotary(q, cos, sin, interleaved=self.interleaved)  # type: ignore[misc]
            k_rot = apply_triton_rotary(k, cos, sin, interleaved=self.interleaved)  # type: ignore[misc]
        elif _fused_rope_serves(q, k, cos, self.interleaved):
            # one launch for q and k, forward and backward, bit-equal to the torch statements below
            from foldjet_engine.kernels import design_glue

            q_rot, k_rot = design_glue.esmc_rope(q, k, cos[: q.shape[1]], sin[: q.shape[1]])
        else:
            q_rot = _apply_rotary_emb_torch(q, cos, sin, self.interleaved)
            k_rot = _apply_rotary_emb_torch(k, cos, sin, self.interleaved)
        return q_rot, k_rot


# ---------------------------------------------------------------------------
# Feed-forward network helpers
# ---------------------------------------------------------------------------


def _swiglu_hidden_dim(expansion_ratio: float, d_model: int) -> int:
    """Round hidden dim to the nearest multiple of 256 after applying expansion_ratio."""
    return int(((expansion_ratio * d_model) + 255) // 256 * 256)


def swiglu_halves(x: torch.Tensor) -> torch.Tensor:
    """``silu(x1) * x2`` of ``x [..., 2F]`` split in halves.

    The engine's one-launch ``design_glue.swiglu`` is not connected: against these torch ops it measured 0.994x on the ef2inv step
    (CUDA-graph step, alternating in one process, 7 reps).
    """
    x1, x2 = x.chunk(2, dim=-1)
    return F.silu(x1) * x2


class _SwiGLU(nn.Module):
    """SwiGLU activation: ``silu(x1) * x2`` where ``x`` is split along the last dim."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return swiglu_halves(x)


class _PyTorchLayerNormLinear(nn.Module):
    """LayerNorm followed by a Linear projection, sharing the parameter
    names ``layer_norm_weight``, ``layer_norm_bias`` and ``weight`` so the
    state-dict layout matches the accelerated TE module loaded on GPU.
    """

    def __init__(self, d_in: int, d_out: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.d_in = d_in
        self.eps = eps
        self.layer_norm_weight = nn.Parameter(torch.ones(d_in))
        self.layer_norm_bias = nn.Parameter(torch.zeros(d_in))
        self.weight = nn.Parameter(torch.empty(d_out, d_in))
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.layer_norm(
            x, (self.d_in,), self.layer_norm_weight, self.layer_norm_bias, self.eps
        )
        return F.linear(x, self.weight)


class _PyTorchLayerNormMLP(nn.Module):
    """LayerNorm + SwiGLU MLP, sharing the parameter names
    ``layer_norm_weight``, ``layer_norm_bias``, ``fc1_weight``,
    ``fc2_weight`` so the state-dict layout matches the accelerated TE
    module loaded on GPU.
    """

    def __init__(
        self, hidden_size: int, ffn_hidden_size: int, eps: float = 1e-5
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.ffn_hidden_size = ffn_hidden_size
        self.eps = eps
        self.layer_norm_weight = nn.Parameter(torch.ones(hidden_size))
        self.layer_norm_bias = nn.Parameter(torch.zeros(hidden_size))
        self.fc1_weight = nn.Parameter(torch.empty(2 * ffn_hidden_size, hidden_size))
        self.fc2_weight = nn.Parameter(torch.empty(hidden_size, ffn_hidden_size))
        nn.init.normal_(self.fc1_weight, std=0.02)
        nn.init.normal_(self.fc2_weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.layer_norm(
            x,
            (self.hidden_size,),
            self.layer_norm_weight,
            self.layer_norm_bias,
            self.eps,
        )
        x = F.linear(x, self.fc1_weight)
        x = swiglu_halves(x)
        return F.linear(x, self.fc2_weight)


def _swiglu_ln_ffn(d_model: int, expansion_ratio: float, bias: bool) -> nn.Module:
    """LayerNorm + SwiGLU MLP. Uses Transformer Engine's fused LN+MLP when
    available; otherwise returns the pure-PyTorch fallback with matching
    state-dict layout."""
    assert not bias, "ESMC was trained with bias=False; bias=True not supported"
    hidden = _swiglu_hidden_dim(expansion_ratio, d_model)
    if _te_available:
        return te.LayerNormMLP(  # type: ignore[union-attr]
            hidden_size=d_model,
            ffn_hidden_size=hidden,
            bias=bias,
            activation="swiglu",
            init_method=None,
            output_layer_init_method=None,
        )
    return _PyTorchLayerNormMLP(hidden_size=d_model, ffn_hidden_size=hidden)


def _make_attn_layernorm_qkv(d_model: int, bias: bool) -> nn.Module:
    """LayerNorm + fused QKV projection. Uses Transformer Engine when
    available; pure-PyTorch fallback otherwise."""
    assert not bias, "ESMC was trained with bias=False; bias=True not supported"
    if _te_available:
        return te.LayerNormLinear(  # type: ignore[union-attr]
            d_model, d_model * 3, bias=bias, init_method=None
        )
    return _PyTorchLayerNormLinear(d_model, d_model * 3)


def _make_attn_out_proj(d_model: int, bias: bool) -> nn.Module:
    """Attention output projection. Uses Transformer Engine when available;
    pure-PyTorch ``nn.Linear`` otherwise."""
    if _te_available:
        return te.Linear(  # type: ignore[union-attr]
            d_model, d_model, bias=bias, init_method=None
        )
    return nn.Linear(d_model, d_model, bias=bias)


def _drop_te_extra_state(
    module: nn.Module, state_dict: dict, prefix: str, local_metadata: dict
) -> None:
    """Strip Transformer Engine's non-tensor ``_extra_state``; TE <2.0 returns
    it as an ``io.BytesIO`` that the checkpoint loader cannot dtype-infer."""
    for key in list(state_dict):
        if key.endswith("_extra_state"):
            del state_dict[key]


def _gelu_ln_ffn(d_model: int, expansion_ratio: float, bias: bool) -> nn.Sequential:
    hidden = int(expansion_ratio * d_model)
    return nn.Sequential(
        nn.LayerNorm(d_model),
        nn.Linear(d_model, hidden, bias=bias),
        nn.GELU(),
        nn.Linear(hidden, d_model, bias=bias),
    )


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


def _scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    n_heads: int,
    d_head: int,
    seq_id: torch.Tensor | None,
) -> torch.Tensor:
    """Scaled dot-product attention with optional chain-aware mask.

    Dispatches in order of preference:
      1. xformers ``memory_efficient_attention`` — preferred fused kernel,
         requires ``xformers``, no chain mask.
      2. Flash Attention 2 (``flash_attn.flash_attn_func``) — secondary
         fused kernel, requires ``flash-attn``, no chain mask, fp16 /
         bf16 only.
      3. PyTorch's ``F.scaled_dot_product_attention`` — last-resort path;
         also handles the chain-aware mask when ``seq_id`` is present
         and the fp32 path that Flash Attention 2 does not support.
    """
    if seq_id is None and _xformers_available:
        b, s, _ = q.shape
        q4 = q.view(b, s, n_heads, d_head)
        k4 = k.view(b, s, n_heads, d_head)
        v4 = v.view(b, s, n_heads, d_head)
        context = xops.memory_efficient_attention(  # type: ignore[union-attr]
            q4, k4, v4, attn_bias=None, scale=d_head**-0.5
        )
        return context.reshape(b, s, n_heads * d_head)
    if (
        seq_id is None
        and _flash_attn_available
        and q.dtype in (torch.float16, torch.bfloat16)
    ):
        b, s, _ = q.shape
        q4 = q.view(b, s, n_heads, d_head)
        k4 = k.view(b, s, n_heads, d_head)
        v4 = v.view(b, s, n_heads, d_head)
        context = flash_attn_func(  # type: ignore[misc]
            q4, k4, v4, dropout_p=0.0, softmax_scale=d_head**-0.5
        )
        return context.reshape(b, s, n_heads * d_head)  # type: ignore[union-attr]
    b, s, _ = q.shape
    q = q.view(b, s, n_heads, -1).transpose(1, 2)
    k = k.view(b, s, n_heads, -1).transpose(1, 2)
    v = v.view(b, s, n_heads, -1).transpose(1, 2)
    if seq_id is not None:
        mask = (seq_id.unsqueeze(-1) == seq_id.unsqueeze(-2)).unsqueeze(1)
        context = F.scaled_dot_product_attention(q, k, v, mask)
    else:
        context = F.scaled_dot_product_attention(q, k, v)
    _, h, _, d_out = context.shape
    return context.transpose(1, 2).reshape(b, s, h * d_out)


def _masked_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, n_heads: int, mask: torch.Tensor | None) -> torch.Tensor:
    """:func:`_scaled_dot_product_attention` for the forward of a stack, with a chain mask built by the caller (once per stack, not per block; ``None``: one chain)."""
    b, s, _ = q.shape
    q = q.view(b, s, n_heads, -1).transpose(1, 2)
    k = k.view(b, s, n_heads, -1).transpose(1, 2)
    v = v.view(b, s, n_heads, -1).transpose(1, 2)
    context = F.scaled_dot_product_attention(q, k, v, mask)
    _, h, _, d_out = context.shape
    return context.transpose(1, 2).reshape(b, s, h * d_out)


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention with QK LayerNorm and RoPE.

    Args:
        d_model: Model hidden dimension.
        n_heads: Number of attention heads.
        bias: Whether to use bias in linear layers.
        qk_layernorm: Whether to apply LayerNorm to queries and keys before
            computing attention scores.
    """

    def __init__(
        self, d_model: int, n_heads: int, bias: bool = False, qk_layernorm: bool = True
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        assert not bias, "ESMC was trained with bias=False; bias=True not supported"
        self.layernorm_qkv = _make_attn_layernorm_qkv(d_model, bias)
        self.out_proj = _make_attn_out_proj(d_model, bias)

        if qk_layernorm:
            self.q_ln = nn.LayerNorm(d_model, bias=bias)
            self.k_ln = nn.LayerNorm(d_model, bias=bias)
        else:
            self.q_ln = nn.Identity()
            self.k_ln = nn.Identity()

        self.rotary = RotaryEmbedding(d_model // n_heads)

    def _apply_rotary(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = q.unflatten(-1, (self.n_heads, self.d_head))
        k = k.unflatten(-1, (self.n_heads, self.d_head))
        q, k = self.rotary(q, k)
        q = q.flatten(-2, -1)
        k = k.flatten(-2, -1)
        return q, k

    def forward(
        self,
        x: torch.Tensor,
        seq_id: torch.Tensor | None,
        output_attentions: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return ``(context, attn_weights)``.

        ``attn_weights`` is ``None`` unless ``output_attentions=True`` — the
        fused SDPA backends (xformers, flash-attn 2, ``F.scaled_dot_product_attention``)
        don't expose attention probabilities, so capturing them forces a
        materialized ``softmax(Q @ K.T / sqrt(d)) @ V`` path with shape
        ``(B, H, L, L)``.
        """
        qkv = self.layernorm_qkv(x)
        q, k, v = torch.chunk(qkv, 3, dim=-1)
        q = self.q_ln(q).to(q.dtype)
        k = self.k_ln(k).to(q.dtype)
        q, k = self._apply_rotary(q, k)

        b, s, _ = q.shape

        if output_attentions:
            # Manual SDPA so attention probabilities are observable.
            q4 = q.view(b, s, self.n_heads, self.d_head).transpose(1, 2)
            k4 = k.view(b, s, self.n_heads, self.d_head).transpose(1, 2)
            v4 = v.view(b, s, self.n_heads, self.d_head).transpose(1, 2)
            scale = self.d_head**-0.5
            attn_scores = (q4 @ k4.transpose(-2, -1)) * scale
            if seq_id is not None:
                mask = (seq_id.unsqueeze(-1) == seq_id.unsqueeze(-2)).unsqueeze(1)
                attn_scores = attn_scores.masked_fill(~mask, float("-inf"))
            attn_weights = torch.softmax(attn_scores, dim=-1)
            context = (attn_weights @ v4).transpose(1, 2).reshape(b, s, -1)
            return self.out_proj(context), attn_weights

        context = _scaled_dot_product_attention(
            q, k, v, n_heads=self.n_heads, d_head=self.d_head, seq_id=seq_id
        )
        return self.out_proj(context), None


# ---------------------------------------------------------------------------
# Transformer blocks
# ---------------------------------------------------------------------------


class UnifiedTransformerBlock(nn.Module):
    """Single transformer block: pre-norm attention + pre-norm FFN with residual scaling.

    Args:
        d_model: Hidden dimension.
        n_heads: Number of attention heads.
        bias: Whether linear layers include bias terms.
        expansion_ratio: Hidden-dim expansion ratio for the FFN.
        residue_scaling_factor: Scales residual connections to stabilise deep
            networks (``1 / sqrt(n_layers / 36)`` is the ESM3 scheme).
        qk_layernorm: Whether to apply QK LayerNorm in attention.
        ffn_type: Feed-forward activation: ``"swiglu"`` or ``"gelu"``.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        bias: bool = False,
        expansion_ratio: float = 4.0,
        residue_scaling_factor: float = 1.0,
        qk_layernorm: bool = True,
        ffn_type: str = "swiglu",
    ):
        super().__init__()

        self.attn = MultiHeadAttention(
            d_model, n_heads, bias=bias, qk_layernorm=qk_layernorm
        )

        if ffn_type == "swiglu":
            self.ffn = _swiglu_ln_ffn(d_model, expansion_ratio, bias)
        elif ffn_type == "gelu":
            self.ffn = _gelu_ln_ffn(d_model, expansion_ratio, bias)
        else:
            raise ValueError(
                f"Unknown ffn_type: {ffn_type!r}. Choose 'swiglu' or 'gelu'."
            )

        self.scaling_factor = residue_scaling_factor

    def forward(
        self,
        x: torch.Tensor,
        sequence_id: torch.Tensor | None,
        output_attentions: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Args:
            x: ``(batch, seq_len, d_model)``
            sequence_id: ``(batch, seq_len)`` integer chain-ID tensor used to
                restrict attention to tokens within the same chain (``-1`` marks
                padding). ``None`` skips chain-aware masking (fast path).
            output_attentions: When ``True``, returns the per-head attention
                weights for this block alongside the residual output.

        Returns:
            ``(output, attn_weights_or_None)``.  Shape of ``output`` is
            ``(batch, seq_len, d_model)``; ``attn_weights`` shape is
            ``(batch, num_heads, seq_len, seq_len)`` or ``None``.
        """
        attn_out, attn_weights = self.attn(
            x, sequence_id, output_attentions=output_attentions
        )
        x = x + attn_out / self.scaling_factor
        x = x + self.ffn(x) / self.scaling_factor
        return x, attn_weights


#: ``True``: a stack run for its INPUT gradient (frozen weights, bf16 stream: the masked-LM gradient of a design run) takes the engine's block glue --
#: residual add + LayerNorm, QK norm + rotary, SwiGLU, each one launch forward and backward (``design_glue``) -- between the block's four GEMMs and the
#: attention. ``False`` (or ``runtime.off=esmcblock``): the torch statements (a same-process A/B switch).
FUSED_BLOCK = "esmcblock" not in get_config().runtime.off

#: ``True``: the folding tower (no gradient, bf16 stream, fp32 LayerNorm values, chain mask, hidden states collected) takes the same block glue in its
#: forward. ``False`` (or ``runtime.off=esmctower``): the module statements.
FUSED_FOLD_TOWER = "esmctower" not in get_config().runtime.off


def _norm_layout(module: nn.Module, *weights: str) -> bool:
    """A LayerNorm + projection(s) block of the pure-torch layout: the torch fallback itself, or the tower's fp32-norm copy of it (same parameter names)."""
    return all(hasattr(module, name) for name in ("layer_norm_weight", "layer_norm_bias", "eps", *weights)) and not isinstance(module, nn.LayerNorm)


class _PrefixLinear(torch.autograd.Function):
    """``F.linear`` of a ``[B, L, K]`` stream whose input gradient is wanted for the first ``keep`` sequences only (frozen weight): the backward GEMM runs on
    those rows and the rest of the gradient is zero, so a batch that carries a forward-only sequence beside the differentiated ones costs no extra backward GEMM."""

    
    def forward(ctx, x, weight, keep):
        ctx.save_for_backward(weight)
        ctx.keep = keep
        return F.linear(x, weight)

    
    def backward(ctx, grad):
        (weight,) = ctx.saved_tensors
        keep = ctx.keep
        dx = grad.new_empty(*grad.shape[:-1], weight.shape[1])
        head = grad[:keep].reshape(-1, grad.shape[-1])
        torch.mm(head, weight, out=dx[:keep].view(-1, weight.shape[1]))
        dx[keep:].zero_()
        return dx, None, None


def _prefix_linear(x: torch.Tensor, weight: torch.Tensor, keep: int) -> torch.Tensor:
    return _PrefixLinear.apply(x, weight, keep)


class TransformerStack(nn.Module):
    """Stack of :class:`UnifiedTransformerBlock` layers with a final LayerNorm.

    Args:
        d_model: Hidden dimension.
        n_heads: Number of attention heads.
        n_layers: Number of transformer blocks.
        scale_residue: When ``True`` apply ESM3 residue scaling
            ``sqrt(n_layers / 36)`` to each block.
        bias: Bias flag forwarded to every sub-module.
        qk_layernorm: QK LayerNorm flag forwarded to every block.
        ffn_type: FFN activation type (``"swiglu"`` or ``"gelu"``).
        expansion_ratio: FFN expansion ratio.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_layers: int,
        scale_residue: bool = True,
        bias: bool = False,
        qk_layernorm: bool = True,
        ffn_type: str = "swiglu",
        expansion_ratio: float = 8 / 3,
    ):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                UnifiedTransformerBlock(
                    d_model,
                    n_heads,
                    residue_scaling_factor=math.sqrt(n_layers / 36)
                    if scale_residue
                    else 1.0,
                    expansion_ratio=expansion_ratio,
                    bias=bias,
                    qk_layernorm=qk_layernorm,
                    ffn_type=ffn_type,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model, bias=False)

    def _fused_serves(self, x: torch.Tensor, *, forward_only: bool = False) -> bool:
        """Whether the block glue serves this call: a bf16 CUDA stream that requires a gradient (or, with ``forward_only``, one that does not and is not
        differentiated: the folding tower), every block of the pure-torch layout (no Transformer Engine, no flash-attention rotary / variant; the
        LayerNorm values may be fp32, as the tower keeps them), and no parameter that needs a gradient (the glue computes the input gradient only)."""
        if (
            x.dim() != 3
            or x.dtype != torch.bfloat16
            or (x.requires_grad and torch.is_grad_enabled()) == forward_only
            or _te_available
            or _flash_attn_rotary_available
        ):
            return False
        try:
            from foldjet_engine.kernels import design_glue
        except ImportError:
            return False
        if not design_glue.esmc_block_supported(x, x.shape[-1]):
            return False
        for block in self.blocks:
            attn = block.attn
            if (
                type(attn) is not MultiHeadAttention
                or not _norm_layout(attn.layernorm_qkv, "weight")
                or not _norm_layout(block.ffn, "fc1_weight", "fc2_weight")
                or not isinstance(attn.q_ln, nn.LayerNorm)
                or not isinstance(attn.k_ln, nn.LayerNorm)
                or attn.rotary.interleaved
                or attn.rotary.scale is not None
                or attn.d_head % 2
                or any(p.requires_grad for p in block.parameters())
                or attn.layernorm_qkv.weight.dtype != torch.bfloat16
                or block.ffn.fc1_weight.dtype != torch.bfloat16
                or attn.q_ln.bias is not None
                or attn.q_ln.weight.dtype != attn.k_ln.weight.dtype
                or attn.q_ln.eps != attn.k_ln.eps
            ):
                return False
        return not any(p.requires_grad for p in self.norm.parameters())

    def _forward_fused(
        self, x: torch.Tensor, sequence_id: torch.Tensor | None = None, collect: tuple[int, ...] = (), grad_batch: int | None = None
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """The blocks of :meth:`forward` for an input gradient (or, with ``collect`` / ``sequence_id``, for the folding tower's forward): the same statements,
        with the casts / LayerNorms / residual adds / QK norm + rotary / SwiGLU around each GEMM and the attention one engine launch each (and their
        backwards). Returns ``(x, collected)``: the stream entering each block listed in ``collect``; the chain mask of ``sequence_id`` is built once, not per block."""
        mask = None
        if sequence_id is not None:  # additive (0 / -inf, the stream's dtype): the bool mask would be converted by a `where` launch in every block
            same = (sequence_id.unsqueeze(-1) == sequence_id.unsqueeze(-2)).unsqueeze(1)
            mask = torch.zeros(same.shape, dtype=x.dtype, device=x.device).masked_fill_(~same, float("-inf"))
        collected: list[torch.Tensor] = []
        # the first ``grad_batch`` sequences of the batch are the ones a gradient is taken for: the GEMMs of the backward run on those rows only
        linear = F.linear if grad_batch is None else functools.partial(_prefix_linear, keep=grad_batch)
        from foldjet_engine.kernels import design_glue

        batch, length, width = x.shape
        blocks = self.blocks
        first = blocks[0].attn.layernorm_qkv
        xn = design_glue.esmc_ln(x, first.layer_norm_weight, first.layer_norm_bias, first.eps)
        for index, block in enumerate(blocks):
            if index in collect:
                collected.append(x)
            attn, ffn = block.attn, block.ffn
            qkv = linear(xn, attn.layernorm_qkv.weight)
            rotary = attn.rotary
            rotary._update_cos_sin_cache(length, device=x.device, dtype=x.dtype)
            q, k, v = design_glue.esmc_qk_rope(
                qkv.view(batch * length, 3 * width),
                attn.q_ln.weight,
                attn.k_ln.weight,
                rotary._cos_cached[:length],
                rotary._sin_cached[:length],
                batch,
                length,
                attn.d_head,
                attn.q_ln.eps,
            )
            if mask is not None:
                context = _masked_attention(q, k, v, attn.n_heads, mask)
            else:
                context = _scaled_dot_product_attention(q, k, v, n_heads=attn.n_heads, d_head=attn.d_head, seq_id=None)
            x, xn = design_glue.esmc_add_ln(x, linear(context, attn.out_proj.weight), ffn.layer_norm_weight, ffn.layer_norm_bias, block.scaling_factor, ffn.eps)
            hidden = design_glue.esmc_swiglu(linear(xn, ffn.fc1_weight))
            update = linear(hidden, ffn.fc2_weight)
            if index + 1 < len(blocks):
                following = blocks[index + 1].attn.layernorm_qkv
                x, xn = design_glue.esmc_add_ln(x, update, following.layer_norm_weight, following.layer_norm_bias, block.scaling_factor, following.eps)
            else:
                x = x + update / block.scaling_factor
        return x, collected

    def forward(
        self,
        x: torch.Tensor,
        sequence_id: torch.Tensor | None = None,
        layers_to_collect: list[int] | None = None,
        output_attentions: bool = False,
        grad_batch: int | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        tuple[torch.Tensor, ...],
        tuple[torch.Tensor, ...] | None,
    ]:
        """Run the full transformer stack.

        Args:
            x: ``(batch, seq_len, d_model)``
            sequence_id: Optional chain-id tensor forwarded to each block.
            layers_to_collect: Layer indices (0-based pre-block inputs plus
                ``n_layers`` for the post-norm output) whose hidden states
                should be returned.
            output_attentions: When ``True``, collects the per-block attention
                weights and returns them as the fourth tuple element.

        Returns:
            ``(post_norm, pre_norm, hidden_states, attentions)`` where
            ``hidden_states`` is a (possibly empty) tuple of tensors and
            ``attentions`` is a tuple of per-block ``(B, H, L, L)`` tensors
            or ``None`` when ``output_attentions`` is ``False``.
        """
        if layers_to_collect is None:
            layers_to_collect = []

        if (
            FUSED_BLOCK
            and not output_attentions
            and sequence_id is None
            and (not layers_to_collect or max(layers_to_collect) <= len(self.blocks))
            and self._fused_serves(x)
        ):
            x, collected = self._forward_fused(x, None, tuple(layers_to_collect), grad_batch)
            norm_x = self.norm(x)
            if len(self.blocks) in layers_to_collect:
                collected.append(norm_x)
            return norm_x, x, tuple(collected), None
        if (
            FUSED_FOLD_TOWER
            and not output_attentions
            and (not layers_to_collect or max(layers_to_collect) <= len(self.blocks))
            and self._fused_serves(x, forward_only=True)
        ):
            x, collected = self._forward_fused(x, sequence_id, tuple(layers_to_collect))
            norm_x = self.norm(x)
            if len(self.blocks) in layers_to_collect:
                collected.append(norm_x)
            return norm_x, x, tuple(collected), None

        collected: list[torch.Tensor] = []
        all_attentions: list[torch.Tensor] = []
        for layer_idx, block in enumerate(self.blocks):
            if layer_idx in layers_to_collect:
                collected.append(x)
            x, attn_weights = block(x, sequence_id, output_attentions=output_attentions)
            if output_attentions and attn_weights is not None:
                all_attentions.append(attn_weights)

        norm_x = self.norm(x)
        if len(self.blocks) in layers_to_collect:
            collected.append(norm_x)

        attentions = tuple(all_attentions) if output_attentions else None
        return norm_x, x, tuple(collected), attentions


# ---------------------------------------------------------------------------
# Base classes
# ---------------------------------------------------------------------------


class ESMCPreTrainedModel(nn.Module):
    """Base class for ESMC models: the config and the weight initialisation.

    Weights are loaded by
    :func:`foldjet.models.modules.language_model._load_esmc_weights`.
    """

    config_class = ESMCConfig
    base_model_prefix = "esmc"

    def __init__(self, config: ESMCConfig):
        super().__init__()
        self.config = config
        self._register_state_dict_hook(_drop_te_extra_state)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()


# ---------------------------------------------------------------------------
# Base encoder model
# ---------------------------------------------------------------------------


class ESMCModel(ESMCPreTrainedModel):
    """The bare ESMC encoder outputting raw hidden states.

    ESMC is a protein language model trained by EvolutionaryScale using a
    masked-token objective over amino acid sequences.  The architecture is a
    standard Transformer encoder with RoPE positional embeddings, QK LayerNorm,
    and SwiGLU feed-forward networks.

    Args:
        config: An :class:`ESMCConfig` instance.
    """

    def __init__(self, config: ESMCConfig):
        super().__init__(config)
        self.embed = nn.Embedding(config.vocab_size, config.d_model)
        self.transformer = TransformerStack(
            config.d_model,
            config.n_heads,
            config.n_layers,
        )
        self.apply(self._init_weights)

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        sequence_id: Optional[torch.Tensor] = None,
        output_hidden_states: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
    ) -> ESMCOutput:
        r"""
        sequence_id (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
            Integer chain-ID tensor for chain-aware attention masking. Tokens with the same
            non-negative integer value can attend to each other; tokens with different values
            cannot (cross-chain masking). Padding positions should be set to ``-1``.
            When provided, ``attention_mask`` is ignored.
        output_attentions (`bool`, *optional*):
            Whether to return the per-block attention weights of shape
            ``(batch_size, num_heads, sequence_length, sequence_length)``.
            Forces a manual-SDPA path inside :class:`MultiHeadAttention` so the
            attention probabilities are observable.
        """
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )

        layers_to_collect: list[int] = (
            list(range(self.config.n_layers + 1)) if output_hidden_states else []
        )

        if sequence_id is not None:
            trans_seq_id: torch.Tensor | None = sequence_id
        else:
            if attention_mask is None:
                attention_mask = input_ids != self.config.pad_token_id
            assert attention_mask is not None
            bool_mask = attention_mask.bool()
            # Fused SDPA fast path (xformers / flash) is correct only when the
            # mask is uniform; output_attentions forces the manual branch.
            if bool_mask.all() and not output_attentions:
                trans_seq_id = None
            else:
                trans_seq_id = bool_mask.to(torch.long) - 1

        x = self.embed(input_ids)
        last_hidden_state, _, collected, attentions = self.transformer(
            x,
            sequence_id=trans_seq_id,
            layers_to_collect=layers_to_collect,
            output_attentions=output_attentions,
        )

        return ESMCOutput(
            last_hidden_state=last_hidden_state,
            hidden_states=torch.stack(collected, dim=0) if collected else None,
            attentions=attentions,
        )


def _esmc_lm_head(
    d_model: int, output_dim: int, hidden_dim: int | None = None
) -> nn.Sequential:
    """Linear → GELU → LayerNorm → Linear projection head for masked LM."""
    hidden_dim = hidden_dim if hidden_dim is not None else d_model
    return nn.Sequential(
        nn.Linear(d_model, hidden_dim),
        nn.GELU(),
        nn.LayerNorm(hidden_dim),
        nn.Linear(hidden_dim, output_dim),
    )


@dataclass
class ESMCMaskedLMOutput:
    """``logits`` ``(batch, length, vocab_size)`` and the encoder's outputs (``loss`` with ``labels``)."""

    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    last_hidden_state: torch.Tensor | None = None
    hidden_states: torch.Tensor | None = None
    attentions: tuple[torch.Tensor, ...] | None = None


class ESMCForMaskedLM(ESMCPreTrainedModel):
    """ESMC with its masked language modelling head (design models read its logits).

    The head is Linear, GELU, LayerNorm, Linear to ``vocab_size``. The model is plain
    ``nn.Module`` like :class:`ESMCModel`; weights come from
    :func:`foldjet.models.modules.language_model.load_esmc_masked_lm`.
    """

    def __init__(self, config: ESMCConfig):
        super().__init__(config)
        self.esmc = ESMCModel(config)
        self.lm_head = _esmc_lm_head(config.d_model, config.vocab_size)
        self.apply(self._init_weights)

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head[-1]  # type: ignore[return-value]

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        sequence_id: Optional[torch.Tensor] = None,
        output_hidden_states: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> ESMCMaskedLMOutput:
        """Logits for every position; ``labels`` (``-100`` ignored) add the cross-entropy ``loss``."""
        encoder = self.esmc(
            input_ids=input_ids,
            attention_mask=attention_mask,
            sequence_id=sequence_id,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
        )
        logits = self.lm_head(encoder.last_hidden_state)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.config.vocab_size), labels.view(-1), ignore_index=-100
            )
        return ESMCMaskedLMOutput(
            loss=loss,
            logits=logits,
            last_hidden_state=encoder.last_hidden_state,
            hidden_states=encoder.hidden_states,
            attentions=encoder.attentions,
        )


__all__ = ["ESMCForMaskedLM", "ESMCModel", "ESMCPreTrainedModel"]
