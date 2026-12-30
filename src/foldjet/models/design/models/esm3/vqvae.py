"""ESM3's structure tokenizer: the VQ-VAE encoder (backbone -> 4096-code tokens) and decoder (tokens -> backbone).

Both are fp32, as the release runs them. Parameter names are those of
``esm.models.vqvae.StructureTokenEncoder`` / ``StructureTokenDecoder``
(``esm3_structure_encoder_v0.pth`` / ``esm3_structure_decoder_v0.pth``), ``strict``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from foldjet_engine.modules import LayerNorm, SwiGLUGate
from torch import nn

from foldjet.models.design.models.esm3 import constants as C
from foldjet.models.design.models.esm3.frames import (
    backbone_from_frames,
    frames_from_backbone,
    graham_schmidt,
)
from foldjet.models.design.models.esm3.model import (
    GeometricReasoning,
    Transformer,
    swiglu_hidden,
)
from foldjet.models.design.shared.loading import read_state as mmap_read

_KNN = 16


class _GeometricBlock(nn.Module):
    """A block of geometric attention and a biased SwiGLU FFN (the encoder's ``UnifiedTransformerBlock``)."""

    def __init__(self, d_model: int, v_heads: int) -> None:
        super().__init__()
        self.geom_attn = GeometricReasoning(d_model, v_heads, bias=True)
        hidden = swiglu_hidden(4, d_model)
        self.ffn = nn.Sequential(
            LayerNorm(d_model),
            nn.Linear(d_model, hidden * 2, bias=True),
            SwiGLUGate(hidden),
            nn.Linear(hidden, d_model, bias=True),
        )

    def forward(self, x: torch.Tensor, frames) -> torch.Tensor:
        x = x + self.geom_attn(x, *frames)
        return x + self.ffn(x)


class _GeometricStack(nn.Module):
    def __init__(self, d_model: int, v_heads: int, n_layers: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            _GeometricBlock(d_model, v_heads) for _ in range(n_layers)
        )

    def forward(self, x: torch.Tensor, frames) -> torch.Tensor:
        for block in self.blocks:
            x = block(x, frames)
        return x


class _RelativePosition(nn.Module):
    def __init__(self, bins: int, dim: int) -> None:
        super().__init__()
        self.bins = bins
        self.embedding = nn.Embedding(2 * bins + 2, dim)

    def forward(self, query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        diff = (key - query[:, None]).clamp(-self.bins, self.bins) + self.bins + 1
        return self.embedding(diff)


class _EMACodebook(nn.Module):
    """The codebook, as it is used at inference: a nearest-code lookup."""

    def __init__(self, n_codes: int, dim: int) -> None:
        super().__init__()
        self.register_buffer("embeddings", torch.zeros(n_codes, dim))
        self.register_buffer("N", torch.zeros(n_codes))
        self.register_buffer("z_avg", torch.zeros(n_codes, dim))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        flat = z.reshape(-1, z.shape[-1])
        distances = (
            (flat**2).sum(1, keepdim=True)
            - 2 * flat @ self.embeddings.t()
            + (self.embeddings.t() ** 2).sum(0, keepdim=True)
        )
        return distances.argmin(1).reshape(z.shape[:-1])


def _neighbours(ca: torch.Tensor, valid: torch.Tensor, knn: int) -> torch.Tensor:
    """The ``knn`` nearest residues of each (by CA, then by sequence distance where a coordinate is missing), ``[B, L, knn]``."""
    length = ca.shape[-2]
    ca = ca.masked_fill(~valid[..., None], 0.0)
    pair_missing = ~(valid[..., None, :] & valid[..., :, None])
    dists = (ca.unsqueeze(-2) - ca.unsqueeze(-3)).norm(dim=-1)
    arange = torch.arange(length, device=ca.device)
    seq_dists = (arange.unsqueeze(-1) - arange.unsqueeze(-2)).abs().to(dists.dtype)
    ordered = (seq_dists * 1e2 + 1e6).where(pair_missing, dists)
    return ordered.sort(dim=-1, descending=False, stable=True).indices[
        ..., : min(knn, length)
    ]


class StructureEncoder(nn.Module):
    """Backbone (N, CA, C) -> structure tokens: local neighbourhoods through two geometric blocks, then the nearest code."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        v_heads: int,
        n_layers: int,
        d_out: int,
        n_codes: int,
    ) -> None:
        super().__init__()
        del n_heads  # one, and unused: the blocks are geometric only
        self.transformer = _GeometricStack(d_model, v_heads, n_layers)
        self.pre_vq_proj = nn.Linear(d_model, d_out)
        self.codebook = _EMACodebook(n_codes, d_out)
        self.relative_positional_embedding = _RelativePosition(32, d_model)

    @torch.no_grad()
    def encode(self, coords: torch.Tensor, residue_index: torch.Tensor) -> torch.Tensor:
        """Tokens ``[B, L]`` (int64) of ``[B, L, >=3, 3]`` coordinates (N, CA, C first) and ``[B, L]`` residue numbers."""
        coords = coords[..., :3, :].float()
        rot, trans, valid = frames_from_backbone(coords)
        batch, length = valid.shape
        edges = _neighbours(
            coords[..., 1, :].masked_fill(~valid[..., None], 0.0), valid, _KNN
        )  # [B, L, E]
        count = edges.shape[-1]

        def gather(t: torch.Tensor) -> torch.Tensor:
            """``t [B, L, ...]`` at ``edges`` -> ``[B * L, E, ...]``."""
            index = edges.reshape(batch, length * count, *([1] * (t.dim() - 2))).expand(
                -1, -1, *t.shape[2:]
            )
            return t.gather(1, index).reshape(batch * length, count, *t.shape[2:])

        frames = (gather(rot), gather(trans), gather(valid))
        res = gather(residue_index)
        z = self.relative_positional_embedding(res[:, 0], res)
        z = self.transformer(z, frames).reshape(batch, length, count, -1)[:, :, 0]
        z = self.pre_vq_proj(z.masked_fill(~valid[..., None], 0.0))
        return self.codebook(z)


class _PairwisePae(nn.Module):
    """``PairwisePredictionHead``; only the predicted-aligned-error slice of its output is read."""

    def __init__(
        self, input_dim: int, downproject_dim: int, hidden_dim: int, n_bins: int
    ) -> None:
        super().__init__()
        self.downproject = nn.Linear(input_dim, downproject_dim, bias=False)
        self.linear1 = nn.Linear(downproject_dim, hidden_dim, bias=False)
        self.activation_fn = nn.GELU()
        self.norm = LayerNorm(hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, n_bins, bias=False)

    def pae_logits(self, x: torch.Tensor, bins: int) -> torch.Tensor:
        q, k = self.downproject(x).chunk(2, dim=-1)
        prod = q[:, None, :, :] * k[:, :, None, :]
        diff = q[:, None, :, :] - k[:, :, None, :]
        h = self.norm(self.activation_fn(self.linear1(torch.cat([prod, diff], dim=-1))))
        return F.linear(h, self.linear2.weight[-bins:])


class _Regression(nn.Module):
    def __init__(self, embed_dim: int, output_dim: int) -> None:
        super().__init__()
        self.dense = nn.Linear(embed_dim, embed_dim)
        self.activation_fn = nn.GELU()
        self.norm = LayerNorm(embed_dim)
        self.output = nn.Linear(embed_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(self.norm(self.activation_fn(self.dense(x))))


class _Dim6RotHead(nn.Module):
    """``Dim6RotStructureHead``: a frame per residue from two Gram-Schmidt'd vectors and a translation."""

    def __init__(self, input_dim: int, trans_scale_factor: float = 10) -> None:
        super().__init__()
        self.ffn1 = nn.Linear(input_dim, input_dim)
        self.activation_fn = nn.GELU()
        self.norm = LayerNorm(input_dim)
        self.proj = nn.Linear(input_dim, 9 + 7 * 2)
        self.trans_scale_factor = trans_scale_factor

    def forward(self, x: torch.Tensor):
        x = self.norm(self.activation_fn(self.ffn1(x)))
        trans, a, b, _ = self.proj(x).split([3, 3, 3, 14], dim=-1)
        trans = trans * self.trans_scale_factor
        a = a / (a.norm(dim=-1, keepdim=True) + 1e-5)
        b = b / (b.norm(dim=-1, keepdim=True) + 1e-5)
        return graham_schmidt(a + trans, trans, b + trans)  # (rot, trans)


def _pae_bin_centers(
    max_bin: float, num_bins: int, device: torch.device
) -> torch.Tensor:
    bins = torch.linspace(0, max_bin, steps=num_bins - 1, device=device)
    step = max_bin / (num_bins - 2)
    centers = bins + step / 2
    return torch.cat([centers, (centers[-1] + step).unsqueeze(-1)], dim=0)


class StructureDecoder(nn.Module):
    """Structure tokens (BOS ... EOS) -> backbone, pLDDT, predicted aligned error and pTM."""

    def __init__(self, d_model: int, n_heads: int, n_layers: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(C.CODEBOOK + 5, d_model)
        self.decoder_stack = Transformer(
            d_model, n_heads, 1, n_layers, n_layers_geom=0, scale_residue=False
        )
        self.affine_output_projection = _Dim6RotHead(d_model, 10)
        bins = [64, C.VQVAE_DIRECTION_LOSS_BINS * 6, C.VQVAE_PAE_BINS]
        self.pairwise_classification_head = _PairwisePae(d_model, 128, 128, sum(bins))
        self.plddt_head = _Regression(d_model, C.VQVAE_PLDDT_BINS)

    @torch.no_grad()
    def decode(self, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        """``tokens [B, L]`` with BOS first and EOS last -> ``bb_pred [B, L, 3, 3]``, ``plddt`` (0..1), ``ptm``, ``predicted_aligned_error``."""
        length = tokens.shape[1]
        rope = self._rope(length, tokens.device)
        x = self.decoder_stack(self.embed(tokens), rope, None, None)
        rot, trans = self.affine_output_projection(x)
        bb_pred = backbone_from_frames(rot, trans)

        special = tokens >= C.CODEBOOK
        aa_mask = ~special
        pae_logits = self.pairwise_classification_head.pae_logits(x, C.VQVAE_PAE_BINS)
        square = aa_mask[:, :, None] & aa_mask[:, None, :]
        probs = pae_logits.masked_fill(
            ~square.unsqueeze(-1), torch.finfo(pae_logits.dtype).min
        ).softmax(dim=-1)
        centers = _pae_bin_centers(C.VQVAE_MAX_PAE_BIN, C.VQVAE_PAE_BINS, x.device)
        pae = (probs * centers).sum(-1)
        seqlens = aa_mask.sum(-1, keepdim=True)
        d0 = 1.24 * (seqlens.clamp_min(19) - 15) ** (1 / 3) - 1.8
        f_d = 1.0 / (1 + (centers / d0.unsqueeze(-1)) ** 2)
        per_pair = (probs * f_d.unsqueeze(-2)).sum(-1)
        weight = square.expand_as(per_pair).to(per_pair.dtype)
        ptm = ((weight * per_pair).sum(-1) / (1e-10 + weight.sum(-1))).max(-1).values

        edges = torch.linspace(
            0, 1, C.VQVAE_PLDDT_BINS + 1, device=x.device, dtype=x.dtype
        )
        plddt = self.plddt_head(x).softmax(-1) @ ((edges[:-1] + edges[1:]) / 2)
        return {
            "bb_pred": bb_pred,
            "plddt": plddt,
            "ptm": ptm,
            "predicted_aligned_error": pae,
        }

    def _rope(self, length: int, device: torch.device):
        from foldjet.models.design.models.esm3.model import rotary_tables

        head_dim = self.embed.embedding_dim // self.decoder_stack.blocks[0].attn.n_heads
        return rotary_tables(length, head_dim, device)


def read_state(path: str) -> dict[str, torch.Tensor]:
    """Return the checkpoint on the host, memory-mapped.

    There is no second host copy, and it is safe to call from a thread while the card
    is busy.
    """
    return mmap_read(path)


def _load(
    make,
    path: str,
    device: torch.device | str,
    state: dict | None = None,
) -> nn.Module:
    """Return the network built on ``device`` with the checkpoint as stored, in fp32.

    There is no host initialisation; the checkpoint is copied as stored and widened
    to fp32 on the card.
    """
    state = read_state(path) if state is None else state
    with torch.device(device):
        model = make()
    model.load_state_dict(
        {
            k: v.to(device).float() if v.is_floating_point() else v.to(device)
            for k, v in state.items()
        },
        strict=True,
    )
    return model.eval().requires_grad_(requires_grad=False)


def load_encoder(
    path: str, device: torch.device | str, state: dict | None = None
) -> StructureEncoder:
    """Load the structure encoder from the checkpoint at ``path``."""
    return _load(lambda: StructureEncoder(**C.ENCODER_CONFIG), path, device, state)  # type: ignore[return-value]


def load_decoder(
    path: str, device: torch.device | str, state: dict | None = None
) -> StructureDecoder:
    """Load the structure decoder from the checkpoint at ``path``."""
    return _load(lambda: StructureDecoder(**C.DECODER_CONFIG), path, device, state)  # type: ignore[return-value]
