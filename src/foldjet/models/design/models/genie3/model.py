"""The Genie 3 (``v1``) and Genie 2 (``legacy``) denoiser, on the engine's AlphaFold-family modules.

One network, two variants (``Genie3Config.variant``): a per-token single representation and a pair representation are built from the
noisy Calpha frames, refined by a latent stack, and an IPA structure module turns them into the denoised positions::

    frames        Frenet frame of every token from its neighbours' noisy positions               (geometry below)
    single        Linear(sinusoids of token / residue index, chain, timestep, masks)
    pair          outer sum of the single + relative position + binned distance and orientation of the noisy frames
    latent        v1: 5 blocks of [reduced IPA + transition on the single, single -> pair, TriMul out / in, pair transition] over the
                  tokens and 10 global tokens;   legacy: 5 blocks of [TriMul out / in, pair transition]
    structure     8 x [IPA, LayerNorm, transition, LayerNorm, frame update]          -> the frames' translations

What is the engine's: the structure module's IPA (:class:`foldjet_engine.modules.InvariantPointAttention`, ``scalar_bias``; its fused H100
path), the triangle multiplicative updates (:class:`TriangleMultiplicationAF2`), the pair transition (:class:`TransitionAF2`) and the
LayerNorms. What is this module's: the geometry (frames, quaternions, distance bins), the reduced IPA (attention with a pair bias and a
pair read-out, no points) and the wiring.

The pair quaternion of two frames is the leading eigenvector of a 4 x 4 matrix, which the release takes with ``torch.linalg.eigh``; it is
defined up to sign and the sign cuSOLVER returns is not a function of anything a kernel could reproduce (it differs between the CPU and
the GPU on half the matrices). ``quaternion_sign="canonical"`` (the default) takes the closed-form quaternion with ``w >= 0``;
``"eigh"`` calls the release's ``torch.linalg.eigh`` (not capturable in a CUDA graph; the reference for the comparison).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from foldjet_engine.kernels.ipa.cuda.fused import linear_splitk
from torch import nn

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["PAIR_QUANTUM", "Genie3Config", "Genie3Denoiser", "Static", "build_static"]

#: The engine's batched TriMul kernel takes ``n_global + n + tail`` in multiples of this many rows (planes of 16-byte rows: 8 bf16).
PAIR_QUANTUM = 8

INF = 1e5  # the release's additive attention mask


@dataclass(frozen=True)
class Genie3Config:
    """The architecture of a release (``generation/config/model/{v1,legacy}.py``)."""

    variant: str = "v1"  # "v1": Genie 3;  "legacy": Genie 2
    c_s: int = 384
    c_z: int = 128
    n_timestep: int = 1000
    max_n_res: int = 256
    max_n_chain: int = 4
    c_pos_emb: int = 256
    c_chain_emb: int = 64
    c_timestep_emb: int = 512
    n_latent: int = 5
    c_hidden_mul: int = 128
    pair_transition_n: int = 4
    n_head_latent: int = 12
    c_hidden_latent: int = 16
    n_global: int = 10
    n_structure: int = 8
    n_head: int = 12
    c_hidden_ipa: int = 16
    n_qk_point: int = 4
    n_v_point: int = 8
    max_relative_index: int = 32
    max_relative_chain: int = 2

    @property
    def legacy(self) -> bool:
        return self.variant == "legacy"

    @property
    def bins(self) -> tuple[float, float, int]:
        """The distance bins of the template feature: ``(lowest, highest, count)`` centres."""
        return (2.0, 20.0, 37) if self.legacy else (0.0, 32.0, 65)

    @property
    def timestep_columns(self) -> slice:
        """Where the timestep's sinusoids sit in the single input (after the token / residue index and chain encodings)."""
        start = (
            self.c_pos_emb + self.c_chain_emb
            if self.legacy
            else 2 * self.c_pos_emb + self.c_chain_emb
        )
        return slice(start, start + self.c_timestep_emb)

    @property
    def c_single_in(self) -> int:
        return 855 if self.legacy else 1158

    @classmethod
    def named(cls, variant: str) -> Genie3Config:
        if variant not in ("v1", "legacy"):
            msg = f"unknown Genie variant {variant!r}: v1 (Genie 3) or legacy (Genie 2)"
            raise ValueError(msg)
        return cls(variant=variant, n_global=0 if variant == "legacy" else 10)


# ---------------------------------------------------------------------------------------------------------------------- geometry
def sinusoidal(v: torch.Tensor, n: int, d: int) -> torch.Tensor:
    """The release's ``sinusoidal_encoding``: cos on the even channels and sin on the odd ones, ``v * pi / n ** (2 k / d)``."""
    k = torch.arange(1, d + 1, device=v.device)
    sin_div = n ** (2 * k / d)
    cos_div = n ** (2 * (k - 1) / d)
    sin_enc = torch.sin(v.unsqueeze(-1) * math.pi / sin_div)
    cos_enc = torch.cos(v.unsqueeze(-1) * math.pi / cos_div)
    enc = torch.zeros_like(sin_enc)
    enc[..., 0::2] = cos_enc[..., 0::2]
    enc[..., 1::2] = sin_enc[..., 1::2]
    return enc


def frenet_rotations(
    c: torch.Tensor, left: torch.Tensor, right: torch.Tensor, *, legacy: bool
) -> torch.Tensor:
    """Rotation matrices ``[..., 3, 3]`` with columns ``[T, B, N]`` of the frame centred on ``c`` with neighbours ``left`` and ``right``."""
    cl, cr = c - left, c - right
    if legacy:
        t = F.normalize(-cr, dim=-1)
        b = F.normalize(torch.linalg.cross(cl, -cr), dim=-1)
        n = F.normalize(torch.linalg.cross(b, t), dim=-1)
    else:
        t = F.normalize(cl, dim=-1)
        b = F.normalize(torch.linalg.cross(cl, cr), dim=-1)
        n = F.normalize(torch.linalg.cross(t, b), dim=-1)
    return torch.stack([t, b, n], dim=-1)


def rot_to_quat(r: torch.Tensor) -> torch.Tensor:
    """Unit quaternion ``(w, x, y, z)`` of rotation matrices ``[..., 3, 3]`` (Shepperd's branch on the largest of the four), ``w >= 0``."""
    m00, m01, m02 = r[..., 0, 0], r[..., 0, 1], r[..., 0, 2]
    m10, m11, m12 = r[..., 1, 0], r[..., 1, 1], r[..., 1, 2]
    m20, m21, m22 = r[..., 2, 0], r[..., 2, 1], r[..., 2, 2]
    qw, qx, qy, qz = (
        1 + m00 + m11 + m22,
        1 + m00 - m11 - m22,
        1 - m00 + m11 - m22,
        1 - m00 - m11 + m22,
    )
    cand = torch.stack(
        [
            torch.stack([qw, m21 - m12, m02 - m20, m10 - m01], -1),
            torch.stack([m21 - m12, qx, m01 + m10, m02 + m20], -1),
            torch.stack([m02 - m20, m01 + m10, qy, m12 + m21], -1),
            torch.stack([m10 - m01, m02 + m20, m12 + m21, qz], -1),
        ],
        dim=-2,
    )  # [..., 4, 4]: candidate k is 4 q_k q
    pick = torch.stack([qw, qx, qy, qz], -1).argmax(-1)
    q = cand.gather(-2, pick[..., None, None].expand(*pick.shape, 1, 4)).squeeze(-2)
    q = F.normalize(q, dim=-1)
    return torch.where(q[..., :1] < 0, -q, q)


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product of quaternions ``(w, x, y, z)``."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )


def pair_quaternion(
    rots: torch.Tensor, *, legacy: bool, sign: str = "canonical"
) -> torch.Tensor:
    """``[B, N, N, 4]``: the quaternion of ``R_j^T R_i`` (``R_j R_i`` for ``legacy``), pair ``(i, j)``.

    ``sign="canonical"``: ``w >= 0``. ``"eigh"``: the release's statement (leading eigenvector of the 4 x 4 matrix, cuSOLVER's sign).
    """
    if sign == "eigh":
        ri, rj = rots[:, :, None], rots[:, None, :]
        r = torch.matmul(rj, ri) if legacy else torch.matmul(rj.transpose(-2, -1), ri)
        xx, xy, xz = r[..., 0, 0], r[..., 0, 1], r[..., 0, 2]
        yx, yy, yz = r[..., 1, 0], r[..., 1, 1], r[..., 1, 2]
        zx, zy, zz = r[..., 2, 0], r[..., 2, 1], r[..., 2, 2]
        k = [
            [xx + yy + zz, zy - yz, xz - zx, yx - xy],
            [zy - yz, xx - yy - zz, xy + yx, xz + zx],
            [xz - zx, xy + yx, yy - xx - zz, yz + zy],
            [yx - xy, xz + zx, yz + zy, zz - xx - yy],
        ]
        k = (1.0 / 3.0) * torch.stack([torch.stack(t, dim=-1) for t in k], dim=-2)
        flat = k.reshape(-1, 4, 4)
        out = torch.cat(
            [
                torch.linalg.eigh(part)[1][..., -1]
                for part in torch.split(flat, 31291, dim=0)
            ],
            dim=0,
        )
        return out.reshape(*k.shape[:-2], 4)
    q = rot_to_quat(rots)
    qi, qj = q[:, :, None], q[:, None, :]
    conj = torch.cat([qj[..., :1], -qj[..., 1:]], -1)
    p = quat_mul(qj, qi) if legacy else quat_mul(conj, qi)
    return torch.where(p[..., :1] < 0, -p, p)


def quat_to_rot(q: torch.Tensor) -> torch.Tensor:
    """Rotation matrices ``[..., 3, 3]`` of quaternions ``(a, b, c, d)`` (not necessarily unit: the release's ``quat_to_rot`` is the quadratic form)."""
    a, b, c, d = q.unbind(-1)
    return torch.stack(
        [
            a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c),
            2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b),
            2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d,
        ],
        dim=-1,
    ).reshape(*q.shape[:-1], 3, 3)  # fmt: skip


def distance_bins(coords: torch.Tensor, lo: float, hi: float, n: int) -> torch.Tensor:
    """``[B, N, N]`` index of the bin centre nearest to ``|x_i - x_j|`` (the release's one-hot of ``argmin |d - v|``; ties go to the lower bin)."""
    diff = coords[:, :, None, :] - coords[:, None, :, :]
    d = (1e-10 + diff.square().sum(-1)) ** 0.5
    size = (hi - lo) / (n - 1)
    centres = lo + torch.arange(n, device=d.device) * size
    below = ((d - lo) / size).floor().clamp(0, n - 2).long()
    pick_above = (d - centres[below + 1]).abs() < (d - centres[below]).abs()
    return below + pick_above.long()


# ----------------------------------------------------------------------------------------------------------------------- inputs
@dataclass
class Static:
    """What a batch fixes for the whole run: its masks, frame indices and the parts of the single / pair inputs that do not depend on the
    noisy positions or the timestep. ``N`` is the padded token count.
    """

    token_mask: torch.Tensor  # [B, N] bool
    frame_c: torch.Tensor  # [B, N] long: the atoms the frame of each token is built on (centre / left / right)
    frame_l: torch.Tensor
    frame_r: torch.Tensor
    single: (
        torch.Tensor
    )  # [B, N, c_s]: the timestep-free part of the single input, before the mask
    pair: torch.Tensor  # [B, N, N, c_z]: relative position and the mask columns of the template, before the pair mask
    pair_mask: torch.Tensor  # [B, N, N] float


def unconditional_indices(
    length: int, n: int, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The release's frame indices of an unconditional chain of ``length`` Calpha tokens padded to ``n``: neighbours ``i - 1`` / ``i + 1``,
    the two ends borrowing the frame of their neighbour (the first token the frame of token 1, the last that of token ``length - 2``).
    """
    i = torch.arange(n, device=device)
    c, left, right = i.clone(), (i - 1).clamp(min=0), (i + 1).clamp(max=length - 1)
    c[0], left[0], right[0] = 1, 0, 2
    c[length - 1], left[length - 1], right[length - 1] = (
        length - 2,
        length - 3,
        length - 1,
    )
    inside = i < length
    zero = torch.zeros_like(i)
    return (
        torch.where(inside, c, zero),
        torch.where(inside, left, zero),
        torch.where(inside, right, zero),
    )


def build_static(
    model: Genie3Denoiser, lengths: list[int], n: int, device: torch.device | str
) -> Static:
    """Features of an unconditional batch (Calpha tokens, one chain, no conditioning) of the given lengths, padded to ``n`` tokens."""
    b = len(lengths)
    token_mask = torch.zeros(b, n, dtype=torch.bool, device=device)
    for row, length in enumerate(lengths):
        token_mask[row, :length] = True
    mask = token_mask.long()
    token_index = torch.arange(n, device=device)[None] * mask
    residue_index = (torch.arange(n, device=device)[None] + 1) * mask
    asym = torch.zeros(b, n, dtype=torch.long, device=device)
    idx = [unconditional_indices(length, n, device) for length in lengths]
    frame_c, frame_l, frame_r = (torch.stack([t[k] for t in idx]) for k in range(3))
    with torch.no_grad():
        single = model.single_static(token_index, residue_index, asym, mask)
        pair = model.pair_static(token_index, residue_index, asym, mask)
    pair_mask = (token_mask[:, :, None] & token_mask[:, None, :]).to(
        torch.get_default_dtype()
    )
    return Static(token_mask, frame_c, frame_l, frame_r, single, pair, pair_mask)


# ------------------------------------------------------------------------------------------------------------------------ modules
class ReducedIPA(nn.Module):
    """The latent stack's attention (the release's ``ReducedInvariantPointAttention``): scalar attention with a pair bias and a pair read-out, no points.

    ``a = softmax(q k / sqrt(2 c) + b(z) / sqrt(2) + mask)``; out = ``Linear([a v, sum_j a_ij z_ij])``.
    """

    def __init__(
        self,
        c_s: int,
        c_z: int,
        c_hidden: int,
        n_head: int,
        attention: nn.Module | None = None,
        engine: _Engine | None = None,
    ) -> None:
        super().__init__()
        self.c_hidden, self.n_head = c_hidden, n_head
        self.attention = (
            [attention] if attention is not None else None
        )  # the engine's fused attention (a list: not a submodule, it has no parameters)
        self.engine = [engine]  # for the A/B switch ``fused_rpa`` read at call time
        hc = c_hidden * n_head
        self.linear_q = nn.Linear(c_s, hc)
        self.linear_kv = nn.Linear(c_s, 2 * hc)
        self.linear_b = nn.Linear(c_z, n_head)
        self.linear_out = nn.Linear(n_head * (c_z + c_hidden), c_s)

    def _qkv(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The query and key / value Linears as one ``[3 H C, c_s]`` weight and bias (built once per parameter version)."""
        params = (
            self.linear_q.weight,
            self.linear_kv.weight,
            self.linear_q.bias,
            self.linear_kv.bias,
        )
        key = tuple((p.data_ptr(), p._version) for p in params)
        if getattr(self, "_qkv_key", None) != key:
            self._qkv_cache = (
                torch.cat([params[0], params[1]], 0).detach(),
                torch.cat([params[2], params[3]], 0).detach(),
            )
            self._qkv_key = key
        return self._qkv_cache

    def forward(
        self, s: torch.Tensor, z: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        b, n = s.shape[:2]
        if self.attention is not None and self.engine[0].fused_rpa:
            # the bias Linear, the softmax and both read-outs in ONE pass over the pair stream (the engine's ReducedPairAttention); the output Linear reads its concatenation
            hc = self.n_head * self.c_hidden
            if self.engine[0].fused_glue:
                # q and kv in ONE GEMM (cuBLAS fills the SMs better with 576 columns than with 192 + 384), the attention reads the two slices in place; the output Linear (K = 1728) as batched
                # GEMMs over K (one GEMM fills 84 of the 132 SMs)
                qkv = F.linear(s, *self._qkv())
                q, kv = qkv[..., :hc].view(b, n, self.n_head, -1), qkv[..., hc:]
                out = self.attention[0](
                    q, kv, z, self.linear_b.weight, self.linear_b.bias, mask.to(z.dtype)
                )
                return linear_splitk(
                    out.view(b * n, -1), self.linear_out.weight, self.linear_out.bias, 3
                ).view(b, n, -1)
            q = self.linear_q(s).view(b, n, self.n_head, -1)
            kv = self.linear_kv(
                s
            )  # [k (H, C) | v (H, C)]: the weight rows are laid out so at load
            return self.linear_out(
                self.attention[0](
                    q, kv, z, self.linear_b.weight, self.linear_b.bias, mask.to(z.dtype)
                )
            )
        q = self.linear_q(s).view(b, n, self.n_head, -1)
        k, v = (
            t.reshape(b, n, self.n_head, -1)
            for t in torch.split(self.linear_kv(s), self.n_head * self.c_hidden, dim=-1)
        )
        bias = self.linear_b(z).permute(0, 3, 1, 2)  # [B, H, N, N]
        a = (
            torch.einsum("bihc,bjhc->bhij", q, k) * math.sqrt(1.0 / (2 * self.c_hidden))
            + math.sqrt(1.0 / 2) * bias
        )
        m = mask.to(a.dtype)
        a = torch.softmax(
            a + INF * (m[:, None, :, None] * m[:, None, None, :] - 1), dim=-1
        )
        o = torch.einsum("bhij,bjhc->bihc", a, v).reshape(b, n, -1)
        o_pair = torch.matmul(a.permute(0, 2, 1, 3), z).reshape(
            b, n, -1
        )  # [B, N, H, N] @ [B, N, N, c_z]: sum_j a_ij z_ij
        return self.linear_out(torch.cat([o, o_pair], dim=-1))


class _Transition(nn.Module):
    """The single representation's transition (``StructureTransition``): residual MLP of ``n`` three-layer blocks, then LayerNorm."""

    def __init__(self, c: int) -> None:
        super().__init__()
        self.linear_1, self.linear_2, self.linear_3 = (
            nn.Linear(c, c),
            nn.Linear(c, c),
            nn.Linear(c, c),
        )
        self.layer_norm = nn.LayerNorm(c)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        h = self.linear_3(F.relu(self.linear_2(F.relu(self.linear_1(s)))))
        return self.layer_norm(s + h)


class LatentBlock(nn.Module):
    """One block of the v1 latent stack (``LatentTransformerBlock``); a legacy block is its pair half."""

    def __init__(self, cfg: Genie3Config, engine: _Engine) -> None:
        super().__init__()
        self.engine = engine
        c_s, c_z = cfg.c_s, cfg.c_z
        self.tri_out = engine.trimul(c_z, cfg.c_hidden_mul, outgoing=True)
        self.tri_in = engine.trimul(c_z, cfg.c_hidden_mul, outgoing=False)
        self.pair_transition = engine.transition(c_z, cfg.pair_transition_n)
        self.has_single = not cfg.legacy
        if self.has_single:
            self.ipa = ReducedIPA(
                c_s,
                c_z,
                cfg.c_hidden_latent,
                cfg.n_head_latent,
                engine.reduced_attention(),
                engine,
            )
            self.ipa_layer_norm = nn.LayerNorm(c_s)
            self.ipa_transition = _Transition(c_s)
            self.linear_pi = nn.Linear(c_s, c_z, bias=False)
            self.linear_pj = nn.Linear(c_s, c_z, bias=False)
            self.linear_p = nn.Linear(c_z, c_z, bias=False)

    def _pair_projections(self) -> tuple[torch.Tensor, torch.Tensor]:
        """``linear_p . linear_pi`` and ``linear_p . linear_pj`` (constants of the weights: built once per parameter version)."""
        params = (self.linear_p.weight, self.linear_pi.weight, self.linear_pj.weight)
        key = tuple((p.data_ptr(), p._version) for p in params)
        if getattr(self, "_pp_key", None) != key:
            self._pp_cache = (params[0] @ params[1], params[0] @ params[2])
            self._pp_key = key
        return self._pp_cache

    def forward(
        self,
        s: torch.Tensor | None,
        p: torch.Tensor,
        mask: torch.Tensor,
        pair_mask: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        pair_op = self.engine.pair_op
        cast = None  # the bf16 copy of the stream when the prologue already made it
        if self.has_single:
            assert s is not None
            s = self.ipa_layer_norm(s + self.ipa(s, p, mask))
            s = self.ipa_transition(s) * mask[..., None]
            # linear_p(linear_pi(s)_i + linear_pj(s)_j) is linear in the sum: two per-token projections and a broadcast add, not an N x N GEMM
            if self.engine.fused_glue:
                wl, wr = self._pair_projections()
            else:
                wl, wr = (
                    self.linear_p.weight @ self.linear_pi.weight,
                    self.linear_p.weight @ self.linear_pj.weight,
                )
            left, right = F.linear(s, wl), F.linear(s, wr)
            fused = (
                self.engine.pair_bf16
                and self.engine.pair_backend == "cuda"
                and self.engine.fused_stream
                and self.engine.fused_prologue
            )
            if fused:
                # ONE pass: the stream plus the broadcast sum of the two projections, and its bf16 copy for the first TriMul (the engine's PairPrologueCast)
                p, cast = self.engine.prologue(p, left, right)
            else:
                p = p + (left[:, :, None, :] + right[:, None, :, :])
        if (
            self.engine.pair_bf16
            and self.engine.pair_backend == "cuda"
            and self.engine.fused_stream
        ):
            # fp32 stream, bf16 operands: each update is added to the stream and the stream cast for the next operation in ONE pass (the engine's StreamAddCast)
            stream_add = self.engine.stream_add
            update = self.tri_out(
                p.to(torch.bfloat16) if cast is None else cast, mask, 0.0, False
            )
            p, cast = stream_add(p, update)
            update = self.tri_in(cast, mask, 0.0, False)
            p, cast = stream_add(p, update)
            update = self.pair_transition(cast, False)
            p, _ = stream_add(p, update, pair_mask > 0, False)
            # no ``* pair_mask``: a position of a padded token is read only through attention weights that are exactly 0 there (the -1e5 mask) and
            # the next block's own masked operations, so the valid positions do not depend on it
            return (
                (s, p * pair_mask[..., None]) if self.engine.reference_glue else (s, p)
            )
        p = p + pair_op(self.tri_out, p, mask, 0.0, False)
        p = p + pair_op(self.tri_in, p, mask, 0.0, False)
        p = p + pair_op(self.pair_transition, p, False) * pair_mask[..., None]
        return s, p * pair_mask[..., None]


class StructureLayer(nn.Module):
    """IPA, LayerNorm, transition, frame update (``StructureLayer``)."""

    def __init__(self, cfg: Genie3Config, engine: _Engine) -> None:
        super().__init__()
        self.ipa = engine.ipa(cfg)
        self.engine = [engine]  # for the A/B switch ``fused_frame`` read at call time
        self.frame_update = engine.frame_update()
        self.ipa_layer_norm = engine.layer_norm(cfg.c_s)
        self.transition = _Transition(cfg.c_s)
        self.transition.layer_norm = engine.layer_norm(cfg.c_s)
        self.bb_update = nn.Linear(cfg.c_s, 6)

    def forward(
        self,
        s: torch.Tensor,
        z: torch.Tensor,
        mask: torch.Tensor,
        rots: torch.Tensor,
        trans: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.ipa.inference_glue = (
            3 if self.engine[0].fused_glue else None
        )  # the engine's constant-parameter path: cached projection weights, the output projection as 3 GEMMs over K
        s = self.ipa_layer_norm(s + self.ipa(s, z, mask, rots, trans))
        s = self.transition(s)
        if self.frame_update is not None and self.engine[0].fused_frame:
            # the bb_update Linear, the unit quaternion and the frame composition in ONE kernel (the engine's BackboneFrameUpdate)
            new_rots, new_trans = self.frame_update(
                s, self.bb_update.weight, self.bb_update.bias, rots, trans
            )
            return s, new_rots, new_trans
        params = self.bb_update(s)
        quats, shift = params[..., :3], params[..., 3:]
        denom = torch.sqrt(quats.square().sum(-1) + 1)
        q = (
            torch.cat([torch.ones_like(quats[..., :1]), quats], dim=-1)
            / denom[..., None]
        )
        update = quat_to_rot(q)
        # frame.compose(update): (R, t) o (R', t') = (R R', R t' + t)
        new_trans = torch.einsum("bnij,bnj->bni", rots, shift) + trans
        return s, torch.matmul(rots, update), new_trans


class _Engine:
    """Which engine backend each part connects to (``cuda`` on an H100, the reference elsewhere) and how the parts are built."""

    def __init__(
        self,
        device: torch.device | str,
        precision: str = "fp32",
        *,
        reference: bool = False,
    ) -> None:
        dev = torch.device(device)
        h100 = (
            dev.type == "cuda"
            and torch.cuda.get_device_capability(dev) == (9, 0)
            and not reference
        )
        self.h100 = h100
        self.precision = precision
        self.ipa_backend = "cuda" if h100 else "pytorch"
        self.norm_backend = "cuda" if h100 else "pytorch"
        # the AF2 triangle / transition kernels take bf16 activations (the update is added to an fp32 stream, ``residual=False``); fp32 and
        # tf32 run the engine's reference statements (tf32: the pair stack's matmuls on TF32 tensor cores, the IPA's projections stay fp32)
        if precision not in ("fp32", "tf32", "bf16"):
            msg = f"precision {precision!r}: fp32, tf32 or bf16"
            raise ValueError(msg)
        self.pair_backend = "cuda" if h100 and precision == "bf16" else "pytorch"
        self.pair_bf16 = precision == "bf16"
        self.reference_glue = False  # True: the block ends with ``* pair_mask`` and the latent pair is handed over as a slice (the A/B reference of the lean glue)
        self.fused_stream = True  # False: the update, the add and the cast as separate torch ops (the A/B reference of the fused stream)
        self.fused_prologue = True  # False: the pair prologue (stream + projections, then the bf16 cast) as separate torch ops (the A/B reference of the fused prologue)
        self.fused_input = True  # False: the pair input (template term, broadcast sum, pair mask, pad) as separate torch ops (the A/B reference of the fused input)
        self.fused_rpa = True  # False: the reduced IPA's bias Linear, softmax and read-outs as separate torch ops (the A/B reference of the fused attention)
        self.fused_frame = True  # False: a structure layer's frame update as separate torch ops (the A/B reference of the fused frame update)
        self.fused_glue = True  # False: the latent attention's Linears and the structure IPA's output projection as the plain per-call GEMMs (the A/B reference of the GEMM glue)
        self.fused_geom = False  # OFF: the kernel quaternion matches the reference to 4e-7 on every pair, yet the model output moves 4e-3 rms (bf16 level) with it and 3e-5 with the reference quaternion - unexplained, so not enabled; False: the frames, quaternions and distance bins as separate torch ops (the A/B reference of the fused geometry)
        from foldjet_engine.modules.pair_input import TemplatePairInput
        from foldjet_engine.modules.pair_prologue import (
            PairPrologueCast,
        )
        from foldjet_engine.modules.stream import StreamAddCast

        self.stream_add = StreamAddCast(
            128, backend="cuda" if h100 and precision == "bf16" else "pytorch"
        )
        self.prologue = PairPrologueCast(
            128, backend="cuda" if h100 and precision == "bf16" else "pytorch"
        )
        self.pair_input = TemplatePairInput(
            128,
            n_bins=65,
            n_global=10,
            backend="cuda" if h100 and precision == "bf16" else "pytorch",
        )
        self.pair_geometry = None
        if h100 and precision == "bf16":
            from foldjet_engine.modules.pair_geometry import (
                PairGeometry,
            )

            self.pair_geometry = PairGeometry(0.0, 32.0, 65, backend="cuda")
        self.pair_tf32 = precision == "tf32"

    def pair_op(
        self, module: nn.Module, p: torch.Tensor, *args: object
    ) -> torch.Tensor:
        """``module(p, *args)``: the update of one pair-stack block, for the fp32 stream ``p`` (bf16 operands for the engine's kernels, TF32 for the reference's)."""
        if self.pair_bf16 and self.pair_backend == "cuda":
            return module(p.to(torch.bfloat16), *args).float()
        if self.pair_tf32:
            saved = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = True
            try:
                return module(p, *args)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = saved
        return module(p, *args)

    def frame_update(self) -> nn.Module | None:
        """The engine's fused frame update where the IPA runs its CUDA kernels (``fused_frame`` switches it off at call time), else None."""
        if not (self.h100 and self.ipa_backend == "cuda"):
            return None
        from foldjet_engine.modules.backbone_update import (
            BackboneFrameUpdate,
        )

        return BackboneFrameUpdate(384, backend="cuda")

    def reduced_attention(self) -> nn.Module | None:
        """The engine's fused reduced-IPA attention where the pair stack runs its CUDA kernels (``fused_rpa`` switches it off at call time), else None (the statements in :class:`ReducedIPA`)."""
        if not (self.pair_bf16 and self.pair_backend == "cuda"):
            return None
        from foldjet_engine.modules.reduced_pair_attention import (
            ReducedPairAttention,
        )

        return ReducedPairAttention(12, 16, 128, backend="cuda")

    def trimul(self, c_z: int, c_hidden: int, *, outgoing: bool) -> nn.Module:
        from foldjet_engine.modules.triangle import (
            TriangleMultiplicationAF2,
        )

        return TriangleMultiplicationAF2(
            c_z,
            d_hidden=c_hidden,
            outgoing=outgoing,
            p_drop=0.0,
            master_weights=True,
            backend=self.pair_backend,
        )

    def transition(self, c_z: int, n: int) -> nn.Module:
        from foldjet_engine.modules.transition import TransitionAF2

        return TransitionAF2(c_z, n, master_weights=True, backend=self.pair_backend)

    def ipa(self, cfg: Genie3Config) -> nn.Module:
        from foldjet_engine.modules.ipa import InvariantPointAttention

        return InvariantPointAttention(
            cfg.c_s, cfg.c_z, n_head=cfg.n_head, d_hidden=cfg.c_hidden_ipa, n_point_qk=cfg.n_qk_point, n_point_v=cfg.n_v_point,
            variant="multimer", scalar_bias=True, backend=self.ipa_backend,
        )  # fmt: skip

    def layer_norm(self, c: int) -> nn.Module:
        from foldjet_engine.modules.norm import LayerNorm

        return LayerNorm(c, backend=self.norm_backend)

    def backends(self) -> dict[str, str]:
        return {
            "InvariantPointAttention": self.ipa_backend,
            "TriangleMultiplicationAF2": self.pair_backend,
            "TransitionAF2": self.pair_backend,
            "LayerNorm": self.norm_backend,
        }


class Genie3Denoiser(nn.Module):
    """``forward(static, xl, timestep_index)`` -> the release's ``out["xl"]`` ``[B, N, 3]``: noisy Calpha positions in, denoised positions out."""

    def __init__(
        self,
        cfg: Genie3Config,
        device: torch.device | str = "cuda",
        precision: str = "fp32",
        quaternion_sign: str = "canonical",
        *,
        reference: bool = False,
    ) -> None:
        super().__init__()
        self.cfg, self.quaternion_sign = cfg, quaternion_sign
        self.engine = _Engine(device, precision, reference=reference)
        c_s, c_z = cfg.c_s, cfg.c_z
        self.single_linear = nn.Linear(cfg.c_single_in, c_s, bias=False)
        self.linear_zi = nn.Linear(c_s, c_z, bias=False)
        self.linear_zj = nn.Linear(c_s, c_z, bias=False)
        n_rel = 2 * cfg.max_relative_index + 2
        self.linear_relpos = nn.Linear(
            2 * n_rel + 1 + 2 * cfg.max_relative_chain + 2
            if not cfg.legacy
            else n_rel + 1,
            c_z,
            bias=False,
        )
        _lo, _hi, n_bins = cfg.bins
        self.linear_template = nn.Linear(
            n_bins + (6 if cfg.legacy else 8), c_z, bias=False
        )
        self.latent = nn.ModuleList(
            LatentBlock(cfg, self.engine) for _ in range(cfg.n_latent)
        )
        self.structure = nn.ModuleList(
            StructureLayer(cfg, self.engine) for _ in range(cfg.n_structure)
        )
        self.register_buffer(
            "ts_table", torch.zeros(cfg.n_timestep + 1, c_s), persistent=False
        )

    # -------------------------------------------------------------------------------------------------------- the single input
    def _single_features(
        self,
        token_index: torch.Tensor,
        residue_index: torch.Tensor,
        asym: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """The columns of the release's single input that do not depend on the timestep (the timestep's own sit at ``cfg.timestep_columns``, left out here).

        Unconditional Calpha tokens: ``gt_restype`` 0, ``atom_type`` CA, ``atom_symbol`` C, ``is_atomized`` 0, every conditioning mask 0.
        """
        cfg = self.cfg
        pos = sinusoidal(token_index, cfg.max_n_res, cfg.c_pos_emb)
        chain = sinusoidal(asym, cfg.max_n_chain, cfg.c_chain_emb)
        mf = mask.to(torch.get_default_dtype())[..., None]
        zeros = torch.zeros_like
        if cfg.legacy:
            before = [pos, chain]
            after = [
                zeros(mf).expand(*mf.shape[:-1], 20),
                zeros(mf),
                zeros(mf),
                zeros(mf),
            ]
        else:
            res = sinusoidal(residue_index, cfg.max_n_res, cfg.c_pos_emb)
            atom_type = torch.zeros(*mf.shape[:-1], 37, device=mf.device)
            atom_type[..., 1] = 1.0
            atom_symbol = torch.zeros(*mf.shape[:-1], 4, device=mf.device)
            atom_symbol[..., 1] = 1.0
            before = [pos, res, chain]
            after = [
                zeros(mf).expand(*mf.shape[:-1], 20),
                atom_type,
                atom_symbol,
                zeros(mf),
                mf,
                mf,
                mf,
                zeros(mf),
                zeros(mf),
                zeros(mf),
                zeros(mf),
                zeros(mf),
            ]
        return torch.cat([*before, *after], dim=-1)

    def single_static(
        self,
        token_index: torch.Tensor,
        residue_index: torch.Tensor,
        asym: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """``[B, N, c_s]``: the single input's timestep-free columns through their share of the projection."""
        static = self._single_features(token_index, residue_index, asym, mask)
        ts = self.cfg.timestep_columns
        w = self.single_linear.weight
        keep = torch.ones(w.shape[1], dtype=torch.bool, device=w.device)
        keep[ts] = False
        return F.linear(static, w[:, keep])

    def prepare(self) -> None:
        """The timestep's contribution to the single input for every timestep index: ``Linear_ts(sinusoid(k))``, ``k = 0 .. n_timestep``."""
        cfg = self.cfg
        ts = cfg.timestep_columns
        k = torch.arange(cfg.n_timestep + 1, device=self.single_linear.weight.device)
        emb = sinusoidal(k, cfg.n_timestep, cfg.c_timestep_emb)
        self.ts_table = F.linear(emb, self.single_linear.weight[:, ts]).contiguous()

    # --------------------------------------------------------------------------------------------------------- the pair input
    def pair_static(
        self,
        token_index: torch.Tensor,
        residue_index: torch.Tensor,
        asym: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """``[B, N, N, c_z]``: the relative-position term and the template's mask columns (``cond_*`` zero), both before the pair mask."""
        cfg = self.cfg
        same_chain = asym[:, :, None] == asym[:, None, :]
        k = cfg.max_relative_index
        n_bins = cfg.bins[2]
        if cfg.legacy:
            d = torch.where(
                same_chain,
                (token_index[:, :, None] - token_index[:, None, :] + k).clamp(0, 2 * k),
                torch.full_like(same_chain, 2 * k + 1, dtype=torch.long),
            )
            relpos = F.one_hot(d, 2 * k + 2).to(torch.get_default_dtype())
            return F.linear(
                torch.cat(
                    [relpos, same_chain[..., None].to(torch.get_default_dtype())], -1
                ),
                self.linear_relpos.weight,
            )
        same_res = residue_index[:, :, None] == residue_index[:, None, :]
        rel_pos = _relpos_one_hot(residue_index, same_chain, k)
        rel_token = _relpos_one_hot(token_index, same_chain & same_res, k)
        # entity_id and sym_id are 0 for an unconditional chain: same entity, rel_chain bin of ``~same_chain`` = 2 * max_relative_chain + 1 (never taken: one chain)
        same_entity = torch.ones_like(same_chain)[..., None].to(
            torch.get_default_dtype()
        )
        rel_chain = _relpos_one_hot(
            torch.zeros_like(asym), ~same_chain, cfg.max_relative_chain
        )
        feat = torch.cat([rel_pos, rel_token, same_entity, rel_chain], dim=-1)
        relpos = F.linear(feat, self.linear_relpos.weight)
        mf = mask.to(torch.get_default_dtype())
        struct_pair = mf[:, :, None] * mf[:, None, :]
        w = self.linear_template.weight
        # the template's mask columns: token_struct_pair_mask, token_struct_frame_pair_mask (both = struct_pair here); the two cond columns are 0
        return relpos + struct_pair[..., None] * (w[:, n_bins + 4] + w[:, n_bins + 5])

    def _template_tables(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The template Linear's distance-bin columns as rows ``[n_bins, c_z]`` and its four quaternion columns as ``[4, c_z]`` (the engine's TemplatePairInput layout); kept
        until the weight changes.
        """
        w = self.linear_template.weight
        key = (w.data_ptr(), w._version)
        if getattr(self, "_tables_key", None) != key:
            n_bins = self.cfg.bins[2]
            self._tables = (
                w[:, :n_bins].t().contiguous(),
                w[:, n_bins : n_bins + 4].t().contiguous(),
            )
            self._tables_key = key
        return self._tables

    def _template(
        self, trans: torch.Tensor, rots: torch.Tensor, static: Static
    ) -> torch.Tensor:
        """The template term of the pair input for the noisy frames: binned distance and pair quaternion through their columns of the projection."""
        cfg = self.cfg
        lo, hi, n_bins = cfg.bins
        w = self.linear_template.weight
        bins = distance_bins(trans, lo, hi, n_bins)
        dist = F.embedding(bins, w[:, :n_bins].t())
        quat = pair_quaternion(rots, legacy=cfg.legacy, sign=self.quaternion_sign)
        out = (
            dist
            + F.linear(quat, w[:, n_bins : n_bins + 4]) * static.pair_mask[..., None]
        )  # the quaternion is masked by the frame pair mask (= pair mask)
        return out * static.pair_mask[..., None]

    # -------------------------------------------------------------------------------------------------------------- forward
    def frames(
        self, xl: torch.Tensor, static: Static
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gather = lambda idx: torch.gather(xl, 1, idx[..., None].expand(-1, -1, 3))
        rots = frenet_rotations(
            gather(static.frame_c),
            gather(static.frame_l),
            gather(static.frame_r),
            legacy=self.cfg.legacy,
        )
        m = static.token_mask
        return rots * m[..., None, None], xl * m[..., None]

    def forward(
        self, static: Static, xl: torch.Tensor, timestep_index: torch.Tensor
    ) -> torch.Tensor:
        cfg = self.cfg
        mask = static.token_mask
        mf = mask.to(xl.dtype)
        fused_geom = (
            self.engine.pair_geometry is not None
            and self.engine.fused_geom
            and self.quaternion_sign == "canonical"
            and bool(cfg.n_global)
            and not cfg.legacy
            and self.engine.fused_input
        )
        if fused_geom:
            # the frames, their quaternions, the pair quaternion and the distance bins in two kernels (the engine's PairGeometry)
            rots, trans, bins, quat = self.engine.pair_geometry(
                xl, static.frame_c, static.frame_l, static.frame_r, mf
            )
        else:
            rots, trans = self.frames(xl, static)
        s0 = (
            static.single + self.ts_table.index_select(0, timestep_index.reshape(1))[0]
        ) * mf[..., None]
        zi, zj = self.linear_zi(s0), self.linear_zj(s0)
        tail = 0
        if (
            cfg.n_global
            and self.engine.pair_bf16
            and self.engine.pair_backend == "cuda"
        ):
            tail = (
                -(cfg.n_global + s0.shape[1]) % PAIR_QUANTUM
            )  # the engine's batched TriMul kernel takes L % 8 == 0: masked tokens at the end change nothing
        fused_input = (
            bool(cfg.n_global)
            and not cfg.legacy
            and self.engine.pair_bf16
            and self.engine.pair_backend == "cuda"
            and self.engine.fused_input
        )
        if fused_input:
            # the template term, the broadcast sum, the pair mask and the pad of the global tokens / tail in ONE pass (the engine's TemplatePairInput)
            lo, hi, n_bins = cfg.bins
            table, w4 = self._template_tables()
            if not fused_geom:
                bins = distance_bins(trans, lo, hi, n_bins)
                quat = pair_quaternion(
                    rots, legacy=cfg.legacy, sign=self.quaternion_sign
                )
            z = self.engine.pair_input(
                zi,
                zj,
                static.pair,
                static.pair_mask,
                bins,
                quat,
                table,
                w4,
                cfg.n_global,
                tail,
            )
        else:
            z = (
                zi[:, :, None, :]
                + zj[:, None, :, :]
                + static.pair
                + self._template(trans, rots, static)
            )
            z = z * static.pair_mask[..., None]

        s = s0
        if cfg.n_global:
            b = s.shape[0]
            s = torch.cat(
                [
                    s.new_zeros(b, cfg.n_global, cfg.c_s),
                    s,
                    s.new_zeros(b, tail, cfg.c_s),
                ],
                dim=1,
            )
            if not fused_input:
                z = F.pad(z, (0, 0, cfg.n_global, tail, cfg.n_global, tail))
            lmask = torch.cat(
                [mask.new_ones(b, cfg.n_global), mask, mask.new_zeros(b, tail)], dim=1
            )
        else:
            lmask = mask
        lmf = lmask.to(xl.dtype)
        pair_mask = lmf[:, :, None] * lmf[:, None, :]
        for block in self.latent:
            s, z = block(s if cfg.n_global else None, z, lmask, pair_mask)
        if cfg.n_global:
            stop = cfg.n_global + mask.shape[1]
            s, z = (
                s[:, cfg.n_global : stop],
                z[:, cfg.n_global : stop, cfg.n_global : stop],
            )
            if not self.engine.reference_glue:
                z = (
                    z.contiguous()
                )  # once: each of the 8 structure layers would copy the slice
        else:
            s = s0
        r, t = rots, trans
        for layer in self.structure:
            s, r, t = layer(s, z, mask, r, t)
        return t

    # ------------------------------------------------------------------------------------------------------------------ weights
    def load_release(self, state: Mapping[str, torch.Tensor]) -> list[str]:
        """Copy a release's ``state_dict`` (``model.`` prefix removed) in. Returns the names of tensors it holds that this denoiser has no
        place for (v1's ``sequence_net``, which the unconditional backbone sampler does not read).
        """
        cfg = self.cfg
        dev = self.single_linear.weight.device
        used: set[str] = set()

        def get(name: str) -> torch.Tensor:
            used.add(name)
            return state[name].to(dev, torch.get_default_dtype())

        def put(linear: nn.Linear, prefix: str) -> None:
            linear.weight.data.copy_(get(prefix + ".weight"))
            if linear.bias is not None:
                linear.bias.data.copy_(get(prefix + ".bias"))

        with torch.no_grad():
            put(self.single_linear, "single_feature_net.linear")
            pf = "pair_feature_net."
            put(self.linear_zi, pf + ("linear_s_p_i" if cfg.legacy else "linear_zi"))
            put(self.linear_zj, pf + ("linear_s_p_j" if cfg.legacy else "linear_zj"))
            put(
                self.linear_relpos,
                pf
                + ("linear_relpos" if cfg.legacy else "relpos_embedder.linear_relpos"),
            )
            put(self.linear_template, pf + "linear_template")
            for key in (
                pf + "linear_cond_template.weight",
                pf + "linear_motif_template.weight",
            ):
                if key in state:
                    used.add(
                        key
                    )  # conditional-template columns: multiplied by an all-zero mask for an unconditional run
            for i, block in enumerate(self.latent):
                p = f"pair_transform_net.net.{i}."
                _load_trimul(block.tri_out, get, p + "tri_mul_out.")
                _load_trimul(block.tri_in, get, p + "tri_mul_in.")
                t = block.pair_transition
                t.ln_in.weight.copy_(get(p + "pair_transition.layer_norm.weight"))
                t.ln_in.bias.copy_(get(p + "pair_transition.layer_norm.bias"))
                for dst, src in ((t.expand, "linear_1"), (t.squeeze, "linear_2")):
                    dst.weight.data = get(p + f"pair_transition.{src}.weight").to(
                        dst.weight.dtype
                    )
                    dst.bias.data = get(p + f"pair_transition.{src}.bias").to(
                        dst.bias.dtype
                    )
                if block.has_single:
                    put(block.ipa.linear_q, p + "ipa.linear_q")
                    put(block.ipa.linear_kv, p + "ipa.linear_kv")
                    kvl = block.ipa.linear_kv  # the release's rows are (head, k | v, channel); the module reads [k (head, channel) | v (head, channel)]
                    kvl.weight.data = (
                        kvl.weight.data.view(
                            cfg.n_head_latent, 2, cfg.c_hidden_latent, -1
                        )
                        .transpose(0, 1)
                        .reshape(kvl.weight.shape)
                        .contiguous()
                    )
                    kvl.bias.data = (
                        kvl.bias.data.view(cfg.n_head_latent, 2, cfg.c_hidden_latent)
                        .transpose(0, 1)
                        .reshape(-1)
                        .contiguous()
                    )
                    put(block.ipa.linear_b, p + "ipa.linear_b")
                    put(block.ipa.linear_out, p + "ipa.linear_out")
                    put(block.ipa_layer_norm, p + "ipa_layer_norm")
                    put(
                        block.ipa_transition.linear_1,
                        p + "ipa_transition.layers.0.linear_1",
                    )
                    put(
                        block.ipa_transition.linear_2,
                        p + "ipa_transition.layers.0.linear_2",
                    )
                    put(
                        block.ipa_transition.linear_3,
                        p + "ipa_transition.layers.0.linear_3",
                    )
                    put(
                        block.ipa_transition.layer_norm, p + "ipa_transition.layer_norm"
                    )
                    for name in ("linear_pi", "linear_pj", "linear_p"):
                        getattr(block, name).weight.data.copy_(
                            get(p + name + ".weight")
                        )
            for i, layer in enumerate(self.structure):
                p = f"structure_net.net.{i}."
                _load_ipa(layer.ipa, get, p + "ipa.", cfg)
                put(layer.ipa_layer_norm, p + "ipa_layer_norm")
                put(layer.transition.linear_1, p + "transition.layers.0.linear_1")
                put(layer.transition.linear_2, p + "transition.layers.0.linear_2")
                put(layer.transition.linear_3, p + "transition.layers.0.linear_3")
                put(layer.transition.layer_norm, p + "transition.layer_norm")
                put(layer.bb_update, p + "bb_update.linear")
        self.prepare()
        return sorted(set(state) - used)


def _relpos_one_hot(
    pos: torch.Tensor, condition: torch.Tensor, clip: int
) -> torch.Tensor:
    """AF3 Algorithm 3's ``relpos``: one-hot of ``clip(pos_i - pos_j + clip, 0, 2 clip)``, bin ``2 clip + 1`` where ``condition`` is false."""
    offset = (pos[:, :, None] - pos[:, None, :] + clip).clamp(0, 2 * clip)
    offset = torch.where(condition, offset, torch.full_like(offset, 2 * clip + 1))
    return F.one_hot(offset, 2 * clip + 2).to(torch.get_default_dtype())


def _load_trimul(module: nn.Module, get, prefix: str) -> None:
    """OpenFold's triangle multiplication into the engine's ``TriangleMultiplicationAF2`` (a = left, b = right, in both directions)."""
    for dst, src in (
        (module.to_left, "linear_a_p"), (module.to_left_gate, "linear_a_g"), (module.to_right, "linear_b_p"),
        (module.to_right_gate, "linear_b_g"), (module.to_gate, "linear_g"), (module.to_out, "linear_z"),
    ):  # fmt: skip
        dst.weight.data = get(prefix + src + ".weight").to(dst.weight.dtype)
        dst.bias.data = get(prefix + src + ".bias").to(dst.bias.dtype)
    for dst, src in (
        (module.ln_pair, "layer_norm_in"),
        (module.ln_out, "layer_norm_out"),
    ):
        dst.weight.data = get(prefix + src + ".weight")
        dst.bias.data = get(prefix + src + ".bias")


def _load_ipa(module: nn.Module, get, prefix: str, cfg: Genie3Config) -> None:
    """The release's IPA (``linear_q`` / ``linear_kv`` / the two point projections) into the engine's separately-laid-out ``InvariantPointAttention``."""
    h, c, pq, pv = cfg.n_head, cfg.c_hidden_ipa, cfg.n_qk_point, cfg.n_v_point
    q_w, q_b = get(prefix + "linear_q.weight"), get(prefix + "linear_q.bias")
    kv_w = get(prefix + "linear_kv.weight").view(h, 2, c, -1)
    kv_b = get(prefix + "linear_kv.bias").view(h, 2, c)
    module.to_q_scalar.weight.data = q_w
    module.to_q_scalar.bias.data = q_b
    module.to_k_scalar.weight.data = kv_w[:, 0].reshape(h * c, -1).contiguous()
    module.to_k_scalar.bias.data = kv_b[:, 0].reshape(-1).contiguous()
    module.to_v_scalar.weight.data = kv_w[:, 1].reshape(h * c, -1).contiguous()
    module.to_v_scalar.bias.data = kv_b[:, 1].reshape(-1).contiguous()
    # points: the release's row is (coordinate, head, point); the engine's is (head, coordinate, point)
    qp_w, qp_b = (
        get(prefix + "linear_q_points.weight").view(3, h, pq, -1),
        get(prefix + "linear_q_points.bias").view(3, h, pq),
    )
    module.to_q_point.weight.data = (
        qp_w.permute(1, 0, 2, 3).reshape(h * 3 * pq, -1).contiguous()
    )
    module.to_q_point.bias.data = qp_b.permute(1, 0, 2).reshape(-1).contiguous()
    kvp_w = get(prefix + "linear_kv_points.weight").view(3, h, pq + pv, -1)
    kvp_b = get(prefix + "linear_kv_points.bias").view(3, h, pq + pv)
    module.to_k_point.weight.data = (
        kvp_w[:, :, :pq].permute(1, 0, 2, 3).reshape(h * 3 * pq, -1).contiguous()
    )
    module.to_k_point.bias.data = (
        kvp_b[:, :, :pq].permute(1, 0, 2).reshape(-1).contiguous()
    )
    module.to_v_point.weight.data = (
        kvp_w[:, :, pq:].permute(1, 0, 2, 3).reshape(h * 3 * pv, -1).contiguous()
    )
    module.to_v_point.bias.data = (
        kvp_b[:, :, pq:].permute(1, 0, 2).reshape(-1).contiguous()
    )
    module.to_bias.weight.data = get(prefix + "linear_b.weight")
    module.to_bias.bias.data = get(prefix + "linear_b.bias")
    module.to_out.weight.data = get(prefix + "linear_out.weight")
    module.to_out.bias.data = get(prefix + "linear_out.bias")
    module.trainable_point_weights.data = get(prefix + "head_weights")
