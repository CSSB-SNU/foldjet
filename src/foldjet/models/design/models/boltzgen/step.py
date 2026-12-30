"""BoltzGen's whole denoiser step on the engine: the three DiT stacks and the row ops between them.

:mod:`foldjet.models.design.models.boltzgen` puts the two Pairformer stacks of the trunk on the engine. The diffusion sampler that follows
runs ``DiffusionModule.forward_fast_step`` 200 times per design: upstream's fused Triton atom encoder, token transformer
and atom decoder, with a few torch ops between them (the atom -> token mean, the token -> atom broadcast, the position head).
This module replaces that step, for the duration of a connected run, by

* the engine's ``AtomDiTStack`` x 2 (encoder / decoder, 3 blocks each) and ``TokenDiTStack`` (24 blocks) of Boltz-2
  (``"boltz2"``: one AdaLN, the up-gate transition, the clipped window), every leaf upstream's own ``Parameter`` (nothing
  copied: :func:`foldjet.models.design.shared.connector.tie`), the per-block pair biases computed by the engine from the raw pair from the
  per-block LayerNorm / projection of upstream's ``DiffusionConditioning`` (tied the same way);
* the four row ops of ``foldjet_engine.modules.boltz_step_rows`` between them (``r_to_q_trans`` + ``q0``, the ReLU token mean + ``s_to_a``,
  the token -> atom gather + the encoder's skip, the final LayerNorm + 3-wide head);
* upstream's own torch for what it leaves in torch too: the conditioning MLP (``single_conditioner.forward_from_base``), ``s_to_a_linear``,
  ``a_norm`` and the two token <-> atom GEMMs.

Upstream's sampler (``AtomDiffusion._sample_fast_graph``: the noise schedule, the augmentation, the Kabsch alignment and the
boundary-step CUDA graph) is untouched: this connects through the four hooks it reads at the start of a sampling call
(``get_packed_dit_weights`` / ``prepare_token_bias`` / ``get_packed_atom_weights`` / ``prepare_atom_sample_pack``: they return the
engine's per-fold state instead of upstream's Triton packs) and ``score_model.forward_fast_step``. A call the engine cannot serve
(``unsupported``: any non-bf16 geometry) falls back to upstream's own step.
"""

from __future__ import annotations

import contextlib
import dataclasses
import itertools
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from foldjet.config import get_config
from foldjet.models.design.shared import connector

if TYPE_CHECKING:
    from collections.abc import Iterator

#: One upstream ``DiffusionTransformerLayer`` (``layer``) and its block's pair projection (``proj``: LayerNorm + Linear, from the
#: diffusion conditioning) as the engine's block: the leaves on the left are upstream's, ``layer.`` / ``proj.`` prefixed.
_ATTENTION = {
    "layer.adaln.s_norm.weight": "attention.ada_ln_in.ln_cond.weight",
    "layer.adaln.s_scale.weight": "attention.ada_ln_in.to_scale.weight",
    "layer.adaln.s_scale.bias": "attention.ada_ln_in.to_scale.bias",
    "layer.adaln.s_bias.weight": "attention.ada_ln_in.to_bias.weight",
    "layer.pair_bias_attn.proj_q.weight": "attention.to_query.weight",
    "layer.pair_bias_attn.proj_q.bias": "attention.to_query.bias",
    "layer.pair_bias_attn.proj_k.weight": "attention.to_key.weight",
    "layer.pair_bias_attn.proj_v.weight": "attention.to_value.weight",
    "layer.pair_bias_attn.proj_g.weight": "attention.to_gate.weight",
    "layer.pair_bias_attn.proj_o.weight": "attention.to_out.weight",
    "layer.output_projection_linear.weight": "attention.to_scale.weight",
    "layer.output_projection_linear.bias": "attention.to_scale.bias",
    "proj.0.weight": "attention.ln_pair.weight",
    "proj.1.weight": "attention.to_bias.weight",
}
_TRANSITION = {
    "layer.transition.adaln.s_norm.weight": "transition.ada_ln_in.ln_cond.weight",
    "layer.transition.adaln.s_scale.weight": "transition.ada_ln_in.to_scale.weight",
    "layer.transition.adaln.s_scale.bias": "transition.ada_ln_in.to_scale.bias",
    "layer.transition.adaln.s_bias.weight": "transition.ada_ln_in.to_bias.weight",
    "layer.transition.a_to_b.weight": "transition.up.weight",
    "layer.transition.b_to_a.weight": "transition.squeeze.weight",
    "layer.transition.output_projection.0.weight": "transition.to_scale.weight",
    "layer.transition.output_projection.0.bias": "transition.to_scale.bias",
}

#: ``swish_gate`` is one ``Linear(d, 4d)`` whose output is ``[x | gates]`` (``SwiGLU``: ``silu(gates) * x``); the engine's transition
#: is ``silu(expand_a h) * expand_b h``, so ``expand_b`` is the first row block and ``expand_a`` the second (row order).
BLOCK = connector.Leaves(
    {**_ATTENTION, **_TRANSITION},
    packed={
        "layer.transition.swish_gate.0.weight": (
            "transition.expand_b.weight",
            "transition.expand_a.weight",
        )
    },
    # the pair LayerNorm's offset adds one constant per head to every logit of that head: the softmax cancels it
    absorbed=("proj.0.bias",),
)


class _Block(torch.nn.Module):
    """Upstream's layer and its pair projection under one name, so :func:`connector.tie` sees every leaf of the engine block."""

    def __init__(self, layer: torch.nn.Module, proj: torch.nn.Module) -> None:
        super().__init__()
        self.layer = layer
        self.proj = proj


def _blocks(layers, projections) -> list[torch.nn.Module]:
    layers, projections = list(layers), list(projections)
    if len(layers) != len(projections):
        msg = f"{len(layers)} transformer layers against {len(projections)} pair projections"
        raise ValueError(msg)
    return [
        _Block(layer, proj) for layer, proj in zip(layers, projections, strict=True)
    ]


def _as_leaves(stack) -> None:
    """The engine reads its weights with ``get_parameter``: the two row views of ``swish_gate`` become inference leaves on the SAME storage."""
    for block in stack.blocks:
        for name in ("expand_a", "expand_b"):
            lin = getattr(block.transition, name)
            w = lin._parameters["weight"]
            if not isinstance(w, torch.nn.Parameter):
                lin._parameters["weight"] = torch.nn.Parameter(w, requires_grad=False)


def engine_token_stack(token_transformer, projections, *, backend: str):
    """The engine ``TokenDiTStack("boltz2")`` on upstream's ``DiffusionTransformer`` and the conditioning's ``token_trans_proj_z``."""
    from foldjet_engine.modules.dit_stack import TokenDiTStack

    layers = list(token_transformer.layers)
    first = layers[0]
    d = int(first.pair_bias_attn.proj_q.weight.shape[0])
    heads = int(first.pair_bias_attn.num_heads)
    d_pair = int(projections[0][1].weight.shape[1])
    stack = connector.on_meta(
        lambda: TokenDiTStack(
            "boltz2", len(layers), d, d, d_pair, heads, backend=backend
        )
    )
    connector.tie(
        stack.blocks,
        _blocks(layers, projections),
        BLOCK,
        upstream_is="BoltzGen's token layer",
        engine_is="token",
        unit="layer",
    )
    _as_leaves(stack)
    return connector.real(stack, "token")


def engine_atom_stack(atom_transformer, projections, *, backend: str):
    """The engine ``AtomDiTStack("boltz2")`` on upstream's ``AtomTransformer`` (window 32 x 128) and its ``atom_{enc,dec}_proj_z``."""
    from foldjet_engine.modules.dit_stack import AtomDiTStack

    if (atom_transformer.attn_window_queries, atom_transformer.attn_window_keys) != (
        32,
        128,
    ):
        msg = "the engine atom blocks take a 32 x 128 window"
        raise ValueError(msg)
    layers = list(atom_transformer.diffusion_transformer.layers)
    first = layers[0]
    d = int(first.pair_bias_attn.proj_q.weight.shape[0])
    heads = int(first.pair_bias_attn.num_heads)
    d_pair = int(projections[0][1].weight.shape[1])
    stack = connector.on_meta(
        lambda: AtomDiTStack(
            "boltz2", len(layers), d, d, d_pair, heads, backend=backend
        )
    )
    connector.tie(
        stack.blocks,
        _blocks(layers, projections),
        BLOCK,
        upstream_is="BoltzGen's atom layer",
        engine_is="atom",
        unit="layer",
    )
    _as_leaves(stack)
    return connector.real(stack, "atom")


@dataclasses.dataclass
class Fold:
    """What one sampling call keeps: the engine's view of one fold's conditioning (made once, read by every step)."""

    token_pair: (
        torch.Tensor
    )  # [1, L, L, 128] bf16, the raw pair the token blocks project
    atom_enc_pair: torch.Tensor  # [1, nwin, 32, 128, 16] bf16
    atom_dec_pair: torch.Tensor
    token_mask: torch.Tensor  # [1, L] bool
    atom_mask: torch.Tensor  # [1, atoms] bool
    segments: object  # boltz_step_rows.Segments
    q0: torch.Tensor  # [atoms, 128] fp32
    cond: (
        torch.Tensor
    )  # [1, 1, atoms, 128] bf16 (the atom conditioning shared by the samples)
    tokens: int = 0  # the real tokens (the pair, mask and segments are padded to a whole tile; the pads are masked keys)
    prec: str = "bf16"
    expanded: dict = dataclasses.field(default_factory=dict)
    cond32: torch.Tensor | None = None  # dc["c"][:1] as the conditioning made it
    sources: dict = dataclasses.field(
        default_factory=dict
    )  # name -> the conditioning's un-projected pair (references, not copies)
    f32: dict = dataclasses.field(
        default_factory=dict
    )  # the fp32 stream's operands, made once per fold on first use

    def operands32(self, pad: int, rows: bool = False) -> dict:
        """The fp32 stream's pairs and conditioning (the engine's TF32 blocks take every activation in fp32)."""
        if not self.f32:

            def pair(name: str, extra: int = 0) -> torch.Tensor:
                source = self.sources[name].float()
                return (
                    F.pad(source, (0, 0, 0, extra, 0, extra)) if extra else source
                ).clone(
                    memory_format=torch.contiguous_format
                )  # a normal tensor: the engine keys its hoisted tables on version counters, which an inference tensor has not

            self.f32 = {
                "token_pair": pair("token_trans_proj_z", pad),
                "atom_enc_pair": pair("atom_enc_proj_z"),
                "atom_dec_pair": pair("atom_dec_proj_z"),
                "cond": self.cond32.reshape(1, 1, -1, self.cond32.shape[-1]).clone(),
            }
        if (
            rows and "ok" not in self.f32
        ):  # only the all-fp32 step reads these; ``nonzero`` is a host read, kept out of the mixed step's first call
            self.f32["tok"] = (tok := self.segments.tok.long())
            self.f32["ok"] = (
                (tok >= 0).nonzero().flatten()
            )  # the atoms of a token, listed once (a boolean index would synchronise inside a graph capture)
            self.f32["gate"] = (tok >= 0)[None, :, None]
            self.f32["safe"] = tok.clamp(min=0)
        return self.f32

    def cond_for(self, samples: int) -> torch.Tensor:
        """The shared conditioning as a stride-0 view over the samples (the engine reads it once per atom, not once per sample)."""
        one = self.expanded.get(samples)
        if one is None:
            one = self.expanded[samples] = self.cond.expand(samples, -1, -1, -1)
        return one


def _normalise(fold: Fold) -> None:
    """Every tensor of ``fold`` as a normal tensor: Lightning predicts under ``inference_mode`` and the engine keys its hoisted tables on version
    counters, which an inference tensor has not ("Inference tensors do not track version counter" made upstream disable its fast sampler for the
    rest of the run and fall back to the stock one: the whole of the diffusion-ON pipeline slowdown).
    """

    def fix(t):
        return t.clone() if torch.is_tensor(t) and t.is_inference() else t

    for field in dataclasses.fields(fold):
        value = getattr(fold, field.name)
        if torch.is_tensor(value):
            setattr(fold, field.name, fix(value))
        elif field.name == "segments":
            setattr(fold, field.name, type(value)(*(fix(t) for t in value)))
        elif field.name == "sources":
            fold.sources = {k: fix(v) for k, v in value.items()}


class EngineStep:
    """The engine's ``forward_fast_step`` for one ``DiffusionModule`` and the conditioning that feeds it."""

    def __init__(self, score_model, conditioning, *, backend: str) -> None:
        self.tile = (
            128 if backend == "cuda" else connector.BUCKET
        )  # the H100 token block runs whole 128-query tiles
        from foldjet_engine.modules.boltz_step_rows import (
            AtomEncoderIn,
            AtomGatherAdd,
            AtomPositionHead,
            AtomTokenPool,
        )

        self.score = score_model
        enc = score_model.atom_attention_encoder
        dec = score_model.atom_attention_decoder
        self.token = engine_token_stack(
            score_model.token_transformer,
            conditioning.token_trans_proj_z,
            backend=backend,
        )
        self.enc = engine_atom_stack(
            enc.atom_encoder, conditioning.atom_enc_proj_z, backend=backend
        )
        self.dec = engine_atom_stack(
            dec.atom_decoder, conditioning.atom_dec_proj_z, backend=backend
        )
        self.rows = (
            AtomEncoderIn(backend="cuda"),
            AtomTokenPool(backend="cuda"),
            AtomGatherAdd(backend="cuda"),
            AtomPositionHead(
                eps=float(dec.atom_feat_to_atom_pos_update[0].eps), backend="cuda"
            ),
        )
        self.enc_in32 = AtomEncoderIn(
            stream="fp32", backend="cuda"
        )  # the fp32 atom stream of the "mixed" step
        self.blocks = (
            len(self.token.blocks) + len(self.enc.blocks) + len(self.dec.blocks)
        )
        self.steps = 0  # observability: engine steps run
        self.stream = get_config().design.boltzgen.diffusion_mode  # "mixed": bf16 operands, fp32 atom stream; "bf16": all bf16; "fp32": TF32 blocks
        self.fold: Fold | None = None
        self._pos: tuple[torch.Tensor, torch.Tensor] | None = (
            None  # the head's folded weights, per weight version
        )

    # -- the per-fold state -------------------------------------------------------------------------------------------
    def prepare(self, raw: dict, feats: dict, dc: dict) -> Fold:
        """The :class:`Fold` of one sampling call: ``raw`` the conditioning's un-projected pairs (``{name: (bias, pair)}``)."""
        import time

        t0 = time.perf_counter()
        _tr = False
        _lap: list = []

        def lap(name):
            if _tr:
                torch.cuda.synchronize()
                _lap.append((name, time.perf_counter()))

        lap("start")
        from foldjet_engine.modules.boltz_step_rows import token_segments

        def pair(name: str, bias: torch.Tensor, pad: int = 0) -> torch.Tensor:
            held, source = raw[name]
            if held is not bias:
                msg = f"the {name} bias of this call is not the one the conditioning just made"
                raise RuntimeError(msg)
            source = source.to(torch.bfloat16)
            return (
                F.pad(source, (0, 0, 0, pad, 0, pad)) if pad else source
            ).contiguous()

        a2t = feats["atom_to_token"][0].float()
        n_tok = int(a2t.shape[-1])
        pad = connector.pad_to(n_tok, self.tile)
        has = a2t.sum(-1) > 0.5
        tok = torch.where(
            has, a2t.argmax(-1), torch.full_like(has, -1, dtype=torch.long)
        )
        lap("prep")
        _seg = token_segments(tok, n_tok + pad)
        lap("segments")
        fold = Fold(
            token_pair=pair("token_trans_proj_z", dc["token_trans_bias"], pad),
            atom_enc_pair=pair("atom_enc_proj_z", dc["atom_enc_bias"]),
            atom_dec_pair=pair("atom_dec_proj_z", dc["atom_dec_bias"]),
            token_mask=F.pad(feats["token_pad_mask"].bool(), (0, pad)).contiguous(),
            atom_mask=feats["atom_pad_mask"].bool().contiguous(),
            segments=_seg,
            tokens=n_tok,
            q0=dc["q"][0].float().contiguous(),
            cond=dc["c"][:1]
            .to(torch.bfloat16)
            .reshape(1, 1, -1, dc["c"].shape[-1])
            .contiguous(),
            cond32=dc["c"][:1],
            sources={
                name: raw[name][1]
                for name in ("token_trans_proj_z", "atom_enc_proj_z", "atom_dec_proj_z")
            },
        )
        lap("build")
        _normalise(fold)
        lap("normalise")
        self.fold = fold
        self._pos = None
        if False:
            torch.cuda.synchronize()
            print(
                f"BGTRACE prepare tokens={n_tok} atoms={int(feats['atom_pad_mask'].shape[-1])} {time.perf_counter() - t0:.3f}s",
                flush=True,
            )
            print(
                "BGTRACE sections "
                + " ".join(
                    f"{b[0]}={b[1] - a[1]:.4f}" for a, b in itertools.pairwise(_lap)
                ),
                flush=True,
            )
        return fold

    def _weights(self):
        from foldjet_engine.modules.boltz_step_rows import fold_position_head

        enc, dec = self.score.atom_attention_encoder, self.score.atom_attention_decoder
        ln, lin = dec.atom_feat_to_atom_pos_update
        if (
            self._pos is None
        ):  # once per sampling call (``prepare`` clears it): the weights do not change inside one
            self._pos = (None, *fold_position_head(ln.weight, ln.bias, lin.weight))
        return (
            enc.r_to_q_trans.weight.detach().float().contiguous(),
            enc.atom_to_token_trans[0].weight.detach().to(torch.bfloat16).contiguous(),
            dec.a_to_q_trans.weight.detach().to(torch.bfloat16).contiguous(),
            self._pos[1],
            self._pos[2],
            self.score.a_norm.weight.detach().to(torch.bfloat16).contiguous(),
            self.score.a_norm.bias.detach().to(torch.bfloat16).contiguous(),
        )

    # -- the step -----------------------------------------------------------------------------------------------------
    def _call32(
        self, fold: Fold, s_base, r_noisy, times, a: int, atoms: int, n_tok: int
    ) -> torch.Tensor:
        """The fp32 stream: the residual of every stack, the row ops between them and the conditioning in fp32 (the engine's TF32 blocks)."""
        ops = fold.operands32(n_tok - fold.tokens, rows=True)
        score, enc, dec = (
            self.score,
            self.score.atom_attention_encoder,
            self.score.atom_attention_decoder,
        )
        tok, ok = ops["tok"], ops["ok"]
        s, _ = score.single_conditioner.forward_from_base(times, s_base)
        s_to_a = score.s_to_a_linear(s).view(n_tok, -1)
        cond = ops["cond"].expand(a, -1, -1, -1)
        q = fold.q0[None] + r_noisy.float() @ enc.r_to_q_trans.weight.detach().float().T
        qo = self.enc(
            q.view(a, 1, atoms, -1), cond, ops["atom_enc_pair"], fold.atom_mask
        ).view(a, atoms, -1)
        h = F.relu(F.linear(qo, enc.atom_to_token_trans[0].weight.detach().float()))
        acc = torch.zeros(a, n_tok, h.shape[-1], dtype=torch.float32, device=h.device)
        acc.index_add_(1, tok.index_select(0, ok), h.index_select(1, ok))
        x = acc * fold.segments.wtok[None, :, None] + s_to_a[None]
        x = self.token(
            x.view(a, 1, n_tok, -1),
            s.float().view(1, 1, n_tok, -1),
            ops["token_pair"],
            fold.token_mask,
        )
        x = F.layer_norm(
            x.view(a, n_tok, -1),
            (x.shape[-1],),
            score.a_norm.weight,
            score.a_norm.bias,
            score.a_norm.eps,
        )
        y = F.linear(x, dec.a_to_q_trans.weight.detach().float())
        q2 = qo + y.index_select(1, ops["safe"]) * ops["gate"]
        q3 = self.dec(
            q2.view(a, 1, atoms, -1), cond, ops["atom_dec_pair"], fold.atom_mask
        ).view(a, atoms, -1)
        ln, lin = dec.atom_feat_to_atom_pos_update
        self.steps += 1
        return F.linear(
            F.layer_norm(q3, (q3.shape[-1],), ln.weight, ln.bias, ln.eps),
            lin.weight.float(),
        )

    def _decode(self, q2, fold, ops, a, cd, pd, tf32_atoms):
        """The decoder stack (measured: even its first block on the bf16-operand stream doubles the error, 1.0e-1 against 4.5e-2)."""
        return self.dec(q2, cd, pd, fold.atom_mask)

    def _call_mixed(
        self,
        fold: Fold,
        s_base,
        r_noisy,
        times,
        a: int,
        atoms: int,
        n_tok: int,
        tf32_atoms: str = "",
    ) -> torch.Tensor:
        """bf16 operands (every GEMM, the token stack's stream) with the ATOM residual stream in fp32: the two atom stacks read and write an
        fp32 stream (``sm90_atom`` SF32), the encoder skip and the position head keep it fp32. Measured on a real fold against an fp64
        reference: the atom stacks' bf16 stream was the whole of the bf16 step's excess error (rms 1.5e-1 against 4.7e-2 with them in fp32); of the two,
        the decoder needs TF32 operands too (encoder SF32 + decoder TF32: 4.5e-2; both SF32: 1.0e-1).
        """
        wr, wa2t, waq, wg, bw, an_w, an_b = self._weights()
        _, pool, gather, head = self.rows
        score = self.score
        s, _ = score.single_conditioner.forward_from_base(times, s_base)
        s_to_a = score.s_to_a_linear(s)
        ops = fold.operands32(n_tok - fold.tokens) if tf32_atoms else None
        c32 = ops["cond"].expand(a, -1, -1, -1) if tf32_atoms else None
        ce, cd = (
            (c32, c32)
            if tf32_atoms == "both"
            else (
                c32 if tf32_atoms == "enc" else fold.cond_for(a),
                c32 if tf32_atoms == "dec" else fold.cond_for(a),
            )
        )
        pe = (
            ops["atom_enc_pair"]
            if tf32_atoms in ("both", "enc")
            else fold.atom_enc_pair
        )
        pd = (
            ops["atom_dec_pair"]
            if tf32_atoms in ("both", "dec")
            else fold.atom_dec_pair
        )
        q = self.enc_in32(r_noisy, fold.q0, wr)
        qo = self.enc(q.view(a, 1, atoms, -1), ce, pe, fold.atom_mask)
        h = F.linear(qo.view(a, atoms, -1).to(torch.bfloat16), wa2t)
        x = pool(h, fold.segments, s_to_a.view(n_tok, -1).contiguous())
        hyb = None
        if hyb:  # experiment: the listed token blocks (``a-b`` or ``i,j``) on the TF32 blocks with an fp32 stream, the rest bf16
            x = self._token_hybrid(x.view(a, 1, n_tok, -1), s, fold, n_tok, hyb)
        else:
            x = self.token(
                x.view(a, 1, n_tok, -1),
                s.to(torch.bfloat16).view(1, 1, n_tok, -1),
                fold.token_pair,
                fold.token_mask,
            )
        x = F.layer_norm(
            x.view(a, n_tok, -1), (x.shape[-1],), an_w, an_b, score.a_norm.eps
        )
        y = F.linear(x, waq)
        q2 = gather(y, fold.segments, qo.view(a, atoms, -1))
        q3 = self._decode(q2.view(a, 1, atoms, -1), fold, ops, a, cd, pd, tf32_atoms)
        self.steps += 1
        return head(q3.view(a, atoms, -1), wg, bw)

    def _token_hybrid(self, x, s, fold: Fold, n_tok: int, spec: str) -> torch.Tensor:
        """Experiment (``FJ_TOK_FP32``): blocks named in ``spec`` run on the TF32 blocks with an fp32 stream, the others bf16."""
        pick: set[int] = set()
        for part in spec.split(","):
            lo, _, hi = part.partition("-")
            pick.update(range(int(lo), int(hi or lo) + 1))
        ops = fold.operands32(n_tok - fold.tokens)
        s16, s32 = (
            s.to(torch.bfloat16).view(1, 1, n_tok, -1),
            s.float().view(1, 1, n_tok, -1),
        )
        x = x.to(torch.bfloat16)
        for i, block in enumerate(self.token.blocks):
            if i in pick:
                x = block(x.float(), s32, ops["token_pair"], fold.token_mask)
            else:
                x = block(x.to(torch.bfloat16), s16, fold.token_pair, fold.token_mask)
        return x.to(torch.bfloat16)

    def __call__(
        self,
        s_base,
        r_noisy,
        times,
        dit_weights,
        dit_pb,
        atom_weights,
        atom_pack,
        multiplicity: int = 1,
    ) -> torch.Tensor:
        """``DiffusionModule.forward_fast_step``'s contract: the ``r_update`` ``[multiplicity, atoms, 3]`` fp32 of one denoiser step."""
        fold = atom_pack if isinstance(atom_pack, Fold) else self.fold
        a, atoms = int(multiplicity), r_noisy.shape[1]
        n_tok, real = fold.token_mask.shape[1], fold.tokens
        pad = n_tok - real
        if pad:  # the padded tokens' rows are conditioned on zeros; their keys are masked, nothing reads their outputs
            s_base = F.pad(s_base, (0, 0, 0, pad))
        if self.stream == "fp32":
            return self._call32(fold, s_base, r_noisy, times, a, atoms, n_tok)
        if (
            self.stream == "mixed"
        ):  # the decoder on the TF32 blocks, the encoder on the bf16-operand fp32 stream (measured: the decoder needs the TF32 operands)
            return self._call_mixed(
                fold, s_base, r_noisy, times, a, atoms, n_tok, tf32_atoms="dec"
            )
        if self.stream == "mixed32":  # both atom stacks on the TF32 blocks
            return self._call_mixed(
                fold, s_base, r_noisy, times, a, atoms, n_tok, tf32_atoms="both"
            )
        wr, wa2t, waq, wg, bw, an_w, an_b = self._weights()
        enc_in, pool, gather, head = self.rows
        score = self.score
        s, _ = score.single_conditioner.forward_from_base(times, s_base)
        s_to_a = score.s_to_a_linear(s)
        cond = fold.cond_for(a)
        q = enc_in(r_noisy, fold.q0, wr)
        qo = self.enc(q.view(a, 1, atoms, -1), cond, fold.atom_enc_pair, fold.atom_mask)
        h = F.linear(qo.view(a, atoms, -1), wa2t)
        x = pool(h, fold.segments, s_to_a.view(n_tok, -1).contiguous())
        x = self.token(
            x.view(a, 1, n_tok, -1),
            s.to(torch.bfloat16).view(1, 1, n_tok, -1),
            fold.token_pair,
            fold.token_mask,
        )
        x = F.layer_norm(
            x.view(a, n_tok, -1), (x.shape[-1],), an_w, an_b, score.a_norm.eps
        )
        y = F.linear(x, waq)
        q2 = gather(y, fold.segments, qo.view(a, atoms, -1))
        q3 = self.dec(
            q2.view(a, 1, atoms, -1), cond, fold.atom_dec_pair, fold.atom_mask
        )
        self.steps += 1
        return head(q3.view(a, atoms, -1), wg, bw)


def unsupported(model) -> str | None:
    """Why this model's diffusion cannot be connected (None: it can)."""
    score = getattr(getattr(model, "structure_module", None), "score_model", None)
    conditioning = getattr(model, "diffusion_conditioning", None)
    if score is None or conditioning is None:
        return "no diffusion module / conditioning"
    if getattr(score.atom_attention_decoder, "predict_res_type", False):
        return "the decoder predicts residue types"
    if getattr(score.atom_attention_encoder, "gaussian_random_3d_encoding_dim", 0):
        return "gaussian 3D encodings on the atom coordinates"
    return None


@contextlib.contextmanager
def connected_step(model, *, backend: str) -> Iterator[EngineStep | None]:
    """Run ``model``'s sampling steps on the engine for the duration (yields the :class:`EngineStep`, ``None`` if the model is not served)."""
    reason = unsupported(model)
    if reason is not None:
        yield None
        return
    from foldjet_engine.kernels import _capture

    from boltzgen.model.kernels import atom as atom_kernels
    from boltzgen.model.kernels import dit as dit_kernels

    score = model.structure_module.score_model
    conditioning = model.diffusion_conditioning
    step = EngineStep(score, conditioning, backend=backend)
    raw: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    patched: list[tuple[object, str, bool, object]] = []

    def swap(owner: object, name: str, value: object) -> None:
        patched.append((owner, name, name in vars(owner), getattr(owner, name)))
        setattr(owner, name, value)

    run_proj_list = conditioning._run_proj_list

    def recording(x, name, **options):
        out = run_proj_list(x, name, **options)
        raw[name] = (out, x)
        return out

    class _Packed:  # what upstream's Triton packs would be: only ``prec`` is read
        prec = "bf16"

    def token_bias(bias, pad_mask, weights):
        return bias

    def atom_pack(score_model, feats, dc, *, prec="bf16"):
        if score_model is not score:
            return None
        return step.prepare(raw, feats, dc)

    swap(conditioning, "_run_proj_list", recording)
    swap(dit_kernels, "get_packed_dit_weights", lambda *a, **k: _Packed())
    swap(dit_kernels, "prepare_token_bias", token_bias)
    swap(atom_kernels, "get_packed_atom_weights", lambda *a, **k: {})
    swap(atom_kernels, "prepare_atom_sample_pack", atom_pack)
    swap(score, "forward_fast_step", step)

    diffusion = model.structure_module
    sample_fast = diffusion._sample_fast_graph

    def sampled(*args, **kwargs):
        # the engine's hoisted tables (per-block pair biases, conditioning tables) are made at the eager first step and read by the
        # captured ones: the weights and the fold's conditioning do not change inside one sampling call
        # Lightning predicts under ``inference_mode``: its tensors have no version counter, which the engine's hoisted tables key on, so the
        # sampling call runs outside that mode (still without grad, as upstream's fast path requires)
        with (
            torch.inference_mode(False),
            torch.no_grad(),
            _capture.static_weights(),
            _capture.static_inputs(),
        ):
            try:
                import time as _t

                t0 = _t.perf_counter()
                out = sample_fast(*args, **kwargs)
                if False:
                    torch.cuda.synchronize()
                    print(
                        f"BGTRACE sample steps={step.steps} {_t.perf_counter() - t0:.3f}s",
                        flush=True,
                    )
                return out
            except (
                Exception
            ):  # upstream falls back to its stock sampler on this; say why
                import traceback

                traceback.print_exc()
                raise

    swap(diffusion, "_sample_fast_graph", sampled)
    try:
        yield step
    finally:
        for owner, name, had, original in reversed(patched):
            if had:
                setattr(owner, name, original)
            else:  # a bound method of the class: dropping the instance attribute gives upstream's own back
                delattr(owner, name)
        raw.clear()
