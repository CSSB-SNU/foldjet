"""ESM-IF1 sampling and scoring.

**Sampling** is the original's ``GVPTransformerModel.sample``: the encoder runs once per backbone, the decoder writes the target chain left to
right, each token drawn from ``softmax(logits / temperature)``, the positions given in ``fixed`` kept. Differences, all deliberate:

* the ``R`` samples of a backbone are one batch, and the decoding step is one CUDA graph (:func:`foldjet.models.execution.capture_graph`)
  replayed once per position, the next token drawn on the card from Gumbel noise handed in as a tensor
  (Gumbel noise from :func:`foldjet.utils.seed.sample_generator`, one CUDA generator per sample: ``argmax(logits / T + g)`` is a draw from ``softmax(logits / T)``), so a sample's draws
  are a function of ``(seed, sample index)`` and not of the batch it ran in. The original's stream (``torch.multinomial`` on the global
  generator) is not reproduced;
* a complex samples the target chain only; the original also runs the decoder over the remaining chains' padding tokens and throws the
  result away (the target chain comes first, so nothing it computes there reaches the target);
* every encoder length is rounded up to the design bucket (64 rows): the padding is NaN rows, which the original's batch collation also
  uses, and is masked out of every key.

**Scoring** is ``get_sequence_loss`` / ``score_sequence_in_complex``: one teacher-forced pass of the decoder on the encoder output.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

from foldjet.design.esmif1.core import Backbone, bucket_length, pack
from foldjet.models.execution import capture_graph
from foldjet.utils import seed as seeding

if TYPE_CHECKING:
    from foldjet_engine.modules.esm_if1 import ESMIF1

from foldjet_engine.modules.esm_if1.alphabet import AMINO_ACIDS, CATH, INDEX, PAD, TOKENS, decode, encode

#: Decoder cache length granule (the design bucket).
BUCKET = 64


@dataclass(frozen=True)
class Design:
    """One sampled sequence of the target chain."""

    sequence: str
    #: Mean over the designed chain's positions of ``-log p(token | prefix)`` at temperature 1 (``score_sequence``'s ``-ll_fullseq``).
    negative_log_likelihood: float
    #: Fraction of the target chain equal to the structure's own residue.
    recovery: float
    #: ``-log p`` of each sampled token, ``[L]``.
    token_nll: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0, np.float32))


def half_linears(model: ESMIF1) -> ESMIF1:
    """bf16 weights for every ``Linear`` (activations stay fp32 outside the GEMMs: run under ``torch.autocast("cuda", torch.bfloat16)``)."""
    skip = {id(m) for m in model.encoder.gvp_encoder.modules()}  # the GVP stack stays fp32
    for module in model.modules():
        if isinstance(module, torch.nn.Linear) and id(module) not in skip:
            module.to(torch.bfloat16)
    return model


def _autocast(precision: str):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bf16")


def _round(length: int, multiple: int = BUCKET) -> int:
    return -(-max(length, 1) // multiple) * multiple


class _Run:
    """The static buffers and the captured decoding step of one (batch, rows, cache length, encoder length) shape."""

    def __init__(self, model: ESMIF1, precision: str, batch: int, rows: int, cache: int, encoder: int, device: torch.device) -> None:
        c = model.config
        self.model, self.precision, self.batch, self.rows, self.cache, self.encoder = model, precision, batch, rows, cache, encoder
        n = batch * rows
        cdtype = torch.bfloat16 if precision == "bf16" else torch.float32
        self.self_k, self.self_v = model.decoder.new_self_cache(n, cache, dtype=cdtype, device=device)
        hd = c.embed_dim // c.heads
        self.cross_k = torch.zeros(c.layers, batch, c.heads, encoder, hd, dtype=cdtype, device=device)
        self.cross_v = torch.zeros_like(self.cross_k)
        self.cross_mask = torch.zeros(batch, 1, 1, encoder, dtype=torch.bool, device=device)
        self.token = torch.full((batch, rows), CATH, dtype=torch.long, device=device)
        self.position = torch.zeros((), dtype=torch.long, device=device)
        self.out_tokens = torch.zeros(n, cache, dtype=torch.long, device=device)
        self.out_nll = torch.zeros(n, cache, dtype=torch.float32, device=device)
        self.noise = torch.zeros(n, cache, c.vocabulary, dtype=torch.float32, device=device)
        self.fixed = torch.full((batch, cache), -1, dtype=torch.long, device=device)
        self.bias = torch.zeros(c.vocabulary, dtype=torch.float32, device=device)
        self.inverse_temperature = torch.ones((), dtype=torch.float32, device=device)
        self.argmax = False
        self.graph: torch.cuda.CUDAGraph | None = None

    def body(self) -> None:
        batch, rows = self.batch, self.rows
        with _autocast(self.precision):
            logits = self.model.decoder.step(self.token, self.position, self.self_k, self.self_v, self.cross_k, self.cross_v, self.cross_mask)
        logits = logits.float() + self.bias
        log_p = torch.log_softmax(logits, dim=-1)
        scaled = logits * self.inverse_temperature
        if not self.argmax:
            scaled = scaled + self.noise.index_select(1, self.position.view(1)).reshape(batch, rows, -1)
        chosen = scaled.argmax(-1)
        fixed = self.fixed.index_select(1, self.position.view(1))
        chosen = torch.where(fixed >= 0, fixed, chosen)
        index = self.position.view(1)
        self.out_tokens.index_copy_(1, index, chosen.reshape(-1, 1))
        self.out_nll.index_copy_(1, index, (-log_p.gather(-1, chosen.unsqueeze(-1))).reshape(-1, 1))
        self.token.copy_(chosen)
        self.position.add_(1)

    def reset(self) -> None:
        self.token.fill_(CATH)
        self.position.zero_()

    def capture(self) -> None:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.body()  # one eager step: cuBLAS / SDPA selection and workspaces are made outside the capture
        torch.cuda.current_stream().wait_stream(stream)
        self.reset()
        with capture_graph() as graph:
            self.body()
        self.graph = graph
        self.reset()


class Sampler:
    """Samples sequences for batches of backbones; holds one captured step per shape (the second call of a shape launches no capture)."""

    def __init__(self, model: ESMIF1, *, precision: str = "bf16", graph: bool = True) -> None:
        if precision not in {"bf16", "fp32"}:
            message = f"precision is bf16 or fp32, not {precision!r}"
            raise ValueError(message)
        self.model, self.precision, self.use_graph = (half_linears(model) if precision == "bf16" else model), precision, graph
        self.device = next(model.parameters()).device
        self._runs: dict[tuple[int, int, int, int], _Run] = {}

    def run_for(self, batch: int, rows: int, cache: int, encoder: int) -> _Run:
        key = (batch, rows, cache, encoder)
        if key not in self._runs:
            self._runs[key] = _Run(self.model, self.precision, batch, rows, cache, encoder, self.device)
        return self._runs[key]

    @torch.inference_mode()
    def encode(self, backbones: list[Backbone]):
        coords, confidence, padding = pack(backbones, self.device)
        with _autocast(self.precision):
            return self.model.encoder(coords, padding, confidence), padding

    @torch.inference_mode()
    def sample(
        self,
        backbones: list[Backbone],
        *,
        num: int = 1,
        temperature: float = 1.0,
        seed: int = 0,
        argmax: bool = False,
        fixed: list[str | None] | None = None,
        omit: str = "",
    ) -> list[list[Design]]:
        """``num`` sequences for each backbone. ``fixed[b]`` is a string of the target's length, ``-`` where the position is sampled and an
        amino acid where it is kept (the original's ``partial_seq``). ``omit`` lists residue letters (or any alphabet token) never drawn."""
        if temperature <= 0:
            message = "temperature must be positive"
            raise ValueError(message)
        batch = len(backbones)
        steps = max(b.target_length for b in backbones)
        cache = _round(steps + 1)
        encoder_out, padding = self.encode(backbones)
        run = self.run_for(batch, num, cache, encoder_out.shape[1])
        with _autocast(self.precision):
            k, v = self.model.decoder.cross_cache(encoder_out)
        run.cross_k.copy_(k)
        run.cross_v.copy_(v)
        run.cross_mask.copy_((~padding)[:, None, None, :])
        run.argmax = argmax
        run.inverse_temperature.fill_(1.0 / temperature)
        run.bias.zero_()
        for letter in omit:
            run.bias[INDEX[letter]] = float("-inf")
        run.fixed.fill_(-1)
        for b, spec in enumerate(fixed or []):
            if spec is None:
                continue
            if len(spec) != backbones[b].target_length:
                message = f"fixed[{b}] has {len(spec)} positions, the target chain {backbones[b].target_length}"
                raise ValueError(message)
            tokens = torch.tensor([-1 if c == "-" else INDEX[c] for c in spec], dtype=torch.long)
            run.fixed[b, : len(spec)] = tokens.to(self.device)
        if not argmax:
            indices = [j for _ in range(batch) for j in range(num)]
            for row, index in enumerate(indices):  # one private CUDA generator per sample: drawn on the card, no host work between calls
                run.noise[row].uniform_(generator=seeding.sample_generator(seed, index, self.device, "draw"))
            run.noise.clamp_(1e-12, 1 - 1e-7).log_().neg_().log_().neg_()
        run.reset()
        if self.use_graph:
            if run.graph is None:
                run.capture()
            for _ in range(steps):
                run.graph.replay()
        else:
            for _ in range(steps):
                run.body()
        tokens = run.out_tokens[:, :steps].cpu().numpy().reshape(batch, num, steps)
        nll = run.out_nll[:, :steps].cpu().numpy().reshape(batch, num, steps)
        results = []
        for b, backbone in enumerate(backbones):
            n = backbone.target_length
            designs = []
            for r in range(num):
                sequence = decode(tokens[b, r, :n])
                token_nll = nll[b, r, :n].astype(np.float32)
                same = int((tokens[b, r, :n] == np.array(encode(backbone.sequence))).sum())
                designs.append(Design(sequence, float(token_nll.mean()), same / n, token_nll))
            results.append(designs)
        return results


@dataclass(frozen=True)
class Score:
    """The teacher-forced score of one sequence on a backbone."""

    #: ``log p`` of the sequence's own tokens, ``[L]``.
    token_log_probability: np.ndarray
    #: ``score_sequence``'s ``ll_fullseq``: the mean over every position, and ``ll_withcoord``: over the positions that have coordinates.
    ll_fullseq: float
    ll_withcoord: float


@torch.inference_mode()
def logits(model: ESMIF1, backbone: Backbone, sequences: list[str], *, precision: str = "fp32") -> torch.Tensor:
    """Teacher-forced logits ``[N, L, vocabulary]`` of ``sequences`` (each the target chain's length) given the backbone."""
    device = next(model.parameters()).device
    n = backbone.target_length
    for s in sequences:
        if len(s) != n:
            message = f"a sequence of {len(s)} residues for a target chain of {n}"
            raise ValueError(message)
    coords, confidence, padding = pack([backbone], device)
    tokens = torch.tensor([[CATH, *encode(s)] for s in sequences], dtype=torch.long, device=device)
    with _autocast(precision):
        enc = model.encoder(coords, padding, confidence)
        count = tokens.shape[0]
        return model.decoder(tokens[:, :-1], enc.expand(count, -1, -1), padding.expand(count, -1)).float()


def score(model: ESMIF1, backbone: Backbone, sequences: list[str], *, precision: str = "fp32") -> list[Score]:
    out = logits(model, backbone, sequences, precision=precision)
    log_p = torch.log_softmax(out, dim=-1)
    tokens = torch.tensor([encode(s) for s in sequences], device=out.device)
    own = log_p.gather(-1, tokens.unsqueeze(-1)).squeeze(-1).cpu().numpy()
    n = backbone.target_length
    finite = np.all(np.isfinite(backbone.coords[:n]), axis=(-1, -2))
    return [
        Score(row, float(row.mean()), float((row * finite).sum() / max(finite.sum(), 1)))
        for row in own
    ]


__all__ = ["AMINO_ACIDS", "PAD", "TOKENS", "Design", "Sampler", "Score", "bucket_length", "half_linears", "logits", "score"]
