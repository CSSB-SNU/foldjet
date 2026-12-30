"""ESM-IF1 sampling and scoring.

**Sampling** is the original's ``GVPTransformerModel.sample``: the encoder runs once per backbone, the decoder writes the target chain left to
right, each token drawn from ``softmax(logits / temperature)``, the positions given in ``fixed`` kept. Differences, all deliberate:

* the ``R`` samples of a backbone are one batch, and the decoding step is one CUDA graph (:func:`foldjet.models.execution.capture_graph`)
  replayed once per position, the next token drawn on the card from Gumbel noise handed in as a tensor
  (Gumbel noise from :func:`foldjet.runtime.utils.seed.sample_generator`, one CUDA generator per sample: ``argmax(logits / T + g)`` is a draw from ``softmax(logits / T)``), so a sample's draws
  are a function of ``(seed, sample index)`` and not of the batch it ran in. The original's stream (``torch.multinomial`` on the global
  generator) is not reproduced;
* a complex samples the target chain only; the original also runs the decoder over the remaining chains' padding tokens and throws the
  result away (the target chain comes first, so nothing it computes there reaches the target);
* a call is one enqueued unit: the encoder and the cross-attention cache are a second CUDA graph (``_Run.prologue``), the inputs go up and the
  tokens come down through pinned ``non_blocking`` copies, and :meth:`Sampler.submit` returns before the card is done (``Pending.result`` builds the
  designs): :meth:`Sampler.sample_stream` enqueues call ``k + 1`` before the designs of call ``k`` are built, so the card never waits for the host;
* every encoder length is rounded up to the design bucket (64 rows): the padding is NaN rows, which the original's batch collation also
  uses, and is masked out of every key.

**Scoring** is ``get_sequence_loss`` / ``score_sequence_in_complex``: one teacher-forced pass of the decoder on the encoder output.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch

from foldjet.models.design.generation.sequence_base import (
    BUCKET,
    require_positive_temperature,
    round_up,
    sample_streams,
)
from foldjet.models.design.models.esmif1.core import Backbone, bucket_length, pack
from foldjet.models.design.shared.graphs import capture_step

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from foldjet_engine.modules.esm_if1 import ESMIF1

from foldjet_engine.modules.esm_if1.alphabet import (
    AMINO_ACIDS,
    CATH,
    INDEX,
    PAD,
    TOKENS,
    decode,
    encode,
)


@dataclass(frozen=True)
class Design:
    """One sampled sequence of the target chain."""

    sequence: str
    #: Mean over the designed chain's positions of ``-log p(token | prefix)`` at temperature 1 (``score_sequence``'s ``-ll_fullseq``).
    negative_log_likelihood: float
    #: Fraction of the target chain equal to the structure's own residue.
    recovery: float
    #: ``-log p`` of each sampled token, ``[L]``.
    token_nll: np.ndarray = field(
        repr=False, default_factory=lambda: np.zeros(0, np.float32)
    )


def half_linears(model: ESMIF1) -> ESMIF1:
    """bf16 weights for every ``Linear`` (activations stay fp32 outside the GEMMs: run under ``torch.autocast("cuda", torch.bfloat16)``)."""
    skip = {
        id(m) for m in model.encoder.gvp_encoder.modules()
    }  # the GVP stack stays fp32
    for module in model.modules():
        if isinstance(module, torch.nn.Linear) and id(module) not in skip:
            module.to(torch.bfloat16)
    return model


def _autocast(precision: str):
    # cache_enabled=False: a cast made inside a graph capture would live in the graph's pool (the weights that matter are bf16 already)
    return torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=precision == "bf16", cache_enabled=False
    )


def _upload(destination: torch.Tensor, host: torch.Tensor) -> None:
    """Copy host to device without a stream synchronisation.

    The source is pinned and the copy ``non_blocking``: a pageable ``copy_`` waits for the stream, which would serialise a call behind the replays of
    the one before it.
    """
    if destination.is_cuda:
        destination.copy_(host.pin_memory(), non_blocking=True)
    else:
        destination.copy_(host)


_LETTERS = np.array([ord(t) if len(t) == 1 else 0 for t in TOKENS], dtype=np.uint8)


class _Run:
    """The static buffers and the captured decoding step of one (batch, rows, cache length, encoder length) shape."""

    def __init__(
        self,
        model: ESMIF1,
        precision: str,
        batch: int,
        rows: int,
        cache: int,
        encoder: int,
        device: torch.device,
    ) -> None:
        c = model.config
        self.model, self.precision, self.batch, self.rows, self.cache, self.encoder = (
            model,
            precision,
            batch,
            rows,
            cache,
            encoder,
        )
        n = batch * rows
        cdtype = torch.bfloat16 if precision == "bf16" else torch.float32
        self.self_k, self.self_v = model.decoder.new_self_cache(
            n, cache, dtype=cdtype, device=device
        )
        hd = c.embed_dim // c.heads
        self.cross_k = torch.zeros(
            c.layers, batch, c.heads, encoder, hd, dtype=cdtype, device=device
        )
        self.cross_v = torch.zeros_like(self.cross_k)
        self.cross_mask = torch.zeros(
            batch, 1, 1, encoder, dtype=torch.bool, device=device
        )
        self.token = torch.full((batch, rows), CATH, dtype=torch.long, device=device)
        self.position = torch.zeros((), dtype=torch.long, device=device)
        self.out_tokens = torch.zeros(n, cache, dtype=torch.long, device=device)
        self.out_nll = torch.zeros(n, cache, dtype=torch.float32, device=device)
        self.noise = torch.zeros(
            n, cache, c.vocabulary, dtype=torch.float32, device=device
        )
        self.fixed = torch.full((batch, cache), -1, dtype=torch.long, device=device)
        self.bias = torch.zeros(c.vocabulary, dtype=torch.float32, device=device)
        self.inverse_temperature = torch.ones((), dtype=torch.float32, device=device)
        # the encoder's inputs (the prologue graph reads them) and the two graphs of a call: prologue = encoder + cross-attention cache, step = one position
        self.coords = torch.zeros(
            batch, encoder, 3, 3, dtype=torch.float32, device=device
        )
        self.confidence = torch.zeros(
            batch, encoder, dtype=torch.float32, device=device
        )
        self.padding = torch.ones(batch, encoder, dtype=torch.bool, device=device)
        self.graphs: list[
            torch.cuda.CUDAGraph
        ] = []  # the step, one graph per BUCKET block of the cache (a step reads only the block it is in)
        self.limit: int | None = None
        self.prologue_graph: torch.cuda.CUDAGraph | None = None

    def prologue(self) -> None:
        """Write the encoder, cross-attention keys / values and mask into the step's static buffers and put the step's state back to the start."""
        with _autocast(self.precision):
            encoded = self.model.encoder(self.coords, self.padding, self.confidence)
            k, v = self.model.decoder.cross_cache(encoded)
        self.cross_k.copy_(k)
        self.cross_v.copy_(v)
        self.cross_mask.copy_((~self.padding)[:, None, None, :])
        self.reset()

    def body(self) -> None:
        batch, rows = self.batch, self.rows
        with _autocast(self.precision):
            logits = self.model.decoder.step(
                self.token,
                self.position,
                self.self_k,
                self.self_v,
                self.cross_k,
                self.cross_v,
                self.cross_mask,
                self.limit,
            )
        logits = logits.float() + self.bias
        log_p = torch.log_softmax(logits, dim=-1)
        scaled = logits * self.inverse_temperature + self.noise.index_select(
            1, self.position.view(1)
        ).reshape(batch, rows, -1)  # argmax: zero noise
        chosen = scaled.argmax(-1)
        fixed = self.fixed.index_select(1, self.position.view(1))
        chosen = torch.where(fixed >= 0, fixed, chosen)
        index = self.position.view(1)
        self.out_tokens.index_copy_(1, index, chosen.reshape(-1, 1))
        self.out_nll.index_copy_(
            1, index, (-log_p.gather(-1, chosen.unsqueeze(-1))).reshape(-1, 1)
        )
        self.token.copy_(chosen)
        self.position.add_(1)

    def reset(self) -> None:
        self.token.fill_(CATH)
        self.position.zero_()

    def capture(self) -> None:
        # one eager call on a side stream: cuBLAS / SDPA selection and workspaces are made outside the capture (the inputs are loaded)
        self.prologue_graph, _ = capture_step(
            self.prologue, warmup=1, reset=self.reset, static=None, model="esmif1"
        )
        pool = torch.cuda.graph_pool_handle()
        for block in range(self.cache // BUCKET):
            self.limit = (block + 1) * BUCKET
            graph, _ = capture_step(
                self.body,
                warmup=1,
                reset=self.reset,
                pool=pool,
                static=None,
                model="esmif1",
            )
            self.graphs.append(graph)
        self.limit = None


class Sampler:
    """Samples sequences for batches of backbones; holds one captured step per shape (the second call of a shape launches no capture)."""

    def __init__(
        self, model: ESMIF1, *, precision: str = "bf16", graph: bool = True
    ) -> None:
        if precision not in {"bf16", "fp32"}:
            message = f"precision is bf16 or fp32, not {precision!r}"
            raise ValueError(message)
        self.model, self.precision, self.use_graph = (
            (half_linears(model) if precision == "bf16" else model),
            precision,
            graph,
        )
        self.device = next(model.parameters()).device
        self.step_backend = self.model.connect(
            self.device
        )  # engine kernels of the decoding step where the card has them (ESMIF1DecoderStep)
        self._runs: dict[tuple[int, int, int, int], _Run] = {}

    def run_for(self, batch: int, rows: int, cache: int, encoder: int) -> _Run:
        key = (batch, rows, cache, encoder)
        if key not in self._runs:
            self._runs[key] = _Run(
                self.model, self.precision, batch, rows, cache, encoder, self.device
            )
        return self._runs[key]

    @torch.inference_mode()
    def encode(self, backbones: list[Backbone]):
        coords, confidence, padding = pack(backbones, self.device)
        with _autocast(self.precision):
            return self.model.encoder(coords, padding, confidence), padding

    @torch.inference_mode()
    def submit(
        self,
        backbones: list[Backbone],
        *,
        num: int = 1,
        temperature: float = 1.0,
        seed: int = 0,
        argmax: bool = False,
        fixed: list[str | None] | None = None,
        omit: str = "",
        first: int = 0,
    ) -> Pending:
        """Enqueue a call (encoder, every decoding step, the read-back) and return at once.

        :meth:`Pending.result` waits for it and builds the designs. Calls run in submission order on the card, so the host work of one (noise, uploads, building the designs of the one before)
        happens while the card still replays the one before: submit call ``k + 1`` before asking for the result of call ``k``.
        """
        require_positive_temperature(temperature)
        batch = len(backbones)
        steps = max(b.target_length for b in backbones)
        cache = round_up(steps + 1)
        fixed_host = torch.full((batch, cache), -1, dtype=torch.long)
        for b, spec in enumerate(fixed or []):
            if spec is None:
                continue
            if len(spec) != backbones[b].target_length:
                message = f"fixed[{b}] has {len(spec)} positions, the target chain {backbones[b].target_length}"
                raise ValueError(message)
            fixed_host[b, : len(spec)] = torch.tensor(
                [-1 if c == "-" else INDEX[c] for c in spec], dtype=torch.long
            )
        bias_host = torch.zeros(self.model.config.vocabulary)
        for letter in omit:
            bias_host[INDEX[letter]] = float("-inf")
        coords, confidence, padding = pack(backbones, "cpu")
        run = self.run_for(batch, num, cache, coords.shape[1])
        _upload(run.coords, coords)
        _upload(run.confidence, confidence)
        _upload(run.padding, padding)
        _upload(run.fixed, fixed_host)
        _upload(run.bias, bias_host)
        run.inverse_temperature.fill_(1.0 / temperature)
        if self.use_graph and run.prologue_graph is None:
            run.capture()  # the first call of a shape: warm-up + capture of both graphs (the inputs above are what the warm-up runs on)
        if self.use_graph:
            run.prologue_graph.replay()
        else:
            run.prologue()
        if argmax:
            run.noise.zero_()
        else:
            indices = [
                first + j for _ in range(batch) for j in range(num)
            ]  # sample index: ``first`` is the index of the call's first sample
            for row, stream in enumerate(
                sample_streams(seed, indices, self.device, "draw")
            ):  # one private CUDA generator per sample: drawn on the card, no host read between calls
                run.noise[row].uniform_(generator=stream)
            run.noise.clamp_(1e-12, 1 - 1e-7).log_().neg_().log_().neg_()
        if self.use_graph:
            for step in range(steps):
                run.graphs[step // BUCKET].replay()
        else:
            for _ in range(steps):
                run.body()
        rows = batch * num
        pinned = self.device.type == "cuda"
        tokens = torch.empty(rows, steps, dtype=torch.long, pin_memory=pinned)
        nll = torch.empty(rows, steps, dtype=torch.float32, pin_memory=pinned)
        tokens.copy_(run.out_tokens[:, :steps], non_blocking=True)
        nll.copy_(run.out_nll[:, :steps], non_blocking=True)
        done = torch.cuda.Event() if pinned else None
        if done is not None:
            done.record()
        return Pending(backbones, num, tokens, nll, done)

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
        first: int = 0,
    ) -> list[list[Design]]:
        """Sample ``num`` sequences for each backbone.

        ``fixed[b]`` is a string of the target's length, ``-`` where the position is sampled and an
        amino acid where it is kept (the original's ``partial_seq``). ``omit`` lists residue letters (or any alphabet token) never drawn.
        """
        return self.submit(
            backbones,
            num=num,
            temperature=temperature,
            seed=seed,
            argmax=argmax,
            fixed=fixed,
            omit=omit,
            first=first,
        ).result()

    def sample_stream(self, calls: Iterable[dict]) -> Iterator[list[list[Design]]]:
        """Yield the results of ``calls`` (each the keyword arguments of :meth:`sample`, ``backbones`` included), in order.

        Call ``k + 1`` is already enqueued while the designs of call ``k`` are built: the card does not wait for the host between calls.
        """
        pending: Pending | None = None
        for call in calls:
            following = self.submit(**call)
            if pending is not None:
                yield pending.result()
            pending = following
        if pending is not None:
            yield pending.result()


class Pending:
    """A submitted call: the read-back is in flight; :meth:`result` waits for it and builds the designs (once)."""

    def __init__(
        self,
        backbones: list[Backbone],
        num: int,
        tokens: torch.Tensor,
        nll: torch.Tensor,
        done: torch.cuda.Event | None,
    ) -> None:
        self.backbones, self.num, self._tokens, self._nll, self._done = (
            backbones,
            num,
            tokens,
            nll,
            done,
        )
        self._results: list[list[Design]] | None = None

    def result(self) -> list[list[Design]]:
        if self._results is None:
            if self._done is not None:
                self._done.synchronize()
            self._results = self._designs()
            self._tokens = self._nll = None  # type: ignore[assignment]
        return self._results

    def _designs(self) -> list[list[Design]]:
        num = self.num
        tokens = self._tokens.numpy().reshape(len(self.backbones), num, -1)
        nll = self._nll.numpy().reshape(len(self.backbones), num, -1)
        letters = _LETTERS[tokens]
        results = []
        for b, backbone in enumerate(self.backbones):
            n = backbone.target_length
            same = (tokens[b, :, :n] == np.array(encode(backbone.sequence))).sum(axis=1)
            plain = bool(
                letters[b, :, :n].all()
            )  # every token a one-letter residue: the sequences are read straight off the lookup table
            designs = []
            for r in range(num):
                sequence = (
                    letters[b, r, :n].tobytes().decode("ascii")
                    if plain
                    else decode(tokens[b, r, :n])
                )
                token_nll = nll[b, r, :n].astype(np.float32)
                designs.append(
                    Design(
                        sequence, float(token_nll.mean()), int(same[r]) / n, token_nll
                    )
                )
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
def logits(
    model: ESMIF1, backbone: Backbone, sequences: list[str], *, precision: str = "fp32"
) -> torch.Tensor:
    """Teacher-forced logits ``[N, L, vocabulary]`` of ``sequences`` (each the target chain's length) given the backbone."""
    device = next(model.parameters()).device
    n = backbone.target_length
    for s in sequences:
        if len(s) != n:
            message = f"a sequence of {len(s)} residues for a target chain of {n}"
            raise ValueError(message)
    coords, confidence, padding = pack([backbone], device)
    tokens = torch.tensor(
        [[CATH, *encode(s)] for s in sequences], dtype=torch.long, device=device
    )
    with _autocast(precision):
        enc = model.encoder(coords, padding, confidence)
        count = tokens.shape[0]
        return model.decoder(
            tokens[:, :-1], enc.expand(count, -1, -1), padding.expand(count, -1)
        ).float()


def score(
    model: ESMIF1, backbone: Backbone, sequences: list[str], *, precision: str = "fp32"
) -> list[Score]:
    out = logits(model, backbone, sequences, precision=precision)
    log_p = torch.log_softmax(out, dim=-1)
    tokens = torch.tensor([encode(s) for s in sequences], device=out.device)
    own = log_p.gather(-1, tokens.unsqueeze(-1)).squeeze(-1).cpu().numpy()
    n = backbone.target_length
    finite = np.all(np.isfinite(backbone.coords[:n]), axis=(-1, -2))
    return [
        Score(
            row, float(row.mean()), float((row * finite).sum() / max(finite.sum(), 1))
        )
        for row in own
    ]


__all__ = [
    "AMINO_ACIDS",
    "PAD",
    "TOKENS",
    "Design",
    "Sampler",
    "Score",
    "bucket_length",
    "half_linears",
    "logits",
    "score",
]
