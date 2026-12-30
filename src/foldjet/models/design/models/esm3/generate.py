"""Iterative masked decoding of one ESM3 track, batched and CUDA-graphed.

The release's ``ESM3.generate`` (``esm.utils.generation.iterative_sampling_tokens``) decodes
a track in ``num_steps`` rounds: one forward, a sample at every masked position, and the
``num_to_sample`` positions the schedule asks for (lowest entropy, or random) are kept. The
rounds here are the same rounds. What differs, all of it by construction rather than by
approximation:

* only the decoded track is sampled (the release also samples, and throws away, the other
  four tracks every round);
* the draws come from FoldJet's seed module: sample ``i`` of a run owns one CUDA generator,
  ``derive(seed, "sample", i, "esm3")``, so a sample does not depend on how many were asked
  for. The release's own random stream is not reproduced;
* ``num_to_sample`` is a pure function of the step, the schedule and the number of masked
  positions, so it is computed on the host once and no round reads a value back from the
  card: a batch of designs is one forward replay plus a few small kernels per round;
* a forward is a CUDA graph per ``(batch, bucket, track, frames)`` (design buckets of 64
  tokens), with a key mask where a design is shorter than its bucket.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from foldjet.models.design.generation.sequence_base import (
    round_up,
    sample_streams,
    tight_rows,
)
from foldjet.models.design.models.esm3 import constants as C
from foldjet.models.design.models.esm3.model import (
    ESM3,
    Prompt,
    build_prompt,
    load_trunk,
    tf32_matmul,
)
from foldjet.models.design.shared.loading import warm_the_card

if TYPE_CHECKING:
    from collections.abc import Sequence

#: The four tracks of one token per residue and the function track (8 tokens per residue). The residue-annotation
#: track can be prompted but not decoded: the release refuses to iterate it as well.
TRACKS = ("sequence", "structure", "secondary_structure", "sasa", "function")
_MASK = {
    "sequence": C.SEQUENCE_MASK,
    "structure": C.STRUCTURE_MASK,
    "secondary_structure": C.SS8_PAD,
    "sasa": C.SASA_PAD,
    "function": C.INTERPRO_PAD,
}
_PAD = {
    "sequence": C.SEQUENCE_PAD,
    "structure": C.STRUCTURE_PAD,
    "secondary_structure": C.SS8_PAD,
    "sasa": C.SASA_PAD,
    "function": 0,
}
_BOS = {
    "sequence": C.SEQUENCE_BOS,
    "structure": C.STRUCTURE_BOS,
    "secondary_structure": C.SS8_PAD,
    "sasa": C.SASA_PAD,
    "function": 0,
}
_EOS = {
    "sequence": C.SEQUENCE_EOS,
    "structure": C.STRUCTURE_EOS,
    "secondary_structure": C.SS8_PAD,
    "sasa": C.SASA_PAD,
    "function": 0,
}
#: tokens per residue of each track
_DEPTH = {"function": 8}
#: mean probability of "none" over the 8 depths above which a position is decoded as having no function
_NONE_THRESHOLD = 0.05
#: Ids a track may be sampled from: everything that is not special (``get_invalid_tokenizer_ids`` of the release).
_VALID = {
    "sequence": tuple(
        i for i in range(len(C.SEQUENCE_VOCAB)) if i not in C.SEQUENCE_SPECIAL_IDS
    ),
    "structure": tuple(range(C.CODEBOOK)),
    "secondary_structure": tuple(range(3, C.SS8_TOKENS)),
    "sasa": tuple(range(3, C.SASA_TOKENS)),
}


def schedule_fraction(name: str, t: float) -> float:
    """Fraction of the track still masked after a round (``t`` in 0..1 of the rounds done): cosine or linear."""
    if name == "cosine":
        return math.cos(t * math.pi * 0.5)
    if name == "linear":
        return 1 - t
    message = f"unknown schedule {name!r}; known: cosine, linear"
    raise ValueError(message)


@dataclass(frozen=True)
class GenerationConfig:
    """What ``esm.sdk.api.GenerationConfig`` is, for the tracks this model decodes."""

    track: str = "sequence"
    steps: int = 20
    schedule: str = "cosine"
    strategy: str = "random"  # or "entropy"
    temperature: float = 1.0
    temperature_annealing: bool = True
    top_p: float = 1.0
    #: Condition on the coordinates through the geometric attention only (the release's default),
    #: or on the structure tokens as well.
    condition_on_coordinates_only: bool = True
    #: Run each batch at its longest design rounded up to 8 rows instead of the whole 64-token bucket (the rows past a design are masked: the same logits, fewer rows).
    tight_extent: bool = True

    def __post_init__(self) -> None:
        if self.track not in TRACKS:
            message = f"cannot decode track {self.track!r}; known: {list(TRACKS)}"
            raise ValueError(message)
        if self.strategy not in ("random", "entropy"):
            message = f"unknown strategy {self.strategy!r}; known: random, entropy"
            raise ValueError(message)
        if self.steps < 1:
            message = "steps must be at least 1"
            raise ValueError(message)
        schedule_fraction(self.schedule, 0.0)


@dataclass
class Design:
    """One protein as five tracks of tokens (``[length + 2]``, BOS ... EOS); ``None`` = nothing given (all masked)."""

    length: int
    sequence: np.ndarray | None = None
    structure: np.ndarray | None = None
    secondary_structure: np.ndarray | None = None
    sasa: np.ndarray | None = None
    #: ``[length + 2, 8]`` function tokens (None: not prompted, all pad) and ``[length + 2, 16]`` residue-annotation tokens
    function: np.ndarray | None = None
    residue: np.ndarray | None = None
    #: ``[length + 2, 3, 3]`` N / CA / C, ``inf`` at BOS / EOS and where unknown
    coordinates: np.ndarray | None = None
    #: filled by function decoding: ``functions.Annotation`` list
    annotations: list | None = None
    #: filled by structure decoding
    plddt: np.ndarray | None = None
    ptm: float | None = None
    backbone: np.ndarray | None = None
    extra: dict = field(default_factory=dict)

    def track(self, name: str) -> np.ndarray:
        """The tokens of ``name``, or the all-masked default of this length."""
        tokens = getattr(self, name)
        if tokens is not None:
            return tokens
        out = np.full(
            (self.length + 2, *([_DEPTH[name]] if name in _DEPTH else [])),
            _MASK[name],
            np.int64,
        )
        out[0], out[-1] = _BOS[name], _EOS[name]
        return out


def top_p_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """The release's nucleus filter on ``[..., V]`` logits (at least one token always stays)."""
    if top_p >= 1.0:
        return logits
    sorted_logits, order = torch.sort(logits, dim=-1, descending=True)
    keep = sorted_logits.softmax(-1).cumsum(-1) <= top_p
    keep[..., 0] = True
    drop = torch.zeros_like(keep).scatter(-1, order, ~keep)
    return logits.masked_fill(drop, torch.finfo(logits.dtype).min)


def num_to_sample(config: GenerationConfig, total: int) -> list[int]:
    """Tokens kept in each round for a track with ``total`` masked positions (the release's schedule, host side)."""
    steps = config.steps if not 0 < total < config.steps else total
    out, still = [], total
    for step in range(steps):
        target = int(
            schedule_fraction(config.schedule, (step + 1) / steps) * total + 0.1
        )
        keep = max(still - target, 0)
        out.append(keep)
        still -= keep
    return out


def temperatures(config: GenerationConfig, steps: int) -> list[float]:
    if not config.temperature_annealing:
        return [config.temperature] * steps
    return [
        max(config.temperature - step / max(1, steps - 1), 0.001) ** 2
        for step in range(steps)
    ]


class _StepGraph:
    """The forward of one ``(batch, bucket, track)`` shape: static inputs, one CUDA graph (or eager calls)."""

    def __init__(
        self,
        model: ESM3,
        batch: int,
        length: int,
        track: str,
        *,
        frames: bool,
        padded: bool,
        graph: bool,
        pool,
        function: bool = False,
        residue: bool = False,
    ) -> None:
        device = model.device
        self.model, self.track = model, track
        i64 = {"dtype": torch.long, "device": device}
        self.sequence = torch.full((batch, length), C.SEQUENCE_PAD, **i64)
        self.structure = torch.full(
            (batch, length), C.STRUCTURE_PAD, **i64
        )  # what the model reads (specials overridden)
        self.secondary_structure = torch.zeros((batch, length), **i64)
        self.sasa = torch.zeros((batch, length), **i64)
        self.confidence = torch.zeros((batch, length), **i64)
        self.function = (
            torch.zeros((batch, length, 8), **i64)
            if (function or track == "function")
            else None
        )
        self.residue = torch.zeros((batch, length, 16), **i64) if residue else None
        self.real = (
            torch.zeros((batch, length), dtype=torch.bool, device=device)
            if padded
            else None
        )
        # frames are built once per batch (the coordinates never change in a run), outside the replayed graph
        self.frames = None
        if frames:
            rot = torch.eye(3, device=device).expand(batch, length, 3, 3).contiguous()
            self.frames = (
                rot,
                torch.zeros(batch, length, 3, device=device),
                torch.zeros(batch, length, dtype=torch.bool, device=device),
            )
        self.out: torch.Tensor | None = None
        self.graph = None
        if graph:
            self._capture(pool)

    def _prompt(self) -> Prompt:
        return Prompt(
            self.sequence,
            self.structure,
            self.secondary_structure,
            self.sasa,
            self.confidence,
            self.real,
            self.frames,
            self.function,
            self.residue,
        )

    def _capture(self, pool) -> None:
        from foldjet.models.design.shared.graphs import capture_step

        self.graph, self.out = capture_step(
            lambda: self.model.logits(self._prompt(), self.track),
            pool=pool,
            static=None,
            model="esm3",
        )

    def load(
        self,
        tokens: dict[str, torch.Tensor],
        coordinates: torch.Tensor | None,
        real: torch.Tensor | None,
    ) -> None:
        """Copy a batch's prompt into the static inputs (the release's special-position overrides and frames included)."""
        built = build_prompt(
            tokens["sequence"],
            tokens["structure"],
            tokens["secondary_structure"],
            tokens["sasa"],
            coordinates,
            real=real,
        )
        self.sequence.copy_(built.sequence)
        self.structure.copy_(built.structure)
        self.secondary_structure.copy_(built.secondary_structure)
        self.sasa.copy_(built.sasa)
        self.confidence.copy_(built.confidence)
        if self.function is not None and "function" in tokens:
            self.function.copy_(tokens["function"])
        if self.residue is not None and "residue" in tokens:
            self.residue.copy_(tokens["residue"])
        if self.real is not None and real is not None:
            self.real.copy_(real)
        if built.frames is not None:
            assert self.frames is not None
            for static, new in zip(self.frames, built.frames, strict=True):
                static.copy_(new)

    def set_track(self, track: str, tokens: torch.Tensor) -> None:
        """Write the decoded track of the static prompt (device to device, no host read)."""
        getattr(self, track).copy_(tokens)

    def __call__(self) -> torch.Tensor:
        if self.graph is None:
            return self.model.logits(self._prompt(), self.track)
        self.graph.replay()
        assert self.out is not None
        return self.out


def connect_trunk_ops(net: torch.nn.Module, plan, device) -> dict[str, dict]:
    """Backends of the engine's ESM3 ops (``QKNormRotary``, ``AddLayerNorm``, ``RotaryQK``, ``SwiGLUGate``, ``GeometricAttentionCore``: ``kernels/esm3_trunk``) of ``net``, by the plan's policy.

    ``RotaryQK`` takes bf16 activations only: in a network held in fp32 it runs on the engine's reference backend without a refusal; the other ops take bf16 or fp32.
    Reported like ``apply_plan`` does: ``{module name: {"op", "backend", "requested", "reason"}}``.
    """
    from foldjet_engine.modules import (
        AddLayerNorm,
        GeometricAttentionCore,
        QKNormRotary,
        RotaryQK,
        SwiGLUGate,
    )

    from foldjet.models.modules.engine.backends import choose_backend
    from foldjet.models.modules.engine.policy import guard

    first = next(iter(net.parameters()), None)
    half = first is not None and first.dtype == torch.bfloat16
    report = {}
    for name, module in net.named_modules():
        if isinstance(
            module,
            (QKNormRotary, AddLayerNorm, RotaryQK, SwiGLUGate, GeometricAttentionCore),
        ):
            eligible = half or not isinstance(
                module, RotaryQK
            )  # every op but the rotary of the function decoder also has an fp32 kernel
            backend, reason = (
                choose_backend(plan.backend, type(module), device)
                if eligible
                else ("pytorch", None)
            )
            module.set_backend(backend)
            guard(module, plan.unsupported)
            report[name] = {
                "op": "esm3_trunk",
                "backend": backend,
                "requested": plan.backend,
                "reason": reason,
            }
    return report


class Esm3:
    """The open small model with its structure tokenizer, ready to decode tracks."""

    def __init__(
        self, trunk: ESM3, encoder=None, decoder=None, *, graph: bool = True
    ) -> None:
        self.trunk, self.encoder, self.decoder = trunk, encoder, decoder
        self.use_graph = graph and trunk.device.type == "cuda"
        self._graphs: dict[tuple, _StepGraph] = {}
        self._pool = torch.cuda.graph_pool_handle() if self.use_graph else None
        self.trunk.prepare()
        self.backends = self._install_backends()

    def _install_backends(self) -> dict[str, dict]:
        """Give the engine LayerNorms of the three networks this card's backend plan; the choice per module is reported (never silent)."""
        from foldjet.models.modules.engine.backends import BackendPlan
        from foldjet.models.modules.engine.policy import apply_plan

        plan = BackendPlan.make()
        report = {}
        for name, net in (
            ("trunk", self.trunk),
            ("encoder", self.encoder),
            ("decoder", self.decoder),
        ):
            if net is not None:
                report[name] = {
                    **apply_plan(net, plan, self.device),
                    **{
                        f"{k} (esm3 op)": v
                        for k, v in connect_trunk_ops(net, plan, self.device).items()
                    },
                }
        return report

    @classmethod
    def from_directory(
        cls,
        directory: str | Path,
        device: str = "cuda",
        *,
        graph: bool = True,
        structure: bool = True,
    ) -> Esm3:
        """Read the released checkpoints below ``directory`` (the layout ``data/weights/*.pth`` of the Hugging Face repo)."""
        from foldjet_engine.kernels import esm3_trunk
        from foldjet_engine.kernels.layernorm.cuda import pipe

        from foldjet.models.design.models.esm3 import vqvae

        root = Path(directory)
        # the CUDA context and the engine libraries come up beside the host reading the checkpoint
        loaders = (esm3_trunk._fused_ext, esm3_trunk._ext, pipe._ext)
        warming = warm_the_card(device, *loaders)
        trunk = load_trunk(str(root / C.WEIGHT_FILES["trunk"]), device)
        encoder = decoder = None
        if structure:
            encoder = vqvae.load_encoder(str(root / C.WEIGHT_FILES["encoder"]), device)
            decoder = vqvae.load_decoder(str(root / C.WEIGHT_FILES["decoder"]), device)
        if warming is not None:
            warming.join()
        model = cls(trunk, encoder, decoder, graph=graph)
        model.root = root
        return model

    root: Path | None = None
    _function_data = None
    _function_decoder = None
    _function_state = None
    capture_lock = threading.Lock()
    graph_ready = threading.Event()

    def preload_function(self):
        """Read the function tables and build the decoder on the card from a thread beside the generating card.

        The checkpoint is read on the CPU, copied to the card on a side stream and the network is run once on a full chunk
        (the cuBLAS and LayerNorm plans of the decode), so that nothing of the decode start-up is left for the end of the run.
        """
        from foldjet.models.design.models.esm3.functions import (
            FunctionData,
            read_decoder_state,
        )

        data = FunctionData(self.root)
        state = read_decoder_state(self.root)
        self.graph_ready.wait(
            timeout=120
        )  # after the first capture; the card is busy with replays from then on
        stream = torch.cuda.Stream(self.device)
        with self.capture_lock, torch.cuda.stream(stream):
            self._function_state = state
            decoder = self.function_decoder()
            decoder.warm()
        stream.synchronize()
        return data, decoder

    def adopt_function(self, loaded) -> None:
        self._function_data, self._function_decoder = loaded

    def function_tables(self):
        """The keyword / InterPro / residue-annotation tables of `<weights>/data` (read on first use)."""
        from foldjet.models.design.models.esm3.functions import FunctionData

        if self._function_data is None:
            if self.root is None:
                message = "the function tables need the weights directory (Esm3.from_directory)"
                raise RuntimeError(message)
            self._function_data = FunctionData(self.root)
        return self._function_data

    def function_decoder(self):
        """The function-token decoder network (read on first use), with the engine LayerNorm plan applied."""
        from foldjet.models.design.models.esm3.functions import load_decoder
        from foldjet.models.modules.engine.backends import BackendPlan
        from foldjet.models.modules.engine.policy import apply_plan

        if self._function_decoder is None:
            if self.root is None:
                message = "the function decoder needs the weights directory (Esm3.from_directory)"
                raise RuntimeError(message)
            net = load_decoder(self.root, self.device, self._function_state)
            self._function_state = None
            plan = BackendPlan.make()
            self.backends["function_decoder"] = {
                **apply_plan(net, plan, self.device),
                **{
                    f"{k} (esm3 op)": v
                    for k, v in connect_trunk_ops(net, plan, self.device).items()
                },
            }
            self._function_decoder = net
        return self._function_decoder

    @property
    def device(self) -> torch.device:
        return self.trunk.device

    # ------------------------------------------------------------------ structure <-> tokens
    @torch.no_grad()
    def tokenize_backbone(self, backbone: np.ndarray) -> Design:
        """A :class:`Design` conditioned on ``[L, 3 or more, 3]`` backbone coordinates (NaN where a residue has none)."""
        if self.encoder is None:
            message = "this model was loaded without the structure tokenizer"
            raise RuntimeError(message)
        coords = torch.as_tensor(
            np.asarray(backbone, np.float32)[:, :3], device=self.device
        )[None]
        length = coords.shape[1]
        index = torch.arange(1, length + 1, device=self.device)[None]
        tokens = self.encoder.encode(coords, index)[0].cpu().numpy().astype(np.int64)
        padded = np.full((length + 2, 3, 3), np.inf, np.float32)
        padded[1:-1] = np.asarray(backbone, np.float32)[:, :3]
        structure = np.concatenate(
            [[C.STRUCTURE_BOS], tokens, [C.STRUCTURE_EOS]]
        ).astype(np.int64)
        return Design(length=length, structure=structure, coordinates=padded)

    @torch.no_grad()
    def decode_structure(self, designs: Sequence[Design]) -> None:
        """Fill ``backbone`` (``[L, 4, 3]`` N CA C O), ``plddt`` (0..1) and ``ptm`` of designs whose structure track is fully decoded."""
        from foldjet.models.design.models.esm3.frames import infer_oxygen

        if self.decoder is None:
            message = "this model was loaded without the structure tokenizer"
            raise RuntimeError(message)
        by_length: dict[int, list[Design]] = {}
        for design in designs:
            if design.structure is None or (design.structure == C.STRUCTURE_MASK).any():
                continue
            by_length.setdefault(design.length, []).append(design)
        for group in by_length.values():
            tokens = torch.as_tensor(
                np.stack([d.structure for d in group]), device=self.device
            )
            # fp32 GEMMs on TF32 tensor cores (IEEE FFMA otherwise: 3x slower)
            with tf32_matmul():
                out = self.decoder.decode(tokens)
            for row, design in enumerate(group):
                bb = out["bb_pred"][row, 1:-1]
                design.backbone = (
                    torch.cat([bb, infer_oxygen(bb)[:, None]], dim=1).cpu().numpy()
                )
                design.plddt = out["plddt"][row, 1:-1].cpu().numpy()
                design.ptm = float(out["ptm"][row])

    # ------------------------------------------------------------------ decoding
    def _graph_for(
        self,
        batch: int,
        length: int,
        track: str,
        frames: bool,
        padded: bool,
        function: bool = False,
        residue: bool = False,
    ) -> _StepGraph:
        key = (batch, length, track, frames, padded, function, residue)
        if key not in self._graphs:
            # a capture must not meet a CUDA call of another thread (`preload_function` copies the decoder in one)
            with self.capture_lock:
                self._graphs[key] = _StepGraph(
                    self.trunk,
                    batch,
                    length,
                    track,
                    frames=frames,
                    padded=padded,
                    graph=self.use_graph,
                    pool=self._pool,
                    function=function,
                    residue=residue,
                )
            self.graph_ready.set()
        return self._graphs[key]

    def generate(
        self,
        designs: Sequence[Design],
        config: GenerationConfig,
        *,
        seed: int = 0,
        first_index: int = 0,
        batch_size: int = 16,
    ) -> list[Design]:
        """Decode ``config.track`` of every design; sample ``first_index + i`` owns the draws of ``designs[i]``.

        Designs of one bucket of 64 tokens (and with / without coordinates) share a forward; the result
        does not depend on how they are grouped.
        """
        out: list[Design | None] = [None] * len(designs)
        for group in self._groups(designs, batch_size):
            done = self._generate_group(
                [designs[i] for i in group],
                config,
                seed,
                [first_index + i for i in group],
            )
            for i, result in zip(group, done, strict=True):
                out[i] = result
        return [d for d in out if d is not None]

    @staticmethod
    def _groups(designs: Sequence[Design], batch_size: int) -> list[list[int]]:
        """Group the designs (as indices) that share one forward: a 64-token bucket, with / without coordinates, function and residue prompts."""
        keyed: dict[tuple, list[int]] = {}
        for i, design in enumerate(designs):
            keyed.setdefault(
                (
                    round_up(design.length + 2),
                    design.coordinates is None,
                    design.function is None,
                    design.residue is None,
                ),
                [],
            ).append(i)
        return [
            members[lo : lo + batch_size]
            for members in keyed.values()
            for lo in range(0, len(members), batch_size)
        ]

    def prepare(
        self,
        designs: Sequence[Design],
        tracks: Sequence[str],
        *,
        batch_size: int = 16,
        tight: bool = True,
    ) -> None:
        """Capture the step graphs of every track of a multi-track run before the first track decodes.

        Each capture is the same host work wherever it happens; made here it no longer sits between two tracks, where the card waits for it
        (a ``--generate sequence --generate structure`` run otherwise idles 0.1-0.2 s inside its steady window). The shapes are those
        :meth:`_generate_group` asks for: the graphs, and so the designs, are the same.
        """
        if not self.use_graph or len(tracks) <= 1:
            return
        for group in self._groups(designs, batch_size):
            members = [designs[i] for i in group]
            width = tight_rows(max(d.length + 2 for d in members), tight=tight)
            padded = any(d.length + 2 != width for d in members)
            coordinates = any(d.coordinates is not None for d in members)
            for track in tracks:
                self._graph_for(
                    len(members),
                    width,
                    track,
                    coordinates,
                    padded,
                    members[0].function is not None,
                    members[0].residue is not None,
                )

    @torch.no_grad()
    def _generate_group(
        self,
        designs: list[Design],
        config: GenerationConfig,
        seed: int,
        indices: list[int],
    ) -> list[Design]:
        device, track = self.device, config.track
        batch = len(designs)
        lengths = [d.length + 2 for d in designs]
        width = tight_rows(max(lengths), tight=config.tight_extent)
        padded = any(n != width for n in lengths)

        def stack(
            name: str, depth: int | None = None, source: str | None = None
        ) -> torch.Tensor:
            depth = _DEPTH.get(name) if depth is None else depth
            rows = np.full(
                (batch, width, *([depth] if depth else [])), _PAD.get(name, 0), np.int64
            )
            for row, design in enumerate(designs):
                rows[row, : design.length + 2] = (
                    design.track(name) if source is None else getattr(design, source)
                )
            return torch.as_tensor(rows, device=device)

        prompt = {name: stack(name) for name in TRACKS}
        function_prompted = designs[0].function is not None
        residue_prompted = designs[0].residue is not None
        if residue_prompted:
            prompt["residue"] = stack("residue", 16, "residue")
        coordinates = None
        if any(d.coordinates is not None for d in designs):
            host = np.full((batch, width, 3, 3), np.inf, np.float32)
            for row, design in enumerate(designs):
                if design.coordinates is not None:
                    host[row, : design.length + 2] = design.coordinates
            coordinates = torch.as_tensor(host, device=device)
            if config.condition_on_coordinates_only:
                # the structure tokens are dropped and the coordinates stay, as the release does before decoding
                special = prompt["structure"] >= C.CODEBOOK
                prompt["structure"] = torch.where(
                    special,
                    prompt["structure"],
                    torch.full_like(prompt["structure"], C.STRUCTURE_MASK),
                )
        lengths_device = torch.as_tensor(lengths, device=device)[:, None]
        position = torch.arange(width, device=device)[None, :]
        real = (position < lengths_device) if padded else None
        # the "|" of a complex: no residue, nothing to decode there (the model reads its structure token as chain break)
        chain_break = prompt["sequence"] == C.SEQUENCE_CHAINBREAK

        mask_id = _MASK[track]

        def masked(values: torch.Tensor) -> torch.Tensor:
            return (values == mask_id).all(-1) if track in _DEPTH else values == mask_id

        eligible_all = (position >= 1) & (position < lengths_device - 1) & ~chain_break
        tokens = prompt[track].clone()
        if track == "structure":
            tokens = torch.where(
                chain_break, torch.full_like(tokens, C.STRUCTURE_CHAINBREAK), tokens
            )
        totals = (
            (masked(tokens) & eligible_all).sum(-1).tolist()
        )  # the one read-back of a run
        if min(totals) == 0:
            message = f"cannot sample {track}: a design has no masked position"
            raise ValueError(message)
        plans = [num_to_sample(config, total) for total in totals]
        rounds = max(len(plan) for plan in plans)
        keep_all = torch.as_tensor(
            [
                [plan[t] if t < len(plan) else 0 for plan in plans]
                for t in range(rounds)
            ],
            device=device,
        )
        kmax = [
            max(plan[t] if t < len(plan) else 0 for plan in plans)
            for t in range(rounds)
        ]
        temps = [temperatures(config, len(plan)) for plan in plans]
        temp_all = torch.as_tensor(
            [[row[t] if t < len(row) else 1.0 for row in temps] for t in range(rounds)],
            device=device,
            dtype=torch.float32,
        )

        step = self._graph_for(
            batch,
            width,
            track,
            coordinates is not None,
            padded,
            function_prompted,
            residue_prompted,
        )
        step.load(prompt, coordinates, real)
        if track == "structure" and bool(chain_break.any()):
            step.set_track(track, tokens)

        generators = sample_streams(seed, indices, device, ("esm3", track))
        if track not in _DEPTH:
            valid = torch.zeros(_head_size(track), dtype=torch.bool, device=device)
            valid[list(_VALID[track])] = True
        for t in range(rounds):
            if track in _DEPTH:
                # the release's function sampling: argmax per depth of the (annealed) distribution, "none" at positions
                # where the mean probability of none over the 8 depths is above 5 %; no draw is involved
                from foldjet.models.design.models.esm3.functions import NONE

                scaled = (
                    top_p_filter(step(), config.top_p)
                    / temp_all[t].clamp_min(1e-6)[:, None, None, None]
                )
                log_p = scaled.log_softmax(-1)  # [B, W, 8, 260]
                where_none = log_p[..., NONE].exp().mean(-1) > _NONE_THRESHOLD
                none_column = torch.arange(log_p.shape[-1], device=device) == NONE
                log_p = log_p.masked_fill(
                    (~where_none)[..., None, None] & none_column, float("-inf")
                )
                sampled = torch.where(
                    where_none[..., None],
                    torch.full_like(log_p[..., 0], NONE, dtype=torch.long),
                    log_p.argmax(-1),
                )
                clean = log_p.masked_fill(torch.isneginf(log_p), 0.0)
                entropy = -(log_p.exp() * clean).sum(-1).sum(-1)
                if config.strategy == "entropy":
                    score = entropy
                else:
                    score = torch.stack(
                        [
                            torch.rand(width, generator=g, device=device)
                            for g in generators
                        ]
                    )
            else:
                logits = top_p_filter(
                    step().masked_fill(~valid, float("-inf")), config.top_p
                )
                if config.strategy == "entropy":
                    log_probs = logits.log_softmax(-1)
                    score = -(
                        log_probs.exp()
                        * log_probs.masked_fill(torch.isneginf(log_probs), 0.0)
                    ).sum(-1)
                else:
                    score = torch.stack(
                        [
                            torch.rand(width, generator=g, device=device)
                            for g in generators
                        ]
                    )
            if kmax[t] == 0:
                continue
            if track not in _DEPTH:
                if config.temperature == 0:
                    sampled = logits.argmax(-1)
                else:
                    noise = torch.stack(
                        [
                            _gumbel(g, tuple(logits.shape[1:]), device)
                            for g in generators
                        ]
                    )
                    sampled = (logits + temp_all[t][:, None, None] * noise).argmax(-1)
            eligible = masked(tokens) & eligible_all
            chosen = (
                score.masked_fill(~eligible, float("inf"))
                .topk(kmax[t], dim=-1, largest=False)
                .indices
            )  # [B, k]
            take = (
                torch.arange(kmax[t], device=device)[None, :] < keep_all[t][:, None]
            ) & eligible.gather(1, chosen)
            if track in _DEPTH:
                index = chosen[..., None].expand(-1, -1, _DEPTH[track])
                new = torch.where(
                    take[..., None], sampled.gather(1, index), tokens.gather(1, index)
                )
                tokens = tokens.scatter(1, index, new)
            else:
                tokens = tokens.scatter(
                    1,
                    chosen,
                    torch.where(
                        take, sampled.gather(1, chosen), tokens.gather(1, chosen)
                    ),
                )
            step.set_track(track, tokens)

        host = tokens.cpu().numpy()
        results = []
        for row, design in enumerate(designs):
            updated = Design(**design.__dict__)
            setattr(updated, track, host[row, : design.length + 2].copy())
            results.append(updated)
        return results

    # ------------------------------------------------------------------ function tokens -> annotations
    @torch.no_grad()
    def decode_function(self, designs: Sequence[Design]) -> None:
        """Fill ``annotations`` of every design whose function track is decoded (``functions.FunctionDecoder.decode``)."""
        data, decoder = self.function_tables(), self.function_decoder()
        todo = [d for d in designs if d.function is not None]
        found = decoder.decode_many(
            data, [torch.as_tensor(d.function, device=self.device) for d in todo]
        )
        for design, decoded in zip(todo, found, strict=True):
            design.annotations = decoded


def _head_size(track: str) -> int:
    return {
        "sequence": 64,
        "structure": C.CODEBOOK,
        "secondary_structure": C.SS8_TOKENS,
        "sasa": C.SASA_TOKENS,
    }[track]


def _gumbel(
    generator: torch.Generator, shape: tuple[int, ...], device: torch.device
) -> torch.Tensor:
    uniform = torch.rand(*shape, generator=generator, device=device).clamp_(
        1e-20, 1 - 1e-7
    )
    return -torch.log(-torch.log(uniform))
