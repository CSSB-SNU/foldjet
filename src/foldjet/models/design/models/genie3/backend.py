"""``foldjet design generate genie3``: the :class:`~foldjet.models.design.generation.native.DesignBackend` of Genie 3 (and Genie 2).

``--spec`` is the flat spec the native path reads (``length: 50-100``; no target: an unconditional chain of Calpha tokens), ``--weights`` the
release directory (``pretrained/v1`` holding ``config.yaml`` and ``checkpoints/step=N.ckpt``) or a ``.ckpt``; the designs are Calpha traces
written as mmCIF by the shared writer. The spec's own keys: ``direction_scale`` (0.8 up to 300 residues, 0.0 above, as the release's README
says), ``n_sample_step`` (default 100), ``eta``, ``noise_scale``, ``batch_size``, ``precision`` (``bf16`` default: the pair stack on the engine's bf16 TriMul / transition kernels with an fp32 stream; ``tf32``; ``fp32``).

Designs are padded to the 64-token design bucket and masked, so one captured graph serves every length of a bucket, and a batch holds designs
of different lengths (``pad_across_lengths``).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from foldjet.models.design.generation.native import DesignTask, GeneratedDesign
from foldjet.models.design.generation.sampler_base import (
    announce_backends,
    sample_streams,
    tight_rows,
)
from foldjet.models.design.models.genie3 import checkpoint
from foldjet.models.design.models.genie3.model import (
    PAIR_QUANTUM,
    Genie3Config,
    Genie3Denoiser,
    build_static,
)
from foldjet.models.design.models.genie3.sampler import DDIMConfig, Run
from foldjet.models.design.shared import report, terms

if TYPE_CHECKING:
    from foldjet.models.design.models.genie3.model import Static

__all__ = ["NativeGenie3Backend", "load_model"]

#: The README's ``direction_scale``: chains up to this many residues take 0.8, longer ones 0.0.
SHORT_CHAIN = 300
#: The pair stack's precision unless the spec says ``precision``: ``bf16`` (the engine's AlphaFold 2 TriMul / transition kernels on bf16 operands, the pair stream and every
#: other part fp32), ``tf32`` (the reference statements' matmuls on TF32 tensor cores) or ``fp32``. Off an H100 the reference statements run whatever is named.
DEFAULT_PRECISION = "bf16"


def tight_extent(
    longest: int, bucket_len: int, n_global: int, quantum: int = PAIR_QUANTUM
) -> int:
    """The token extent the captured step runs at: the 64-token design bucket still groups the designs into batches, but the pair stack, the
    structure module and the graph take only as many rows as the longest design of the batch needs up to the pair kernels' 8-row quantum
    (``n_global + n`` a multiple of 8, no tail), never more than the bucket. The tokens beyond the longest chain are masked in every
    operation, so the valid positions do not depend on where the extent ends (``test_padding_does_not_change_a_design``).
    """
    return min(bucket_len, tight_rows(longest + n_global, quantum=quantum) - n_global)


def load_model(
    weights: Path,
    device: torch.device,
    *,
    precision: str = DEFAULT_PRECISION,
    quaternion_sign: str = "canonical",
    reference: bool = False,
) -> tuple[Genie3Denoiser, list[str]]:
    """The release's weights in a :class:`Genie3Denoiser` (v1 or legacy, by the checkpoint's parameter names), and the tensors it has no place for."""
    ckpt, _ = checkpoint.find_checkpoint(weights)
    state = checkpoint.read_state_dict(ckpt)
    cfg = Genie3Config.named(checkpoint.variant_of(state))
    with torch.device("meta"):
        model = Genie3Denoiser(
            cfg, device, precision, quaternion_sign, reference=reference
        )
    model = model.to_empty(
        device=device
    )  # every parameter is overwritten by load_release: no random draw
    unused = model.load_release(state)
    for p in model.parameters():
        p.requires_grad_(False)
    return model.eval(), unused


class NativeGenie3Backend:
    """Genie 3 / Genie 2 unconditional backbone generation."""

    name = "genie3"
    #: designs of different lengths in one bucket share a batch (the padding is masked in every operation)
    pad_across_lengths = True
    #: designs a batch holds unless the spec says ``batch_size``
    batch_size = 16

    def __init__(self) -> None:
        self.model: Genie3Denoiser | None = None
        self._models: dict[str, Genie3Denoiser] = {}
        self._weights: Path | None = None
        self._runs: dict[tuple[str, int, int, DDIMConfig], Run] = {}

    def load(self, weights: Path, device: torch.device) -> None:
        terms.require("genie3", accepted=False, weights=weights, once=True)
        self.device = device
        self._weights = Path(weights)
        self.model, unused = load_model(self._weights, device)
        assert self.model is not None
        self._models[self.model.engine.precision] = self.model
        cfg = self.model.cfg
        if unused:
            report.say(
                "genie3",
                f"{len(unused)} checkpoint tensors are not used by the unconditional sampler (e.g. {unused[:2]})",
            )
        announce_backends(
            "genie3",
            self.model.engine.backends(),
            detail=f"{cfg.variant}: engine IPA fused kernels (fp32) + AF2 triangle / transition ({self.model.engine.precision}) + PyTorch geometry"
            if self.model.engine.h100
            else f"{cfg.variant}: engine reference ops",
        )

    def _model_for(self, precision: str) -> Genie3Denoiser:
        """The denoiser of one pair-stack precision (the weights are read again for each: the engine's backends are fixed when a module is built)."""
        if precision not in self._models:
            assert self._weights is not None
            self._models[precision] = load_model(
                self._weights, self.device, precision=precision
            )[0]
        return self._models[precision]

    def target_length(self, task: DesignTask) -> int:
        return 0

    @staticmethod
    def _direction_scale(task: DesignTask, length: int) -> float:
        return float(
            task.extra.get("direction_scale", 0.8 if length <= SHORT_CHAIN else 0.0)
        )

    def _config(self, task: DesignTask) -> DDIMConfig:
        extra = task.extra
        return DDIMConfig(
            n_sample_step=task.num_steps,
            noise_scale=float(extra.get("noise_scale", 1.0)),
            eta=float(extra.get("eta", 1.0)),
        )

    def sample_batch(
        self,
        task: DesignTask,
        *,
        design_indices: list[int],
        binder_len: int,
        bucket_len: int,
        device: torch.device,
        binder_lens: list[int] | None = None,
    ) -> list[GeneratedDesign]:
        model = self._model_for(str(task.extra.get("precision", DEFAULT_PRECISION)))
        lengths = (
            list(binder_lens) if binder_lens else [binder_len] * len(design_indices)
        )
        if min(lengths) < 4:
            msg = f"genie3 needs chains of at least 4 residues (got {min(lengths)})"
            raise ValueError(msg)
        b = len(lengths)
        tight = (
            bool(task.extra.get("tight_extent", True))
            and model.engine.pair_bf16
            and model.engine.pair_backend == "cuda"
        )
        n = (
            tight_extent(max(lengths), bucket_len, model.cfg.n_global)
            if tight
            else bucket_len
        )
        cfg = self._config(task)
        scales = [self._direction_scale(task, length) for length in lengths]
        # one captured run per (precision, B, bucket): a later batch whose longest chain fits the extent it holds replays it (the tokens past the chains are masked);
        # a longer one replaces it, so a bucket holds at most one graph however the lengths of its batches vary
        key = (model.engine.precision, b, bucket_len, cfg)
        run = self._runs.get(key)
        if run is not None and run.static.token_mask.shape[1] >= n:
            n = run.static.token_mask.shape[1]
            run.load(build_static(model, lengths, n, device))
        else:
            self._runs.pop(key, None)
            run = self._runs[key] = Run(
                model,
                build_static(model, lengths, n, device),
                cfg,
                graph=device.type == "cuda",
            )
        run.set_direction_scale(scales)
        steps = cfg.steps
        draws = torch.zeros(steps + 1, b, n, 3, device=device)
        for row, (gen, length) in enumerate(
            zip(
                sample_streams(task.seed, design_indices, device, "genie3"),
                lengths,
                strict=True,
            )
        ):
            draws[:, row, :length] = torch.randn(
                steps + 1, length, 3, generator=gen, device=device
            )
        x = run.sample(draws[0], draws[1:]).cpu().numpy()
        return [
            GeneratedDesign(
                design_id=f"{task.name}_{index}",
                coords_ca=np.ascontiguousarray(x[row, :length], dtype=np.float32),
                chain_ids=["A"] * length,
                residue_indices=np.arange(1, length + 1, dtype=np.int32),
            )
            for row, (index, length) in enumerate(
                zip(design_indices, lengths, strict=True)
            )
        ]

    def sample_one(
        self,
        task: DesignTask,
        *,
        design_idx: int,
        binder_len: int,
        bucket_len: int,
        device: torch.device,
    ) -> GeneratedDesign:
        return self.sample_batch(
            task,
            design_indices=[design_idx],
            binder_len=binder_len,
            bucket_len=bucket_len,
            device=device,
        )[0]


def static_of(
    model: Genie3Denoiser, lengths: list[int], n: int, device: torch.device
) -> Static:
    """The features of an unconditional batch (a test's / a comparison's entry point)."""
    return build_static(model, lengths, n, device)
