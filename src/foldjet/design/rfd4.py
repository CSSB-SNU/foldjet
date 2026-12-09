"""RFD4-Proteina generation: the upstream pipeline with its trunk on foldjet-engine.

Everything but the trunk step (inputs, sampler, autoencoder, writers) is the upstream
``rfd4-proteina`` package, which is not a FoldJet dependency. See docs/guides/DESIGN.md.
"""
# ruff: noqa: PLC0415 - the upstream package and the engine are optional

from __future__ import annotations

import contextlib
import os
import sys
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

#: Padded token counts given to the engine kernels; upstream pads each design up to one.
#: Design models pad in steps of 64 tokens (folding models in steps of 128).
LENGTHS = (128, 192, 256, 320, 384, 448, 512)

#: CUDA capability -> (trunk backend, triangle-multiplication backend if different).
_BACKENDS = {(9, 0): ("cuda", None), (12, 0): ("triton", "cuda")}


def backends_for_this_gpu() -> tuple[str, str | None]:
    """Return the engine backends measured for the visible card (H100, RTX 5090)."""
    if not torch.cuda.is_available():
        msg = "RFD4 generation needs a CUDA GPU"
        raise ValueError(msg)
    capability = torch.cuda.get_device_capability()
    if capability not in _BACKENDS:
        msg = (
            f"no engine trunk for CUDA capability {capability} "
            "(supported: H100, RTX 5090); use --engine off"
        )
        raise ValueError(msg)
    return _BACKENDS[capability]


def lengths_for_this_gpu() -> tuple[int, ...]:
    """Return the padded token counts, refusing a card without an engine trunk."""
    backends_for_this_gpu()  # the same refusal for an unsupported card
    return LENGTHS


class TrunkRunner:
    """One trunk module, called directly or replayed from a CUDA graph per shape."""

    def __init__(self, module: torch.nn.Module, *, graph: bool) -> None:
        """Wrap ``module``; graphs are captured at the first call of each shape."""
        self.module = module
        self.graph = graph
        self.graphs: dict = {}
        self.calls = 0
        self._pool = None

    def __call__(self, *inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """``module(*inputs)``, through the captured graph when graphs are on."""
        self.calls += 1
        if not self.graph:
            return self.module(*inputs)
        amp = (
            torch.get_autocast_dtype("cuda")
            if torch.is_autocast_enabled("cuda")
            else None
        )
        key = (amp, *((t.shape, t.dtype) for t in inputs))
        if key not in self.graphs:
            self.graphs[key] = self._capture(inputs, amp)
        graph, buffers, outputs = self.graphs[key]
        for buffer, value in zip(buffers, inputs, strict=True):
            buffer.copy_(value)
        graph.replay()
        # the next replay overwrites the graph's outputs; the sampler keeps them
        return tuple(output.clone() for output in outputs)

    def _capture(
        self, inputs: tuple[torch.Tensor, ...], amp: torch.dtype | None
    ) -> tuple:
        from foldjet_engine.capture import clear_weight_caches

        # the sampler runs in inference mode; a graph keeps normal tensors
        with torch.inference_mode(mode=False), torch.no_grad():
            buffers = [torch.empty_like(value) for value in inputs]
            for buffer, value in zip(buffers, inputs, strict=True):
                buffer.copy_(value)
            with (
                torch.autocast("cuda", dtype=amp, cache_enabled=False)
                if amp
                else contextlib.nullcontext()
            ):
                for _ in range(2):
                    self.module(*buffers)
                clear_weight_caches()
                if getattr(self.module, "backend", None) == "triton":
                    # makes the weight forms a capture reads instead of rebuilding
                    # them in every replay (the engine keeps those allocated)
                    self.module(*buffers)
                if self._pool is None:
                    self._pool = torch.cuda.graph_pool_handle()
                graph = torch.cuda.CUDAGraph()
                # thread_local: the data loader's pinning thread may touch CUDA
                with torch.cuda.graph(
                    graph, pool=self._pool, capture_error_mode="thread_local"
                ):
                    outputs = self.module(*buffers)
        return graph, buffers, outputs


def compile_blocks(module: torch.nn.Module) -> None:
    """Compile each trunk block, fusing the PyTorch operations between the kernels."""
    # one compiled graph per block and padded length; the default limit is 8
    limit = 2 * len(LENGTHS)
    torch._dynamo.config.cache_size_limit = max(  # noqa: SLF001
        torch._dynamo.config.cache_size_limit,  # noqa: SLF001
        limit,
    )
    for block in (*module.transformer_layers, *module.pair_update_layers):
        if block is not None:
            block.compile(dynamic=False)


@contextlib.contextmanager
def engine_trunk(*, graph: bool, compile: bool) -> Iterator[list[TrunkRunner]]:  # noqa: A002
    """Run the upstream model's trunk step on ``RFD4Trunk`` inside this context.

    Yields the runners built so far, one per upstream model.
    """
    from foldjet_engine.modules import RFD4Trunk, load_rfd4_trunk_state_dict
    from rfproteina.nn.local_latents_transformer import LocalLatentsTransformer

    backend, trimul_backend = backends_for_this_gpu()
    runners: list[TrunkRunner] = []
    saved = (
        LocalLatentsTransformer._trunk_step,  # noqa: SLF001
        LocalLatentsTransformer.reserve_shape_cache,
    )

    def step(model, s, z, c, seq_mask):  # noqa: ANN001, ANN202 - upstream's signature
        runner = model.__dict__.get("_foldjet_trunk")
        if runner is None:
            with torch.inference_mode(mode=False):
                module = RFD4Trunk(backend=backend, trimul_backend=trimul_backend)
                load_rfd4_trunk_state_dict(module, model.state_dict())
                module = module.to(s.device).eval()
                if compile:
                    compile_blocks(module)
            # not a submodule: the pipeline's state dict stays upstream's
            runner = TrunkRunner(module, graph=graph)
            model.__dict__["_foldjet_trunk"] = runner
            runners.append(runner)
        return runner(s, z, c, seq_mask.bool())

    LocalLatentsTransformer._trunk_step = step  # noqa: SLF001
    # upstream would torch.compile its own trunk here; the length padding stays
    LocalLatentsTransformer.reserve_shape_cache = lambda _self, _lengths: None
    try:
        yield runners
    finally:
        (
            LocalLatentsTransformer._trunk_step,  # noqa: SLF001
            LocalLatentsTransformer.reserve_shape_cache,
        ) = saved


def _quoted(path: Path) -> str:
    """Quote a path as a Hydra string value."""
    return "'" + str(path.resolve()).replace("'", "\\'") + "'"


def arguments(
    spec: Path,
    weights: Path,
    out: Path,
    *,
    num: int,
    seed: int,
    lengths: Sequence[int] | None,
    overrides: Sequence[str] = (),
) -> list[str]:
    """Build the ``rfd4-generate`` command line. Later ``overrides`` win.

    ``lengths``: the engine's padded token counts, or None for plain upstream.
    """
    argv = [
        "rfd4-generate",
        f"inputs={_quoted(spec)}",
        f"hf_ckpt_path={_quoted(weights)}",
        f"out_dir={_quoted(out)}",
        f"num_replicates={num}",
        f"seed={seed}",
        "~metrics",  # the refolding oracles are a separate installation
    ]
    if lengths:
        argv.append(f"compile_lengths=[{','.join(map(str, lengths))}]")
    return [*argv, *overrides]


def generate(
    argv: list[str],
    *,
    weights: Path,
    engine: bool,
    graph: bool,
    compile: bool = True,  # noqa: A002
) -> list[TrunkRunner]:
    """Run upstream generation with ``argv``; returns the engine runners it used."""
    try:
        from script_utils.entrypoints import generate as upstream
    except ImportError as error:
        msg = (
            "RFD4 generation needs the upstream rfd4-proteina package in this "
            "environment (docs/guides/DESIGN.md)"
        )
        raise ImportError(msg) from error

    # upstream's configuration interpolates it even when the weights are given
    os.environ.setdefault("DATA_PATH", str(weights.resolve()))
    os.environ.setdefault("WANDB_MODE", "disabled")
    previous = sys.argv
    sys.argv = argv
    try:
        with (
            engine_trunk(graph=graph, compile=compile)
            if engine
            else contextlib.nullcontext([])
        ) as runners:
            upstream()
    finally:
        sys.argv = previous
    return runners
