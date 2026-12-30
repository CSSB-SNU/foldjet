"""BoltzGen training: upstream's own ``Training`` task, its diffusion module on the engine.

Data, model, optimiser, scheduler, EMA, losses and the Lightning loop are upstream's
(``boltzgen.task.train.train.Training``, configured by ``resources/config/train/*.yaml``).
What this changes is what the step runs on: with ``engine=True`` the diffusion module's
token transformer and its atom encoder / decoder transformers, and (for the model whose
trunk is a Pairformer) the trunk's Pairformer stacks, run on foldjet-engine's Boltz-2
blocks and their training kernels, training upstream's own parameters
(:func:`foldjet.models.design.models.boltzgen.connect_training`). ``--seed`` follows
``docs/guides/DESIGN_SEED.md``.
"""

from __future__ import annotations

import contextlib
import itertools
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from foldjet.config import get_config

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

#: Upstream's training configurations (``resources/config/train``).
CONFIGS = {
    "small": "boltzgen_small.yaml",
    "large": "boltzgen.yaml",
    "inverse_folding": "inverse_folding.yaml",
}


def config_path(config: str) -> Path:
    """The YAML of a named upstream configuration, or the path given."""
    if config in CONFIGS:
        import boltzgen

        root = Path(boltzgen.__file__).parent / "resources" / "config" / "train"
        return root / CONFIGS[config]
    return Path(config)


def configure(
    config: str,
    *,
    data: Path,
    out: Path,
    seed: int = 0,
    steps: int | None = None,
    init: Path | None = None,
    overrides: Sequence[str] = (),
    smoke: bool = False,
) -> Any:
    """Upstream's config for ``config`` with this run's paths, seed and step limit.

    ``data``: upstream's ``training_data`` directory (``targets/``, ``msa/``, ``mols/``).
    ``steps``: stop after this many optimiser updates. ``smoke``: the dataset is the
    few-structure one of :mod:`foldjet.models.design.models.boltzgen.data` -- no date / resolution
    filters, no validation split, no validation loop.
    ``overrides``: further ``key=value`` of upstream's own config (OmegaConf dotlist).
    """
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(config_path(config))
    data = Path(data).resolve()
    resources = Path(__import__("boltzgen").__file__).parent / "resources"

    def moved(value: object) -> str:
        """``./training_data/x`` of upstream's YAML -> ``data/x``."""
        return str(data / Path(str(value)).relative_to("training_data"))

    for dataset in cfg.data.datasets:
        for key in ("target_dir", "msa_dir", "moldir", "manifest_path"):
            if dataset.get(key) is not None:
                dataset[key] = moved(dataset[key])
        if dataset.get("split") is not None:
            dataset.split = str(resources / "splits" / Path(str(dataset.split)).name)
    cfg.data.moldir = moved(cfg.data.moldir)
    for key in ("monomer_target_dir", "ligand_target_dir"):
        if cfg.data.get(key) is not None:
            cfg.data[key] = moved(cfg.data[key])
    for key in ("monomer_split", "ligand_split"):
        if cfg.data.get(key) is not None:
            cfg.data[key] = str(resources / "splits" / Path(str(cfg.data[key])).name)
    cfg.data.random_seed = int(seed)
    cfg.output = str(Path(out).resolve())
    cfg.wandb = None
    cfg.slurm = False
    cfg.trainer.devices = 1
    cfg.pretrained = None if init is None else str(init)
    if steps is not None:
        cfg.trainer.max_steps = steps
    if smoke:
        cfg.disable_checkpoint = True
        cfg.trainer.num_sanity_val_steps = 0
        cfg.trainer.limit_val_batches = 0
        cfg.trainer.enable_progress_bar = False
        for dataset in cfg.data.datasets:
            dataset.filters = None
            dataset.split = None
        cfg.model.validators = None
        cfg.model.num_val_datasets = 0
        cfg.model.refolding_validator = None
        cfg.data.datasets = cfg.data.datasets[:1]
        cfg.data.datasets[0].prob = 1
        cfg.data.num_workers = min(int(cfg.data.num_workers), 2)
    # no pinned host memory: the loader's pin thread allocates a pinned buffer whenever the caching host allocator has none, and a
    # cudaHostAlloc while another thread's CUDA graph is being captured fails that capture (cudaErrorStreamCaptureUnsupported, whatever
    # capture_error_mode says). Measured on the small config: 0.211 s/batch without pinning, 0.208 with; ours is the default, an
    # override (data.pin_memory=true) puts it back.
    cfg.data.pin_memory = False
    return OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))


def _callback_base() -> type:
    try:
        from lightning.pytorch import Callback
    except ImportError:
        from pytorch_lightning import Callback
    return Callback


def step_timer(skip: int = 2) -> Any:
    """A Lightning callback: per micro-batch wall time and GPU-busy time of the loop.

    Wall: ``perf_counter`` at the end of every micro-batch (the loop's own cadence,
    dataloader wait included, no synchronisation added). GPU: a CUDA event pair around
    each batch, summed. ``summary()`` returns the numbers.
    """

    class StepTimer(_callback_base()):
        def __init__(self) -> None:
            super().__init__()
            self.ends: list[float] = []
            self.events: list[tuple[Any, Any]] = []
            self.loss: list[Any] = []
            self._begin = None

        def on_train_batch_start(self, trainer, module, batch, batch_idx) -> None:
            import torch

            self._begin = torch.cuda.Event(enable_timing=True)
            self._begin.record()

        def on_train_batch_end(
            self, trainer, module, outputs, batch, batch_idx
        ) -> None:
            import torch

            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self.events.append((self._begin, end))
            self.ends.append(time.perf_counter())
            value = outputs.get("loss") if isinstance(outputs, dict) else outputs
            if value is not None:
                self.loss.append(value.detach())

        def summary(self) -> dict[str, Any]:
            import torch

            torch.cuda.synchronize()
            first = min(skip, max(len(self.ends) - 2, 0))
            ends = self.ends[first:]
            kept = len(ends) - 1
            gpu = sum(a.elapsed_time(b) for a, b in self.events[first + 1 :]) / 1e3
            times = [b - a for a, b in itertools.pairwise(ends)]
            return {
                "micro_batches": len(self.ends),
                "kept": kept,
                "wall_per_batch_s": (ends[-1] - ends[0]) / kept if kept > 0 else None,
                "gpu_in_batch_per_batch_s": gpu / kept if kept > 0 else None,
                "batch_times_s": times,
                "loss": [float(x) for x in self.loss],
            }

    return StepTimer()


#: The tensors of ``diffusion_conditioning`` the structure module reads, in call order.
#: Captured shapes a step keeps (each holds its own memory pool).
MAX_GRAPHS = get_config().design.boltzgen.max_graphs

_CONDITIONING = ("q", "c", "atom_enc_bias", "atom_dec_bias", "token_trans_bias")


def _enabled(name: str) -> bool:
    """An optimisation that is on unless ``runtime.off`` names it (``design.boltzgen.opt_in`` keeps it on)."""
    from foldjet.models.design.generation.driver import switched_off

    return name in get_config().design.boltzgen.opt_in or not switched_off(name)


class OwnedGrads:
    """Persistent gradient buffers the graphs of a training step accumulate into, inside their backward graphs.

    A graph made by :func:`foldjet.models.execution.make_graphed_accumulating` adds its parameters' gradients (one foreach kernel) into
    ``buffer(p)``, a tensor of fixed address that is also ``p.grad``: no ``AccumulateGrad`` (one eager ``add_`` per parameter per micro-batch),
    and no gradient that aliases a graph's static buffer (the earlier ``make_graphed_callables`` fault: ``g2 + g2`` instead of ``g1 + g2``, non-finite
    gradients when another graph's replay rewrote the pool). :meth:`attach` wraps ``optimizer.zero_grad`` so the buffers are zeroed in place (never
    set to ``None``, a graph holds their address). The two halves of a packed weight (``core._PACKED``: the engine's views of upstream's fused weight)
    accumulate straight into the matching rows of the fused weight's buffer and keep ``.grad`` ``None``, so ``sync_packed_gradients`` skips them.
    """

    def __init__(self) -> None:
        self.buffers: dict[
            Any, Any
        ] = {}  # parameter -> its buffer (the parameter's ``.grad`` unless it is half of a packed weight)
        self.views: dict[Any, Any] = {}
        self.attached: list[Any] = []
        self.packed: dict[Any, tuple[Any, int]] | None = None

    def _halves(self) -> dict[Any, tuple[Any, int]]:
        if self.packed is None:
            from foldjet.models.design.models.boltzgen import core

            self.packed = {}
            for fused, halves in core._PACKED:
                row = 0
                for half in halves:
                    self.packed[half] = (fused, row)
                    row += half.shape[0]
        return self.packed

    def _own(self, p: Any) -> Any:
        import torch

        buffer = self.buffers.get(p)
        if buffer is None:
            buffer = torch.zeros_like(p)
            if p.grad is not None:
                buffer.copy_(p.grad)
            p.grad = buffer
            self.buffers[p] = buffer
        elif p.grad is not buffer:
            buffer.copy_(p.grad) if p.grad is not None else None
            p.grad = buffer
        return buffer

    def buffer(self, p: Any) -> Any:
        """The tensor a graph accumulates ``p``'s gradient into (stable address)."""
        halves = self._halves()
        if p in halves:
            fused, row = halves[p]
            view = self.views.get(p)
            if view is None:
                view = self._own(fused)[row : row + p.shape[0]]
                if view.shape != p.shape or view.stride() != p.stride():
                    raise RuntimeError(
                        "a packed half is not a row slice of its fused weight's buffer"
                    )
                self.views[p] = view
            return view
        return self._own(p)

    def attach(self, optimizer: Any) -> Any:
        """Zero the buffers in place after every ``optimizer.zero_grad`` (once per optimiser step). Returns the undo."""
        import torch

        original = optimizer.zero_grad

        def zero_grad(*args: Any, **kwargs: Any) -> None:
            original(*args, **kwargs)
            self.zero()

        optimizer.zero_grad = zero_grad
        self.attached.append(optimizer)
        self.zero()

        def undo() -> None:
            optimizer.__dict__.pop("zero_grad", None)

        del torch
        return undo

    def zero(self) -> None:
        import torch

        if self.buffers:
            torch._foreach_zero_(list(self.buffers.values()))
            for p, buffer in self.buffers.items():
                p.grad = buffer

    def check(self) -> int:
        """Raise unless every owned parameter's ``.grad`` is still its buffer (a graph accumulates into the buffer, not into whatever
        ``.grad`` became); returns the number of buffers.
        """
        for p, buffer in self.buffers.items():
            if p.grad is None or p.grad.data_ptr() != buffer.data_ptr():
                raise RuntimeError(
                    "an owned gradient buffer was replaced: a CUDA graph would accumulate into a stale tensor"
                )
        return len(self.buffers)


class _Recorder(dict):
    """A feature dict that remembers which keys were read."""

    def __init__(self, source: dict) -> None:
        super().__init__(source)
        self.read: set[str] = set()

    def __getitem__(self, key: str) -> Any:
        self.read.add(key)
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        if key in self:
            self.read.add(key)
        return super().get(key, default)


class GraphedStructure:
    """The structure module's training forward AND backward, replayed from a CUDA graph.

    Upstream's training step runs ``AtomDiffusion.forward`` (noise, augmentation, the
    diffusion module over ``diffusion_multiplicity`` samples) eagerly. Every shape is
    fixed by upstream's own ``pad_to_max_*`` batching, so after one eager call per shape
    the module is captured with :func:`torch.cuda.make_graphed_callables` (forward and
    backward each one graph; the parameter gradients are handed back to autograd, so
    accumulation, clipping, the optimiser and the trunk's backward are untouched) and every
    later call copies its features into the graph's static inputs and replays. A capture
    that fails turns the graphs off for good (``off`` holds why); the step then runs
    eagerly, upstream's own.
    """

    def __init__(self, module: Any, owned: OwnedGrads) -> None:
        self.module = module
        self.owned = owned
        self.original = module.forward
        self.entries: dict[tuple, Any] = {}
        self.seen: dict[tuple, _Recorder] = {}
        self.key_counts: dict[tuple, int] = {}
        self.off = ""
        self.captures = self.replays = self.fallbacks = 0

    @staticmethod
    def _key(args: tuple, feats: dict, multiplicity: int) -> tuple:
        # the shapes of the module's own inputs; the features it reads are checked at replay
        del feats
        return (multiplicity, tuple((tuple(a.shape), a.dtype) for a in args))

    def __call__(
        self, s_inputs, s_trunk, feats, diffusion_conditioning, multiplicity=1
    ):
        import torch

        usable = (
            not self.off
            and self.module.training
            and torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        )
        if not usable:
            self.fallbacks += 1
            return self.original(
                s_inputs, s_trunk, feats, diffusion_conditioning, multiplicity
            )
        args = (s_inputs, s_trunk, *(diffusion_conditioning[k] for k in _CONDITIONING))
        key = self._key(args, feats, multiplicity)
        self.key_counts[key] = self.key_counts.get(key, 0) + 1
        entry = self.entries.get(key)
        if entry is None:
            if key not in self.seen:
                # the first call of a shape: upstream's own, recording what it reads
                recorder = _Recorder(feats)
                self.seen[key] = recorder
                self.fallbacks += 1
                return self.original(
                    s_inputs, s_trunk, recorder, diffusion_conditioning, multiplicity
                )
            entry = self._capture(
                key, args, feats, diffusion_conditioning, multiplicity
            )
            if entry is None:
                self.fallbacks += 1
                return self.original(
                    s_inputs, s_trunk, feats, diffusion_conditioning, multiplicity
                )
        body, static, names = entry
        if any(
            feats[n].shape != b.shape or feats[n].dtype != b.dtype
            for n, b in static.items()
        ):
            self.fallbacks += 1
            return self.original(
                s_inputs, s_trunk, feats, diffusion_conditioning, multiplicity
            )
        self.entries[key] = self.entries.pop(key)  # most recently used last
        for name, buffer in static.items():
            buffer.copy_(feats[name])
        outputs = body(*args)
        self.replays += 1
        return dict(zip(names, outputs, strict=True))

    def _capture(self, key, args, feats, diffusion_conditioning, multiplicity):
        import torch

        read = self.seen[key].read
        static = {
            name: feats[name].clone()
            for name in sorted(read)
            if hasattr(feats[name], "shape")
        }
        extras = {
            name: feats[name] for name in read if not hasattr(feats[name], "shape")
        }
        to_keys = diffusion_conditioning["to_keys"]
        original, names_out = self.original, []

        class Body(torch.nn.Module):
            def __init__(self, net) -> None:
                super().__init__()
                self.net = net

            def forward(self, s_inputs, s_trunk, *conditioning):
                dc = dict(zip(_CONDITIONING, conditioning, strict=True))
                dc["to_keys"] = to_keys
                out = original(
                    s_inputs, s_trunk, {**static, **extras}, dc, multiplicity
                )
                tensors = {k: v for k, v in out.items() if torch.is_tensor(v)}
                names_out[:] = list(tensors)
                return tuple(tensors.values())

        body = Body(self.module)
        sample = tuple(a.detach().clone().requires_grad_(a.requires_grad) for a in args)
        try:
            if hasattr(torch.autograd.graph, "set_override_stale_capture_stream"):
                torch.autograd.graph.set_override_stale_capture_stream(True)
            if hasattr(
                torch.autograd.graph, "set_warn_on_accumulate_grad_stream_mismatch"
            ):
                torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(False)
            torch.cuda.synchronize()
            from foldjet.models.execution import (
                make_graphed_accumulating,
            )

            # one private pool per bucket (a graph pair's own pool): graphs sharing a pool share its free blocks, and a block the first graph's
            # cuBLAS workspace left behind was handed to the next capture as static buffers that the first graph's split-K GEMMs then overwrote
            graphed = make_graphed_accumulating(
                body,
                sample,
                self.owned.buffer,
                num_warmup_iters=1 if self.captures else 3,
            )
        except Exception as exc:  # noqa: BLE001 - any capture failure leaves the step eager
            self.off = f"{type(exc).__name__}: {exc}"
            return None
        self.captures += 1
        # keep up to 16 atom-bucket graphs without triggering LRU eviction / shape-churn fallback
        cap = max(MAX_GRAPHS, 16)
        while len(self.entries) >= cap:
            self.entries.pop(
                next(iter(self.entries))
            )  # least recently used first (replays re-insert below)
            self.evictions = getattr(self, "evictions", 0) + 1
            __import__("gc").collect()
            torch.cuda.empty_cache()
        if getattr(self, "evictions", 0) > get_config().design.boltzgen.max_evict:
            # shapes keep changing: every capture costs a pool and a few steps, so the graph is worth less than its memory
            self.off = (
                f"shape churn: {self.captures} captures, {self.evictions} evictions"
            )
            self.entries.clear()
            __import__("gc").collect()
            torch.cuda.empty_cache()
            return None
        entry = (graphed, static, list(names_out))
        self.entries[key] = entry
        return entry


class GraphedNoGrad:
    shared_stream: Any = None  # BGGRAPH_SHARE=stream|pool|stream,pool: debugging switches for the multi-graph fault
    shared_pool: Any = None

    """A module's forward replayed from a CUDA graph whenever it runs without gradients.

    A training step with ``recycling_steps = R`` runs the trunk ``R`` times under
    ``no_grad`` before the one pass that is differentiated (upstream's recycling).
    Those passes are forward only, of fixed shapes (upstream pads every batch to
    ``max_tokens`` / ``max_atoms`` / ``max_seqs``), and made of thousands of small
    kernels: eagerly the GPU waits for the host between them. After one eager call per
    shape (which records which keys of the ``feats`` dict the module reads) the next call
    is captured, and later calls copy their tensors into the graph's static inputs and
    replay. Dropout draws are in the graph (the CUDA generator's offset advances on every
    replay). A capture that fails turns this module's graphs off for good (``off``).
    A call with gradients enabled is upstream's own, untouched.
    """

    def __init__(self, module: Any, name: str) -> None:
        self.module, self.name = module, name
        self.original = module.forward
        self.entries: dict[tuple, Any] = {}
        self.seen: dict[tuple, list] = {}
        self.off = ""
        self.captures = self.replays = self.fallbacks = 0
        self._pool: Any = None
        self.stream: Any = None
        #: the template stack sees one shape per template count (0..4 distinct): all of them stay captured
        self.max_graphs = 8 if name.startswith("template") else MAX_GRAPHS
        #: argument -> the keys of its feature dict the module read (known after the first eager call)
        self.reads: dict[Any, set[str]] = {}

    def _split(self, args: tuple, kwargs: dict) -> tuple[list, tuple]:
        """The tensors a call hands over (dict values by key), and the rest as a hashable key."""
        import torch

        tensors: list[tuple[Any, ...]] = []
        shape: list[Any] = []
        for where, value in [*enumerate(args), *sorted(kwargs.items())]:
            if torch.is_tensor(value):
                tensors.append((where, None, value))
                shape.append((where, tuple(value.shape), value.dtype))
            elif isinstance(value, dict):
                keep = (
                    self.reads.get(where) if self.reads else None
                )  # once known, only the entries the module read name the graph
                shape.append(
                    (
                        where,
                        "dict",
                        tuple(
                            sorted(
                                (k, tuple(v.shape) if torch.is_tensor(v) else None)
                                for k, v in value.items()
                                if keep is None or k in keep
                            )
                        ),
                    )
                )
            elif isinstance(value, (tuple, list)):
                items = [v for v in value if torch.is_tensor(v)]
                for i, v in enumerate(value):
                    if torch.is_tensor(v):
                        tensors.append((where, i, v))
                shape.append(
                    (
                        where,
                        "seq",
                        tuple(
                            tuple(v.shape) if torch.is_tensor(v) else v for v in value
                        ),
                    )
                )
                del items
            else:
                shape.append((where, repr(value)))
        return tensors, tuple(shape)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        import torch

        if (
            self.off
            or torch.is_grad_enabled()
            or torch.cuda.is_current_stream_capturing()
            or not self.module.training
        ):
            self.fallbacks += 1
            return self.original(*args, **kwargs)
        _, shape = self._split(args, kwargs)
        key = (shape, torch.is_autocast_enabled(), torch.get_autocast_dtype("cuda"))
        entry = self.entries.get(key)
        if entry is None:
            if key not in self.seen:
                recorders = {}
                wrapped = []
                for i, a in enumerate(args):
                    if isinstance(a, dict):
                        recorders[i] = _Recorder(a)
                        wrapped.append(recorders[i])
                    else:
                        wrapped.append(a)
                wkw = {}
                for k, v in kwargs.items():
                    if isinstance(v, dict):
                        recorders[k] = _Recorder(v)
                        wkw[k] = recorders[k]
                    else:
                        wkw[k] = v
                self.seen[key] = recorders
                self.fallbacks += 1
                result = self.original(*wrapped, **wkw)
                if recorders and not self.reads:
                    # from here on a graph is named by the entries the module read, not by every feature of the batch
                    # (the MSA depth / template count of an unrelated feature must not make a new graph)
                    self.reads = {
                        where: set(rec.read) for where, rec in recorders.items()
                    }
                    self.seen[(self._split(args, kwargs)[1], key[1], key[2])] = (
                        recorders
                    )
                return result
            entry = self._capture(key, args, kwargs)
            if entry is None:
                self.fallbacks += 1
                return self.original(*args, **kwargs)
        graph, _static_args, _static_kwargs, bindings, out = entry
        for source, target in bindings(args, kwargs):
            target.copy_(source)
        try:
            graph.replay()
        except Exception as exc:
            raise RuntimeError(
                f"replay of the {self.name!r} recycle graph failed: {exc}"
            ) from exc
        self.replays += 1
        return _clone_tree(out)

    def _capture(self, key: tuple, args: tuple, kwargs: dict) -> Any:
        import torch

        recorders = self.seen[key]

        def static_of(where: Any, value: Any) -> Any:
            if torch.is_tensor(value):
                return value.clone()
            if isinstance(value, dict):
                read = recorders[where].read
                return {
                    k: (v.clone() if torch.is_tensor(v) else v)
                    for k, v in value.items()
                    if k in read
                }
            if isinstance(value, (tuple, list)):
                return type(value)(
                    v.clone() if torch.is_tensor(v) else v for v in value
                )
            return value

        static_args = [static_of(i, a) for i, a in enumerate(args)]
        static_kwargs = {k: static_of(k, v) for k, v in kwargs.items()}

        def bindings(live_args: tuple, live_kwargs: dict) -> Iterator[tuple[Any, Any]]:
            for where, live in [*enumerate(live_args), *live_kwargs.items()]:
                target = (
                    static_args[where]
                    if isinstance(where, int)
                    else static_kwargs[where]
                )
                if torch.is_tensor(live):
                    yield live, target
                elif isinstance(live, dict):
                    for k, t in target.items():
                        if torch.is_tensor(t):
                            yield live[k], t
                elif isinstance(live, (tuple, list)):
                    for lv, t in zip(live, target, strict=True):
                        if torch.is_tensor(t):
                            yield lv, t

        try:
            share = ""
            if self.stream is None:
                if "stream" in share:
                    if GraphedNoGrad.shared_stream is None:
                        GraphedNoGrad.shared_stream = torch.cuda.Stream()
                    self.stream = GraphedNoGrad.shared_stream
                else:
                    self.stream = torch.cuda.Stream()
            torch.cuda.synchronize()
            self.stream.wait_stream(torch.cuda.current_stream())
            from foldjet.train.design.graphs import ambient_autocast

            ac = ambient_autocast()
            from foldjet_engine.kernels import _capture

            from foldjet.models.execution import capture_graph

            # the optimizer changes the weights between replays: a capture is never served the eager forms
            # (``mutable_weights``), it repacks the current weights at every replay
            warmups = 1 if self.captures else 3
            with (
                _capture.mutable_weights(),
                torch.cuda.stream(self.stream),
                torch.no_grad(),
                ac(),
            ):
                for _ in range(warmups):
                    self.original(*static_args, **static_kwargs)
            torch.cuda.current_stream().wait_stream(self.stream)
            torch.cuda.synchronize()
            pool = None
            if "pool" in share:
                if GraphedNoGrad.shared_pool is None:
                    GraphedNoGrad.shared_pool = torch.cuda.graph_pool_handle()
                pool = GraphedNoGrad.shared_pool
            # own_cublas_workspace: a split-K GEMM of the graph reads torch's per-stream cuBLAS workspace; one shared with another graph is freed
            # (and its pages unmapped) when the next capture clears it, and this graph then writes into it (illegal address on replay)
            with (
                _capture.mutable_weights(),
                capture_graph(pool=pool, stream=self.stream) as graph,
                torch.no_grad(),
                ac(),
            ):
                out = self.original(*static_args, **static_kwargs)
        except Exception as exc:  # noqa: BLE001 - any capture failure leaves the step eager
            self.off = f"{type(exc).__name__}: {exc} | " + " <- ".join(
                f"{f.name}:{f.lineno}"
                for f in __import__("traceback").extract_tb(exc.__traceback__)[-4:]
            )
            return None
        self.captures += 1
        if len(self.entries) >= self.max_graphs:
            self.entries.pop(next(iter(self.entries)))
        entry = (graph, static_args, static_kwargs, bindings, out)
        self.entries[key] = entry
        return entry


class GraphedGradModule:
    """A stack's differentiated forward AND backward replayed from CUDA graphs (``torch.cuda.make_graphed_callables``).

    For the one pass of a training step that runs with gradients (the last recycling pass) of a stack that takes tensors and
    returns a tuple of tensors: ``module(*tensors, *constants)``. After one eager call per shape the next call captures the
    forward and the backward; later calls replay (the live tensors are the graph's static inputs), the parameter gradients are
    handed back to autograd, so accumulation, clipping and the optimiser are untouched. A no-gradient call and a capture
    that fails run the module's own forward (``off`` says why).
    """

    def __init__(
        self, module: Any, name: str, *, tensors: int, owned: OwnedGrads
    ) -> None:
        self.module, self.name, self.tensors, self.owned = module, name, tensors, owned
        self.original = module.forward
        self.entries: dict[tuple, Any] = {}
        self.seen: set[tuple] = set()
        self.off = ""
        self.captures = self.replays = self.fallbacks = 0
        self._pool: Any = None

    def __call__(self, *args: Any) -> Any:
        import torch

        usable = (
            not self.off
            and self.module.training
            and torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        )
        if not usable or torch.cuda.is_current_stream_capturing():
            self.fallbacks += 1
            return self.original(*args)
        tensors, constants = args[: self.tensors], args[self.tensors :]
        key = (
            tuple((tuple(t.shape), t.dtype, t.requires_grad) for t in tensors),
            constants,
            torch.is_autocast_enabled(),
        )
        entry = self.entries.get(key)
        if entry is None:
            if key not in self.seen:
                self.seen.add(key)
                self.fallbacks += 1
                return self.original(*args)
            entry = self._capture(key, tensors, constants)
            if entry is None:
                self.fallbacks += 1
                return self.original(*args)
        self.replays += 1
        return entry(*tensors)

    def _capture(self, key: tuple, tensors: tuple, constants: tuple) -> Any:
        import torch
        from foldjet_engine.kernels import _capture

        original, owner = self.original, self.module
        # the backward must run outside autocast, as autograd's engine runs it eagerly (an engine backward matmul under an
        # ambient autocast came out bf16 and its kernel refused it); the forward re-enters the caller's autocast itself
        from foldjet.train.design.graphs import ambient_autocast

        ac = ambient_autocast()

        class Body(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.net = owner

            def forward(self, *ts):
                with ac():
                    outs = original(*ts, *constants)
                return tuple(outs)

        body = Body()
        sample = tuple(
            t.detach().clone().requires_grad_(t.requires_grad) for t in tensors
        )
        try:
            if hasattr(torch.autograd.graph, "set_override_stale_capture_stream"):
                torch.autograd.graph.set_override_stale_capture_stream(True)
            if hasattr(
                torch.autograd.graph, "set_warn_on_accumulate_grad_stream_mismatch"
            ):
                torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(False)
            torch.cuda.synchronize()
            from foldjet.models.execution import (
                make_graphed_accumulating,
            )

            with _capture.mutable_weights():
                graphed = make_graphed_accumulating(body, sample, self.owned.buffer)
        except Exception as exc:  # noqa: BLE001 - any capture failure leaves the step eager
            self.off = f"{type(exc).__name__}: {exc} | " + " <- ".join(
                f"{f.name}:{f.lineno}"
                for f in __import__("traceback").extract_tb(exc.__traceback__)[-4:]
            )
            return None
        self.captures += 1
        self.entries[key] = graphed
        return graphed


def _clone_tree(value: Any) -> Any:
    import torch

    if torch.is_tensor(value):
        return value.clone()
    if isinstance(value, tuple):
        return tuple(_clone_tree(v) for v in value)
    if isinstance(value, list):
        return [_clone_tree(v) for v in value]
    if isinstance(value, dict):
        return {k: _clone_tree(v) for k, v in value.items()}
    return value


#: The trunk modules a recycling pass runs (``Boltz.forward``), in the order it runs them.
# the pair stack, the MSA module and the token-distance stack are replayed (bit-equal to eager; 241 -> 221 ms per micro-step, small cfg H100); the template graph made the step slower. A graph owns its cuBLAS workspace (own_cublas_workspace): the earlier "unspecified launch failure" was a split-K GEMM writing into a workspace another capture had freed
TRUNK_MODULES = (
    "pairformer_module",
    "msa_module",
    "token_distance_module",
    "template_module",
)
DEFAULT_GRAPHS = (
    "pairformer_module",
)  # the MSA, token-distance and template stacks are replayed by connect_hoisted's tensor-body graphs; wrapping them twice crashed (illegal memory access)


@contextlib.contextmanager
def graph_recycles(
    model: Any, names: Sequence[str] = DEFAULT_GRAPHS
) -> Iterator[dict[str, GraphedNoGrad]]:
    """Replay the trunk modules' no-gradient (recycling) passes from CUDA graphs."""
    runners: dict[str, GraphedNoGrad] = {}
    try:
        for name in names:
            module = getattr(model, name, None)
            if module is None:
                continue
            runners[name] = GraphedNoGrad(module, name)
            module.forward = runners[name]
        yield runners
    finally:
        for runner in runners.values():
            runner.module.forward = runner.original


@contextlib.contextmanager
def graph_structure(model: Any, owned: OwnedGrads) -> Iterator[GraphedStructure]:
    """Replay ``model.structure_module``'s training forward / backward from a CUDA graph."""
    module = model.structure_module
    runner = GraphedStructure(module, owned)
    module.forward = runner
    try:
        yield runner
    finally:
        module.forward = runner.original
        print(
            "structure graph keys (count, shapes of s_inputs/s_trunk):",
            sorted(
                (
                    (
                        c,
                        k[0],
                        [
                            s[0][1:2] + s[0][-1:] if len(s[0]) < 3 else s[0][1:]
                            for s in k[1][2:]
                        ],
                    )
                    for k, c in runner.key_counts.items()
                ),
                reverse=True,
            )[:12],
            flush=True,
        )
        print(
            f"structure graph: captures {runner.captures} replays {runner.replays} eager {runner.fallbacks} evictions {getattr(runner, 'evictions', 0)} off: {runner.off[:200]}",
            flush=True,
        )


#: Atom-count bucket of a training batch (0: off). Upstream pads each sample's atoms to ``max_atoms`` (or, past it, to a
#: multiple of 32) with zeros and ``atom_pad_mask`` 0; the structure graph is captured per shape, so the batches are padded
#: the same way a little further, to a multiple of this, which leaves a handful of shapes.
BUCKET_ATOMS = get_config().design.boltzgen.bucket_atoms


def bucket_atoms(batch: dict, multiple: int) -> int:
    """Pad every tensor of ``batch`` along its atom axis (size ``atom_pad_mask.shape[-1]``) with zeros up to a multiple of ``multiple``.

    The padding is upstream's own (``featurizer`` pads atoms with zeros and ``atom_pad_mask`` 0), so everything that masks
    padded atoms for ``max_atoms`` masks these. Returns the new atom count.
    """
    import torch

    n = batch["atom_pad_mask"].shape[-1]
    target = -(-n // multiple) * multiple
    if target == n:
        return n
    for key, value in list(batch.items()):
        if (
            not torch.is_tensor(value)
            or value.dim() < 2
            or any(s in key for s in ("msa", "deletion", "paired", "profile"))
        ):
            continue
        for dim in range(1, value.dim()):
            if value.shape[dim] == n:
                shape = list(value.shape)
                shape[dim] = target - n
                value = torch.cat([value, value.new_zeros(shape)], dim=dim)
        batch[key] = value
    return target


def _connect_callback(
    *,
    engine: bool,
    graph: bool,
    backend: str,
    dtype: str,
    state: dict,
    fast: bool = False,
) -> Any:
    """A callback that connects the engine / the graph once Lightning has put the model on the device."""
    import torch

    from foldjet.models.design.models import boltzgen

    class Connect(_callback_base()):
        def __init__(self) -> None:
            super().__init__()
            self.stack = contextlib.ExitStack()

        def on_fit_start(self, trainer, module) -> None:
            state["owned"] = OwnedGrads()
            if engine:
                state["moved"] = self.stack.enter_context(
                    boltzgen.connect_training(
                        module,
                        backend=backend,
                        compute_dtype=torch.bfloat16 if dtype == "bf16" else None,
                    )
                )
                from foldjet.train.design import loop

                loop.announce(
                    "boltzgen",
                    {"diffusion module": backend},
                    detail=f"training; engine parts {state['moved']}",
                )
            if engine and fast:
                # the rest of the step: the MSA module's OPM / pair-weighted averaging, the pair stack's LayerNorms,
                # smooth-LDDT, the recycling passes from CUDA graphs
                skip: frozenset[str] = frozenset()
                if hasattr(module, "msa_module") and "msa" not in skip:
                    state["msa"] = self.stack.enter_context(
                        boltzgen.connect_msa_train(module, backend=backend)
                    )
                if "mini" not in skip:
                    state["mini"] = self.stack.enter_context(
                        boltzgen.connect_miniformer(module, backend=backend)
                    )
                if "transitions" not in skip:
                    state["transitions"] = self.stack.enter_context(
                        boltzgen.connect_transitions(module)
                    )
                if "distance" not in skip:
                    state["distance"] = self.stack.enter_context(
                        boltzgen.connect_distance_encoder(module)
                    )
                if "ln" not in skip:
                    state["layernorm"] = self.stack.enter_context(
                        boltzgen.connect_layernorms(module, backend=backend)
                    )
                if "embedder" not in skip:
                    state["embedder"] = self.stack.enter_context(
                        boltzgen.connect_embedder(module, backend=backend)
                    )
                if "hoist" not in skip:
                    state["hoist"] = self.stack.enter_context(
                        boltzgen.connect_hoisted(
                            module, graph=() if "graph" in skip else True
                        )
                    )
                if "syncfree" not in skip and _enabled("syncfree"):
                    from foldjet.models.design.models.boltzgen import syncfree

                    state["syncfree"] = self.stack.enter_context(
                        syncfree.syncfree_training()
                    )
                if "loss" not in skip:
                    state["loss"] = self.stack.enter_context(
                        boltzgen.connect_losses(backend=backend)
                    )
            from foldjet.models.design.models.boltzgen import micrograph

            micro = (
                graph
                and engine
                and fast
                and _enabled("micrograph")
                and micrograph.unsupported(module) is None
            )
            if engine and fast and "graph" not in skip and not micro:
                state["recycle_graphs"] = self.stack.enter_context(
                    graph_recycles(module)
                )
                state["trunk_grad_graph"] = self.stack.enter_context(
                    graph_trunk_grad(module, state["owned"])
                )
            if micro:
                # the whole micro-batch (forward, loss, backward, gradient accumulation) is one graph per shape: no stack graphs inside it
                state["micro"] = self.stack.enter_context(
                    micrograph.graph_microbatch(
                        module,
                        state["owned"],
                        accumulate=int(
                            getattr(trainer, "accumulate_grad_batches", 1) or 1
                        ),
                        shared_pool=_enabled("micro_sharedpool"),
                        ignore=micrograph.ignored(module),
                        split=_enabled("micro_split"),
                        canon_dtypes=_enabled("micro_dtype"),
                        prewarm_atoms=()
                        if not BUCKET_ATOMS or not _enabled("micro_prewarm")
                        else tuple(range(1536, 4097, BUCKET_ATOMS)),
                        # the loss connection reads its first ``CHECKED_CALLS`` calls back on the host: no capture before they are made
                        ready=lambda: (
                            sum((state.get("loss") or {"n": 1 << 30}).values())
                            >= boltzgen.core.CHECKED_CALLS
                        ),
                    )
                )
            elif graph:
                state["graph"] = self.stack.enter_context(
                    graph_structure(module, state["owned"])
                )

        def on_train_batch_start(self, trainer, module, batch, batch_idx) -> None:
            if graph and BUCKET_ATOMS and not batch.pop("_fj_bucketed", False):
                bucket_atoms(batch, BUCKET_ATOMS)

        def on_train_start(self, trainer, module) -> None:
            if graph or state.get("trunk_grad_graph"):
                # the graphs accumulate their parameters' gradients inside their backward graphs, into buffers that never move
                self.stack.callback(state["owned"].attach(trainer.optimizers[0]))
            if engine and fast:
                # after Lightning has built the optimiser and the EMA callback has its weights
                boltzgen.fast_optimizer(trainer.optimizers[0])
                for callback in trainer.callbacks:
                    if type(callback).__name__ == "EMA":
                        boltzgen.fast_ema(callback)

        def on_before_optimizer_step(self, trainer, module, optimizer) -> None:
            if state["owned"].buffers:
                state["owned_checked"] = state["owned"].check()

        def on_after_backward(self, trainer, module) -> None:
            if engine:
                boltzgen.sync_packed_gradients()

        def teardown(self, trainer, module, stage) -> None:
            self.stack.close()

    return Connect()


def instantiate(cfg: Any) -> Any:
    """``hydra.utils.instantiate(cfg)`` as upstream's ``main.py`` does it.

    OmegaConf (2.3 here) refuses ``DatasetConfig.filters: list[DynamicFilter]`` when it wraps
    the dataclass, whatever the value is (the annotation itself is the "unsupported value
    type"). Upstream's pinned OmegaConf takes it; the annotation is widened to a plain list
    for the duration of the call, which changes no value.
    """
    import hydra

    from boltzgen.task.train import data as upstream

    fields = upstream.DatasetConfig.__dataclass_fields__
    saved = fields["filters"].type
    fields["filters"].type = "Optional[list]"
    annotations = upstream.DatasetConfig.__annotations__
    old = annotations["filters"]
    annotations["filters"] = list | None
    try:
        return hydra.utils.instantiate(cfg)
    finally:
        fields["filters"].type = saved
        annotations["filters"] = old


#: Elements of one ``truncnorm`` quantile chunk (a thread's share of a weight's initial values).
TRUNCNORM_CHUNK = 1 << 16


class _ThreadedTruncnorm:
    """``scipy.stats.truncnorm`` whose ``rvs`` computes the quantiles of its uniforms on several threads (same draws, same values).

    Upstream initialises every linear weight with ``truncnorm.rvs(a=-2, b=2, loc=0, scale=std, size=n)``: ``n`` uniforms from the global
    ``RandomState``, then ``truncnorm._ppf`` (``logsumexp``, ``ndtri_exp``) of each, which is 5 s of single-threaded host time for the 137 M
    parameters of the small model. Here the uniforms are drawn exactly as ``rv_continuous.rvs`` draws them (one ``uniform(size=n)`` call on
    the distribution's random state) and ``_ppf`` runs on chunks of them in a thread pool: ``_ppf`` is elementwise and the NumPy / SciPy
    ufuncs release the GIL, so every value is the one the serial call gives (``tests/design/test_boltzgen_truncnorm_init.py``). Any other
    call (a ``random_state`` argument, array shape parameters, a small size) is the real ``rvs``.
    """

    def __init__(self, real: Any, workers: int, pool: Any = None) -> None:
        self._real, self._workers, self._pool = real, workers, pool

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)

    def rvs(self, *args: Any, **kwds: Any) -> Any:
        import concurrent.futures

        import numpy as np

        real = self._real
        size = kwds.get("size")
        if (
            args
            or "random_state" in kwds
            or not isinstance(size, int)
            or size < 2 * TRUNCNORM_CHUNK
            or self._workers < 2
        ):
            return real.rvs(*args, **kwds)
        shape_args, loc, scale, size = real._parse_args_rvs(**kwds)
        if (
            any(np.ndim(x) for x in (*shape_args, loc, scale))
            or not np.all(real._argcheck(*shape_args))
            or scale < 0
            or scale == 0
        ):
            return real.rvs(*args, **kwds)
        uniform = real._random_state.uniform(size=size)
        flat = uniform.reshape(-1)
        out = np.empty_like(flat)

        def quantiles(lo: int) -> None:
            out[lo : lo + TRUNCNORM_CHUNK] = real._ppf(
                flat[lo : lo + TRUNCNORM_CHUNK], *shape_args
            )

        if self._pool is not None:
            list(self._pool.map(quantiles, range(0, flat.size, TRUNCNORM_CHUNK)))
        else:
            with concurrent.futures.ThreadPoolExecutor(self._workers) as pool:
                list(pool.map(quantiles, range(0, flat.size, TRUNCNORM_CHUNK)))
        return out.reshape(uniform.shape) * scale + loc


@contextlib.contextmanager
def _threaded_trunc_normal_init() -> Iterator[None]:
    """Upstream's ``trunc_normal_init_`` draws through :class:`_ThreadedTruncnorm` for the duration (model construction)."""
    import concurrent.futures
    import os

    from boltzgen.model.layers import initialize

    real = initialize.truncnorm
    workers = min(8, len(os.sched_getaffinity(0)))
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        initialize.truncnorm = _ThreadedTruncnorm(real, workers, pool)
        try:
            yield
        finally:
            initialize.truncnorm = real


@contextlib.contextmanager
def _fast_boltz_norms() -> Iterator[None]:
    """Replace ``Boltz.gradient_norm`` and ``parameter_norm`` with fused ``_foreach_norm``."""
    import torch

    from boltzgen.model.models.boltz import Boltz

    orig_grad = Boltz.gradient_norm
    orig_param = Boltz.parameter_norm

    def _should_log_norms(self) -> bool:
        trainer = getattr(self, "_trainer", None)
        if trainer is None:
            return True
        if not getattr(trainer, "loggers", None):
            return False
        conn = getattr(trainer, "_logger_connector", None)
        return True if conn is None else bool(conn.should_update_logs)

    def gradient_norm(self, module):
        if not _should_log_norms(self):
            return torch.zeros((), device=self.device)
        grads = [
            p.grad.detach()
            for p in module.parameters()
            if p.requires_grad and p.grad is not None
        ]
        if not grads:
            return torch.zeros((), device=self.device)
        norms = torch._foreach_norm(grads)
        return torch.stack(norms).square().sum().sqrt()

    def parameter_norm(self, module):
        if not _should_log_norms(self):
            return torch.zeros((), device=self.device)
        params = [p.detach() for p in module.parameters() if p.requires_grad]
        if not params:
            return torch.zeros((), device=self.device)
        norms = torch._foreach_norm(params)
        return torch.stack(norms).square().sum().sqrt()

    Boltz.gradient_norm = gradient_norm
    Boltz.parameter_norm = parameter_norm
    try:
        yield
    finally:
        Boltz.gradient_norm = orig_grad
        Boltz.parameter_norm = orig_param


@contextlib.contextmanager
def _fast_boltzgen_cpu_pipeline() -> Iterator[None]:
    """Accelerate BoltzGen training DataLoader CPU hotspots without touching upstream files.

    Profiled on ``small`` config (511.5 ms/batch single-worker):
    * ``tokenizer.compute_frame``: 12,372 calls/16 batches (1.18 s) spent in ``np.cross``
      + ``np.moveaxis`` overhead -> inline 3D scalar cross product (~30x faster).
    * ``tokenizer.tokenize``: deterministic per ``(record_id, struct_dir, inverse_fold)``
      (146 ms/batch) -> per-worker bounded LRU cache (256 entries) keyed by
      ``(struct_dir, record.id, inverse_fold)`` via ``load_structure`` tagging.
    * ``data.convert_atom_name``: 79,634 calls/16 batches (205 ms) -> ``lru_cache(4096)``.
    * ``utils.center_random_augmentation``: 3,113 small-tensor calls/16 batches (1.06 s)
      -> fast inline rotation/centering without multi-function dispatch overhead.
    """
    import collections
    import copy
    import functools
    import math

    import numpy as np
    import torch

    from boltzgen.data import data as bg_data
    from boltzgen.data.feature import featurizer as bg_feat
    from boltzgen.data.tokenize import tokenizer as bg_tok
    from boltzgen.model.modules import utils as bg_utils
    from boltzgen.task.train import data as bg_train_data

    orig_compute_frame = bg_tok.compute_frame
    orig_convert_atom = bg_data.convert_atom_name
    orig_feat_convert = getattr(bg_feat, "convert_atom_name", None)
    orig_load_struct = bg_train_data.load_structure
    orig_tokenize = bg_tok.Tokenizer.tokenize
    orig_cra = bg_utils.center_random_augmentation
    orig_feat_cra = getattr(bg_feat, "center_random_augmentation", None)

    def fast_compute_frame(
        n: np.ndarray, ca: np.ndarray, c: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        v1x = float(c[0] - ca[0])
        v1y = float(c[1] - ca[1])
        v1z = float(c[2] - ca[2])
        inv1 = 1.0 / (math.sqrt(v1x * v1x + v1y * v1y + v1z * v1z) + 1e-10)
        e1x, e1y, e1z = v1x * inv1, v1y * inv1, v1z * inv1

        v2x = float(n[0] - ca[0])
        v2y = float(n[1] - ca[1])
        v2z = float(n[2] - ca[2])
        dot = e1x * v2x + e1y * v2y + e1z * v2z
        u2x, u2y, u2z = v2x - e1x * dot, v2y - e1y * dot, v2z - e1z * dot
        inv2 = 1.0 / (math.sqrt(u2x * u2x + u2y * u2y + u2z * u2z) + 1e-10)
        e2x, e2y, e2z = u2x * inv2, u2y * inv2, u2z * inv2

        e3x = e1y * e2z - e1z * e2y
        e3y = e1z * e2x - e1x * e2z
        e3z = e1x * e2y - e1y * e2x
        rot = np.array(
            ((e1x, e2x, e3x), (e1y, e2y, e3y), (e1z, e2z, e3z)), dtype=np.float64
        )
        return rot, ca

    @functools.lru_cache(maxsize=4096)
    def fast_convert_atom_name(name: str) -> tuple[int, int, int, int]:
        s = name.strip().upper()
        out = [ord(ch) - 32 for ch in s]
        while len(out) < 4:
            out.append(0)
        return (out[0], out[1], out[2], out[3])

    # Per-process bounded LRU cache for deterministic (structure, tokenize) pairs
    _tok_cache: collections.OrderedDict[tuple, Any] = collections.OrderedDict()
    _MAX_TOK_CACHE = 256
    _struct_keys: dict[int, tuple[str, str]] = {}

    def tagged_load_structure(record, struct_dir):
        s = orig_load_struct(record, struct_dir)
        _struct_keys[id(s)] = (str(struct_dir), str(record.id))
        if len(_struct_keys) > 512:
            _struct_keys.clear()
            _struct_keys[id(s)] = (str(struct_dir), str(record.id))
        return s

    def cached_tokenize(self, data, *args, **kwargs):
        skey = _struct_keys.get(id(data))
        if skey is not None and not args:
            inv = bool(kwargs.get("inverse_fold", False))
            ckey = (id(self), skey[0], skey[1], inv)
            hit = _tok_cache.get(ckey)
            if hit is not None:
                _tok_cache.move_to_end(ckey)
                return copy.copy(hit)
            res = orig_tokenize(self, data, *args, **kwargs)
            _tok_cache[ckey] = res
            if len(_tok_cache) > _MAX_TOK_CACHE:
                _tok_cache.popitem(last=False)
            return copy.copy(res)
        return orig_tokenize(self, data, *args, **kwargs)

    def fast_center_random_augmentation(
        atom_coords,
        atom_mask,
        s_trans=1.0,
        augmentation=True,
        centering=True,
        return_second_coords=False,
        second_coords=None,
    ):
        # Fast path for the hot CPU per-residue conformer loop: shape [1, N, 3]
        if (
            not return_second_coords
            and second_coords is None
            and augmentation
            and centering
            and atom_coords.device.type == "cpu"
            and atom_coords.dim() == 3
            and atom_coords.shape[0] == 1
        ):
            coords = atom_coords[0]
            mask = atom_mask[0].to(coords.dtype).unsqueeze(-1)
            denom = mask.sum(dim=0, keepdim=True).clamp(min=1.0)
            centered = coords - (coords * mask).sum(dim=0, keepdim=True) / denom
            # Random uniform unit quaternion -> 3x3 rotation matrix
            q = torch.randn(4, dtype=coords.dtype)
            q = q / q.norm().clamp(min=1e-12)
            r, i, j, k = q[0], q[1], q[2], q[3]
            two_s = 2.0
            rot = torch.stack(
                (
                    torch.stack(
                        (
                            1 - two_s * (j * j + k * k),
                            two_s * (i * j - k * r),
                            two_s * (i * k + j * r),
                        )
                    ),
                    torch.stack(
                        (
                            two_s * (i * j + k * r),
                            1 - two_s * (i * i + k * k),
                            two_s * (j * k - i * r),
                        )
                    ),
                    torch.stack(
                        (
                            two_s * (i * k - j * r),
                            two_s * (j * k + i * r),
                            1 - two_s * (i * i + j * j),
                        )
                    ),
                )
            )
            out = centered @ rot.T
            if s_trans != 0:
                out = out + torch.randn(1, 3, dtype=coords.dtype) * s_trans
            return out.unsqueeze(0)
        return orig_cra(
            atom_coords,
            atom_mask,
            s_trans=s_trans,
            augmentation=augmentation,
            centering=centering,
            return_second_coords=return_second_coords,
            second_coords=second_coords,
        )

    bg_tok.compute_frame = fast_compute_frame
    bg_data.convert_atom_name = fast_convert_atom_name
    if orig_feat_convert is not None:
        bg_feat.convert_atom_name = fast_convert_atom_name
    bg_train_data.load_structure = tagged_load_structure
    bg_tok.Tokenizer.tokenize = cached_tokenize
    bg_utils.center_random_augmentation = fast_center_random_augmentation
    if orig_feat_cra is not None:
        bg_feat.center_random_augmentation = fast_center_random_augmentation
    try:
        yield
    finally:
        bg_tok.compute_frame = orig_compute_frame
        bg_data.convert_atom_name = orig_convert_atom
        if orig_feat_convert is not None:
            bg_feat.convert_atom_name = orig_feat_convert
        bg_train_data.load_structure = orig_load_struct
        bg_tok.Tokenizer.tokenize = orig_tokenize
        bg_utils.center_random_augmentation = orig_cra
        if orig_feat_cra is not None:
            bg_feat.center_random_augmentation = orig_feat_cra


@contextlib.contextmanager
def _fast_training_loader(*, graph: bool) -> Iterator[None]:
    """Configure BoltzGen's training DataLoader with fork/unpinned/file_system and side-stream H2D."""
    import torch

    from boltzgen.task.train.data import TrainingDataModule
    from foldjet.models.design.shared import dataloader as _dl

    orig_loader = TrainingDataModule.train_dataloader
    orig_transfer = TrainingDataModule.transfer_batch_to_device

    def train_dataloader(self):
        loader = orig_loader(self)
        _dl.configure_loader(loader, fork=True, unpinned=True, prefetch_factor=4)
        if not torch.cuda.is_available():
            return loader
        device = torch.device("cuda", torch.cuda.current_device())
        bucket = get_config().design.boltzgen.bucket_atoms if graph else 0

        def move_and_bucket(batch: dict) -> dict:
            moved = orig_transfer(self, batch, device, 0)
            if bucket and "atom_pad_mask" in moved:
                bucket_atoms(moved, bucket)
                moved["_fj_bucketed"] = True
            moved["_fj_on_device"] = True
            return moved

        return _dl.SideStreamPrefetch(
            loader,
            move_and_bucket,
            device=device,
            maxsize=2,
            threaded=_enabled("h2d_thread"),
        )

    def transfer_batch_to_device(self, batch, device, dataloader_idx=0):
        if isinstance(batch, dict) and batch.pop("_fj_on_device", False):
            return batch
        return orig_transfer(self, batch, device, dataloader_idx)

    TrainingDataModule.train_dataloader = train_dataloader
    TrainingDataModule.transfer_batch_to_device = transfer_batch_to_device
    try:
        with _dl.file_system_sharing(), _fast_boltzgen_cpu_pipeline():
            yield
    finally:
        TrainingDataModule.train_dataloader = orig_loader
        TrainingDataModule.transfer_batch_to_device = orig_transfer


@contextlib.contextmanager
def _non_expandable_allocator() -> Iterator[None]:
    """Disable VMM expandable segments during BoltzGen graph training.

    With ``expandable_segments:True`` (FoldJet's process default) combined with
    per-bucket CUDA graph private pools, PyTorch's caching allocator triggers
    ~480 ``cuMemCreate/Map/Unmap/Release`` calls per 4 micro-batches (~18 ms/mb
    CPU stall, cutting H100 steady GPU utilization from ~95% to ~87%). Switching
    to standard caching segments eliminates the VMM thrashing.
    """
    import os

    import torch

    setter = getattr(torch._C, "_accelerator_setAllocatorSettings", None)
    prev_env = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
    changed = False
    if prev_env is None or "expandable_segments:True" in prev_env:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:False"
        if setter is not None and torch.cuda.is_available():
            with contextlib.suppress(RuntimeError):
                setter("expandable_segments:False")
        changed = True
    try:
        yield
    finally:
        if changed:
            if prev_env is None:
                os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
            else:
                os.environ["PYTORCH_CUDA_ALLOC_CONF"] = prev_env
                if setter is not None and torch.cuda.is_available():
                    with contextlib.suppress(RuntimeError):
                        setter(prev_env)


def train(
    cfg: Any,
    *,
    engine: bool = True,
    graph: bool = True,
    backend: str = "auto",
    dtype: str = "tf32",
    seed: int = 0,
    timer_skip: int = 2,
    fast: bool = True,
) -> dict[str, Any]:
    """Run upstream's ``Training`` task for ``cfg``; returns what the step timer saw."""
    import torch

    from foldjet.models.design.shared import dataloader as _dl
    from foldjet.runtime.utils import seed as _seed

    with contextlib.ExitStack() as outer:
        if graph:
            outer.enter_context(_non_expandable_allocator())
        _seed.seed_everything(seed, deterministic=False)
        state: dict[str, Any] = {}
        with contextlib.ExitStack() as lean:
            if fast and _enabled("lean_imports"):
                from foldjet.models.design.shared import lean_imports

                # torchmetrics (imported with Lightning, by the first callback) binds names of ``transformers`` for its text metrics, which
                # loads transformers' model registry; BoltzGen training never calls them (upstream BoltzGen does not import transformers)
                lean.enter_context(lean_imports.stubbed({"transformers": "*"}))
                # most of an import is stat / read on the file system (the GIL released): the independent heavy packages load side by side
                lean_imports.import_ahead("pytorch_lightning", "hydra", "scipy.stats")
            timer = step_timer(skip=timer_skip)
            callbacks = [timer]
            if engine or graph:
                callbacks.append(
                    _connect_callback(
                        engine=engine,
                        graph=graph,
                        backend=backend,
                        dtype=dtype,
                        state=state,
                        fast=fast,
                    )
                )
            if fast and _enabled("threaded_init"):
                lean.enter_context(
                    _threaded_trunc_normal_init()
                )  # the model is built here (hydra instantiates the task's ``model``)
            task = instantiate(cfg)
        trainer = dict(task.trainer or {})
        trainer["callbacks"] = [*(trainer.get("callbacks") or []), *callbacks]
        task.trainer = trainer
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with contextlib.ExitStack() as stack:
            if fast:
                stack.enter_context(_dl.deferred_lightning_logging())
                stack.enter_context(_fast_boltz_norms())
                stack.enter_context(_fast_training_loader(graph=graph))
            task.run(cfg)
        total = time.perf_counter() - started
    summary = timer.summary()
    runner = state.get("graph")
    summary.update(
        total_s=total,
        engine=engine,
        graph=None
        if runner is None
        else {
            "captures": runner.captures,
            "replays": runner.replays,
            "eager": runner.fallbacks,
            "off": runner.off,
        },
        moved=state.get("moved"),
        micro=None if state.get("micro") is None else state["micro"].stats(),
        recycle_graphs={
            k: {
                "captures": v.captures,
                "replays": v.replays,
                "eager": v.fallbacks,
                "off": v.off,
            }
            for k, v in (state.get("recycle_graphs") or {}).items()
        },
        msa=state.get("msa"),
        loss_calls=state.get("loss"),
        layernorm=state.get("layernorm"),
        mini_triangular=state.get("mini"),
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
    )
    return summary


@contextlib.contextmanager
def graph_trunk_grad(
    model: Any, owned: OwnedGrads, names: Sequence[str] = ("pairformer_module",)
) -> Iterator[dict[str, GraphedGradModule]]:
    """The differentiated pass of the trunk modules ``names`` (forward + backward) from CUDA graphs; no-gradient calls go to
    whatever ``forward`` the module had (its recycle graph).
    """
    import torch

    runners: dict[str, GraphedGradModule] = {}
    restore = []
    try:
        for name in names:
            module = getattr(model, name, None)
            if module is None:
                continue
            runner = getattr(module, "_fj_grad_graph", None)
            if runner is None:
                runner = GraphedGradModule(module, name, tensors=4, owned=owned)
                object.__setattr__(module, "_fj_grad_graph", runner)
            runners[name] = runner
            previous = module.forward

            def forward(
                s,
                z,
                mask,
                pair_mask,
                use_kernels=False,
                *,
                runner=runner,
                previous=previous,
            ):
                if torch.is_grad_enabled():
                    return runner(s, z, mask, pair_mask, use_kernels)
                return previous(s, z, mask, pair_mask, use_kernels=use_kernels)

            module.forward = forward
            restore.append((module, previous))
        yield runners
    finally:
        for name, runner in runners.items():
            print(
                f"{name} grad graph: captures {runner.captures} replays {runner.replays} eager {runner.fallbacks} off: {runner.off[:300]}",
                flush=True,
            )
        for module, previous in restore:
            module.forward = previous
