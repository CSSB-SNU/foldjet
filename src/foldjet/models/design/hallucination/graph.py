"""One CUDA graph over a whole gradient step.

A hallucination step is small work repeated a hundred and fifty times at a fixed
shape: the same sequence draw, the same fold, the same backward, the same update, on
tensors whose sizes never change inside a trajectory. That is the shape of work a CUDA
graph is for, and the measured reason to want one is that these steps are
launch-bound -- a BoltzDesign1 step spends about a third of its wall time on the
device and the rest issuing the thousands of kernels a 48-block Pairformer and its
backward are made of.

What this module does is capture :meth:`Hallucination.gradient_step` itself, not a
module inside it, so the launches of the fold, the losses, the backward, the
rescaling and the update all go away together. Three things make that possible:

* **The options become device scalars.** ``soft``, ``temp``, ``hard`` and
  ``lr_scale`` ramp every step, and a graph cannot re-read a Python float. They are
  held in zero-dimensional tensors that :func:`soft_sequence` multiplies by just as
  happily, and a replay writes this step's values into them with ``fill_`` (a kernel,
  not a host-to-device copy) before replaying.
* **The parameters become one static buffer.** The loop's own update rebinds
  ``self.params`` to a fresh tensor each step; a graph writes the same memory every
  time, so the capture holds a leaf and subtracts into it under ``no_grad``.
* **The warm-up is undone.** The warm-up steps and the captured one are real steps
  that update the parameters in place, and none of them belongs to the trajectory, so
  the sequence the capture started from is written back before the first replay. (A
  test on a device compares three captured steps against three eager ones from the
  same seed; without this they were three steps apart and the losses said so.)
* **The row stays outside.** :meth:`Hallucination.record` reads the loss scalars, and
  reading a device scalar synchronises, which no capture permits. The captured body
  returns the tensors it wrote; the row is built from them after the replay, when
  they hold this step's numbers.

Two traps cost other ports of this repository a day each and are handled here. A
backward is captured only if warm-up ran on *the same stream the capture uses* --
otherwise an autograd node holds a stale reference to the default stream and the
capture is refused -- so :class:`CapturedStep` warms up inside its own stream and
captures on it. And a connector ties the engine's split projections to row *views* of
the upstream's fused weights, whose ``SliceBackward0`` remembers the stream those
views were created on, so ``connect`` is taken here as a callable and entered inside
that same stream.

What a capture cannot survive is a host synchronisation or a host-to-device copy in
the predictor, and that is the useful part of a refusal: it names a line. The two
that stopped this loop were a ``torch.equal`` in the connector's mask check and
upstream ESMFold2's sampler reading its noise schedule with ``.item()``.

One thing a capture does freeze, and it is the reason this is opt-in: anything a step
decides on the **host** is decided once, at capture, and every replay repeats that
decision. The choice of parameter set is the case that matters -- BindCraft draws one
of AlphaFold's five per step (``sample_models``), and a captured step would fold the
same one a hundred and fifty times. A graph is for the two programs that fold one
model, and for a BindCraft run with ``sample_models`` off. Draws made on the
**device** are not frozen: the pseudo-perplexity term's mask draw is a
``torch.rand`` and replays as a fresh draw, because the capture records the kernel and
PyTorch gives a captured graph its own philox offset.
"""

from __future__ import annotations

import contextlib
import dataclasses
import time
from typing import TYPE_CHECKING, Any

import torch

from foldjet.config import get_config
from foldjet.models.design.hallucination._nvtx import phase
from foldjet.models.design.hallucination.loop import norm_seq_grad
from foldjet.models.design.hallucination.losses import weighted_total
from foldjet.models.design.hallucination.optimiser import apgm_next
from foldjet.models.design.shared.graphs import capture_step as capture_one_graph

#: Wall-clock marks (epoch s) for ``design.hallucination.timings``; filled only when it is set.
MARKS: dict[str, float] = {}
_TIMED = get_config().design.hallucination.timings


def _mark(name: str) -> None:
    if _TIMED:
        MARKS[name] = time.time()


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from torch import Tensor

    from foldjet.models.design.hallucination.loop import Hallucination, StepRecord
    from foldjet.models.design.hallucination.spec import Stage, StepValues

__all__ = ["RAMPED", "CapturedPredict", "CapturedStep", "capture_step"]

#: The options a stage ramps, and so the ones a replay has to be able to change.
#: ``step`` is not here: it indexes the schedule and no tensor reads it.
RAMPED = ("soft", "temp", "hard", "lr_scale")

#: How many eager steps run before the capture. One is enough for the allocator to
#: settle in simple cases; three is what the ports in this repository needed before a
#: backward would capture, and the cost is three steps of a hundred and fifty.
DEFAULT_WARMUP = 3


@dataclasses.dataclass
class _Body:
    """What one captured step wrote, in the memory the graph writes every replay."""

    output: Any
    losses: dict[str, Tensor]
    total: Tensor
    grad: Tensor
    models: list[int]


class CapturedStep:
    """One gradient step of ``loop``, captured as a single CUDA graph.

    Built by :func:`capture_step`. :meth:`step` has
    :meth:`Hallucination.gradient_step`'s signature and returns its row, so a stage
    can be run through either and the trajectory is the same procedure.

    A capture is valid for one shape: the parameters, the target, the features and
    the number of folded models are all baked into it. The loop keeps one per
    parameter shape (:attr:`Hallucination.graphs`), which is what makes a connector
    bucket the unit -- a bucketed trunk pads every length in a bucket onto the same
    shape, so one graph serves the bucket.
    """

    def __init__(
        self,
        loop: Hallucination,
        stage: Stage,
        values: StepValues,
        *,
        warmup: int = DEFAULT_WARMUP,
        connect: Callable[[], contextlib.AbstractContextManager[Any]] | None = None,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        if (
            loop.sample_models
            and loop.num_models < loop.model_count
            and not loop.swap_models
        ):
            msg = (
                "a captured step folds the parameter sets it was captured with: "
                "sample_models draws a different one each step, so capturing this "
                "run would silently fold one model for the whole trajectory (unless "
                "select_models swaps the weights in place: Hallucination(swap_models=True))"
            )
            raise ValueError(msg)
        self.loop = loop
        self.stage = stage
        self.stack = contextlib.ExitStack()
        self.parts: Any = {}
        self.graph: torch.cuda.CUDAGraph | None = None
        device = loop.params.device
        #: A loop holds one capture per (shape, dropout); the second one shares the first's
        #: parameter buffer, snapshot and ramped values, because the stages that run on
        #: either graph update the same parameters.
        sibling = next(
            (c for c in loop.graphs.values() if c.params.shape == loop.params.shape),
            None,
        )
        self.dropout = bool(loop.dropout)
        self.multi = False
        if sibling is not None:
            self.params = sibling.params
            self.snapshot = sibling.snapshot
            self.values = sibling.values
        else:
            self.params = (
                loop.params.detach().clone().requires_grad_(requires_grad=True)
            )
            #: The parameters the replay's loss was computed from: the update is in place,
            #: so the row would otherwise be filed against the next step's sequence.
            self.snapshot = loop.params.detach().clone()
            self.values = {
                name: torch.full(
                    (),
                    float(getattr(values, name)),
                    device=device,
                    dtype=loop.params.dtype,
                )
                for name in RAMPED
            }
        # the loop's own update, record and mutate all read `params`; from here on
        # they read the buffer the graph writes
        loop.params = self.params
        if stream is None and sibling is not None:
            stream = sibling.side
        side = stream if stream is not None else torch.cuda.Stream(device=device)
        self.side = side
        # the warm-up steps and the captured one are real steps and they update the
        # parameters in place; none of them is a step of the trajectory, so the
        # sequence the capture started from is put back before the first replay
        start = self.params.detach().clone()
        start_previous = (
            None if loop.previous is None else loop.previous.detach().clone()
        )
        try:
            if loop.swap_models:
                loop.select_models(loop.model_numbers())

            def prepare() -> None:
                """On the capture's own stream, before the warm-ups."""
                _mark("capture.start")
                if sibling is not None:
                    self.parts = sibling.parts
                elif connect is not None:
                    # the connector's sliced views are created on this stream, so the
                    # backward's SliceBackward0 remembers it and not stream 0
                    self.parts = self.stack.enter_context(connect())
                _mark("capture.connected")

            def warm(i: int) -> None:
                self._run()
                if _TIMED:
                    torch.cuda.synchronize()
                _mark(f"capture.warmup{i}")

            weights = contextlib.nullcontext()
            if loop.swap_models:
                # the weights change between replays: the engine's packs of them are built
                # in the graph and rebuilt by every replay, not served from the eager caches
                from foldjet_engine.capture import mutable_weights

                weights = mutable_weights()
            elif loop.frozen_weights:
                # the weights never change in this run: the capture is served the packs (casts, layouts, folds) of the eager warm-up, and a
                # replay runs none of the packing kernels
                from foldjet_engine.capture import static_weights

                weights = static_weights()
            pool = None
            if loop.protocol is not None:
                # the graphs of one run (a graph per recycle count and model count) never run
                # at once, so they share one memory pool: the peak, not the sum
                if getattr(loop, "graph_pool", None) is None:
                    loop.graph_pool = torch.cuda.graph_pool_handle()
                pool = loop.graph_pool
            graph, self.body = capture_one_graph(
                self._run,
                pool=pool,
                warmup=warmup,
                stream=side,
                prepare=prepare,
                warm=warm,
                around=weights,
                synchronize=False,
                static=None,  # the design variables change between replays (and a swapped parameter set changes the weights)
            )
            _mark("capture.captured")
            self.graph = graph
            with torch.no_grad():
                self.params.copy_(start)
                if loop.previous is not None:
                    loop.previous.copy_(start_previous)
        except BaseException:
            # a refused capture leaves the connector patched in otherwise, and the
            # caller is about to read the exception rather than this object
            self.close()
            raise

    # -- the captured body ------------------------------------------------------
    def _run(self) -> _Body:
        """One step, written so that every tensor it reads is one this object owns.

        This is :meth:`Hallucination.gradient_step` with the row taken out and the
        update done in place -- deliberately the same seven lines, because a second
        descent written for the graph would be a second program to keep right.
        """
        loop = self.loop
        params = self.params
        if params.grad is not None:
            params.grad = None
        seq = loop.sequence(params, self._step_values())
        models = loop.model_numbers()
        self.multi = len(models) > 1 and loop.protocol is not None
        if self.multi:
            # several parameter sets in one step: each is selected (a device copy, captured)
            # and folded in turn, and the gradients are averaged, as in the eager step
            output, losses, total, grad = loop._descend(
                params, seq, self._step_values(), models
            )
        else:
            # a swapping run selects its parameter set on the host, before the capture and
            # before each replay: the copy must not be captured, or every replay would load
            # the capture's
            with loop.grad_scope():
                prepare = getattr(loop.extra_gradients, "prepare", None)
                if (
                    prepare is not None
                ):  # a term that shares a batch with the fold's inputs (ef2inv: the masked language-model copies and the fold's ESM-C pair)
                    prepare(loop, params, self._step_values())
                output = loop.forward(
                    seq["pseudo"],
                    models=models,
                    select=not loop.swap_models,
                    hard=seq["hard"],
                )
                losses = loop.losses(output, seq, self.values["temp"])
                total = weighted_total(losses, loop.spec.weights)
                (grad,) = torch.autograd.grad(total, params)
        if loop.previous is not None:
            # simplex APGM: the same update as the eager step, in place; the row is
            # filed against the iterate the step led to (``snapshot``), not the one
            # the loss was read at, as upstream's ``best_x``
            new = apgm_next(
                params.detach(),
                loop.previous,
                grad,
                momentum=loop.spec.momentum,
                stepsize=loop.learning_rate,
            )
            with torch.no_grad():
                self.snapshot.copy_(new)
                loop.previous.copy_(params)
                params.copy_(new)
            return _Body(
                output=output,
                losses=dict(losses),
                total=total,
                grad=grad,
                models=list(models),
            )
        normalise = norm_seq_grad if loop.spec.normalise_gradient else (lambda g: g)
        update = normalise(grad)
        if loop.optimiser is not None:
            update = loop.optimiser(update)
        if loop.extra_gradients is not None:
            for weight, extra in loop.extra_gradients(
                loop, params, self._step_values()
            ):
                update = update + weight * normalise(extra)
        scale = self.values["lr_scale"] if loop.spec.scale_learning_rate else 1.0
        with torch.no_grad():
            self.snapshot.copy_(params)
            params.sub_(loop.learning_rate * scale * update)
        return _Body(
            output=output,
            losses=dict(losses),
            total=total,
            grad=grad,
            models=list(models),
        )

    def _step_values(self) -> StepValues:
        """Give this step's options, the ramped four as the tensors a replay writes."""
        from foldjet.models.design.hallucination.spec import StepValues

        step = float(self.loop.step_index)
        return StepValues(step=step, **self.values)  # type: ignore[arg-type]

    # -- running it -------------------------------------------------------------
    def step(
        self, stage: Stage, values: StepValues, *, defer: bool = False
    ) -> StepRecord:
        """Replay the step with ``values``, then build the row from what it wrote.

        ``fill_`` is a kernel launch carrying the value in its arguments, so the four
        ramped options reach the device without a host-to-device copy and without a
        synchronisation -- the same reason the row is built afterwards and not inside.
        """
        if self.graph is None:
            msg = "this capture has been closed"
            raise RuntimeError(msg)
        with phase("step.fill"):
            for name, tensor in self.values.items():
                tensor.fill_(float(getattr(values, name)))
        models = self.body.models
        if self.loop.swap_models and not self.multi:
            # the graph reads the live parameter storage, so a parameter set drawn on the
            # host is a device-to-device copy into it before the replay
            with phase("step.swap"):
                models = self.loop.model_numbers()
                self.loop.select_models(models)
        with phase("step.replay"):
            self.graph.replay()
        body = self.body
        with phase("step.record"):
            row = self.loop.record(
                stage,
                values,
                body.output,
                losses=body.losses,
                total=body.total,
                models=list(models),
                params=self.snapshot,
                defer=defer,
            )
        self.loop.step_index += 1
        return row

    def close(self) -> None:
        """Release the graph and whatever ``connect`` opened for it."""
        self.stack.close()
        if self.graph is not None:
            self.graph.reset()
            self.graph = None


def capture_step(
    loop: Hallucination,
    stage: Stage,
    values: StepValues,
    *,
    warmup: int = DEFAULT_WARMUP,
    connect: Callable[[], contextlib.AbstractContextManager[Any]] | None = None,
    stream: torch.cuda.Stream | None = None,
) -> CapturedStep:
    """Capture ``loop``'s gradient step at this shape, or say what refused.

    ``connect``: the connector context to open *inside* the capture stream, as a
    callable so it is entered there and not before. ``stream``: the stream to warm up
    and capture on; a fresh one by default.

    Raises whatever the capture raised. ``cudaErrorStreamCaptureInvalidated`` means
    the step synchronised with the host or copied to the device while it was being
    captured, and the fix is in the step, not here.
    """
    return CapturedStep(
        loop, stage, values, warmup=warmup, connect=connect, stream=stream
    )


class CapturedPredict:
    """:meth:`Hallucination.predict` (one forward of a discrete sequence, no grad) as a CUDA graph.

    BindCraft2's point-mutation stage folds sixteen sequences one after another, and eagerly
    each fold launches the whole trunk from the host. The capture shares the gradient step's
    stream and connector (``sibling``); the sequence is a static index buffer the replay
    reads, and the outputs are the graph's own memory, so a caller consumes them (``record``
    clones what it keeps) before the next :meth:`run`.
    """

    def __init__(
        self, loop: Hallucination, sibling: CapturedStep, *, warmup: int = 0
    ) -> None:
        # warmup 0: the sibling's eager warm-up step already built what the trunk makes
        # lazily; two more eager folds at L=512 are seconds of host work with the card idle
        self.loop = loop
        self.sibling = sibling
        self.index = loop.current_index().detach().clone()
        self.graph: torch.cuda.CUDAGraph | None = None
        side = sibling.side
        saved = loop.dropout
        loop.dropout = False
        try:
            if loop.swap_models:
                loop.select_models(loop.model_numbers())
            weights = contextlib.nullcontext()
            if loop.swap_models:
                from foldjet_engine.capture import mutable_weights

                weights = mutable_weights()
            self.graph, self.body = capture_one_graph(
                self._run,
                warmup=warmup,
                stream=side,
                around=weights,
                synchronize=False,
                static=None,
            )
        finally:
            loop.dropout = saved

    def _run(self) -> dict[str, Any]:
        return self.loop._predict_eager(self.index, select=not self.loop.swap_models)

    def run(self, index: Tensor, models: Sequence[int]) -> dict[str, Any]:
        """Fold ``index`` with parameter set ``models``; the values are the graph's own buffers."""
        if self.graph is None:
            msg = "this capture has been closed"
            raise RuntimeError(msg)
        self.index.copy_(index)
        if self.loop.swap_models:
            self.loop.select_models(list(models))
        with phase("predict.replay"):
            self.graph.replay()
        state = dict(self.body)
        state["index"] = index
        state["params"] = state["params"].clone()
        return state

    def close(self) -> None:
        if self.graph is not None:
            self.graph.reset()
            self.graph = None
