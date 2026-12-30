"""The optimizer layer of the design trainers: the EMA and the optimizer step as one CUDA graph.

:class:`Ema` is the one parameter average (PXDesign, AlphaProtein Novo).
:class:`OptimizerGraph` is upstream's optimizer step (NaN check, clip, Muon, Adam)
as one CUDA graph (RFD4, PXDesign).

The host never waits for the graph. The math is ``clip_grad_norm_``, ``GroupedMuon`` and
``torch.optim.Adam`` on their own state tensors; the one change is where "skip the
step on a NaN gradient" is decided: on the GPU, as a 0/1 factor on every update,
instead of on the host.
"""

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING

import torch

from foldjet.config import get_config

if TYPE_CHECKING:
    from collections.abc import Sequence

#: the Newton-Schulz baddbmms as GEMMs that read their addend (engine ``ops.gemm_beta``) instead of torch.baddbmm's copy of it into the
#: result first
FUSED_NS = True


class Ema:
    """EMA of ``params`` (fp32 masters) kept in ``shadow``.

    :meth:`update` with no argument moves ``shadow`` by ``1 - decay`` (``lerp`` over
    foreach lists); with a 0-dim tensor ``weight`` (a value the host rewrites between
    graph replays, e.g. a warm-up ramp) it adds ``weight * (param - shadow)``.
    """

    def __init__(
        self, params: Sequence[torch.nn.Parameter], decay: float | None = None
    ) -> None:
        self.params = list(params)
        self.shadow = [p.detach().clone() for p in self.params]
        self.decay = decay

    @torch.no_grad()
    def update(self, weight: torch.Tensor | None = None) -> None:
        """Move ``shadow`` towards the parameters."""
        current = [p.detach() for p in self.params]
        if weight is None:
            torch._foreach_lerp_(self.shadow, current, 1.0 - self.decay)
            return
        diff = torch._foreach_sub(current, self.shadow)
        torch._foreach_mul_(diff, weight)
        torch._foreach_add_(self.shadow, diff)


def unsupported(optimizers: list[torch.optim.Optimizer]) -> str | None:
    """Why these optimizers cannot run as the graph, or None.

    Their states must exist: take one ordinary step first.
    """
    for optimizer in optimizers:
        kind = type(optimizer).__name__
        if kind == "GroupedMuon":
            state, keys = optimizer.state, ("momentum_buffer",)
        elif type(optimizer) is torch.optim.Adam:
            state, keys = optimizer.state, ("exp_avg", "exp_avg_sq", "step")
        else:
            return f"optimizer {kind}"
        for group in optimizer.param_groups:
            if kind == "Adam" and (
                group["amsgrad"]
                or group["maximize"]
                or group["weight_decay"]
                or group.get("decoupled_weight_decay")
            ):
                return "Adam with amsgrad, maximize or weight decay"
            for parameter in group["params"]:
                if parameter.grad is None:
                    return "a parameter without a gradient"
                if any(key not in state[parameter] for key in keys):
                    return "an optimizer state not made yet"
    return None


class OptimizerGraph:
    """The optimizer step of ``optimizers``, replayed from one CUDA graph.

    ``clip``: the max gradient norm per optimizer (None or 0: no clipping).
    ``skip_nan``: leave parameters and states as they are when any gradient holds a
    NaN. Calling it applies the gradients and zeroes them in place. It reads
    ``group["lr"]`` at every call, so schedulers keep working.
    """

    def __init__(
        self,
        optimizers: list[torch.optim.Optimizer],
        *,
        clip: float | None,
        skip_nan: bool,
        pool: object | None = None,
        average: dict | None = None,
        average_weight: float = 0.0,
    ) -> None:
        """Make the graph's own tensors and capture it.

        ``pool``: the memory pool of the training step's graphs. The two run one
        after the other and this graph returns nothing, so its intermediates can
        use the memory theirs use.
        """
        why = unsupported(optimizers)
        if why is not None:
            msg = f"optimizer graph: {why}"
            raise ValueError(msg)
        self.optimizers = list(optimizers)
        self.clip = clip
        self.skip_nan = skip_nan
        #: id(parameter) -> its EMA average (fp32, the shape of the parameter): updated inside the fused kernels as
        #: lerp(average, new parameter, average_weight); ``self.averaged``: the ids so served
        self._average = average or {}
        self._average_weight = float(average_weight)
        self.averaged: set = set()
        parameters = [
            p for o in self.optimizers for g in o.param_groups for p in g["params"]
        ]
        self.device = parameters[0].device
        self._grads = [p.grad for p in parameters]
        self._lr = [
            [torch.zeros((), device=self.device) for _ in o.param_groups]
            for o in self.optimizers
        ]
        #: per Adam optimizer and group: (step on the GPU, its parameters)
        self._steps: list = []
        for optimizer in self.optimizers:
            groups = []
            for group in optimizer.param_groups:
                buckets: dict = {}
                if type(optimizer) is torch.optim.Adam:
                    for parameter in group["params"]:
                        step = float(optimizer.state[parameter]["step"])
                        buckets.setdefault(step, []).append(parameter)
                groups.append(
                    [
                        (torch.tensor(s, dtype=torch.float64, device=self.device), ps)
                        for s, ps in buckets.items()
                    ]
                )
            self._steps.append(groups)
        self._skipped = torch.zeros((), dtype=torch.int64, device=self.device)
        # the count reaches the host a step late, without a wait
        self._seen = torch.zeros((), dtype=torch.int64).pin_memory()
        self._event = torch.cuda.Event()
        self._reported = 0
        self._handles = [
            o.register_state_dict_pre_hook(self._write_steps)
            for o in self.optimizers
            if type(o) is torch.optim.Adam
        ]
        self._fused = self._prepare_fused()
        from foldjet.models.execution import capture_graph

        with torch.no_grad(), capture_graph(pool=pool) as self._graph:
            self._step()

    def __call__(self) -> None:
        """One optimizer step on the gradients as they are now."""
        for optimizer, rates in zip(self.optimizers, self._lr, strict=True):
            for group, rate in zip(optimizer.param_groups, rates, strict=True):
                rate.fill_(float(group["lr"]))
        if self._event.query():
            count = int(self._seen)
            if count > self._reported:
                warnings.warn(
                    f"NaN gradients: {count} optimizer steps skipped so far",
                    stacklevel=2,
                )
                self._reported = count
            self._graph.replay()
            self._seen.copy_(self._skipped, non_blocking=True)
            self._event.record()
        else:
            self._graph.replay()

    @property
    def skipped(self) -> int:
        """Steps skipped for a NaN gradient (waits for the GPU)."""
        return int(self._skipped)

    def _write_steps(self, optimizer: torch.optim.Optimizer) -> None:
        """Give Adam's state its step counts back before it is saved."""
        for groups in self._steps[self.optimizers.index(optimizer)]:
            for step, parameters in groups:
                value = float(step)
                for parameter in parameters:
                    optimizer.state[parameter]["step"].fill_(value)

    def _prepare_fused(self) -> dict:
        """The fused passes (engine ``rfd4_optim``): per (optimizer, group) the Muon same-shape buckets or the Adam step buckets, with
        their address tables. ``self._fused_adam`` is the Adam half.

        Empty when the kernels do not serve the parameters or ``design.rfd4.fused_opt = false`` (``design.rfd4.fused_opt=0``); the step then runs the torch ops below.
        """
        fused: dict = {}
        self._fused_adam: dict = {}
        if not get_config().design.rfd4.fused_opt:
            return fused
        try:
            from foldjet_engine.kernels.rfd4_optim.cuda import ops
        except ImportError:
            return fused

        def averages(parameters: list) -> list | None:
            emas = [self._average.get(id(p)) for p in parameters]
            ok = all(
                e is not None
                and e.dtype == torch.float32
                and e.is_contiguous()
                and e.shape == p.shape
                and e.device == p.device
                for e, p in zip(emas, parameters, strict=True)
            )
            return emas if ok else None

        for i, optimizer in enumerate(self.optimizers):
            if type(optimizer).__name__ == "GroupedMuon":
                groups, served = [], []
                for group in optimizer.param_groups:
                    shapes: dict = {}
                    for parameter in group["params"]:
                        shapes.setdefault(parameter.shape, []).append(parameter)
                    buckets = []
                    for shape, parameters in shapes.items():
                        buffers = [
                            optimizer.state[p]["momentum_buffer"] for p in parameters
                        ]
                        if (
                            ops.supported(parameters) is not None
                            or ops.supported(buffers) is not None
                        ):
                            break
                        emas = averages(parameters)
                        if emas is not None:
                            served += parameters
                        buckets.append(
                            (
                                shape,
                                parameters,
                                *(
                                    ops.pointers(t)
                                    for t in (
                                        [p.grad for p in parameters],
                                        buffers,
                                        parameters,
                                    )
                                ),
                                None if emas is None else ops.pointers(emas),
                            )
                        )
                    else:
                        groups.append(buckets)
                        continue
                    groups = []
                    break
                if groups:
                    fused[i] = groups
                    self.averaged |= {id(p) for p in served}
            elif type(optimizer) is torch.optim.Adam:
                groups, served = [], []
                for _group, steps in zip(
                    optimizer.param_groups, self._steps[i], strict=True
                ):
                    buckets = []
                    for count, parameters in steps:
                        tensors = [
                            parameters,
                            [p.grad for p in parameters],
                            [optimizer.state[p]["exp_avg"] for p in parameters],
                            [optimizer.state[p]["exp_avg_sq"] for p in parameters],
                        ]
                        if any(ops.adam_supported(t) is not None for t in tensors):
                            break
                        emas = averages(parameters)
                        if emas is not None:
                            served += parameters
                        buckets.append((count, ops.AdamTable(*tensors, emas=emas)))
                    else:
                        groups.append(buckets)
                        continue
                    groups = []
                    break
                if groups:
                    self._fused_adam[i] = groups
                    self.averaged |= {id(p) for p in served}
        return fused

    def _step(self) -> None:
        owned = set(self._fused) | set(self._fused_adam)
        need_norms = self.skip_nan or (self.clip and owned)
        norms = torch.stack(torch._foreach_norm(self._grads)) if need_norms else None
        keep = (
            ~norms.isnan().any()
            if self.skip_nan
            else torch.ones((), dtype=torch.bool, device=self.device)
        )
        on = keep.float()
        # gradients of the fused optimizers are selected, scaled and zeroed inside their kernels
        offsets, end = [], 0
        for optimizer in self.optimizers:
            count = sum(len(g["params"]) for g in optimizer.param_groups)
            offsets.append((end, end + count))
            end += count
        mine = [
            any(lo <= i < hi and k in owned for k, (lo, hi) in enumerate(offsets))
            for i in range(len(self._grads))
        ]
        zero = torch.zeros((), device=self.device)
        for i, grad in enumerate(self._grads):
            if self.skip_nan and not mine[i]:
                torch.where(keep, grad, zero.to(grad.dtype), out=grad)
        for k, (optimizer, rates, steps) in enumerate(
            zip(self.optimizers, self._lr, self._steps, strict=True)
        ):
            factor = None
            if k in owned:
                if self.clip:
                    total = torch.linalg.vector_norm(
                        norms[offsets[k][0] : offsets[k][1]]
                    )
                    factor = torch.clamp(self.clip / (total + 1e-6), max=1.0)
                else:
                    factor = torch.ones((), device=self.device)
            elif self.clip:
                self._clip(
                    [p.grad for g in optimizer.param_groups for p in g["params"]]
                )
            for j, (group, rate, buckets) in enumerate(
                zip(optimizer.param_groups, rates, steps, strict=True)
            ):
                if k in self._fused_adam:
                    self._adam_fused(group, rate, on, factor, self._fused_adam[k][j])
                elif type(optimizer) is torch.optim.Adam:
                    self._adam(optimizer, group, rate, buckets, on)
                elif k in self._fused:
                    self._muon_fused(group, rate, on, factor, self._fused[k][j])
                else:
                    self._muon(optimizer, group, rate, on)
        self._skipped += (~keep).long()
        rest = [g for g, taken in zip(self._grads, mine, strict=True) if not taken]
        if rest:
            torch._foreach_zero_(rest)

    def _adam_fused(
        self,
        group: dict,
        rate: torch.Tensor,
        on: torch.Tensor,
        factor: torch.Tensor,
        buckets: list,
    ) -> None:
        """``_adam`` in one multi-tensor kernel per step-count bucket (the counts advance here, as there)."""
        from foldjet_engine.kernels.rfd4_optim.cuda import ops

        beta1, beta2 = (float(b) for b in group["betas"])
        for count, table in buckets:
            count += on.double()
            ops.adam(
                table,
                on,
                factor,
                rate,
                count,
                beta1,
                beta2,
                group["eps"],
                self._average_weight,
            )

    def _muon_fused(
        self,
        group: dict,
        rate: torch.Tensor,
        on: torch.Tensor,
        factor: torch.Tensor,
        buckets: list,
    ) -> None:
        """``_muon`` with the elementwise passes fused: gradients are zeroed by the first kernel, the Newton-Schulz start (norm, clamp,
        divide) is two small kernels, the iterations are upstream's own (``_orthogonalize``'s loop).
        """
        from foldjet_engine.kernels.rfd4_optim.cuda import ops

        a, b, c = group["ns_coefficients"]
        for shape, parameters, grads, buffers, pointers, emas in buckets:
            staged = torch.empty(
                (len(parameters), *shape), dtype=torch.bfloat16, device=self.device
            )
            part = ops.partials(staged)
            ops.muon_prep(
                grads,
                buffers,
                staged,
                part,
                group["momentum"],
                group["nesterov"],
                on,
                factor,
            )
            ops.ns_norm(staged, part, group["eps"])
            transposed = shape[0] > shape[1]
            if FUSED_NS:
                # upstream's loop on X = the update in the parameter's orientation (X = U, or U^T when transposed: U^T stays contiguous,
                # (P U)^T = X P^T, the same products), each baddbmm as one GEMM reading its addend (no copy of it into the result)
                x = staged
                for _ in range(group["ns_steps"]):
                    gram = (
                        torch.bmm(x.transpose(-1, -2), x)
                        if transposed
                        else torch.bmm(x, x.transpose(-1, -2))
                    )
                    polynomial = ops.gemm_beta(gram, gram, gram, alpha=c, beta=b)
                    x = (
                        ops.gemm_beta(x, polynomial.transpose(-1, -2), x, beta=a)
                        if transposed
                        else ops.gemm_beta(polynomial, x, x, beta=a)
                    )
                updates, transposed = x, False
            else:
                updates = staged.transpose(-1, -2) if transposed else staged
                for _ in range(group["ns_steps"]):
                    gram = torch.bmm(updates, updates.transpose(-1, -2))
                    polynomial = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
                    updates = torch.baddbmm(updates, polynomial, updates, beta=a)
            if group["adjust_lr_fn"] in (None, "original"):
                ratio = math.sqrt(max(1, shape[0] / shape[1]))
            elif group["adjust_lr_fn"] == "match_rms_adamw":
                ratio = 0.2 * math.sqrt(max(shape))
            else:
                ratio = 1.0
            ops.muon_apply(
                pointers,
                updates,
                shape,
                transposed,
                on,
                rate,
                group["weight_decay"],
                ratio,
                emas,
                self._average_weight,
            )

    def _clip(self, grads: list[torch.Tensor]) -> None:
        """``torch.nn.utils.clip_grad_norm_(parameters, self.clip)``."""
        norms = torch.stack(torch._foreach_norm(grads))
        total = torch.linalg.vector_norm(norms)
        factor = torch.clamp(self.clip / (total + 1e-6), max=1.0)
        torch._foreach_mul_(grads, factor)

    def _muon(
        self, optimizer, group: dict, rate: torch.Tensor, on: torch.Tensor
    ) -> None:
        """``GroupedMuon.step`` for one group, every update times ``on``."""
        from rfproteina.utils.grouped_muon import _orthogonalize

        buckets: dict = {}
        for parameter in group["params"]:
            buckets.setdefault(parameter.shape, []).append(parameter)
        momentum = group["momentum"]
        for shape, parameters in buckets.items():
            grads = [p.grad for p in parameters]
            buffers = [optimizer.state[p]["momentum_buffer"] for p in parameters]
            change = torch._foreach_sub(grads, buffers)
            torch._foreach_mul_(change, on * (1 - momentum))
            torch._foreach_add_(buffers, change)
            updates = (
                torch._foreach_lerp(grads, buffers, momentum)
                if group["nesterov"]
                else buffers
            )
            updates = _orthogonalize(
                torch.stack(updates),
                group["ns_coefficients"],
                group["ns_steps"],
                group["eps"],
            ).float()
            if group["adjust_lr_fn"] in (None, "original"):
                ratio = math.sqrt(max(1, shape[0] / shape[1]))
            elif group["adjust_lr_fn"] == "match_rms_adamw":
                ratio = 0.2 * math.sqrt(max(shape))
            else:
                ratio = 1.0
            decay = 1 - rate * group["weight_decay"] * on
            torch._foreach_mul_(parameters, decay)
            step = torch._foreach_mul(list(updates.unbind()), -rate * ratio * on)
            torch._foreach_add_(parameters, step)

    def _adam(
        self,
        optimizer,
        group: dict,
        rate: torch.Tensor,
        buckets: list,
        on: torch.Tensor,
    ) -> None:
        """``torch.optim.Adam`` for one group, every update times ``on``."""
        beta1, beta2 = (float(b) for b in group["betas"])
        for count, parameters in buckets:
            count += on.double()
            correct1 = (1 - torch.pow(beta1, count)).float()
            correct2 = (1 - torch.pow(beta2, count)).float()
            grads = [p.grad for p in parameters]
            first = [optimizer.state[p]["exp_avg"] for p in parameters]
            second = [optimizer.state[p]["exp_avg_sq"] for p in parameters]
            change = torch._foreach_sub(grads, first)
            torch._foreach_mul_(change, on * (1 - beta1))
            torch._foreach_add_(first, change)
            change = torch._foreach_mul(grads, grads)
            torch._foreach_sub_(change, second)
            torch._foreach_mul_(change, on * (1 - beta2))
            torch._foreach_add_(second, change)
            denominator = torch._foreach_sqrt(second)
            torch._foreach_div_(denominator, correct2.sqrt())
            torch._foreach_add_(denominator, group["eps"])
            update = torch._foreach_div(first, denominator)
            torch._foreach_mul_(update, -rate / correct1 * on)
            torch._foreach_add_(parameters, update)
