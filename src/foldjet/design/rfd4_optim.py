"""Upstream's optimizer step (NaN check, clip, Muon, Adam) as one CUDA graph.

The host never waits for it. The math is ``clip_grad_norm_``, ``GroupedMuon`` and
``torch.optim.Adam`` on their own state tensors; the one change is where "skip the
step on a NaN gradient" is decided: on the GPU, as a 0/1 factor on every update,
instead of on the host.
"""
# ruff: noqa: PLC0415 - the upstream package is optional

from __future__ import annotations

import math
import warnings

import torch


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
        self._graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(
            self._graph, pool=pool, capture_error_mode="thread_local"
        ):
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

    def _step(self) -> None:
        if self.skip_nan:
            norms = torch.stack(torch._foreach_norm(self._grads))  # noqa: SLF001
            keep = ~norms.isnan().any()
        else:
            keep = torch.ones((), dtype=torch.bool, device=self.device)
        on = keep.float()
        if self.skip_nan:
            # a NaN would survive the 0 factor below: drop the gradients' values
            zero = torch.zeros((), device=self.device)
            for grad in self._grads:
                torch.where(keep, grad, zero.to(grad.dtype), out=grad)
        for optimizer, rates, steps in zip(
            self.optimizers, self._lr, self._steps, strict=True
        ):
            if self.clip:
                self._clip(
                    [p.grad for g in optimizer.param_groups for p in g["params"]]
                )
            for group, rate, buckets in zip(
                optimizer.param_groups, rates, steps, strict=True
            ):
                if type(optimizer) is torch.optim.Adam:
                    self._adam(optimizer, group, rate, buckets, on)
                else:
                    self._muon(optimizer, group, rate, on)
        self._skipped += (~keep).long()
        torch._foreach_zero_(self._grads)  # noqa: SLF001

    def _clip(self, grads: list[torch.Tensor]) -> None:
        """``torch.nn.utils.clip_grad_norm_(parameters, self.clip)``."""
        norms = torch.stack(torch._foreach_norm(grads))  # noqa: SLF001
        total = torch.linalg.vector_norm(norms)
        factor = torch.clamp(self.clip / (total + 1e-6), max=1.0)
        torch._foreach_mul_(grads, factor)  # noqa: SLF001

    def _muon(self, optimizer, group: dict, rate: torch.Tensor, on: torch.Tensor) -> None:  # noqa: ANN001
        """``GroupedMuon.step`` for one group, every update times ``on``."""
        from rfproteina.utils.grouped_muon import _orthogonalize

        buckets: dict = {}
        for parameter in group["params"]:
            buckets.setdefault(parameter.shape, []).append(parameter)
        momentum = group["momentum"]
        for shape, parameters in buckets.items():
            grads = [p.grad for p in parameters]
            buffers = [optimizer.state[p]["momentum_buffer"] for p in parameters]
            change = torch._foreach_sub(grads, buffers)  # noqa: SLF001
            torch._foreach_mul_(change, on * (1 - momentum))  # noqa: SLF001
            torch._foreach_add_(buffers, change)  # noqa: SLF001
            updates = (
                torch._foreach_lerp(grads, buffers, momentum)  # noqa: SLF001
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
            torch._foreach_mul_(parameters, decay)  # noqa: SLF001
            step = torch._foreach_mul(list(updates.unbind()), -rate * ratio * on)  # noqa: SLF001
            torch._foreach_add_(parameters, step)  # noqa: SLF001

    def _adam(self, optimizer, group: dict, rate: torch.Tensor, buckets: list, on: torch.Tensor) -> None:  # noqa: ANN001
        """``torch.optim.Adam`` for one group, every update times ``on``."""
        beta1, beta2 = (float(b) for b in group["betas"])
        for count, parameters in buckets:
            count += on.double()
            correct1 = (1 - torch.pow(beta1, count)).float()
            correct2 = (1 - torch.pow(beta2, count)).float()
            grads = [p.grad for p in parameters]
            first = [optimizer.state[p]["exp_avg"] for p in parameters]
            second = [optimizer.state[p]["exp_avg_sq"] for p in parameters]
            change = torch._foreach_sub(grads, first)  # noqa: SLF001
            torch._foreach_mul_(change, on * (1 - beta1))  # noqa: SLF001
            torch._foreach_add_(first, change)  # noqa: SLF001
            change = torch._foreach_mul(grads, grads)  # noqa: SLF001
            torch._foreach_sub_(change, second)  # noqa: SLF001
            torch._foreach_mul_(change, on * (1 - beta2))  # noqa: SLF001
            torch._foreach_add_(second, change)  # noqa: SLF001
            denominator = torch._foreach_sqrt(second)  # noqa: SLF001
            torch._foreach_div_(denominator, correct2.sqrt())  # noqa: SLF001
            torch._foreach_add_(denominator, group["eps"])  # noqa: SLF001
            update = torch._foreach_div(first, denominator)  # noqa: SLF001
            torch._foreach_mul_(update, -rate / correct1 * on)  # noqa: SLF001
            torch._foreach_add_(parameters, update)  # noqa: SLF001
