"""The optimisers ColabDesign's ``set_optimizer`` offers, as graph-safe tensor updates.

ColabDesign builds ``optax.<name>(1.0)`` and takes the *negative of the update* as the
gradient it then scales by ``learning_rate * lr_scale``. ``sgd`` is therefore the identity
(what every other hallucination model runs), and the others are optax's gradient
transformations at unit step size. Each is written here as in-place arithmetic on state
tensors allocated once, with the step count a device tensor, so a captured step replays
it and :meth:`Optimiser.reset` starts a new design without rebinding anything.

Covered: ``sgd``, ``adam``, ``adagrad``, ``rmsprop`` -- the four that need no parameter
values and no random draws. optax's ``adamw`` (weight decay on the parameters),
``noisy_sgd``/``dpsgd`` (noise) and the second-moment-factored ``adafactor``/``sm3``/
``lamb``/``lars``/``yogi``/``radam``/``fromage``/``adabelief`` are not ported
(:data:`UNSUPPORTED`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

__all__ = ["OPTIMISERS", "UNSUPPORTED", "Optimiser", "make_optimiser"]

OPTIMISERS = ("sgd", "adam", "adagrad", "rmsprop")
UNSUPPORTED = (
    "adabelief",
    "adafactor",
    "adamw",
    "dpsgd",
    "fromage",
    "lamb",
    "lars",
    "noisy_sgd",
    "radam",
    "sm3",
    "yogi",
)


class Optimiser:
    """One optax transformation at step size one, over a ``[L, width]`` gradient."""

    def __init__(self, name: str, like: Tensor) -> None:
        if name not in OPTIMISERS:
            known = ", ".join(OPTIMISERS)
            hint = " (not ported)" if name in UNSUPPORTED else ""
            msg = f"unknown optimiser {name!r}{hint}; supported: {known}"
            raise ValueError(msg)
        self.name = name
        self.count = torch.zeros((), dtype=like.dtype, device=like.device)
        self.first = torch.zeros_like(like)
        self.second = torch.zeros_like(like)
        self.reset()

    def reset(self) -> None:
        """Return to the freshly-initialised state, in place."""
        self.count.zero_()
        self.first.zero_()
        self.second.zero_()
        if self.name == "adagrad":
            self.second.fill_(0.1)  # optax's initial_accumulator_value

    def __call__(self, grad: Tensor) -> Tensor:
        """The gradient ColabDesign's ``update_grad`` hands back for ``grad``."""
        if self.name == "sgd":
            return grad
        with torch.no_grad():
            self.count.add_(1)
        if self.name == "adam":
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            first = self.first.mul_(beta1).add_(grad, alpha=1 - beta1)
            second = self.second.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
            first_hat = first / (1 - beta1**self.count)
            second_hat = second / (1 - beta2**self.count)
            return first_hat / (second_hat.sqrt() + eps)
        if self.name == "adagrad":
            eps = 1e-7
            total = self.second.addcmul_(grad, grad)
            scale = torch.where(
                total == 0, torch.zeros_like(total), torch.rsqrt(total + eps)
            )
            return grad * scale
        # rmsprop: decay 0.9, eps 1e-8, inside the root
        nu = self.second.mul_(0.9).addcmul_(grad, grad, value=0.1)
        return grad * torch.rsqrt(nu + 1e-8)


def make_optimiser(name: str, like: Tensor) -> Optimiser | None:
    """The optimiser for ``name`` (``None`` for the identity, plain SGD)."""
    # simplex_apgm (Mosaic) is its own update inside the loop, not one of these
    return None if name in ("sgd", "simplex_apgm") else Optimiser(name, like)
