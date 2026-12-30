"""BoltzGen training without the host waits of upstream's per-micro-batch code.

``torch.cuda.set_sync_debug_mode("warn")`` over a training run lists the places where the host stops for the card in every
micro-batch; each one drains the launch queue, so the card idles until the host has launched the next kernels:

* ``loss/diffusion.py:62,77,83``: ``weighted_rigid_align`` branches on two ``.any()`` reads and runs ``torch.linalg.svd(driver="gesvd")``
  (a status read-back). Upstream's own sampler already has a graph-capturable Kabsch (``kernels/kabsch.py``, one Triton kernel);
  the loss uses it here.
* ``loss/distogram.py:54``: ``(1 - torch.eye(L)).to(pred)`` builds the identity on the host and copies it (a stream synchronisation
  for a pageable copy); it is built on the device here.
* ``modules/encoders.py:68``: ``RelativePositionEncoder`` reads ``torch.any(cyclic > 0)`` to choose a branch; both branches are computed
  and ``torch.where`` picks, which is what the branch computes (bit-equal result).
* ``models/boltz.py:1393``: ``torch.tensor(0.0, device=cuda)`` (a host-to-device copy) becomes ``torch.full((), 0.0)``.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from collections.abc import Iterator


class _TorchWithDeviceScalars:
    """``torch`` with ``torch.tensor(<python number>, device=cuda)`` made on the device (no host copy)."""

    def __getattr__(self, name: str) -> Any:
        return getattr(torch, name)

    @staticmethod
    def tensor(data: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        device = kwargs.get("device")
        on_card = device is not None and torch.device(device).type == "cuda"
        if (
            on_card
            and isinstance(data, (int, float))
            and not isinstance(data, bool)
            and not args
            and set(kwargs) <= {"device", "dtype"}
        ):
            dtype = kwargs.get("dtype")
            if dtype is None:
                dtype = (
                    torch.get_default_dtype()
                    if isinstance(data, float)
                    else torch.int64
                )
            return torch.full((), data, device=device, dtype=dtype)
        return torch.tensor(data, *args, **kwargs)


def rigid_align_kabsch(original: Any) -> Any:
    """``weighted_rigid_align`` on upstream's sync-free Kabsch kernel; anything the kernel does not take goes to ``original``."""
    from boltzgen.model.kernels.kabsch import (
        kabsch_supported,
        weighted_rigid_align_fast,
    )

    def weighted_rigid_align(true_coords, pred_coords, weights, mask):
        if (
            mask is None
            or not true_coords.is_cuda
            or true_coords.dim() != 3
            or true_coords.shape[-1] != 3
            or not kabsch_supported(true_coords.device)
        ):
            return original(true_coords, pred_coords, weights, mask)
        batch = true_coords.shape[0]
        w3 = (mask * weights).unsqueeze(-1).float()
        inv = 1.0 / w3.sum(dim=1, keepdim=True).clamp(min=1e-7)
        options = {"device": true_coords.device, "dtype": torch.float32}
        return weighted_rigid_align_fast(
            true_coords,
            pred_coords,
            w3,
            inv,
            torch.empty(batch, 3, 3, **options),
            torch.empty(batch, **options),
            torch.empty(batch, **options),
        )

    return weighted_rigid_align


def distogram_loss_on_device(original: Any) -> Any:
    """Upstream's ``distogram_loss`` (aggregated distogram) with the off-diagonal mask built on the device."""

    def distogram_loss(output, feats, aggregate_distogram=True):
        pred = output["pdistogram"]
        if (
            not aggregate_distogram
            or not pred.is_cuda
            or pred.dim() != 5
            or pred.shape[3] != 1
        ):
            return original(output, feats, aggregate_distogram)
        with torch.autocast("cuda", enabled=False):
            pred = pred.float().squeeze(3)
            target = feats["disto_target"].sum(dim=3)
            probs = target / target.sum(-1)[..., None].clamp(min=1)
            mask = feats["token_disto_mask"]
            mask = mask[:, None, :] * mask[:, :, None]
            eye = torch.eye(mask.shape[1], device=mask.device)
            mask = mask * (1 - eye[None]).to(pred)
            log_q = torch.nn.functional.log_softmax(pred, dim=-1)
            errors = -1 * torch.sum(probs * log_q, dim=-1)
            denom = 1e-5 + torch.sum(mask, dim=(-1, -2))
            mean = torch.sum(errors * mask, dim=-1)
            mean = mean / denom[..., None]
            batch_loss = torch.sum(mean, dim=-1)
            return torch.mean(batch_loss), batch_loss

    return distogram_loss


def relative_position_forward(
    self: Any, feats: dict[str, torch.Tensor]
) -> torch.Tensor:
    """``RelativePositionEncoder.forward`` with the cyclic branch chosen on the device (both branches computed)."""
    from torch.nn.functional import one_hot

    b_same_chain = torch.eq(
        feats["feature_asym_id"][:, :, None], feats["feature_asym_id"][:, None, :]
    )
    b_same_residue = torch.eq(
        feats["feature_residue_index"][:, :, None],
        feats["feature_residue_index"][:, None, :],
    )
    b_same_entity = torch.eq(
        feats["entity_id"][:, :, None], feats["entity_id"][:, None, :]
    )
    d_residue = (
        feats["feature_residue_index"][:, :, None]
        - feats["feature_residue_index"][:, None, :]
    )
    cyclic = feats["cyclic"]
    period = torch.where(
        cyclic > 0, cyclic, torch.zeros_like(cyclic) + 10000
    ).unsqueeze(1)
    wrapped = (d_residue - period * torch.round(d_residue / period)).long()
    d_residue = torch.where(torch.any(cyclic > 0), wrapped, d_residue.to(wrapped.dtype))
    d_residue = torch.clip(d_residue + self.r_max, 0, 2 * self.r_max)
    d_residue = torch.where(
        b_same_chain, d_residue, torch.zeros_like(d_residue) + 2 * self.r_max + 1
    )
    a_rel_pos = one_hot(d_residue, 2 * self.r_max + 2)
    d_token = torch.clip(
        feats["token_index"][:, :, None]
        - feats["token_index"][:, None, :]
        + self.r_max,
        0,
        2 * self.r_max,
    )
    d_token = torch.where(
        b_same_chain & b_same_residue,
        d_token,
        torch.zeros_like(d_token) + 2 * self.r_max + 1,
    )
    a_rel_token = one_hot(d_token, 2 * self.r_max + 2)
    d_chain = torch.clip(
        feats["sym_id"][:, :, None] - feats["sym_id"][:, None, :] + self.s_max,
        0,
        2 * self.s_max,
    )
    d_chain = torch.where(
        ~b_same_entity, torch.zeros_like(d_chain) + 2 * self.s_max + 1, d_chain
    )
    a_rel_chain = one_hot(d_chain, 2 * self.s_max + 2)
    return self.linear_layer(
        torch.cat(
            [
                a_rel_pos.float(),
                a_rel_token.float(),
                b_same_entity.unsqueeze(-1).float(),
                a_rel_chain.float(),
            ],
            dim=-1,
        )
    )


@contextlib.contextmanager
def syncfree_training() -> Iterator[dict[str, bool]]:
    """Swap the four host-waiting pieces of the training step for their device-side forms, for the duration.

    Opt-in (``design.boltzgen.opt_in=syncfree``): measured on H100 it lifts steady util 71 -> 87 % but the step gets slower (166 vs 128 ms/mb)
    and some runs produce non-finite gradients (also seen, rarely, without it); not understood, so it stays off.
    """
    import boltzgen.model.models.boltz as boltz
    import boltzgen.model.modules.diffusion as diffusion
    import boltzgen.model.modules.encoders as encoders

    held = (
        diffusion.weighted_rigid_align,
        boltz.distogram_loss,
        encoders.RelativePositionEncoder.forward,
        boltz.torch,
    )
    from foldjet.models.design.generation.driver import switched_off

    on = {
        name: not switched_off(
            f"sf_{name}"
        )  # runtime.off=sf_rigid,sf_distogram,sf_relpos,sf_scalar bisects a difference
        for name in ("rigid", "distogram", "relpos", "scalar")
    }
    if on["rigid"]:
        diffusion.weighted_rigid_align = rigid_align_kabsch(held[0])
    if on["distogram"]:
        boltz.distogram_loss = distogram_loss_on_device(held[1])
    if on["relpos"]:
        encoders.RelativePositionEncoder.forward = relative_position_forward
    if on["scalar"]:
        boltz.torch = _TorchWithDeviceScalars()
    try:
        yield on
    finally:
        (
            diffusion.weighted_rigid_align,
            boltz.distogram_loss,
            encoders.RelativePositionEncoder.forward,
            boltz.torch,
        ) = held
