"""One backend policy for the engine MPNN family, shared by every design model that builds an engine ``ProteinMPNN``."""

from __future__ import annotations

import torch

# The MPNN family's kernels are written for the 5090 (sm_120) and the A5000 (sm_86).
_TRITON_CAPABILITIES = {(8, 6), (12, 0)}


def mpnn_backend_for_capability(capability: tuple[int, int] | None) -> str:
    """``triton`` on sm_86 / sm_120, the pytorch reference everywhere else (H100 included)."""
    return "triton" if capability in _TRITON_CAPABILITIES else "pytorch"


def mpnn_backend(device: torch.device) -> str:
    """The MPNN family's kernels are written for the 5090 (sm_120) and the A5000 (sm_86); anything else runs the reference."""
    if device.type == "cuda":
        return mpnn_backend_for_capability(torch.cuda.get_device_capability(device))
    return "pytorch"


def sample_backend(backend: str, device: str | torch.device) -> str:
    """Return ``design sample``'s ``--backend``.

    ``auto`` is the family's policy (:func:`mpnn_backend`); any other value is the
    caller's.
    """
    return mpnn_backend(torch.device(device)) if backend == "auto" else backend
