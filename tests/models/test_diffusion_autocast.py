"""Which autocast the diffusion head runs under.

``af3_default`` (``reference_precision``) disables the bf16 autocast for it only.
"""

from __future__ import annotations

from typing import NoReturn

import torch
from torch import nn

from foldjet.modules.engine.configure import activation_autocast, diffusion_autocast


class _Fake(nn.Module):
    def __init__(
        self,
        precision: str,
        reference: bool,  # noqa: FBT001 - signature kept as is (lint-only change)
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))
        self.foldjet_precision = precision
        self.foldjet_activation_dtype = torch.bfloat16
        self.reference_precision = reference


def _enabled_in(manager) -> bool:
    with manager:
        return torch.is_autocast_enabled("cpu")


def test_bf16_head_stays_under_the_model_autocast() -> None:
    model = _Fake("master", reference=False)
    with activation_autocast(model):
        assert _enabled_in(diffusion_autocast(model))
    assert _enabled_in(diffusion_autocast(model))


def test_af3_default_head_runs_outside_the_autocast_the_trunk_runs_in() -> None:
    model = _Fake("master", reference=True)
    with activation_autocast(model):
        assert torch.is_autocast_enabled("cpu")  # the trunk / entry points
        assert not _enabled_in(diffusion_autocast(model))  # the head
        assert torch.is_autocast_enabled("cpu")  # restored for the code after it


def test_fp32_precision_has_no_autocast_anywhere() -> None:
    model = _Fake("fp32", reference=True)
    assert not _enabled_in(diffusion_autocast(model))
    assert not _enabled_in(activation_autocast(model))


class _SeenError(Exception):
    pass


class _Encoder:
    def prepare(self, batch, trunk_single_cond=None, trunk_pair_cond=None) -> NoReturn:
        raise _SeenError(trunk_single_cond.dtype)


def _atom_encoder_input_dtype(single: torch.Tensor) -> torch.dtype:
    """The trunk-single dtype DiffusionHead._fold_atom_state hands the atom encoder."""
    from types import SimpleNamespace

    from foldjet.modules.dense.diffusion_head import DiffusionHead

    head = SimpleNamespace(
        single_cond_initial_projection=nn.Linear(4, 4),  # fp32 master weights
        atom_cross_att_encoder=_Encoder(),
    )
    try:
        DiffusionHead._fold_atom_state(head, None, {"single": single}, None)
    except _SeenError as seen:
        return seen.args[0]
    raise AssertionError


def test_af3_default_atom_encoder_reads_the_trunk_single_in_fp32() -> None:
    """OpenDDE's atom encoder projects the trunk single (with_trunk_single_cond).

    With the autocast disabled (af3_default's head) a bf16 trunk single met the
    fp32 projection as a bf16 activation: `expected mat1 and mat2 to have the
    same dtype` at atom_cross_attention.py on backend pytorch.
    """
    single = torch.zeros(3, 4, dtype=torch.bfloat16)
    assert _atom_encoder_input_dtype(single) == torch.float32


def test_atom_encoder_input_is_unchanged_under_an_enabled_autocast() -> None:
    """bf16 (master) folds keep their input: the autocast casts the projection, and
    every other family's outputs stay byte-identical."""
    single = torch.zeros(3, 4, dtype=torch.bfloat16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert _atom_encoder_input_dtype(single) == torch.bfloat16
