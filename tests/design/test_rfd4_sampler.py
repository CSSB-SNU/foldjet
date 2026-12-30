"""The host-side branch choice of the fused RFD4 sampler (CPU only; no upstream package needed)."""

from __future__ import annotations

import numpy as np

from foldjet.models.design.models.rfd4.sampler import _variant

SSP = {"sampling_mode": "vf_tsr", "t_lim_ode": 0.95, "t_lim_ode_below": 0.02}


def test_branches_follow_upstreams_comparisons() -> None:
    f = np.float32
    assert _variant(SSP, f(0.0)) == "zero"
    assert _variant(SSP, f(0.01)) == "ode"  # below t_lim_ode_below
    assert _variant(SSP, f(0.5)) == "sde"
    assert _variant(SSP, f(0.96)) == "ode"  # above t_lim_ode
    assert _variant(SSP, f(0.95)) == "sde"  # not strictly above
    assert _variant({**SSP, "sampling_mode": "vf"}, f(0.5)) == "vf"
