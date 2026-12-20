"""AlphaProtein Novo, natively: the terms gate, the checkpoint container, the motif string and the output parser (CPU only; the parity with upstream's JAX network is
``tools/design_measure/apnovo_parity.py`` / ``apnovo_sampler_parity.py``)."""

from __future__ import annotations

import io
import sys

import numpy as np
import pytest

from foldjet.design.apnovo import TermsNotAccepted, check_acknowledged
from foldjet.design.apnovo.checkpoint import read_checkpoint, write_checkpoint
from foldjet.design.apnovo.constants import RESIDUE_ATOM37_MASK
from foldjet.design.apnovo.features import NotPorted, resolve_motif
from foldjet.design.apnovo.postprocess import parse
from foldjet.design.apnovo.sampler import SamplingConfig, lognormal_timesteps, sequence_alpha


def test_refuses_without_flag_and_prints_terms() -> None:
    stream = io.StringIO()
    with pytest.raises(TermsNotAccepted, match="--accept-apn-terms"):
        check_acknowledged(False, stream=stream)
    assert "non-commercial" in stream.getvalue()


def test_environment_never_accepts(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("FOLDJET_APN_TERMS_ACCEPTED", "APN_ACCEPT_TERMS", "ACCEPT_APN_TERMS"):
        monkeypatch.setenv(name, "1")
    with pytest.raises(TermsNotAccepted):
        check_acknowledged(False, stream=io.StringIO())


def test_checkpoint_roundtrip(tmp_path) -> None:
    pytest.importorskip("zstandard")
    flat = {"A_0/Linear_0/weights": np.arange(12, dtype=np.float32).reshape(3, 4), "A_0/Linear_0/bias": np.ones(4, np.float32)}
    write_checkpoint(flat, tmp_path / "generator.bin.zst")
    back = read_checkpoint(tmp_path)
    assert set(back) == set(flat)
    assert all(np.array_equal(back[k], flat[k]) for k in flat)


def test_nothing_of_jax_is_imported() -> None:
    assert not {"jax", "flax", "haiku", "alphafold3", "alphaprotein_novo"} & set(sys.modules)


def test_motif_resolution() -> None:
    rng = np.random.default_rng(0)
    m = resolve_motif("A1,A2|10-12,{},3,{},5", "20-30", rng)
    segments = m.split(",")
    assert 20 <= sum(int(s) if s.isdigit() else 1 for s in segments) <= 30
    assert {"A1", "A2"} <= set(segments)
    with pytest.raises(NotPorted):
        resolve_motif("A1,5/B1", None, rng)


def test_timesteps_and_alpha() -> None:
    cfg = SamplingConfig()
    t = lognormal_timesteps(cfg)
    assert t.shape == (1000,)
    assert abs(float(t[0]) - 100.0) < 1e-2 and abs(float(t[-1]) - 0.01) < 1e-5
    a = sequence_alpha(t, cfg)
    assert float(a[-1]) == pytest.approx(1.0, abs=1e-6) and float(a[0]) == pytest.approx(0.0, abs=1e-3)


def test_parse_infers_residue_from_atoms_that_left_the_placeholder() -> None:
    length = 2
    atom_mask = np.ones((length, 37), np.int32)
    positions = np.zeros((length, 37, 3), np.float32)
    # residue 0 looks like GLY: only the glycine atoms are away from CA; residue 1 is a fixed motif residue
    gly = RESIDUE_ATOM37_MASK[7]
    positions[0] = np.where(gly[:, None] > 0, np.arange(37)[:, None] * 2.0 + 3.0, 5.0)  # CA (slot 1) is at 5; atoms off the glycine set sit on it
    out = parse(positions, atom_mask, aatype=np.array([64, 3]), sequence_mask=np.ones(2), fixed_seq_mask=np.array([0, 1]), input_aatype=np.array([0, 5]), use_discrete_aatype=True)
    assert out["aatype"][0] == 7 and out["aatype"][1] == 5
