"""ef2inv's host-free step: device features equal upstream's, the step repeats exactly, a capture works.

The model tests need the releases (``EF2INV_WEIGHTS``: an ESMFold2-Experimental directory,
``EF2INV_ESMC``, ``EF2INV_CCD``, ``EF2INV_TARGET``: a PDB/mmCIF with chain A) and a GPU; the
scatter test needs only the Biohub ``esm`` package.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("esm.models.esmfold2")

from foldjet.models.design.hallucination.ef2inv_static import (
    deterministic_scatter,
    mean_by_token,
)

_ENV = ("EF2INV_WEIGHTS", "EF2INV_ESMC", "EF2INV_CCD", "EF2INV_TARGET")
needs_release = pytest.mark.skipif(
    not torch.cuda.is_available() or not all(os.environ.get(k) for k in _ENV),
    reason="needs a GPU and the ef2inv release paths (" + ", ".join(_ENV) + ")",
)
BINDER = 40


def test_scatter_mean_equals_upstream_and_restores_it():
    layers = pytest.importorskip(
        "esm.models.esmfold2.layers"
    )  # the Biohub fork of esm; the stock package has no layers module

    upstream = layers.scatter_atom_to_token
    generator = torch.Generator().manual_seed(0)
    atoms, tokens = 300, 40
    x = torch.randn(1, atoms, 16, generator=generator)
    index = torch.sort(
        torch.randint(0, tokens, (1, atoms), generator=generator), 1
    ).values
    mask = torch.rand(1, atoms, generator=generator) > 0.1
    got = mean_by_token(x, index, tokens, mask)
    want = upstream(x, index, tokens, atom_mask=mask)
    # tokens with no valid atom are zero in both
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    assert torch.equal(got, mean_by_token(x, index, tokens, mask))
    with deterministic_scatter():
        assert layers.scatter_atom_to_token is mean_by_token
    assert layers.scatter_atom_to_token is upstream


@pytest.fixture(scope="module")
def setup():
    from foldjet.models.design.hallucination import targets

    return targets.ef2inv_setup(
        target=Path(os.environ["EF2INV_TARGET"]),
        chain="A",
        binder_length=BINDER,
        models=[Path(os.environ["EF2INV_WEIGHTS"])],
        esmc=Path(os.environ["EF2INV_ESMC"]),
        ccd=Path(os.environ["EF2INV_CCD"]),
        seed=0,
        device=torch.device("cuda"),
        graph=True,
    )


def _raw(target: str, binder: str):
    from esm.models.esmfold2 import (
        ProteinInput,
        StructurePredictionInput,
        prepare_esmfold2_input,
    )

    request = StructurePredictionInput(
        sequences=[
            ProteinInput(id=str(i), sequence=s, msa=None)
            for i, s in enumerate([target, binder])
        ]
    )
    raw, _ = prepare_esmfold2_input(request, seed=None)
    return raw


@needs_release
def test_device_features_equal_upstream_featuriser(setup):
    from foldjet.models.design.hallucination.spec import AA_ALPHABET

    complex_ = setup.keep[2]
    rng = np.random.RandomState(3)
    for _ in range(4):
        index = torch.as_tensor(rng.randint(0, 20, BINDER), device="cuda")
        binder = "".join(np.array(list(AA_ALPHABET))[index.cpu().numpy()])
        raw = _raw(setup.target_sequence, binder)
        built = complex_.atoms(index)
        n = int(raw["atom_attention_mask"].sum())
        assert int(built["n_valid"]) == n
        for name in (
            "ref_pos",
            "ref_element",
            "ref_charge",
            "ref_atom_name_chars",
            "ref_space_uid",
            "atom_to_token",
        ):
            assert torch.equal(
                built[name][0][:n].cpu().to(raw[name].dtype), raw[name][:n]
            ), name
            assert not built[name][0][n:].any(), f"{name}: padding is not zero"
        assert torch.equal(
            complex_.tab_vocab[index].cpu(), raw["input_ids"][complex_.target_len :]
        )


@needs_release
def test_step_and_gradient_repeat_exactly_and_capture_works(setup):
    complex_ = setup.keep[2]
    net = setup.keep[0][0]
    net.config.lm_dropout = 0.0
    net.config.lm_mask_pct = 0.0
    length = complex_.n_tokens
    generator = torch.Generator(device="cuda").manual_seed(0)
    soft = torch.softmax(
        torch.randn(length, 20, device="cuda", generator=generator) * 3, -1
    )
    weight = torch.randn(
        length,
        length,
        net.distogram_head.out_features,
        device="cuda",
        generator=generator,
    )

    def run():
        s = soft.clone().requires_grad_(True)
        d = complex_.distogram(s, 1)[0].float()
        (d * weight).sum().backward()
        return d.detach(), s.grad

    with setup.connect():
        (d1, g1), (d2, g2) = run(), run()
    assert torch.equal(d1, d2)
    assert torch.equal(g1, g2)
    stage = setup.stages[0]
    captured = setup.loop.capture(
        stage, stage.values(0), connect=setup.connect, warmup=1
    )
    try:
        setup.loop.restart(0)
        for i in range(3):
            setup.loop.gradient_step(stage, stage.values(i), defer=True)
        setup.loop.flush()
        assert all(np.isfinite(row.loss) for row in setup.loop.log)
    finally:
        captured.close()
