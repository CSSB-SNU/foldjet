"""ef2inv's device-built features: equal to ``foldjet.data.featurise``, and the step is one CUDA graph.

Needs a GPU, the converted ``esmfold2-fast`` checkpoint (``EF2INV_WEIGHTS``, with its ``.lm.npz`` shim beside it), the ESM-C 6B
directory (``EF2INV_ESMC``), the FoldJet CCD cache and a structure file with chain A (``EF2INV_TARGET``).
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import pytest
import torch

_ENV = ("EF2INV_WEIGHTS", "EF2INV_ESMC", "EF2INV_TARGET")
needs_release = pytest.mark.skipif(
    not torch.cuda.is_available() or not all(os.environ.get(k) for k in _ENV),
    reason="needs a GPU and the ef2inv release paths (" + ", ".join(_ENV) + ")",
)
BINDER = 40
AA = "ARNDCQEGHILKMFPSTWYV"


@pytest.fixture(scope="module")
def parts():
    from foldjet.models.design.hallucination import targets
    from foldjet.models.design.hallucination.ef2inv_device import DeviceComplex
    from foldjet.models.modules.dense.spec import SPECS

    device = torch.device("cuda")
    chain = targets.read_chain(os.environ["EF2INV_TARGET"], "A")
    target = str(chain["sequence"])

    def featurise(chains: list) -> dict:
        return targets._native_featurise_chains(
            chains, device=device, seed=0, spec=SPECS["esmfold2-fast"]
        )

    complex_ = DeviceComplex(
        target_sequence=target,
        binder_length=BINDER,
        letters=AA,
        featurise=featurise,
        device=device,
    )
    return target, featurise, complex_


def _random_binder(seed: int) -> str:
    rng = random.Random(seed)
    return "".join(rng.choice(AA) for _ in range(BINDER))


@needs_release
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_device_features_equal_featuriser(parts, seed):
    from foldjet.models.design.hallucination.ef2inv_device import device_features_equal

    target, featurise, complex_ = parts
    binder = _random_binder(seed)
    index = torch.tensor([AA.index(c) for c in binder], device="cuda")
    got = complex_.features(index)
    want = featurise([("A", target), ("B", binder)])
    assert device_features_equal(got, want) == []


@needs_release
def test_every_amino_acid_alone_and_terminal(parts):
    from foldjet.models.design.hallucination.ef2inv_device import device_features_equal

    target, featurise, complex_ = parts
    for letter in AA:  # each letter in the interior and in the C-terminal position, glycine and tryptophan included
        binder = "A" * (BINDER - 1) + letter if letter in "GW" else letter * BINDER
        index = torch.tensor([AA.index(c) for c in binder], device="cuda")
        assert (
            device_features_equal(
                complex_.features(index), featurise([("A", target), ("B", binder)])
            )
            == []
        )


@needs_release
def test_lm_pair_equals_the_host_route(parts):
    from foldjet.models import checkpoints
    from foldjet.models.io import language

    try:  # private weights; a random-init tower has no trained shim to compare
        checkpoints.resolve("esmc-6b")
    except FileNotFoundError as err:
        reason = str(err).splitlines()[0]
        pytest.skip(f"the esmc-6b checkpoint is not installed here: {reason}")
    target, featurise, complex_ = parts
    binder = _random_binder(3)
    index = torch.tensor([AA.index(c) for c in binder], device="cuda")
    cache: dict = {}
    weights = Path(os.environ["EF2INV_WEIGHTS"])
    shim, tower = language.pair_components(
        "esmc", weights, device=torch.device("cuda"), dtype=torch.bfloat16, cache=cache
    )
    got = complex_.lm_pair(index, tower=tower, shim=shim, dtype=torch.bfloat16)
    feats = featurise([("A", target), ("B", binder)])
    want = language.pair_representation(
        "esmc",
        weights,
        aatype=feats["aatype"],
        asym_id=feats["asym_id"],
        residue_index=feats["residue_index"],
        is_protein=feats["is_protein"],
        mask=feats["seq_mask"],
        dtype=torch.bfloat16,
        cache=cache,
    )
    assert got.shape == want.shape
    # not bit-equal since the tower runs on the block glue and over the binder chain alone (the target chain's states are held): the accuracy of a bf16 tower
    # (80 blocks; each route is within ~1 % of an fp64 evaluation, tests/design/test_esmc_block_glue.py), so the two agree to a few per cent of the pair's rms
    diff = (got.float() - want.float()).pow(2).mean().sqrt() / want.float().pow(
        2
    ).mean().sqrt()
    assert diff < 0.03, diff.item()


def test_ssm_state_in_graph_is_a_truncated_normal_without_a_host_read():
    """The capturable draw is ``AlphaFold3._ssm_state``'s distribution: truncated at 3 std, std ~ sqrt(2 / 5c), reproducible per seed."""
    from types import SimpleNamespace

    from foldjet.models.design.hallucination import targets

    channels = 64
    model = SimpleNamespace(
        spec=SimpleNamespace(ssm_random_init=True, trunk_single_track=False),
        evoformer_pair_channel=channels,
    )
    torch.manual_seed(0)
    state = targets._ssm_state_in_graph(model, 40, torch.device("cpu"))
    std = (2.0 / (5.0 * channels)) ** 0.5
    assert state.shape == (40, 40, channels)
    assert state.abs().max() <= 3 * std * (1 + 1e-6)
    assert abs(float(state.mean())) < 0.02 * std
    assert (
        0.95 * std < float(state.std()) < 1.0 * std
    )  # a normal cut at 3 std has std 0.986
    torch.manual_seed(0)
    assert torch.equal(
        state, targets._ssm_state_in_graph(model, 40, torch.device("cpu"))
    )
    model.spec.ssm_random_init = False
    assert not targets._ssm_state_in_graph(model, 4, torch.device("cpu")).any()
