"""PXDesign training: schedule, entry parsing, task dict, EMA (CPU, no upstream package needed)."""

import pytest
import torch

from foldjet.models.design import pxdesign_data, pxdesign_train


def test_lr_schedule_is_protenix_af3():
    cfg = pxdesign_train.TrainConfig(
        lr=1.0, warmup_steps=10, decay_every=100, decay_factor=0.5
    )
    assert pxdesign_train.lr_at(5, cfg) == pytest.approx(0.5)
    assert pxdesign_train.lr_at(10, cfg) == pytest.approx(1.0)
    assert pxdesign_train.lr_at(150, cfg) == pytest.approx(0.5)


def test_parse_entry():
    assert pxdesign_data.parse_entry("A:B") == ("A", "B", None)
    assert pxdesign_data.parse_entry("A:B:1-116") == ("A", "B", "1-116")
    with pytest.raises(ValueError, match="TARGET:BINDER"):
        pxdesign_data.parse_entry("A")


def test_task_dict(tmp_path):
    task = pxdesign_data.task_dict(
        "t", tmp_path / "x.cif", "A", 80, crop="1-116", hotspots=(40, 99)
    )
    assert task["binder_length"] == 80
    assert task["target"]["chains"]["A"] == {"crop": ["1-116"], "hotspots": [40, 99]}


def test_ema_lerp():
    from foldjet.train.design import optim as train_optim

    p = torch.nn.Parameter(torch.zeros(3))
    ema = train_optim.Ema([p], 0.9)
    with torch.no_grad():
        p.fill_(1.0)
    ema.update()
    assert torch.allclose(ema.shadow[0], torch.full((3,), 0.1))


protenix_loss = pytest.importorskip(
    "protenix.model.loss", reason="Protenix's losses are upstream's"
)


#: smooth LDDT of a perfect prediction is not 0: the sigmoids at delta 0 are 0.62 .. 0.98 (AF3 algorithm 27)
PERFECT_LDDT = 1 - (0.6225 + 0.7311 + 0.8808 + 0.9820) / 4


def _batch(n_atom=24, samples=4):
    g = torch.Generator().manual_seed(0)
    coord = torch.randn(n_atom, 3, generator=g) * 8
    label = {"coordinate": coord, "coordinate_mask": torch.ones(n_atom)}
    rep = torch.zeros(n_atom, dtype=torch.long)
    rep[::2] = 1
    feats = {"distogram_rep_atom_mask": rep, "distogram_rep_index": rep.nonzero()[:, 0]}
    return feats, label, coord.expand(samples, -1, -1).clone()


def test_losses_perfect_prediction():
    cfg = pxdesign_train.TrainConfig(samples=4)
    feats, label, pred = _batch()
    sigma = torch.tensor([1.0, 2.0, 8.0, 16.0])
    out = pxdesign_train.Losses(cfg)(pred, sigma, feats, label)
    assert out["mse"] < 1e-6
    assert out["smooth_lddt"] == pytest.approx(PERFECT_LDDT, abs=0.02)
    assert torch.isfinite(out["loss"])


def test_sigma_below_4_is_masked_from_lddt_and_distogram():
    cfg = pxdesign_train.TrainConfig(samples=2)
    feats, label, pred = _batch(samples=2)
    pred = pred.clone()
    pred[0] += (
        torch.randn_like(pred[0]) * 5
    )  # the bad sample has sigma 1 < 4: must not count
    sigma = torch.tensor([1.0, 8.0])
    out = pxdesign_train.Losses(cfg)(pred, sigma, feats, label)
    assert out["smooth_lddt"] == pytest.approx(PERFECT_LDDT, abs=0.02)
    n_tok = int(feats["distogram_rep_atom_mask"].sum())
    logits = torch.zeros(2, n_tok, n_tok, 64)
    out = pxdesign_train.Losses(cfg)(pred, sigma, feats, label, token_logits=logits)
    assert out["distogram_token"] == pytest.approx(
        torch.log(torch.tensor(64.0)).item(), rel=1e-3
    )


def test_token_distogram_shape():
    head = pxdesign_train.TokenDistogram(c_z=16, no_bins=64)
    assert head(torch.randn(3, 7, 16)).shape == (3, 7, 7, 64)


def test_augment_is_a_rigid_motion_of_the_centred_input():
    g = torch.Generator().manual_seed(1)
    coords = torch.randn(30, 3, generator=g) * 5
    mask = torch.ones(30)
    out = pxdesign_train.augment(coords, mask, 3)
    d0 = torch.cdist(coords, coords)
    for k in range(3):
        assert torch.allclose(torch.cdist(out[k], out[k]), d0, atol=1e-2)


def test_rigid_align_matches_protenix_kabsch():
    from protenix.metrics.rmsd import weighted_rigid_align

    g = torch.Generator().manual_seed(2)
    x = torch.randn(3, 40, 3, generator=g) * 6
    target = torch.randn(3, 40, 3, generator=g) * 6 + 2
    weight = torch.rand(40, generator=g) + 0.1
    theirs = weighted_rigid_align(
        x=x, x_target=target, atom_weight=weight, stop_gradient=True
    )
    ours = pxdesign_train.rigid_align(x, target, weight)
    assert torch.allclose(ours, theirs, atol=1e-3)
    exact = torch.randn(40, 3, generator=g)
    angle = torch.tensor(0.7)
    rot = torch.tensor(
        [[angle.cos(), -angle.sin(), 0], [angle.sin(), angle.cos(), 0], [0, 0, 1.0]]
    )
    moved = exact @ rot.T + torch.tensor([1.0, -2.0, 3.0])
    assert torch.allclose(
        pxdesign_train.rigid_align(exact[None], moved[None], torch.ones(40))[0],
        moved,
        atol=1e-4,
    )


def test_distogram_by_index_matches_upstream_label():
    from protenix.model.loss import DistogramLoss, softmax_cross_entropy

    cfg = pxdesign_train.TrainConfig()
    feats, label, _ = _batch()
    feats = pxdesign_train.with_rep_index(feats)
    n = int(feats["distogram_rep_atom_mask"].sum())
    logits = torch.randn(n, n, 64)
    ours = pxdesign_train.Losses(cfg)._distogram(logits, feats, label, None)
    bins, pair = DistogramLoss().calculate_label(
        label["coordinate"], label["coordinate_mask"], feats["distogram_rep_atom_mask"]
    )
    err = softmax_cross_entropy(logits=logits, labels=bins)
    assert ours.item() == pytest.approx(
        ((err * pair).sum() / (pair.sum() + 1e-6)).item(), rel=1e-5
    )


def test_paper_config_values_and_overrides():
    cfg = pxdesign_train.paper_config(
        steps=7, seed=3, engine=True, graph=True, overrides=("samples=2", "workers=5")
    )
    assert (cfg.batch_size, cfg.samples, cfg.crop, cfg.lr, cfg.steps, cfg.workers) == (
        64,
        2,
        640,
        5e-4,
        7,
        5,
    )
    with pytest.raises(ValueError, match="not a PXDesign training hyper-parameter"):
        pxdesign_train.paper_config(
            steps=1, seed=0, engine=True, graph=True, overrides=("nope=1",)
        )


def test_epoch_order_is_a_function_of_seed_and_epoch():
    a = pxdesign_data.epoch_order(10, 5, 0)
    assert a == pxdesign_data.epoch_order(10, 5, 0)
    assert sorted(a) == list(range(10))
    assert a != pxdesign_data.epoch_order(10, 5, 1)
    assert a != pxdesign_data.epoch_order(10, 6, 0)
