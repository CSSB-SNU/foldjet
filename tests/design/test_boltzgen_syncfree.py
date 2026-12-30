"""BoltzGen's training step without host waits: each replacement equals the upstream piece it replaces."""

import pytest
import torch

pytest.importorskip(
    "boltzgen.model.modules.encoders",
    reason="BoltzGen's modules are upstream's (docs/guides/DESIGN.md)",
)

from boltzgen.model.loss import diffusion as upstream_loss
from boltzgen.model.modules.encoders import RelativePositionEncoder

from foldjet.models.design.models.boltzgen import syncfree


def _feats(batch: int, tokens: int, *, cyclic: bool) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(0)
    residue = torch.randint(0, 200, (batch, tokens), generator=gen)
    out = {
        "feature_asym_id": torch.randint(0, 3, (batch, tokens), generator=gen),
        "feature_residue_index": residue,
        "entity_id": torch.randint(0, 3, (batch, tokens), generator=gen),
        "token_index": torch.arange(tokens).repeat(batch, 1),
        "sym_id": torch.randint(0, 3, (batch, tokens), generator=gen),
        "cyclic": torch.zeros(batch, tokens, dtype=torch.long),
    }
    if cyclic:
        out["cyclic"][0] = 120
    return out


@pytest.mark.parametrize("cyclic", [False, True])
def test_relative_position_forward_equals_upstream(*, cyclic: bool) -> None:
    torch.manual_seed(0)
    encoder = RelativePositionEncoder(token_z=16)
    feats = _feats(2, 23, cyclic=cyclic)
    assert torch.equal(
        encoder(feats), syncfree.relative_position_forward(encoder, feats)
    )


def test_device_scalars_only_touch_cuda_python_numbers() -> None:
    proxy = syncfree._TorchWithDeviceScalars()
    assert proxy.zeros is torch.zeros
    assert proxy.tensor(1.5).item() == 1.5
    assert proxy.tensor([1, 2], dtype=torch.float32).tolist() == [1.0, 2.0]


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="the Kabsch kernel and the card-side forms need a GPU",
)
class TestOnTheCard:
    def test_kabsch_equals_the_svd_alignment_and_float64(self) -> None:
        gen = torch.Generator(device="cuda").manual_seed(0)
        true = torch.randn(6, 300, 3, device="cuda", generator=gen) * 10
        rot, _ = torch.linalg.qr(torch.randn(6, 3, 3, device="cuda", generator=gen))
        pred = (
            true @ rot.transpose(1, 2)
            + torch.randn(6, 1, 3, device="cuda", generator=gen)
            + 0.05 * torch.randn_like(true)
        )
        weights = torch.rand(6, 300, device="cuda", generator=gen) + 0.5
        mask = (torch.rand(6, 300, device="cuda", generator=gen) > 0.2).float()
        fast = syncfree.rigid_align_kabsch(upstream_loss.weighted_rigid_align)(
            true, pred, weights, mask
        )
        slow = upstream_loss.weighted_rigid_align(true, pred, weights, mask)
        assert (fast - slow).abs().max() < 1e-4
        assert ((fast - slow) ** 2).mean().sqrt() < 1e-5

    def test_distogram_mask_on_the_card_equals_upstream(self) -> None:
        from boltzgen.model.loss.distogram import distogram_loss

        gen = torch.Generator(device="cuda").manual_seed(1)
        out = {
            "pdistogram": torch.randn(2, 17, 17, 1, 64, device="cuda", generator=gen)
        }
        feats = {
            "disto_target": torch.rand(2, 17, 17, 3, 64, device="cuda", generator=gen),
            "token_disto_mask": (
                torch.rand(2, 17, device="cuda", generator=gen) > 0.1
            ).float(),
        }
        ours, ours_batch = syncfree.distogram_loss_on_device(distogram_loss)(
            out, feats, aggregate_distogram=True
        )
        ref, ref_batch = distogram_loss(out, feats, aggregate_distogram=True)
        assert torch.equal(ours, ref)
        assert torch.equal(ours_batch, ref_batch)
