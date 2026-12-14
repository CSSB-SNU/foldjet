"""AlphaFold2-Multimer in PyTorch: the design path's contract.

These run on randomly initialised weights and a trimmed trunk, so they are about the
contract -- shapes, the feature layout, the gradient path into a soft sequence, and the
seam the engine's pair kernels plug into. The numerical verification against the JAX
model on the released AlphaFold-Multimer v3 parameters is a separate, weight-bound
check; see docs/guides/DESIGN.md.
"""

import pytest
import torch

from foldjet.design.af2 import (
    AF2Multimer,
    AF2Output,
    aatype_features,
    binder_features,
    blank_features,
    design_config,
    sequence_features,
)
from foldjet.design.af2.features import straight_through_onehot
from foldjet.design.af2.msa_ops import (
    MSA_KERNEL_MIN_ROWS,
    MSA_OPS,
    iter_msa_ops,
    msa_backend_for,
    msa_depths,
    replace_msa_ops,
)
from foldjet.design.af2.pair_ops import (
    PAIR_OPS,
    iter_pair_owners,
    iter_pair_stacks,
    pair_stack_shapes,
    replace_pair_modules,
    replace_pair_stacks,
)

#: A trunk short enough to build and run on a CPU, at the released widths.
EVOFORMER_BLOCKS, EXTRA_MSA_BLOCKS, TEMPLATE_BLOCKS = 2, 1, 1

#: Two short chains: a fixed "target" and a hallucinated "binder".
TARGET_LEN, BINDER_LEN = 6, 5


def _small_model() -> AF2Multimer:
    cfg = design_config("model_1_multimer_v3")
    cfg.model.evoformer_stack.no_blocks = EVOFORMER_BLOCKS
    cfg.model.extra_msa.extra_msa_stack.no_blocks = EXTRA_MSA_BLOCKS
    cfg.model.template.template_pair_stack.no_blocks = TEMPLATE_BLOCKS
    # two structure-module iterations, so that what happens between them is visible
    cfg.model.structure_module.no_blocks = 2
    model = AF2Multimer("model_1_multimer_v3", config=cfg)
    model.eval()
    return model


def _wake_up(model: AF2Multimer) -> AF2Multimer:
    """Fill the zero-initialised tensors of a randomly built model with noise.

    OpenFold initialises every block's last linear and every head's last linear to zero
    (``init="final"``), so a randomly built model computes a *constant*: every trunk
    update, the backbone update and all four heads are exactly zero, and anything that
    only acts on those updates -- dropout, the rotation gradient, the pLDDT gradient --
    is invisible. The released parameters are not zero there; these tests say so by
    making the model generic.
    """
    with torch.no_grad():
        for p in model.parameters():
            if not p.any():
                p.normal_(0.0, 0.02)
    return model


@pytest.fixture(scope="module")
def small_model():
    return _small_model()


@pytest.fixture(scope="module")
def live_model():
    torch.manual_seed(7)
    return _wake_up(_small_model())


@pytest.fixture(scope="module")
def feats():
    torch.manual_seed(0)
    return binder_features(
        target_aatype=torch.randint(0, 20, (TARGET_LEN,)),
        target_all_atom_positions=torch.randn(TARGET_LEN, 37, 3) * 5.0,
        target_all_atom_mask=torch.ones(TARGET_LEN, 37),
        binder_length=BINDER_LEN,
    )


def test_straight_through_onehot_is_a_onehot_with_the_soft_gradient():
    soft = torch.tensor([[0.1, 0.7, 0.2], [0.6, 0.3, 0.1]], requires_grad=True)
    hard = straight_through_onehot(soft)
    assert torch.equal(hard.detach(), torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]))
    (hard * torch.arange(3.0)).sum().backward()
    # the gradient is the one the soft sequence would have had
    assert torch.equal(soft.grad, torch.arange(3.0).expand(2, 3))


def test_sequence_features_layout_matches_alphafolds():
    length = 4
    soft = torch.rand(length, 20)
    soft = soft / soft.sum(-1, keepdim=True)
    hard = torch.rand(length, 20)
    out = sequence_features(soft, hard)

    assert out["target_feat"].shape == (length, 21)
    assert out["msa_feat"].shape == (1, length, 49)
    # target_feat is the restype one-hot padded by the unknown class
    assert torch.equal(out["target_feat"][:, :20], soft)
    assert torch.all(out["target_feat"][:, 20] == 0)
    # msa_feat: [0:20] the cluster MSA one-hot, [25:45] the profile, the rest zero
    assert torch.equal(out["msa_feat"][0, :, :20], soft)
    assert torch.equal(out["msa_feat"][0, :, 25:45], hard)
    assert torch.all(out["msa_feat"][0, :, 20:25] == 0)
    assert torch.all(out["msa_feat"][0, :, 45:] == 0)


def test_the_two_sequences_both_stay_on_the_graph():
    logits = torch.rand(3, 20, requires_grad=True)
    soft = torch.softmax(logits, -1)
    out = sequence_features(soft, straight_through_onehot(soft))
    # the profile block alone, so this is the straight-through path and nothing else
    (out["msa_feat"][0, :, 25:45] * torch.arange(20.0)).sum().backward()
    assert logits.grad is not None
    assert logits.grad.abs().max() > 0


def test_sequence_features_default_hard_is_the_soft_sequence():
    soft = torch.tensor([[0.2, 0.5, 0.3] + [0.0] * 17])
    out = sequence_features(soft)
    assert torch.equal(out["msa_feat"][0, :, 25:45], soft)


def test_sequence_features_rejects_a_wrong_width():
    with pytest.raises(ValueError, match=r"\[L, 20\]"):
        sequence_features(torch.zeros(4, 21))


def test_blank_features_break_the_chains_by_fifty():
    f = blank_features([3, 4])
    assert torch.equal(f["residue_index"], torch.tensor([0, 1, 2, 52, 53, 54, 55]))
    # ColabDesign's get_multi_id: all three numbered from zero by chain
    assert torch.equal(f["asym_id"], torch.tensor([0.0, 0, 0, 1, 1, 1, 1]))
    assert torch.equal(f["entity_id"], f["asym_id"])
    assert torch.equal(f["sym_id"], f["asym_id"])


def test_binder_features_template_holds_the_target_only(feats):
    total = TARGET_LEN + BINDER_LEN
    assert feats["template_aatype"].shape == (1, total)
    # the target keeps its sequence, the binder is removed from the template entirely
    assert torch.equal(
        feats["template_aatype"][0, :TARGET_LEN], feats["aatype"][:TARGET_LEN]
    )
    assert torch.all(feats["template_aatype"][0, TARGET_LEN:] == 21)
    assert torch.all(feats["template_all_atom_mask"][0, :TARGET_LEN] == 1)
    assert torch.all(feats["template_all_atom_mask"][0, TARGET_LEN:] == 0)
    assert torch.all(feats["aatype"][TARGET_LEN:] == 0)


def test_binder_features_hides_the_target_sequence_on_request():
    f = binder_features(
        target_aatype=torch.randint(0, 20, (TARGET_LEN,)),
        target_all_atom_positions=torch.zeros(TARGET_LEN, 37, 3),
        target_all_atom_mask=torch.ones(TARGET_LEN, 37),
        binder_length=BINDER_LEN,
        rm_target_seq=True,
    )
    assert torch.all(f["template_aatype"] == 21)
    # hiding the sequence hides the sidechains with it (everything past CB)
    assert torch.all(f["template_all_atom_mask"][0, :TARGET_LEN, 5:] == 0)
    assert torch.all(f["template_all_atom_mask"][0, :TARGET_LEN, :5] == 1)


def test_every_pair_block_is_found_and_carries_the_five_operations(small_model):
    kinds = [k for k, _, _ in iter_pair_owners(small_model)]
    assert kinds.count("evoformer") == EVOFORMER_BLOCKS
    assert kinds.count("extra_msa") == EXTRA_MSA_BLOCKS
    assert kinds.count("template") == TEMPLATE_BLOCKS
    for _, _, owner in iter_pair_owners(small_model):
        for name in PAIR_OPS:
            assert isinstance(getattr(owner, name), torch.nn.Module)

    shapes = pair_stack_shapes(small_model)
    assert shapes["evoformer"]["c_z"] == 128
    assert shapes["evoformer"]["no_heads_pair"] == 4
    assert set(shapes) == {"evoformer", "extra_msa", "template"}


def test_pair_stacks_are_the_evoformer_and_extra_msa_blocks(small_model):
    # a template block holds its pair operations directly, not in a PairStack
    kinds = [k for k, _, _ in iter_pair_stacks(small_model)]
    assert kinds.count("evoformer") == EVOFORMER_BLOCKS
    assert kinds.count("extra_msa") == EXTRA_MSA_BLOCKS
    assert "template" not in kinds


def test_replace_pair_modules_reaches_the_template_stack(small_model):
    seen = []

    def factory(kind, index, name, old) -> None:
        seen.append((kind, index, name, type(old).__name__))

    assert replace_pair_modules(small_model, factory) == 0
    assert len(seen) == 5 * (EVOFORMER_BLOCKS + EXTRA_MSA_BLOCKS + TEMPLATE_BLOCKS)
    assert {k for k, _, _, _ in seen} == {"evoformer", "extra_msa", "template"}
    assert {n for _, _, n, _ in seen} == set(PAIR_OPS)


def test_replace_pair_stacks_swaps_every_one():
    victim = _small_model()

    seen = []

    class Passthrough(torch.nn.Module):
        def forward(
            self, z: torch.Tensor, *args: object, **kwargs: object
        ) -> torch.Tensor:
            return z

    def factory(kind, index, old) -> torch.nn.Module:
        seen.append((kind, index, type(old).__name__))
        return Passthrough()

    n = replace_pair_stacks(victim, factory)
    assert n == EVOFORMER_BLOCKS + EXTRA_MSA_BLOCKS
    assert {k for k, _, _ in seen} == {"evoformer", "extra_msa"}
    assert {t for _, _, t in seen} == {"PairStack"}
    assert all(
        isinstance(block.pair_stack, Passthrough)
        for _, _, block in iter_pair_stacks(victim)
    )


def test_forward_fills_the_output_contract(small_model, feats):
    total = TARGET_LEN + BINDER_LEN
    soft = torch.full((total, 20), 1.0 / 20)
    with torch.no_grad():
        out = small_model(feats, soft_sequence=soft, num_recycles=0)

    assert isinstance(out, AF2Output)
    assert out.positions.shape == (total, 37, 3)
    assert out.positions.dtype == torch.float32
    assert out.atom_mask.shape == (total, 37)
    assert out.atom_mask.dtype == torch.bool
    assert out.plddt.shape == (total,)
    assert torch.all((out.plddt >= 0) & (out.plddt <= 1))
    assert out.pae.shape == (total, total)
    assert out.ptm.shape == ()
    assert out.iptm.shape == ()
    assert out.distogram_logits.shape == (total, total, 64)
    assert out.aligned_error_logits.shape == (total, total, 64)
    assert out.single.shape == (total, 384)
    assert out.pair.shape == (total, total, 128)
    # atom_mask follows the sequence being designed, not the input features' aatype
    expected = aatype_features(soft.argmax(-1), feats["seq_mask"])["atom37_atom_exists"]
    assert torch.equal(out.atom_mask, expected.bool())


def test_update_aatype_off_keeps_the_features_residue_types(small_model, feats):
    total = TARGET_LEN + BINDER_LEN
    soft = torch.full((total, 20), 1.0 / 20)
    with torch.no_grad():
        out = small_model(
            feats, soft_sequence=soft, num_recycles=0, update_aatype=False
        )
    assert torch.equal(out.atom_mask, feats["atom37_atom_exists"].bool())


def test_a_soft_sequence_is_on_the_autograd_graph(small_model, feats):
    total = TARGET_LEN + BINDER_LEN
    soft = torch.full((total, 20), 1.0 / 20, requires_grad=True)
    out = small_model(feats, soft_sequence=soft, num_recycles=0)

    # every output the design loss reads is differentiable
    for name in ("positions", "plddt", "pae", "ptm", "iptm",
                 "distogram_logits", "aligned_error_logits", "single", "pair"):
        assert getattr(out, name).requires_grad, name
    assert not out.atom_mask.requires_grad

    # The loss is on the trunk, not on pLDDT: OpenFold initialises the heads' last
    # linear to zero (`init="final"`), so on random weights every confidence head is a
    # constant and its gradient is exactly zero. The released parameters are not, and
    # the pLDDT gradient against the JAX model is checked there.
    (out.pair.sum() + out.single.sum()).backward()
    assert soft.grad is not None
    assert soft.grad.shape == (total, 20)
    assert torch.isfinite(soft.grad).all()
    assert soft.grad.abs().max() > 0


def test_recycling_runs_the_trunk_again_and_keeps_the_last_pass_differentiable(
    small_model, feats
):
    total = TARGET_LEN + BINDER_LEN
    soft = torch.full((total, 20), 1.0 / 20, requires_grad=True)
    with torch.no_grad():
        once = small_model(feats, soft_sequence=soft, num_recycles=0)
        twice = small_model(feats, soft_sequence=soft, num_recycles=1)
    # a recycling pass feeds the trunk its own output, so the answer moves
    assert not torch.allclose(once.pair, twice.pair)

    out = small_model(feats, soft_sequence=soft, num_recycles=1)
    out.pair.sum().backward()
    assert soft.grad is not None
    assert soft.grad.abs().max() > 0


def test_dropout_changes_the_answer_and_leaves_the_module_in_eval(live_model, feats):
    total = TARGET_LEN + BINDER_LEN
    soft = torch.full((total, 20), 1.0 / 20)
    torch.manual_seed(0)
    with torch.no_grad():
        wet = live_model(feats, soft_sequence=soft, num_recycles=0, dropout=True)
        dry = live_model(feats, soft_sequence=soft, num_recycles=0, dropout=False)
        again = live_model(feats, soft_sequence=soft, num_recycles=0, dropout=False)
    assert not torch.allclose(wet.pair, dry.pair)
    assert torch.equal(dry.pair, again.pair)
    # the call is the whole scope of "dropout on"
    assert not live_model.training
    assert not any(
        m.training
        for m in live_model.modules()
        if isinstance(m, torch.nn.Dropout)
    )


def test_the_confidence_heads_carry_a_gradient_into_the_sequence(live_model, feats):
    total = TARGET_LEN + BINDER_LEN
    soft = torch.full((total, 20), 1.0 / 20, requires_grad=True)
    out = live_model(feats, soft_sequence=soft, num_recycles=0)
    (out.plddt.mean() + out.pae.mean() + out.ptm + out.iptm).backward()
    assert soft.grad is not None
    assert torch.isfinite(soft.grad).all()
    assert soft.grad.abs().max() > 0


def test_stop_rot_gradient_changes_the_backward(live_model, feats):
    total = TARGET_LEN + BINDER_LEN
    grads = []
    for stop in (False, True):
        live_model.af.structure_module.stop_rot_gradient = stop
        soft = torch.full((total, 20), 1.0 / 20, requires_grad=True)
        out = live_model(feats, soft_sequence=soft, num_recycles=0)
        out.positions.sum().backward()
        grads.append(soft.grad.clone())
    live_model.af.structure_module.stop_rot_gradient = False
    assert not torch.equal(grads[0], grads[1])


def test_load_params_swaps_the_live_parameters(feats):
    total = TARGET_LEN + BINDER_LEN
    soft = torch.full((total, 20), 1.0 / 20)
    a, b = _small_model(), _small_model()
    with torch.no_grad():
        before = a(feats, soft_sequence=soft, num_recycles=0)
        target = b(feats, soft_sequence=soft, num_recycles=0)
    assert not torch.allclose(before.pair, target.pair)

    a.load_params(b.af.state_dict(), model_name="model_3_multimer_v3")
    with torch.no_grad():
        after = a(feats, soft_sequence=soft, num_recycles=0)
    assert torch.equal(after.pair, target.pair)
    assert a.model_name == "model_3_multimer_v3"


def test_stop_rot_gradient_is_colabdesigns_and_does_not_touch_the_forward(
    small_model, feats
):
    # ColabDesign comments AlphaFold's stop_gradient on the backbone rotation out, and
    # BindCraft descends the gradient that comes through, so this port defaults to it.
    assert small_model.af.structure_module.stop_rot_gradient is False
    assert design_config("model_1_multimer_v3").globals.stop_rot_gradient is False
    assert (
        AF2Multimer("model_1_multimer_v3", config=design_config(
            "model_1_multimer_v3", stop_rot_gradient=True
        )).af.structure_module.stop_rot_gradient
        is True
    )

    total = TARGET_LEN + BINDER_LEN
    soft = torch.full((total, 20), 1.0 / 20)
    seen = []
    for stop in (False, True):
        small_model.af.structure_module.stop_rot_gradient = stop
        with torch.no_grad():
            seen.append(small_model(feats, soft_sequence=soft, num_recycles=0))
    small_model.af.structure_module.stop_rot_gradient = False
    # it is a backward-only switch
    assert torch.equal(seen[0].positions, seen[1].positions)
    assert torch.equal(seen[0].pair, seen[1].pair)


def test_forward_needs_a_sequence(small_model, feats):
    without = {k: v for k, v in feats.items() if k != "target_feat"}
    with pytest.raises(KeyError, match="target_feat"):
        small_model(without, num_recycles=0)


def test_bad_recycle_count_is_refused(small_model, feats):
    soft = torch.zeros(TARGET_LEN + BINDER_LEN, 20)
    with pytest.raises(ValueError, match="num_recycles"):
        small_model(feats, soft_sequence=soft, num_recycles=-1)


def test_msa_depths_count_the_template_row(feats):
    # ColabDesign's _prep_binder asks for one MSA row, and the extra-MSA stack is one
    # masked row -- but AlphaFold-Multimer concatenates one row per template onto the
    # MSA before the Evoformer, so the trunk sees two.
    assert feats["msa_feat"].shape[0] == 1
    assert feats["extra_msa"].shape[0] == 1
    assert msa_depths(feats) == {"msa_feat": 1, "evoformer": 2, "extra_msa": 1}


def test_the_msa_backend_follows_the_depth_not_the_card():
    # at a design run's depth the call is launch-bound, and the engine's column
    # attention refuses an MSA below 128 rows outright
    assert msa_backend_for(2) == "pytorch"
    assert msa_backend_for(2, column=True) == "pytorch"
    assert msa_backend_for(64) == "pytorch"
    assert msa_backend_for(MSA_KERNEL_MIN_ROWS) == "cuda"
    assert msa_backend_for(256, column=True) == "cuda"


def test_every_msa_attention_is_reachable_and_replaceable(small_model):
    found = list(iter_msa_ops(small_model))
    kinds = [k for k, _, _, _ in found]
    assert kinds.count("evoformer") == 2 * EVOFORMER_BLOCKS
    assert kinds.count("extra_msa") == 2 * EXTRA_MSA_BLOCKS
    assert {n for _, _, n, _ in found} == set(MSA_OPS)

    seen = []

    def factory(kind, index, name, old) -> None:
        seen.append((kind, index, name))

    assert replace_msa_ops(small_model, factory) == 0
    assert len(seen) == len(found)
