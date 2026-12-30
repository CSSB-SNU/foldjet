"""AlphaFold2-Multimer in PyTorch: the design path's contract.

These run on randomly initialised weights and a trimmed trunk, so they are about the
contract -- shapes, the feature layout, the gradient path into a soft sequence, and the
seam the engine's pair kernels plug into. The numerical verification against the JAX
model on the released AlphaFold-Multimer v3 parameters is a separate, weight-bound
check; see docs/guides/DESIGN.md.
"""

import copy

import pytest
import torch

pytest.importorskip(
    "ml_collections",
    reason="the `design-af2` extra: vendored OpenFold's config (docs/guides/DESIGN.md)",
)

from foldjet.models.design.models.af2 import (
    PAIR_KERNEL_WIDTHS,
    AF2Multimer,
    AF2Output,
    aatype_features,
    binder_features,
    blank_features,
    connect,
    design_config,
    sequence_features,
)
from foldjet.models.design.models.af2._openfold.data.data_transforms import (
    make_atom14_masks,
)
from foldjet.models.design.models.af2.connect import (
    OPM,
    PAIR_BLOCK,
    PAIR_BLOCK_PACKED,
    _engine_opm,
    _engine_pair_blocks,
    _Masks,
    _msa_op_backend,
    _opm_forward,
    _run,
    _takes_residual_flag,
    _update,
    opm_backend_for,
    pair_backends,
)
from foldjet.models.design.models.af2.features import (
    restype_atom_tables,
    straight_through_onehot,
)
from foldjet.models.design.models.af2.msa_ops import (
    MSA_KERNEL_MIN_ROWS,
    MSA_OPS,
    OPM_OP,
    iter_msa_ops,
    iter_opms,
    msa_backend_for,
    msa_depths,
    replace_msa_ops,
)
from foldjet.models.design.models.af2.pair_ops import (
    PAIR_OPS,
    iter_pair_owners,
    iter_pair_stacks,
    pair_stack_shapes,
    replace_pair_modules,
    replace_pair_stacks,
)

#: Whether the engine's H100 shallow-MSA routes (row attention, outer product) are live.
_ON_H100 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)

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
    for name in (
        "positions",
        "plddt",
        "pae",
        "ptm",
        "iptm",
        "distogram_logits",
        "aligned_error_logits",
        "single",
        "pair",
    ):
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
        m.training for m in live_model.modules() if isinstance(m, torch.nn.Dropout)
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
        AF2Multimer(
            "model_1_multimer_v3",
            config=design_config("model_1_multimer_v3", stop_rot_gradient=True),
        ).af.structure_module.stop_rot_gradient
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
    # ... except the ROW attention of a shallow MSA on an H100, which takes the engine's
    # fused pair-bias pass (msa_ops.SHALLOW_ROW_MAX); the column attention stays upstream
    assert msa_backend_for(2) == ("cuda" if _ON_H100 else "pytorch")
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


# --------------------------------------------------------------- the engine connector


def test_the_pair_leaf_map_accounts_for_every_leaf_of_every_block(small_model):
    # one map for all three stacks: the Evoformer and extra-MSA PairStack and the
    # template block hold the five operations under the same five names
    known = set(PAIR_BLOCK) | set(PAIR_BLOCK_PACKED)
    for kind, index, owner in iter_pair_owners(small_model):
        theirs = set(dict(owner.named_parameters()))
        assert theirs == known, (kind, index, sorted(theirs ^ known))


def test_the_pair_backends_follow_the_width_not_the_card():
    # d_pair 128: the Evoformer and the extra-MSA stack, every operation on a kernel
    assert set(pair_backends(128, "cuda").values()) == {"cuda"}
    # d_pair 64: the template stack. The triangle multiplication's H100 bias kernels
    # serve 64 as well (trimul_h100.AF2_WIDTHS), so every operation is on a kernel.
    assert set(pair_backends(64, "cuda").values()) == {"cuda"}
    # and the widths are the one place a kernel's arrival changes
    assert PAIR_KERNEL_WIDTHS["tri_mul_out"] == (64, 128)
    assert PAIR_KERNEL_WIDTHS["tri_mul_in"] == PAIR_KERNEL_WIDTHS["tri_mul_out"]
    assert set(pair_backends(64, "pytorch").values()) == {"pytorch"}


def test_connect_moves_every_block_and_gives_the_forward_back(small_model, feats):
    total = TARGET_LEN + BINDER_LEN
    soft = torch.full((total, 20), 1.0 / 20)
    with torch.no_grad():
        before = small_model(feats, soft_sequence=soft)

    report = {}
    with connect(small_model, backend="pytorch", report=report) as moves:
        assert moves == {
            "evoformer": EVOFORMER_BLOCKS,
            "extra_msa": EXTRA_MSA_BLOCKS,
            "template": TEMPLATE_BLOCKS,
            "outer_product_mean": EVOFORMER_BLOCKS + EXTRA_MSA_BLOCKS,
            "msa": 2 * (EVOFORMER_BLOCKS + EXTRA_MSA_BLOCKS),
            "ipa": 1,
        }
        # a pair op reports "<backend>/<residual form>", so a silent failure to ask a
        # module for its update cannot be mistaken for an accuracy ceiling; the MSA
        # attentions and the IPA report the backend alone
        assert set(report.values()) == {"pytorch/residual", "pytorch"}
        assert report["ipa"] == "pytorch"
        assert report["evoformer.0.pair_transition"] == "pytorch/residual"
        with torch.no_grad():
            during = small_model(feats, soft_sequence=soft)

    with torch.no_grad():
        after = small_model(feats, soft_sequence=soft)
    # the engine's reference is AlphaFold's own statements: the forward moves by the
    # order the sums are taken in, not by anything structural
    assert torch.allclose(during.plddt, before.plddt, atol=1e-4)
    # and upstream's own forward comes back untouched
    assert torch.equal(after.positions, before.positions)


def test_connect_ties_upstreams_own_parameter_objects(small_model):
    owners = [o for k, _, o in iter_pair_owners(small_model) if k == "evoformer"]
    blocks = _engine_pair_blocks(owners, "evoformer", "pytorch")
    up, eng = owners[0], blocks[0]
    # whole tensors are the same object, not a copy
    assert eng.tri_att_start.ln_pair.weight is up.tri_att_start.layer_norm.weight
    assert eng.pair_transition.expand.bias is up.pair_transition.linear_1.bias
    assert eng.tri_mul_out.to_gate.weight is up.tri_mul_out.linear_g.weight
    # the fused [a | b] projection arrives as two contiguous row views of upstream's
    halves = (eng.tri_mul_out.to_left.weight, eng.tri_mul_out.to_right.weight)
    fused = up.tri_mul_out.linear_ab_p.weight
    storage = fused.untyped_storage().data_ptr()
    assert all(h.untyped_storage().data_ptr() == storage for h in halves)
    assert torch.equal(torch.cat(list(halves)), fused)
    # a view is not a leaf: an optimiser over the engine stack never sees one
    assert "to_left.weight" not in dict(eng.tri_mul_out.named_parameters())
    # nothing left on the meta device
    assert not [n for n, t in eng.named_parameters() if t.device.type == "meta"]


def test_the_packed_halves_carry_their_gradient_onto_the_fused_matrix(live_model):
    # a woken model: OpenFold's output projection is zero-initialised, so on a freshly
    # built one the update -- and its gradient -- is exactly zero
    owners = [o for k, _, o in iter_pair_owners(live_model) if k == "evoformer"]
    # a design model takes no weight gradient; this test is about where one would land, and the engine's leaves are views taken at
    # tie time, so the flag is set before the blocks are built
    live_model.requires_grad_(requires_grad=True)
    try:
        blocks = _engine_pair_blocks(owners, "evoformer", "pytorch")
        up, eng = owners[0], blocks[0]
        fused = up.tri_mul_out.linear_ab_p.weight
        fused.grad = None
        pair = torch.randn(1, 4, 4, 128, requires_grad=True)
        eng.tri_mul_out(pair, None).sum().backward()
    finally:
        live_model.requires_grad_(requires_grad=False)
    assert fused.grad is not None
    assert fused.grad.shape == fused.shape
    assert fused.grad.abs().sum() > 0
    fused.grad = None  # the model fixture is shared


def test_an_unknown_part_is_refused(small_model):
    with (
        pytest.raises(ValueError, match="has no part"),
        connect(small_model, backend="pytorch", parts=["evoformer", "nope"]),
    ):
        pass


def test_a_mismatched_block_is_refused_by_name(small_model):
    owners = [o for k, _, o in iter_pair_owners(small_model) if k == "evoformer"]
    victim = copy.deepcopy(owners[0])
    del victim.pair_transition.linear_1.bias
    victim.pair_transition.linear_1.register_parameter("linear_1_bias_renamed", None)
    with pytest.raises(KeyError, match="pair_transition"):
        _engine_pair_blocks([victim], "evoformer", "pytorch")


def test_a_parameter_swap_inside_the_context_is_what_the_engine_runs(feats):
    # BindCraft draws a model per step and AF2ParamBank writes into the module's own
    # tensors; the engine's leaves ARE those tensors, so the swap needs no reconnect
    model = _wake_up(_small_model())
    total = TARGET_LEN + BINDER_LEN
    soft = torch.full((total, 20), 1.0 / 20)
    swapped = {k: v.clone() for k, v in model.af.state_dict().items()}
    key = "evoformer.blocks.0.pair_stack.tri_mul_out.linear_ab_p.weight"
    swapped[key] = swapped[key] + 0.05
    with connect(model, backend="pytorch"):
        with torch.no_grad():
            before = model(feats, soft_sequence=soft).pair.clone()
        model.load_params(swapped)
        with torch.no_grad():
            after = model(feats, soft_sequence=soft).pair
        assert not torch.allclose(before, after)


def test_the_cached_restype_tables_are_openfolds_own():
    # make_atom14_masks rebuilds these per call -- three torch.tensor(list, device=...)
    # and a [21, 37] mask filled one scalar at a time -- which on CUDA is ~165
    # host-to-device copies a forward and refuses a CUDA-graph capture.  Cached, they
    # must still be exactly what OpenFold builds.
    aatype = torch.arange(21, dtype=torch.long).repeat_interleave(3)
    theirs = make_atom14_masks({"aatype": aatype.clone()})
    seq_mask = torch.ones(aatype.shape[0])
    ours = aatype_features(aatype, seq_mask)
    for key in (
        "atom14_atom_exists",
        "atom37_atom_exists",
        "residx_atom14_to_atom37",
        "residx_atom37_to_atom14",
    ):
        assert torch.equal(ours[key], theirs[key]), key
    # and the cache hands back the same objects, not a rebuild
    first = restype_atom_tables(aatype.device)
    assert restype_atom_tables(aatype.device) is first


def test_the_residual_mode_is_a_switch_and_the_update_only_seam_is_wired(live_model):
    # "fp32" keeps the pair residual chain in float32 and adds each operation's update
    # into it; on the reference (no dtype cast) the two modes are the same arithmetic,
    # so the switch itself is checked here and what it costs in bf16 is in DESIGN.md
    with (
        pytest.raises(ValueError, match="residual must be one of"),
        connect(live_model, backend="pytorch", residual="nope"),
    ):
        pass

    feats_mask = torch.ones(1, 4, 4)
    owners = [o for k, _, o in iter_pair_owners(live_model) if k == "evoformer"]
    blocks = _engine_pair_blocks(owners, "evoformer", "pytorch")
    ops = blocks[0]
    ops.set_dropout(enabled=False)
    pair = torch.randn(1, 4, 4, 128)

    def run(mode, dtype) -> torch.Tensor:
        ops.compute_dtype = dtype
        return _run(
            ops,
            pair,
            feats_mask,
            order=PAIR_OPS,
            drops=[],
            masks=_Masks(),
            mask_trans=True,
            residual=mode,
        )

    # on the reference the block has no compute dtype, so the two modes are the same
    # statements and must agree exactly
    assert torch.equal(run("engine", None), run("fp32", None))
    # The bf16 half of the switch is a GPU path and cannot be exercised here: the
    # engine's fp32 master weights meet a bf16 activation under `master_autocast`,
    # which only engages on CUDA, so on the CPU `F.linear` refuses the pair outright
    # ("mat1 and mat2 must have the same dtype"). What the fp32 stream is worth is an
    # end-to-end measurement against the JAX oracle; it is in docs/guides/DESIGN.md.
    #
    # What is checkable here is the seam the engine's opt-in lands in: a module that
    # takes `residual=` is asked for its update instead of having it subtracted back.
    assert _takes_residual_flag(ops.pair_transition)
    plain = ops.pair_transition(pair)
    update = _update(ops.pair_transition, pair, None, takes_mask=False)
    assert torch.allclose(plain, pair + update, atol=1e-5)


def test_the_fp32_streams_add_is_the_unfused_chain(live_model):
    # The fp32 stream's add, the pair transition's row mask and the next operation's
    # cast are the engine's StreamAddCast, one pass over [B, L, L, c_z] instead of
    # three or four. Its cuda kernels are bit-identical to the chain below by
    # construction (the sum in fp32, one rounding); what is checked here is that the
    # chain `_run` builds IS that: every update added into a float32 carrier, the
    # transition's masked rows left at their old value.
    owners = [o for k, _, o in iter_pair_owners(live_model) if k == "evoformer"]
    ops = _engine_pair_blocks(owners, "evoformer", "pytorch")[0]
    ops.set_dropout(enabled=False)
    # the whole block is on the reference, so its own StreamAddCast is too
    assert ops.stream.backend_name == "pytorch"
    pair = torch.randn(1, 4, 4, 128)
    mask = torch.ones(1, 4, 4)
    mask[:, 3, :] = 0.0
    mask[:, :, 3] = 0.0
    residue, keep = _Masks().read(mask)

    ops.compute_dtype = torch.float32  # exercise the branch without a bf16 cast
    fused_in = pair.clone().requires_grad_(requires_grad=True)
    fused = _run(
        ops,
        fused_in,
        mask,
        order=PAIR_OPS,
        drops=[],
        masks=_Masks(),
        mask_trans=True,
        residual="fp32",
    )

    plain_in = pair.clone().requires_grad_(requires_grad=True)
    chain = plain_in.float()
    for name in PAIR_OPS:
        block = getattr(ops, name)
        transition = name == "pair_transition"
        step = _update(block, chain, residue, takes_mask=not transition)
        if transition:
            step = torch.where(keep, step, torch.zeros_like(step))
        chain = chain + step
    assert torch.allclose(fused, chain, atol=1e-6)
    # and the masked rows of the transition's update really were dropped
    assert not torch.equal(fused, pair)

    # **The backward too, and this is the regression that matters.** A gradient norm ten
    # times the port's was once blamed on this fused add; it is not (measured: forcing
    # every block's stream op onto the reference changes the model's gradient by nothing
    # at all, and the cuda kernel matches its own reference to ratio 1.0 at
    # [1, 215, 215, 128] in all four mask / cast combinations -- see DESIGN.md). What
    # keeps that honest is checking d(loss)/d(pair) and not the output alone: the fused
    # op returns BOTH the fp32 chain and its bf16 cast, so its backward has to sum two
    # incoming gradients, and getting that wrong is how a per-block factor would appear.
    weight = torch.randn_like(fused)
    (fused.float() * weight).sum().backward()
    (chain.float() * weight).sum().backward()
    assert fused_in.grad is not None
    assert plain_in.grad is not None
    assert torch.allclose(fused_in.grad, plain_in.grad, atol=1e-6), (
        (fused_in.grad - plain_in.grad).abs().max()
    )


def test_an_msa_attention_no_kernel_serves_is_left_upstream(small_model):
    # at a design run's depth every MSA attention answers "pytorch", and then moving it
    # buys nothing and costs time (DESIGN.md): connect leaves it where it is, unless the
    # caller asked for the reference explicitly, which is the verification mode
    _, _, name, block = next(iter_msa_ops(small_model))
    # (the one exception: the row attention of a shallow MSA on an H100, which has the
    # engine's fused pair-bias route)
    assert name == "msa_att_row"
    assert _msa_op_backend(block, name, "cuda") == ("cuda" if _ON_H100 else "pytorch")
    assert _msa_op_backend(block, name, "pytorch") == "pytorch"
    for _, _, n, b in iter_msa_ops(small_model):
        if n == "msa_att_col":
            assert _msa_op_backend(b, n, "cuda") == "pytorch"
    blocks = {id(b): b for _, _, _, b in iter_msa_ops(small_model)}.values()
    for b in blocks:  # a folding-depth MSA, where the row attention's kernel is reached
        b._foldjet_msa_rows = MSA_KERNEL_MIN_ROWS
    assert _msa_op_backend(block, "msa_att_row", "cuda") == "cuda"
    # ... but the extra-MSA stack's global column attention has no kernel at any depth
    extra = [b for b in blocks if not hasattr(b.msa_att_col, "_msa_att")]
    assert extra
    for b in extra:
        assert _msa_op_backend(b, "msa_att_col", "cuda") == "pytorch"
    for b in blocks:
        del b._foldjet_msa_rows  # the fixture is shared

    report = {}
    with connect(small_model, backend="cuda", parts=["msa"], report=report) as moves:
        if _ON_H100:  # only the row attentions are moved, onto the shallow route
            assert moves == {"msa": EVOFORMER_BLOCKS + EXTRA_MSA_BLOCKS}
            assert set(report.values()) == {"upstream", "cuda"}
        else:
            assert moves == {"msa": 0}
            assert set(report.values()) == {"upstream"}
    with connect(small_model, backend="pytorch", parts=["msa"], report=report) as moves:
        assert moves["msa"] == 2 * (EVOFORMER_BLOCKS + EXTRA_MSA_BLOCKS)
        assert set(report.values()) == {"pytorch"}


# ------------------------------------------------------------- the outer product mean


def test_the_outer_product_leaf_map_accounts_for_every_leaf(small_model):
    found = list(iter_opms(small_model))
    assert len(found) == EVOFORMER_BLOCKS + EXTRA_MSA_BLOCKS
    assert {kind for kind, _, _ in found} == {"evoformer", "extra_msa"}
    for _, _, block in found:
        theirs = set(dict(getattr(block, OPM_OP).named_parameters()))
        assert theirs == set(OPM), sorted(theirs ^ set(OPM))
    # both projections carry a bias, which is the engine's projection_bias=True
    assert "linear_1.bias" in OPM


def test_the_outer_product_runs_on_the_engine_and_ties_upstreams_parameters(live_model):
    # the backend is not the card's: AlphaFold 2's biased projections are a shape the
    # engine's H100 route refuses, and the speed comes from fp32 masters under a bf16
    # activation instead
    # ... except for a SHALLOW MSA (1-4 rows, a design run's) on an H100, which takes the
    # engine's small-S route (both widths); a deep MSA stays on the reference
    expected = "cuda" if _ON_H100 else "pytorch"
    assert opm_backend_for(256, "cuda") == expected
    assert opm_backend_for(64, "cuda") == expected
    assert opm_backend_for(256, "cuda", rows=64) == "pytorch"

    _, _, block = next(iter_opms(live_model))
    up = getattr(block, OPM_OP)
    engine, taken = _engine_opm(up, "pytorch")
    assert taken == "pytorch"
    # upstream's own Parameter objects, so an AF2ParamBank swap needs no reconnect
    assert engine.ln_msa.weight is up.layer_norm.weight
    assert engine.to_left.weight is up.linear_1.weight
    assert engine.to_left.bias is up.linear_1.bias
    assert engine.to_right.weight is up.linear_2.weight
    assert engine.to_out.bias is up.linear_out.bias
    assert not [n for n, t in engine.named_parameters() if t.device.type == "meta"]
    # the masters stay float32 under a bulk cast to bf16
    assert engine.master_weights

    msa = torch.randn(1, 2, 5, up.c_m)
    msa_mask = torch.ones(1, 2, 5)
    msa_mask[:, 1, :] = 0.0
    theirs = up(msa, mask=msa_mask)
    ours = _opm_forward(engine, None)(msa, msa_mask)
    # the pair UPDATE, in upstream's dtype: its block adds it itself
    assert ours.shape == theirs.shape == (1, 5, 5, up.c_z)
    assert ours.dtype == msa.dtype
    assert torch.allclose(ours, theirs, atol=1e-5), (ours - theirs).abs().max()


def test_connect_moves_every_outer_product_and_gives_it_back(small_model, feats):
    total = TARGET_LEN + BINDER_LEN
    soft = torch.full((total, 20), 1.0 / 20)
    report = {}
    with torch.no_grad():
        before = small_model(feats, soft_sequence=soft)
        with connect(
            small_model,
            backend="pytorch",
            parts=["outer_product_mean"],
            report=report,
        ) as moves:
            assert moves == {"outer_product_mean": EVOFORMER_BLOCKS + EXTRA_MSA_BLOCKS}
            assert set(report.values()) == {"pytorch"}
            assert report["opm.evoformer.0"] == "pytorch"
            during = small_model(feats, soft_sequence=soft)
        after = small_model(feats, soft_sequence=soft)
    assert torch.allclose(during.plddt, before.plddt, atol=1e-4)
    assert torch.equal(after.positions, before.positions)


def test_a_design_model_takes_no_weight_gradient(small_model, feats):
    """A design run descends the sequence only, so no parameter requires grad (a parameter that does makes every connected engine op
    compute its weight gradient too) -- and the sequence gradient is still there."""
    assert not any(p.requires_grad for p in small_model.parameters())
    total = TARGET_LEN + BINDER_LEN
    soft = torch.full((total, 20), 1.0 / 20, requires_grad=True)
    out = small_model(feats, soft_sequence=soft, num_recycles=0)
    (out.pair.sum() + out.single.sum()).backward()
    assert soft.grad is not None and soft.grad.abs().max() > 0
    assert all(p.grad is None for p in small_model.parameters())


@pytest.mark.skipif(
    not _ON_H100,
    reason="H100 (sm_90a): the shallow-MSA routes are the engine's H100 kernels",
)
def test_the_shallow_msa_column_and_transition_routes_match_float64(live_model):
    """The opt-in shallow-MSA routes (``SHALLOW_MSA``, ``FJ_AF2_SHALLOW_MSA``): an Evoformer block's column attention and MSA transition
    of a two-row MSA on the engine -- the update and the MSA gradient against float64 at the bf16 floor, and upstream's own module
    (the switch off, still moved) at the float32 floor. Off by default, so the default connect leaves both upstream."""
    import importlib

    from foldjet.models.design.models.af2.msa_ops import iter_msa_transitions

    C = importlib.import_module("foldjet.models.design.models.af2.connect")
    model = copy.deepcopy(live_model).cuda()
    block = next(
        b
        for _, _, b in iter_msa_transitions(model)
        if hasattr(b.msa_att_col, "_msa_att")
    )
    refs = {
        n: copy.deepcopy(getattr(block, n)).double()
        for n in ("msa_transition", "msa_att_col")
    }
    torch.manual_seed(3)
    length = 37
    msa = (
        torch.randn(1, 2, length, block.msa_transition.c_m, device="cuda") * 2
    ).requires_grad_(True)
    mask = torch.ones(1, 2, length, device="cuda")
    mask[:, 1, : length // 3] = 0.0
    ct = torch.randn(1, 2, length, msa.shape[-1], device="cuda")

    def run(module, mask_, m):
        out = module(m, mask=mask_)
        (g,) = torch.autograd.grad(out, [m], ct.to(out.dtype))
        return out.detach().double(), g.double()

    def rel(a, b):
        return ((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt()).item()

    report = {}
    with connect(model, backend="cuda", parts=["msa"], report=report):
        assert {v for k, v in report.items() if k.endswith("msa_att_col")} == {
            "upstream"
        }
        assert not [k for k in report if k.endswith("msa_transition")]
    from foldjet.config import scoped_config

    try:
        scope = scoped_config({"design.hallucination.af2_shallow_msa": ("all",)})
        scope.__enter__()
        with connect(model, backend="cuda", parts=["msa"], report=report) as moves:
            assert moves["msa_transition"] == EVOFORMER_BLOCKS + EXTRA_MSA_BLOCKS
            for name, key in (("msa_transition", "transition"), ("msa_att_col", "col")):
                want = run(
                    refs[name].cuda(),
                    mask.double(),
                    msa.detach().double().requires_grad_(True),
                )
                errs = {}
                for on in (True, False):
                    C.SHALLOW_MSA[key] = on
                    out, g = run(getattr(block, name), mask, msa)
                    errs[on] = (rel(out, want[0]), rel(g, want[1]))
                C.SHALLOW_MSA[key] = True
                assert max(errs[False]) < 1e-4, (name, errs)  # upstream's float32
                assert max(errs[True]) < 8e-2, (name, errs)  # the bf16 route
    finally:
        scope.__exit__(None, None, None)
