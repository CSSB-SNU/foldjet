"""``foldjet.models.design.shared.loading``: no initialiser stays switched off; a CPU run starts no thread."""

import pytest
import torch

from foldjet.models.design.shared.loading import meta_build, warm_the_card


def test_meta_build_draws_nothing_and_restores_the_initialisers():
    original = torch.nn.init.normal_
    with meta_build():
        embedding = torch.nn.Embedding(5, 3)
        linear = torch.nn.Linear(4, 2)
        assert torch.nn.init.normal_ is not original  # off inside the block
    assert torch.nn.init.normal_ is original
    assert embedding.weight.device.type == "meta"
    assert linear.weight.device.type == "meta"
    # the values come from a state dict afterwards, exactly as in load_trunk
    state = {"weight": torch.arange(15.0).reshape(5, 3)}
    embedding.load_state_dict(state, assign=True)
    assert torch.equal(embedding.weight, state["weight"])


def test_meta_build_restores_the_initialisers_when_the_block_raises():
    original = torch.nn.init.kaiming_uniform_
    with pytest.raises(RuntimeError), meta_build():
        raise RuntimeError
    assert torch.nn.init.kaiming_uniform_ is original


def test_a_cpu_run_starts_no_warm_up_thread():
    assert warm_the_card("cpu", lambda: None) is None
