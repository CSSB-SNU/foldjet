"""ef2inv's pseudo-perplexity term runs on the released ESM-C weights, not on a random initialisation.

``ESMCForMaskedLM.from_pretrained(path)`` matched the Transformers-port layout against nothing (every ``esmc.*`` key "newly
initialized"); ``load_esmc_masked_lm`` maps the port's names (tower and masked-LM head) onto the vendored class, strictly.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from foldjet.models.modules import language_model as lm

ESMC = Path(os.environ.get("FOLDJET_ESMC_6B", Path.home() / "esmc-6b"))
UBIQUITIN = (
    "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
)


def test_port_head_names_map_onto_the_sequential_head():
    keys = [
        f"lm_head.{n}.{k}"
        for n in ("dense", "layer_norm", "decoder")
        for k in ("weight", "bias")
    ]
    state = {k: torch.zeros(1) for k in keys}
    state["esmc.embed_tokens.weight"] = torch.zeros(1)
    state["esmc.norm.weight"] = torch.zeros(1)
    out = lm._esmc_from_port(state, head=True)
    assert {k for k in out if k.startswith("lm_head.")} == {
        f"lm_head.{i}.{k}" for i in "023" for k in ("weight", "bias")
    }
    assert "esmc.embed.weight" in out
    assert not any(k.startswith("lm_head.") for k in lm._esmc_from_port(state))


@pytest.mark.skipif(
    not torch.cuda.is_available() or not ESMC.is_dir(),
    reason="needs a GPU and the local ESM-C 6B weights",
)
def test_masked_lm_loads_the_released_weights_and_predicts_a_natural_protein():
    from foldjet.models.modules.esmc.modeling import ESMCForMaskedLM

    device = torch.device("cuda")
    # strict: raises on any missing / unexpected / mismatched key (nothing "newly initialized")
    model = lm.load_esmc_masked_lm(str(ESMC), device=device, dtype=torch.bfloat16)
    config = model.config
    random_init = ESMCForMaskedLM(config).to(device=device, dtype=torch.bfloat16).eval()
    assert not torch.equal(
        model.esmc.embed.weight.cpu(), random_init.esmc.embed.weight.cpu()
    )
    assert not torch.equal(
        model.lm_head[-1].weight.cpu(), random_init.lm_head[-1].weight.cpu()
    )

    n = len(UBIQUITIN)
    ids = torch.tensor(
        [lm.BOS] + [lm.ESMC_VOCAB.index(c) for c in UBIQUITIN] + [lm.EOS],
        device=device,
    )
    batch = ids.repeat(n, 1)
    rows = torch.arange(n, device=device)
    batch[rows, rows + 1] = lm.MASK  # each residue masked once
    amino = torch.tensor(
        [lm.ESMC_VOCAB.index(c) for c in "ACDEFGHIKLMNPQRSTVWY"], device=device
    )

    def scores(net: torch.nn.Module) -> tuple[float, float]:
        with torch.no_grad():
            logits = net(input_ids=batch).logits[rows, rows + 1][:, amino].float()
        truth = amino.tolist()
        target = torch.tensor(
            [truth.index(int(ids[i + 1])) for i in range(n)], device=device
        )
        accuracy = (logits.argmax(-1) == target).float().mean().item()
        nll = -logits.log_softmax(-1)[rows, target].mean().item()
        return accuracy, nll

    accuracy, nll = scores(model)
    random_accuracy, random_nll = scores(random_init)
    assert accuracy > 0.4, accuracy  # chance is 0.05
    assert nll < 2.2, nll  # uniform over the 20 amino acids is ln 20 = 3.0
    assert random_accuracy < 0.25 and random_nll > nll + 0.5
