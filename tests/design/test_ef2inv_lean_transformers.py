"""With ef2inv's lean imports, upstream's ESMFold2 builds and runs, and no stand-in is touched."""

from __future__ import annotations

import pytest

pytest.importorskip("transformers.models.esmfold2")


def test_lean_import_builds_model_and_touches_no_stub() -> None:
    import sys

    from foldjet.models.design import ef2inv
    from foldjet.models.design.shared import lean_imports as lean

    already = "transformers" in sys.modules
    with ef2inv.lean_imports():
        from transformers.models.esmfold2.configuration_esmfold2 import (
            ConfidenceHeadConfig,
            ESMFold2Config,
            FoldingTrunkConfig,
        )
        from transformers.models.esmfold2.modeling_esmfold2_experimental import (
            ESMFold2ExperimentalModel,
        )
    cfg = ESMFold2Config(
        type="experimental",
        folding_trunk=FoldingTrunkConfig(n_layers=1),
        confidence_head=ConfidenceHeadConfig(
            enabled=False, folding_trunk=FoldingTrunkConfig(n_layers=1)
        ),
    )
    model = ESMFold2ExperimentalModel(cfg)
    assert model.folding_trunk is not None
    if not already:
        # upstream saw cuequivariance as not installed, as it says it does
        common = sys.modules["transformers.models.esmfold2.modeling_esmfold2_common"]
        assert common.CUE_AVAILABLE is False
    assert lean.TOUCHED == []
