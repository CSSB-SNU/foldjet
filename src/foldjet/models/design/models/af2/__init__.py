"""AlphaFold2-Multimer as a PyTorch model, for sequence design inside FoldJet.

The network is a vendored subset of OpenFold (Apache-2.0, ``_openfold/``); this package
is the design path on top of it: the released AlphaFold-Multimer v3 parameters, a
feature builder, a soft-sequence input `torch.autograd` reaches, and one output
dataclass. See ``_openfold/NOTICE.md`` for what was taken and what was changed.

    from foldjet.models.design.models.af2 import AF2Multimer, binder_features

    model = AF2Multimer.from_released_params(npz).cuda()
    feats = binder_features(target_aatype=..., target_all_atom_positions=...,
                            target_all_atom_mask=..., binder_length=100, device="cuda")
    soft = torch.full((L, 20), 1 / 20, device="cuda", requires_grad=True)
    out = model(feats, soft_sequence=soft, num_recycles=1)
    out.plddt.mean().backward()
"""

from .config import MODEL_NAMES, design_config
from .connect import (
    PAIR_KERNEL_WIDTHS,
    PARTS,
    backend_for_this_gpu,
    connect,
    opm_backend_for,
)
from .features import (
    aatype_features,
    binder_features,
    blank_features,
    sequence_features,
    straight_through_onehot,
    to_device,
)
from .model import (
    AF2FlatBank,
    AF2Multimer,
    AF2Output,
    AF2ParamBank,
    read_released_arrays,
)
from .msa_ops import msa_backend_for, msa_depths

__all__ = [
    "MODEL_NAMES",
    "PAIR_KERNEL_WIDTHS",
    "PARTS",
    "AF2FlatBank",
    "AF2Multimer",
    "AF2Output",
    "AF2ParamBank",
    "aatype_features",
    "backend_for_this_gpu",
    "binder_features",
    "blank_features",
    "connect",
    "design_config",
    "msa_backend_for",
    "msa_depths",
    "opm_backend_for",
    "read_released_arrays",
    "sequence_features",
    "straight_through_onehot",
    "to_device",
]
