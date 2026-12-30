"""ESM-C, vendored from the Biohub Transformers fork (Apache-2.0).

Source: github.com/Biohub/transformers @ b435f1f92dd5b4a653be57157d4f4f5ddba4f145,
``src/transformers/models/esmc/``. The fork was taken down; its ESM-C is the
implementation ESMFold2's language model was validated with (hidden states matched the
released ESMFold2 to correlation 0.9999).

FoldJet keeps the encoder (``ESMCModel``) and its arithmetic as they were and needs no
Transformers: the config and model classes are a plain class and an ``nn.Module``, and
weights are loaded by :func:`foldjet.models.modules.language_model._load_esmc_weights`. The
task heads, the sparse autoencoders and the ``flash_attention_2`` varlen path are not
carried. Provenance and licence: ``licenses/THIRD_PARTY_NOTICES.md``.
"""

from foldjet.models.modules.esmc.configuration import ESMCConfig
from foldjet.models.modules.esmc.modeling import ESMCModel

__all__ = ["ESMCConfig", "ESMCModel"]
