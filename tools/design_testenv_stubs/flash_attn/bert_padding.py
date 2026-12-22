"""Import stub for ``tools/design_testenv.sh`` only (never imported by FoldJet).

PXDesign's Protenix imports ``flash_attn.bert_padding`` as soon as the
``flash_attn`` package is importable. The shared environment carries
FlashAttention-4 (``flash_attn.cute``, a namespace package without
``__init__``), which has no such module; this file merges into that namespace
so the import succeeds. The functions raise if called: the design tests never
take the unpadded-FlashAttention route.
"""

from typing import NoReturn


def unpad_input(*_args: object, **_kwargs: object) -> NoReturn:
    msg = "flash_attn.bert_padding is a test-environment stub"
    raise NotImplementedError(msg)
