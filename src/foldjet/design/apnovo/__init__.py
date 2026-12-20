"""AlphaProtein Novo (Google DeepMind), natively in FoldJet.

The denoiser is :mod:`foldjet_engine.modules.apnovo` (PyTorch, upstream Flax parameter names); this package reads the user's checkpoint without JAX / Flax /
``alphafold3`` (:mod:`~foldjet.design.apnovo.checkpoint`), featurises a manifest with FoldJet's own parsers (:mod:`~foldjet.design.apnovo.features`), runs
the joint structure + sequence sampler batched over designs as one CUDA graph per step (:mod:`~foldjet.design.apnovo.sampler`, :mod:`~foldjet.design.apnovo.runner`)
and writes the designs (:mod:`~foldjet.design.apnovo.postprocess`). Nothing of upstream's code or weights is in FoldJet; the generator parameters are the user's own
copy and the terms are shown on every run (:mod:`~foldjet.design.apnovo.terms`).
"""

from foldjet.design.apnovo.terms import TERMS_NOTICE, TermsNotAccepted, check_acknowledged

__all__ = ["TERMS_NOTICE", "TermsNotAccepted", "check_acknowledged"]
