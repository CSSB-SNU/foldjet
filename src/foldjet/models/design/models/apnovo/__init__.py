"""AlphaProtein Novo (Google DeepMind), natively in FoldJet.

The denoiser is :mod:`foldjet_engine.modules.apnovo` (PyTorch, upstream Flax parameter names); this package reads the user's checkpoint without JAX / Flax /
``alphafold3`` (:mod:`~foldjet.models.design.models.apnovo.checkpoint`), featurises a manifest with FoldJet's own parsers (:mod:`~foldjet.models.design.models.apnovo.features`), runs
the joint structure + sequence sampler batched over designs as one CUDA graph per step (:mod:`~foldjet.models.design.models.apnovo.sampler`, :mod:`~foldjet.models.design.models.apnovo.runner`)
and writes the designs (:mod:`~foldjet.models.design.models.apnovo.postprocess`). Nothing of upstream's code or weights is in FoldJet; the generator parameters are the user's own
copy and the terms are shown on every run (:mod:`foldjet.models.design.shared.terms`, the one registry and gate of every design model's weights terms).
"""

from foldjet.models.design.shared.terms import TermsNotAccepted

__all__ = ["TermsNotAccepted"]
