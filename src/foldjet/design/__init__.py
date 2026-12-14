"""Design models on foldjet-engine, organised by capability (docs/guides/DESIGN.md).

The capability is the package; the models are its data, the way the folding families
are rows of :class:`foldjet.modules.dense.spec.DenseSpec`:

* :mod:`~foldjet.design.hallucination` -- binder design by gradient descent on a soft
  sequence (BindCraft, BoltzDesign1, ef2inv). One loop, one loss library, one spec.
* :mod:`~foldjet.design.generation` -- design by diffusion (PXDesign, BoltzGen,
  RFD4-Proteina). One driver, one spec.
* :mod:`~foldjet.design.sequence` -- sequence design (ProteinMPNN, LigandMPNN),
  scored or sampled. One shared core; no spec, because the checkpoint is the model.

Two modules sit under all of them: :mod:`~foldjet.design.prediction`, the contract a
design loop reads a folded structure through, and :mod:`~foldjet.design.connector`,
the mechanism that puts an engine stack under an upstream model's forward.

Each model keeps a file of its own for what is genuinely its own -- a leaf map, a
sample axis, a settings file, a CUDA-graph cache.
"""
