"""ESM3 (EvolutionaryScale / Biohub, ``esm3-sm-open-v1``) as a FoldJet design model.

A native PyTorch implementation of the open small model: the multimodal trunk
(:mod:`~foldjet.models.design.models.esm3.model`), the VQ-VAE structure tokenizer's encoder and
decoder (:mod:`~foldjet.models.design.models.esm3.vqvae`) and the iterative masked decoding that
generates a sequence, a structure or a secondary-structure / SASA track
(:mod:`~foldjet.models.design.models.esm3.generate`). The released ``esm`` package is NOT imported at
run time and no weight is redistributed: ``foldjet design generate esm3`` reads the released
``.pth`` files from a directory the user downloaded, after the licence notice
(:mod:`foldjet.models.design.shared.terms`, the one registry of every design model's weights terms) has been shown. Submodules import torch; this
package does not, so ``foldjet design --help`` stays cheap.
"""
