"""Genie 3 (and Genie 2): SE(3)-equivariant diffusion over protein backbones, natively on the engine.

Lin et al., "Fast and Ultra-Capable Protein Design: Advancing the Frontier Through Atomistic SE(3)-Equivariance with Genie 3"
(bioRxiv 2026, doi 10.64898/2026.05.01.722168); the code and weights are the AlQuraishi lab's (aqlaboratory/genie3, Apache-2.0).

``foldjet design generate genie3 --spec in.yaml --weights DIR --out OUT``; the pieces: :mod:`~foldjet.models.design.models.genie3.checkpoint` (the
user's own ``step=*.ckpt``, read without running its pickle), :mod:`~foldjet.models.design.models.genie3.model` (the denoiser on the engine's IPA,
triangle-multiplication and transition modules), :mod:`~foldjet.models.design.models.genie3.sampler` (the DDIM loop as one captured CUDA-graph step)
and :mod:`~foldjet.models.design.models.genie3.backend` (the :class:`~foldjet.models.design.generation.native.DesignBackend` the generate command runs).
"""
