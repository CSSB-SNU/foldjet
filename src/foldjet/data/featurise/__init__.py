"""FoldJet's featuriser for the dense (AF3-layout) checkpoints.

Turns a fold query into the feature dict the released checkpoints were trained
on: chains -> atoms from the CCD -> tokens -> token, MSA, template, reference
conformer, bond and frame features, plus the empty output structure the mmCIF
writer fills in.
"""
