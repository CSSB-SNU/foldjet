"""What every design model uses, whichever capability it belongs to.

One module per concern, imported by name rather than re-exported here, so a
reader of ``from foldjet.models.design.shared import connector`` can see which of these
a model actually touches:

* ``connector`` -- which engine backend a card gets, and the switch that puts an
  engine block in an upstream model's place.
* ``inputs``, ``residues``, ``structure``, ``dataloader`` -- the design inputs:
  backbones, the residue tables, reading and writing atoms, and the loader.
* ``graphs``, ``fused``, ``mpnn_backend`` -- CUDA graph capture, the fused
  blocks and the MPNN kernels' entry point.
* ``loading``, ``lean_imports``, ``prefetch`` -- start-up: weights, the imports
  kept out of the hot path, and the read-ahead.
* ``readout``, ``report``, ``registry``, ``terms`` -- what a run prints: the
  outputs, the backend lines, the model table and the licence notices.
"""
