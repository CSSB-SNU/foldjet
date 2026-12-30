"""Runtime execution, batching, evaluation, and shared utilities for FoldJet.

Subpackages:
    - :mod:`foldjet.runtime.batch` — multi-input, multi-GPU batch prediction runner.
    - :mod:`foldjet.runtime.eval` — structure ranking and reference validation helpers.
    - :mod:`foldjet.runtime.utils` — seeding, alignment, and low-level tensor utilities.

Modules in this package handle CUDA allocator setup, input/result containers,
lifecycle/stages, MSA server queries, progress reporting, and test-time scaling.
"""

__all__ = ["batch", "eval", "utils"]
