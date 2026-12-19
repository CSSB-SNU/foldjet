"""AlphaProtein Novo (Google DeepMind), connected as an external backend.

AP Novo is a JAX/Flax diffusion generator on top of the ``alphafold3`` package, with
AlphaFold 3 for the folding stage. FoldJet copies none of it: no AP Novo or AlphaFold 3
code, weights or data live in this package, and nothing here imports ``jax``,
``alphafold3`` or ``torch``. ``foldjet design generate apnovo`` finds the user's own
installation (an ``alphaprotein_novo`` checkout and the Python of its environment),
shows the weights' terms, and runs upstream's ``run_pipeline.py`` unchanged.
"""

from foldjet.design.apnovo.run import (
    TERMS_NOTICE,
    ApnovoError,
    build_command,
    run,
)

__all__ = ["TERMS_NOTICE", "ApnovoError", "build_command", "run"]
