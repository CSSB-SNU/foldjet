"""Design by diffusion: one driver, three programs.

PXDesign, BoltzGen and RFD4-Proteina are one capability here, not two. Each samples
coordinates with a diffusion module whose transformers are the engine's, and each is
run by the same six statements (:mod:`~foldjet.design.generation.driver`); what they
condition on and what they produce are fields of
:class:`~foldjet.design.generation.spec.GenerationSpec`, not different code.

    from foldjet.design.generation import generate, spec_for

    moved = generate(spec_for("pxdesign"), ["infer", "-i", "target.yaml"])
"""

from foldjet.design.generation.driver import entry_point, generate, leave
from foldjet.design.generation.native import (
    NATIVE_MODELS,
    NOT_NATIVE,
    DesignBackend,
    DesignTask,
    GeneratedDesign,
    get_backend,
    parse_design_spec,
    register_backend,
    run_native_generation,
)
from foldjet.design.generation.spec import (
    BOLTZGEN,
    MODELS,
    PXDESIGN,
    RFD4,
    SPECS,
    GenerationSpec,
    model_and_arguments,
    passthrough,
    spec_for,
)

__all__ = [
    "BOLTZGEN",
    "MODELS",
    "NATIVE_MODELS",
    "NOT_NATIVE",
    "PXDESIGN",
    "RFD4",
    "SPECS",
    "DesignBackend",
    "DesignTask",
    "GeneratedDesign",
    "GenerationSpec",
    "entry_point",
    "generate",
    "get_backend",
    "leave",
    "model_and_arguments",
    "parse_design_spec",
    "passthrough",
    "register_backend",
    "run_native_generation",
    "spec_for",
]
