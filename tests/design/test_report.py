"""The one stderr / backend-line style of the design commands, and the CA mmCIF of the native generation path."""

from __future__ import annotations

import numpy as np

from foldjet.models.design.generation.native import GeneratedDesign, write_design_cif
from foldjet.models.design.shared import connector, report


def test_backends_line_has_the_one_format() -> None:
    line = report.backends_line(
        "apnovo", {"APNovoDenoiser": "cuda"}, detail="engine apnovo_step kernels"
    )
    assert (
        line
        == "apnovo: backends: APNovoDenoiser=cuda (engine apnovo_step kernels; Triton: none)"
    )
    assert report.backends_line("m", {"A": "cuda", "B": "pytorch"}).endswith(
        "A=cuda, B=pytorch (Triton: none)"
    )


def test_backends_line_never_says_no_triton_over_a_triton_module() -> None:
    line = report.backends_line("m", {"A": "cuda x2, triton x1", "B": "pytorch"})
    assert "Triton: none" not in line
    assert "triton backend" in line
    assert report.backends_line("m", {"A": "cuda"}, triton="torch.compile").endswith(
        "Triton: torch.compile)"
    )


def test_summarise_counts_modules_per_backend() -> None:
    parts = {
        "trunk": {
            "a": {"backend": "cuda"},
            "b": {"backend": "cuda"},
            "c": {"backend": "pytorch"},
        }
    }
    assert report.summarise(parts) == {"trunk": "cuda x 2, pytorch x 1"}


def test_say_prefixes_the_model(capsys) -> None:
    report.say("esm3", "wrote 2 design(s)")
    assert capsys.readouterr().err == "esm3: wrote 2 design(s)\n"


def test_diffusion_models_share_one_backend_table() -> None:
    from foldjet.models.design.hallucination import ef2inv
    from foldjet.models.design.models import boltzgen, pxdesign

    for module in (boltzgen, pxdesign, ef2inv):
        assert module._BACKENDS is connector.GENERATIVE_BACKENDS


def test_native_ca_cif_is_written_by_the_structure_core(tmp_path) -> None:
    coords = np.arange(9, dtype=np.float32).reshape(3, 3)
    design = GeneratedDesign(
        design_id="d1", coords_ca=coords, sequence="AGS", chain_ids=["A", "A", "B"]
    )
    path = write_design_cif(design, tmp_path / "out" / "d1.cif")
    text = path.read_text()
    assert text.startswith("data_d1")
    assert text.count(" CA ") >= 3
    assert "ALA" in text
    assert "SER" in text
