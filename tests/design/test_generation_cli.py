"""``design generate`` and ``design binder``: which word is the model.

No GPU and no release: the command lines only, up to the one call that would run one.
"""

import pytest

generation = pytest.importorskip("foldjet.design.generation")


def test_a_releases_own_first_word_is_not_taken_for_the_model():
    """``binder -- infer ...`` names no model: ``infer`` is PXDesign's own word."""
    assert generation.model_and_arguments(
        "infer", ("-i", "target.yaml"), default="pxdesign"
    ) == ("pxdesign", ("infer", "-i", "target.yaml"))
    # a word that IS a model still selects it, and its arguments stay its own
    assert generation.model_and_arguments(
        "boltzgen", ("run", "--output", "out"), default="pxdesign"
    ) == ("boltzgen", ("run", "--output", "out"))
    # rfd4 takes FoldJet's own options, so there is nothing to pass through and an
    # unknown name stays unknown for `spec_for` to refuse by name
    assert generation.model_and_arguments("infer", (), default="rfd4") == ("infer", ())


def test_the_binder_command_passes_a_bare_dashdash_line_to_the_default_model(
    monkeypatch,
):
    """The line `design binder -- infer ...` that the command's own help gives."""
    pytest.importorskip("rich_click")
    from click.testing import CliRunner

    from foldjet.design.cli import BINDER_MODEL, design

    seen = {}

    def generate(row, argv, **options):  # noqa: ANN001, ANN003, ANN202
        seen["model"] = row.model
        seen["argv"] = tuple(argv)
        seen["options"] = options
        return []

    monkeypatch.setattr(generation, "generate", generate)
    line = ["infer", "-i", "target.yaml", "-o", "out", "--N_sample", "4"]
    result = CliRunner().invoke(design, ["binder", "--", *line])
    assert result.exit_code == 0, result.output
    assert seen["model"] == BINDER_MODEL
    assert seen["argv"] == tuple(line)

    named = CliRunner().invoke(design, ["binder", "boltzgen", "--", "run", "-o", "out"])
    assert named.exit_code == 0, named.output
    assert seen["model"] == "boltzgen"
    assert seen["argv"] == ("run", "-o", "out")


def test_the_generate_command_still_refuses_a_model_it_does_not_know():
    """``generate`` defaults to rfd4, whose arguments are FoldJet's own: a first word
    that is not a model is a mistake there and is named as one."""
    pytest.importorskip("rich_click")
    from click.testing import CliRunner

    from foldjet.design.cli import design

    result = CliRunner().invoke(design, ["generate", "--", "infer", "-i", "t.yaml"])
    assert result.exit_code != 0
    assert "unknown generation model 'infer'" in result.output
