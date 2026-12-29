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

    from foldjet.design.commands import BINDER_MODEL, design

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


def test_what_a_release_defers_of_its_imports_is_entered_before_it_is_imported():
    """``imports`` opens first and closes last, around the program's own import.

    That order is what the deferral depends on: a stub that goes into ``sys.modules``
    after the release has been imported defers nothing.
    """
    import contextlib
    import dataclasses
    import importlib.util
    import sys
    import types

    order = []

    @contextlib.contextmanager
    def imports():  # noqa: ANN202
        order.append("imports in")
        yield
        order.append("imports out")

    @contextlib.contextmanager
    def connect(**options):  # noqa: ANN003, ANN202
        order.append("connect")
        yield []

    program = types.ModuleType("a_program_for_this_test")
    program.main = lambda: order.append("run")

    class Loader:
        """Hands the import machinery the module above, and says when it ran."""

        def create_module(self, spec):  # noqa: ANN202
            return program

        def exec_module(self, module) -> None:
            order.append("import the program")

    class Finder:
        """Finds that one name, so the import is observable."""

        def find_spec(self, name, path=None, target=None):  # noqa: ANN202
            if name != program.__name__:
                return None
            return importlib.util.spec_from_loader(name, Loader())

    row = dataclasses.replace(
        generation.PXDESIGN,
        entry=(program.__name__, "main"),
        invoke="argv",
        connect=connect,
        imports=imports,
        seed_flag=None,
    )
    sys.meta_path.insert(0, Finder())
    try:
        generation.generate(row, ())
    finally:
        sys.meta_path.pop(0)
        sys.modules.pop(program.__name__, None)
    assert order == [
        "imports in",
        "import the program",
        "connect",
        "run",
        "imports out",
    ]


def test_the_fast_exit_only_fires_when_this_process_is_the_command(monkeypatch):
    """``leave`` is the teardown of a finished command, not of whoever imported it."""
    import sys

    from foldjet.design.generation import driver

    monkeypatch.setattr(sys, "argv", ["pytest", "design", "generate"])
    assert driver.leave(0) == 0  # a test keeps its process
    assert driver.leave(3) == 3  # and its exit code

    import atexit
    import os

    done = []
    monkeypatch.setattr(sys, "argv", ["/usr/local/bin/foldjet", "design", "generate"])
    monkeypatch.setattr(atexit, "_run_exitfuncs", lambda: done.append("handlers"))
    monkeypatch.setattr(os, "_exit", lambda code: done.append(("exit", code)))
    driver.leave(0)
    # what a release registered runs first (the streams are flushed before it);
    # nothing of the interpreter's own teardown runs at all
    assert done == ["handlers", ("exit", 0)]


def test_the_generate_command_still_refuses_a_model_it_does_not_know():
    """``generate`` defaults to rfd4, whose arguments are FoldJet's own: a first word
    that is not a model is a mistake there and is named as one."""
    pytest.importorskip("rich_click")
    from click.testing import CliRunner

    from foldjet.design.commands import design

    result = CliRunner().invoke(design, ["generate", "--", "infer", "-i", "t.yaml"])
    assert result.exit_code != 0
    assert "unknown generation model 'infer'" in result.output


def test_a_model_with_its_own_options_is_reached_through_its_capability_verb(tmp_path):
    """``generate esm3`` / ``sample esmif1`` / ``score esmif1``: the verb dispatches, the model parses its own line."""
    pytest.importorskip("rich_click")
    from click.testing import CliRunner

    from foldjet.design.commands import design

    runner = CliRunner()
    for line, expected in (
        (["generate", "esm3", "--help"], "--accept-terms"),
        (["sample", "esmif1", "--help"], "--checkpoint"),
        (["score", "esmif1", "--help"], "--sequence"),
        (["esm3", "--help"], "--accept-terms"),  # the older spelling
        (["esmif1", "--help"], "--checkpoint"),
    ):
        result = runner.invoke(design, line)
        assert result.exit_code == 0, (line, result.output)
        assert expected in result.output, (line, result.output)

    # the older flag spellings stay, as further spellings of the one flag
    def flag_of(command, name):
        return next(p for p in design.commands[command].params if p.name == name).opts

    assert {"--accept-terms", "--accept-apn-terms"} <= set(flag_of("generate", "accept_terms"))
    assert {"--accept-terms", "--i-have-read-the-esm3-terms"} <= set(flag_of("esm3", "acknowledged"))

    # the verbs keep their own command lines for the models that have no own command
    assert runner.invoke(design, ["generate", "--help"]).exit_code == 0

    # score needs a sequence to score, sample refuses one (the options are otherwise the same)
    structure = tmp_path / "x.pdb"
    structure.write_text("END\n")
    checkpoint = tmp_path / "w.pt"
    checkpoint.write_bytes(b"0")
    common = [str(structure), "--checkpoint", str(checkpoint), "--chain", "A"]
    scored = runner.invoke(design, ["score", "esmif1", *common])
    assert scored.exit_code != 0 and "needs at least one --sequence" in scored.output
    sampled = runner.invoke(design, ["sample", "esmif1", *common, "--sequence", "AAA"])
    assert sampled.exit_code != 0 and "takes no --sequence" in sampled.output
