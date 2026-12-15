"""All seed handling of ``foldjet design`` goes through ``foldjet.utils.seed``.

Scans every ``src/foldjet/design`` source file and fails on a direct touch of a global
generator's seed or state, or on a private generator built from a seed in place.
"""

import re
from pathlib import Path

import pytest

DESIGN = Path(__file__).resolve().parents[2] / "src" / "foldjet" / "design"

FORBIDDEN = re.compile(
    r"manual_seed|set_rng_state|get_rng_state|torch\.Generator\(|np\.random\.seed"
    r"|numpy\.random\.seed|\brandom\.seed|(?<![\w])default_rng\(|RandomState\(|torch\.random\.fork_rng"
    r"|design\.seeding|design import seeding"
)

# Vendored upstream data transforms: each takes ``seed=None`` and builds its generator
# only when a caller passes one; no FoldJet caller does, and one that did would have to
# pass ``foldjet.utils.seed.derive(...)``.
VENDORED = "_openfold"

# TODO(RFD4 agent): rfd4.py saves/restores CUDA generator state by hand; move it to
# ``foldjet.utils.seed.seed_context`` / ``RNGState``, then delete this entry.
TEMPORARY = {"rfd4.py"}


def _hits(path: Path) -> list[str]:
    out = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        code = line.split("#", 1)[0]
        if FORBIDDEN.search(code) and '"""' not in code:
            out.append(f"{path.relative_to(DESIGN)}:{number}: {line.strip()}")
    return out


def _files() -> list[Path]:
    return sorted(
        p for p in DESIGN.rglob("*.py") if VENDORED not in p.parts and "__pycache__" not in p.parts
    )


def test_no_direct_seed_handling_in_design():
    found = [h for p in _files() if p.name not in TEMPORARY for h in _hits(p)]
    assert not found, "seed handling outside foldjet.utils.seed:\n" + "\n".join(found)


@pytest.mark.xfail(reason="rfd4.py is being moved to utils.seed by its owner", strict=False)
def test_temporarily_allowed_files_are_clean():
    found = [h for p in _files() if p.name in TEMPORARY for h in _hits(p)]
    assert not found, "\n".join(found)


def test_the_old_module_is_gone():
    assert not (DESIGN / "seeding.py").exists()


def test_deterministic_is_a_switch_with_a_per_model_default():
    from foldjet.design import cli

    assert set(cli._DETERMINISTIC_BY_DEFAULT) >= {  # noqa: SLF001
        "pxdesign", "boltzgen", "rfd4", "bindcraft", "boltzdesign1", "ef2inv"
    }
    for name in ("generate", "hallucinate"):
        option = next(p for p in cli.design.commands[name].params if p.name == "deterministic")
        assert option.secondary_opts == ["--no-deterministic"]
        assert option.envvar == "FOLDJET_DETERMINISTIC"
        assert option.default is None
