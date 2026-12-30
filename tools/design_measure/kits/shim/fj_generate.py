"""``foldjet design generate MODEL --seed S -- ARGS`` without click (the upstream envs do not ship it).

(kept in its own directory: a script puts ITS directory first on sys.path, and ``kits/boltzgen.py`` would shadow the ``boltzgen`` package.)

usage (inside the upstream env's python, ``PYTHONPATH=<foldjet>/src:<engine>/src``):
    python fj_generate.py MODEL SEED [--deterministic] -- <the release's own argv>
Same calls as ``foldjet.models.design.generation.driver`` makes for the CLI verb, so the FoldJet arm of a kit comparison is the real command.
"""

import sys


def main() -> None:
    model, seed = sys.argv[1], int(sys.argv[2])
    rest = sys.argv[3:]
    deterministic = False
    if rest and rest[0] in ("--deterministic", "--no-deterministic"):
        deterministic = rest.pop(0) == "--deterministic"
    if rest and rest[0] == "--":
        rest.pop(0)
    sys.argv = ["foldjet", *rest]
    from foldjet.models.design import generation

    row = generation.spec_for(model)
    moved = generation.generate(
        row, tuple(rest), backend="auto", seed=seed, deterministic=deterministic
    )
    for one in moved:
        print("engine:", one, file=sys.stderr)
    sys.exit(generation.leave(0))


if __name__ == "__main__":
    main()
