"""Pretune the launch configs of the batched sampling / scoring paths (and the one-structure shapes).

    python pretune_many.py RUN_DIR CHECKPOINT SET_DIR NAME

The batched command looks up kernel launch keys at shapes the one-structure call never
makes (rows = backbones x sequences, encoder batches of 1-32 backbones). This drives the
Pretuner over ``sample_many`` / ``score_many`` on real backbones so exactly those keys
are tuned: full-width groups, partial last groups, several sequence counts and order
counts, and ``items=1`` groups (the shapes of the single-structure call). Merge the shards with
``python -m foldjet_engine.kernels._pretune --merge --run RUN_DIR`` and take the new keys with ``add_only.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from foldjet_engine.kernels import _pretune

_pretune.install_shape_recorder()  # before any kernel module binds _shape_key's functions

from foldjet_engine.kernels import _launch_config  # noqa: E402

from foldjet.models.design import inputs, mpnn, mpnn_batch  # noqa: E402
from foldjet.models.design._prefetch import read_backbone  # noqa: E402

#: (kind, backbones, sequences or orders, items per group; 0 = the command's default)
PLAN = (
    ("sample", 400, 8, 0), ("sample", 200, 1, 0), ("sample", 200, 2, 0), ("sample", 200, 4, 0),
    ("sample", 200, 16, 0), ("sample", 200, 20, 0), ("sample", 200, 10, 0), ("sample", 200, 15, 0),
    ("sample", 128, 8, 0), ("sample", 64, 8, 0), ("sample", 40, 8, 0), ("sample", 20, 8, 0),
    ("sample", 9, 8, 0), ("sample", 5, 8, 0), ("sample", 3, 8, 0),
    ("sample", 8, 8, 1), ("sample", 8, 10, 1), ("sample", 4, 32, 1),
    ("score", 400, 1, 0), ("score", 200, 3, 0), ("score", 128, 1, 0), ("score", 64, 1, 0),
    ("score", 40, 1, 0), ("score", 9, 1, 0), ("score", 3, 1, 0), ("score", 8, 1, 1),
)  # fmt: skip


def main(argv: list[str]) -> int:
    run, checkpoint, root, unit = Path(argv[0]), argv[1], argv[2], argv[3]
    hook = _pretune.Pretuner(run, hard_deadline=None)
    hook.unit = unit
    _launch_config.PRETUNE[0] = hook
    try:
        model = mpnn.load_model(checkpoint, backend="triton", device="cuda")
        paths = inputs.expand([root])
        for kind, count, number, per_group in PLAN:
            chosen = paths[: min(count, len(paths))]
            stream = [(i, p.stem, read_backbone(p)) for i, p in enumerate(chosen)]
            before = hook.new_keys
            if kind == "sample":
                mpnn_batch.sample_many(
                    model, stream, lambda _r: None, sequences=number, graph=False, items=per_group
                )
            else:
                mpnn_batch.score_many(model, stream, lambda _r: None, orders=number, items=per_group)
            torch.cuda.synchronize()
            print(
                f"{unit} {kind} N={len(chosen)} k={number} items={per_group}: {hook.new_keys - before} new keys",
                flush=True,
            )
            torch.cuda.empty_cache()
    finally:
        _launch_config.PRETUNE[0] = None
        hook.write({"t": "end"})
        hook.shard.close()
    print(f"{hook.new_keys} new keys; shard {hook.shard_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
