"""Take only the keys a pretune merge ADDED; leave every existing key as it was.

    python add_only.py MERGED_KERNELS_DIR ENGINE_KERNELS_DIR GPU_TAG

MERGED_KERNELS_DIR holds ``<family>/configs/<GPU_TAG>.json`` as ``_pretune --merge`` wrote them; for each, the keys
absent from the engine worktree's table are added to it (the version goes up by one) and nothing else changes.
A re-tuned existing key can win on a single shape and lose in the real step, so existing keys are never replaced.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from foldjet_engine.kernels import _pretune


def main(merged: str, engine: str, gpu: str) -> None:
    added_total = 0
    for source in sorted(Path(merged).glob(f"*/configs/{gpu}.json")):
        target = Path(engine) / source.parent.parent.name / "configs" / f"{gpu}.json"
        new = json.loads(source.read_text())
        old = json.loads(target.read_text()) if target.is_file() else {"ops": {}, "version": 0}
        ops = json.loads(json.dumps(old["ops"]))
        added = 0
        for op, table in new["ops"].items():
            have = ops.setdefault(op, {})
            canon = {_pretune._canon(k) for k in have}  # noqa: SLF001
            for key, entries in table.items():
                if _pretune._canon(key) not in canon:  # noqa: SLF001
                    have[key] = entries
                    added += 1
        if added:
            data = {
                "gpu": old.get("gpu") or new.get("gpu"),
                "source": new.get("source", old.get("source", "")),
                "version": int(old.get("version") or 0) + 1,
                "ops": ops,
            }
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(_pretune._dump_table(data))  # noqa: SLF001
        print(f"{source.parent.parent.name:24s} {added:3d} keys added")
        added_total += added
    print(f"total added: {added_total}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
