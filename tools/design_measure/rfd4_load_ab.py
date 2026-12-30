"""Same-process alternating A/B of the released-bundle load in the RFD4 flow training command's start.

usage: LOADAB=copy,assign REPS=6 python rfd4_load_ab.py design train --model flow --weights W --data D --out O ...

``get_model_n_ckpt_resume`` is upstream's model build plus ``model.load_state_dict(bundle, strict=True)``. Here it is called ``REPS``
times, the variants in turn: ``copy`` is the plain strict load (a ``copy_`` into every CPU parameter), ``assign`` is
``load_state_dict(assign=True)`` (the parameters become the bundle's tensors; ``requires_grad`` is the module's own). Per call the
seconds of the ``load_state_dict`` and of the whole call plus the move of the model to the card are printed; in the first
repetition a digest of every parameter and buffer (dtype, shape, ``requires_grad``, bytes) is printed for each variant so that
identical output can be read off. Then the process ends.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import os
import statistics
import time

import torch

from foldjet.models.design.models.rfd4 import train as rfd4_train

_ORIGINAL = rfd4_train.overwritten_init


def _digest(model: torch.nn.Module) -> tuple[str, int]:
    h, flags = hashlib.md5(), 0
    for name, tensor in [*model.named_parameters(), *model.named_buffers()]:
        h.update(
            f"{name}|{tensor.dtype}|{tuple(tensor.shape)}|{tensor.requires_grad}|{tensor.device}".encode()
        )
        h.update(
            tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        )
        flags += tensor.requires_grad
    ties = len(list(model.named_parameters(remove_duplicate=False))) - len(
        list(model.named_parameters())
    )
    h.update(f"ties={ties}".encode())
    print(f"tied parameters: {ties}", flush=True)
    return h.hexdigest(), flags


@contextlib.contextmanager
def _ab(module: str):
    with _ORIGINAL(module):
        owner = importlib.import_module(module)
        inner = owner.get_model_n_ckpt_resume
        variants = os.environ.get("LOADAB", "copy,assign").split(",")
        reps = int(os.environ.get("REPS", "6"))

        def run(cfg, *args, **options):
            if "partial_autoencoder" in module:
                from rfproteina.partial_autoencoder.autoencoder import (
                    AutoEncoder as Proteina,
                )
            else:
                from rfproteina.proteina import Proteina

            load_seconds: list[float] = []
            original = Proteina.load_state_dict
            current = {"variant": variants[0]}

            def load(self, state, strict=True, assign=False):
                begin = time.perf_counter()
                result = original(
                    self, state, strict=strict, assign=current["variant"] == "assign"
                )
                load_seconds.append(time.perf_counter() - begin)
                return result

            Proteina.load_state_dict = load
            table: dict[str, list[tuple[float, float, float]]] = {
                v: [] for v in variants
            }
            digests: dict[str, tuple[str, int]] = {}
            try:
                for rep in range(reps):
                    for variant in variants:
                        current["variant"] = variant
                        load_seconds.clear()
                        begin = time.perf_counter()
                        model, _ = inner(cfg, *args, **options)
                        built = time.perf_counter() - begin
                        if rep == 0:
                            digests[variant] = _digest(model)
                        begin = time.perf_counter()
                        model.to("cuda")
                        torch.cuda.synchronize()
                        moved = time.perf_counter() - begin
                        table[variant].append((sum(load_seconds), built, moved))
                        print(
                            f"rep {rep} {variant}: load {sum(load_seconds):.3f} s, call {built:.3f} s, to cuda {moved:.3f} s",
                            flush=True,
                        )
                        del model
            finally:
                Proteina.load_state_dict = original
            for variant, rows in table.items():
                warm = rows[2:] or rows  # drop the cold and the second
                med = [statistics.median(r[i] for r in warm) for i in range(3)]
                spread = [
                    (min(r[i] for r in warm), max(r[i] for r in warm)) for i in range(3)
                ]
                print(
                    f"AB {variant}: load {med[0]:.3f} s [{spread[0][0]:.3f}..{spread[0][1]:.3f}], build+load {med[1]:.3f} s, "
                    f"to cuda {med[2]:.3f} s [{spread[2][0]:.3f}..{spread[2][1]:.3f}], load+to cuda {med[0] + med[2]:.3f} s",
                    flush=True,
                )
            for variant, digest in digests.items():
                print(
                    f"DIGEST {variant}: {digest[0]} requires_grad={digest[1]}",
                    flush=True,
                )
            print(
                "IDENTICAL" if len(set(digests.values())) == 1 else "DIFFERENT",
                flush=True,
            )
            os._exit(0)

        owner.get_model_n_ckpt_resume = run
        yield


rfd4_train.overwritten_init = _ab

if __name__ == "__main__":
    import sys

    from foldjet.cli import console

    sys.exit(console())
