"""Refusal probe: does an engine module's ``cuda`` backend serve the shapes the design models call it with?

For every requirements row of the given module classes (default: the ones the design connectors use), build the module once per
(row variant, dtype, mode), then ask ``module.unsupported(**inputs)`` of its ``cuda`` backend at design lengths (the 64-token design
bucket multiples, BindCraft's 215) instead of the row's own folding lengths. Nothing is run: ``unsupported`` is the module's own
range check (the call a connector hits, and refuses, before it falls back to upstream). One JSON line per case on stdout (or
``--out``), then one summary line per (module, variant, mode): the lengths served and the lengths refused with the reason.

usage (H100, through sbatch only):  python refusal_probe.py [--out FILE] [--lengths 64,192,...] [--modules A,B,...]
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import sys
from collections import defaultdict

import torch
from foldjet_engine.measure import config as cfgmod

#: Engine classes the design connectors (and the design branch's native models) put on the card.
DESIGN_CLASSES = (
    "LayerNorm",
    "Transition",
    "OuterProductMean",
    "MSAPairWeightedAveraging",
    "TriangleAttention",
    "TriangleMultiplication",
    "AttentionPairBias",
    "PairformerBlock",
    "TokenDiTBoltz2",
    "TokenDiTProtenix",
    "TokenDiTMiniWorldBiasOnly",
    "TriangleMultiplicationAF2",
    "TriangleAttentionAF2",
    "TransitionAF2",
    "MSARowAttentionWithPairBias",
    "MSAColumnAttention",
    "MSAColumnGlobalAttention",
    "InvariantPointAttention",
    "AddLayerNorm",
    "RotaryQK",
    "QKNormRotary",
    "SwiGLUGate",
    "GeometricAttentionCore",
    "TokenPairInit",
    "PairEmbedAdaLN",
    "PairEmbedGeom",
    "PairEmbedCA",
    "BidirectionalTriangleMultiplication",
)
#: Token-pair lengths of the 64-token design bucket (+ BindCraft's 215 residues, + 128 as the control the rows already carry).
DESIGN_LENGTHS = (64, 128, 192, 215, 256, 320, 384, 448, 512)
TOKEN_STREAMS = ("token", "msa_token", "pair")


def _atom_stream(stream: str) -> bool:
    return stream.startswith("atom")


def _token_stream(stream: str) -> bool:
    return stream.startswith(("token", "msa_token"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out")
    parser.add_argument("--lengths", default=",".join(map(str, DESIGN_LENGTHS)))
    parser.add_argument("--modules", default=",".join(DESIGN_CLASSES))
    parser.add_argument("--backend", default="cuda")
    parser.add_argument("--atom-lengths", default="1024,1250,1280,1536,2048,3072")
    args = parser.parse_args()
    lengths = tuple(int(v) for v in args.lengths.replace(";", ",").split(","))
    wanted = tuple(args.modules.replace(";", ",").split(","))
    device = torch.device("cuda")
    cfg = cfgmod.Config(
        modules=wanted,
        backends=("pytorch", args.backend),
        lengths="min",
        depths="min",
        samples="all",
    )
    built: dict[tuple, object] = {}
    records: list[dict] = []
    seen: set[tuple] = set()
    for case in cfgmod.cases(cfg):
        if args.backend not in case.cls.backends:
            key = (
                case.module,
                json.dumps(case.kwargs, sort_keys=True, default=str),
                case.mode,
            )
            if key not in seen:
                seen.add(key)
                records.append(
                    {
                        "module": case.module,
                        "kwargs": case.kwargs,
                        "mode": case.mode,
                        "stream": case.stream,
                        "length": None,
                        "status": "no-backend",
                        "reason": f"class has no {args.backend} backend",
                    }
                )
            continue
        atom_lengths = tuple(int(v) for v in args.atom_lengths.split(","))
        for length in (
            lengths
            if _token_stream(case.stream)
            else atom_lengths
            if _atom_stream(case.stream)
            else (case.length,)
        ):
            probe_case = dataclasses.replace(case, length=length)
            ident = (
                probe_case.module,
                json.dumps(case.kwargs, sort_keys=True, default=str),
                probe_case.stream,
                length,
                probe_case.depth,
                probe_case.samples,
                probe_case.dtype,
                probe_case.mode,
            )
            if ident in seen:
                continue
            seen.add(ident)
            rec = {
                "module": case.module,
                "kwargs": case.kwargs,
                "stream": case.stream,
                "length": length,
                "depth": case.depth,
                "samples": case.samples,
                "dtype": case.dtype,
                "mode": case.mode,
                "row": case.row,
            }
            try:
                bkey = (
                    case.module,
                    json.dumps(case.kwargs, sort_keys=True, default=str),
                    case.dtype,
                    case.mode,
                )
                if bkey not in built:
                    built.clear()  # one module at a time on the card
                    torch.cuda.empty_cache()
                    built[bkey] = cfgmod.build(probe_case, device=device)
                base = built[bkey]
                inputs = cfgmod.inputs(probe_case, base, device=device)
                module = cfgmod.clone(base).set_backend(args.backend)
                train = case.mode == "train"
                probe = {
                    k: v.detach().requires_grad_(train)
                    if isinstance(v, torch.Tensor) and v.is_floating_point()
                    else v
                    for k, v in inputs.items()
                }
                autocast = cfgmod.autocast(probe_case)
                ctx = (
                    torch.autocast("cuda", dtype=autocast)
                    if autocast is not None
                    else contextlib.nullcontext()
                )
                with torch.set_grad_enabled(train), ctx:
                    why = module.unsupported(**probe)
                rec.update(status="served" if why is None else "refused", reason=why)
                if why is not None:
                    # where the FoldJet guard sends the refused call (foldjet.models.modules.engine.policy.fallback_backend): the engine's
                    # own ladder cuda -> triton -> pytorch. ``triton`` on an H100 run is the bug the audit looks for.
                    fallback = "pytorch"
                    if args.backend == "cuda" and "triton" in case.cls.backends:
                        check = getattr(module, "_supports_triton", None)
                        with torch.set_grad_enabled(train), ctx:
                            if check is None or check(**probe) is None:
                                fallback = "triton"
                    rec["fallback"] = fallback
                del module, inputs, probe
            except Exception as exc:  # noqa: BLE001 - every failure becomes a record
                rec.update(status="error", reason=f"{type(exc).__name__}: {exc}"[:300])
            records.append(rec)
    out = open(args.out, "w") if args.out else sys.stdout  # noqa: SIM115 - or stdout, which is not closed
    for rec in records:
        out.write(json.dumps(rec, default=str) + "\n")
    if args.out:
        out.close()
    groups: dict[tuple, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for rec in records:
        key = (
            rec["module"],
            json.dumps(rec["kwargs"], default=str, sort_keys=True),
            rec["mode"],
            rec.get("dtype"),
        )
        groups[key][
            rec["status"]
            + (
                "|" + str(rec["reason"])[:160] + "|fallback=" + str(rec.get("fallback"))
                if rec["status"] != "served"
                else ""
            )
        ].append((rec["length"], rec.get("depth"), rec.get("samples")))
    print(
        "\n==== SUMMARY (module | variant | mode | dtype -> status[|reason]: (length,depth,samples) list) ===="
    )
    for key, by in sorted(groups.items()):
        for status, items in by.items():
            lens = sorted({i[0] for i in items if i[0] is not None})
            print(
                f"{key[0]} | {key[1]} | {key[2]} | {key[3]} -> {status}: L={lens} depths={sorted({i[1] for i in items if i[1] is not None})}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
