# Optional chemistry/GPU backends load at the selected execution boundary.
# ruff: noqa: PLC0415
"""Checkpoint tensor-layout conversion for the common inference runtime."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import threading
import time
from typing import TYPE_CHECKING, Any

from foldjet.models.io.output import Decoded, numpy_tree, target_name
from foldjet.models.io.runtime import Case, Runtime

if TYPE_CHECKING:
    from collections.abc import Iterator

    from foldjet.data.ccd import CCDDatabase
    from foldjet.models.bucketing import BucketShape
    from foldjet.models.io.request import Request


# --- CPU featurisation that can run ahead of the GPU ---------------------------------
# Featurisation (`featurise.pipeline` + the bond orders) is pure CPU and takes 40-50 %
# of a trunk call on a mid-size target. A staged caller that already knows the next
# trunk_seed calls `prefetch_features` while the GPU works on the current one;
# `_prepare` then takes the finished result instead of featurising itself. The result
# is used only if the payload it was built from is byte-identical to the one
# `_prepare` builds. One featurisation runs at a time (prefetched or not), so a
# prefetch never competes with the GPU thread's own for the CPU.
_FEATURISE_LOCK = threading.Lock()
_PREFETCH: dict[tuple, Any] = {}
_PREFETCH_LOCK = threading.Lock()
#: set by a staged caller; called once per `_prepare`, right after its featurisation
#: (taken from a prefetch or done here) and before the GPU work
ON_FEATURISED: Any = None
# seconds the GPU thread was blocked on a prefetch / featurised on its own
PREFETCH_TIMES: dict[str, float] = {
    "wait": 0.0,
    "featurise_here": 0.0,
}
# how the prefetches were used (a caller can print it)
PREFETCH_STATS: dict[str, int] = {
    "hit": 0,
    "stale": 0,
    "failed": 0,
    "none": 0,
}


def _payload_key(
    payload: dict[str, Any],
    bucketing: bool,  # noqa: FBT001 - private helper, called positionally
    glycan_leaving: str = "drop",
) -> str:
    # a family that featurises glycans its own way does not share the features
    rule = b"" if glycan_leaving == "drop" else glycan_leaving.encode()
    return hashlib.sha1(  # noqa: S324 - a cache key, not a security hash
        json.dumps(payload, sort_keys=True).encode() + bytes([bool(bucketing)]) + rule
    ).hexdigest()


# Features handed over by a DataLoader worker are matched by the CONTENT of the input
# they were made from, not by re-deriving the AF3 payload (`Input.af3()` rewrites every
# MSA as a3m text and costs 0.1-3 s per call on the GPU thread). The payload is a pure
# function of the loaded input (spec + resources), the trunk_seed and the bucketing
# flag, so a signature of those identifies it.
_PROVIDED: dict[str, tuple] = {}


def _spec_signature(target: Any, trunk_seed: int, bucketing: bool) -> str:  # noqa: FBT001 - signature is public API of the worker hand-over
    digest = hashlib.sha1()  # noqa: S324 - a cache key, not a security hash
    digest.update(
        json.dumps(
            target.spec.model_dump(mode="json"), sort_keys=True, default=str
        ).encode()
    )
    for chain in target.chains:
        digest.update(
            repr(
                (
                    chain.kind,
                    chain.sequence,
                    chain.ccds,
                    None if chain.alignment is None else chain.alignment.tokens.shape,
                )
            ).encode()
        )
        if chain.alignment is not None:
            digest.update(
                chain.alignment.tokens[
                    :: max(1, len(chain.alignment.tokens) // 64)
                ].tobytes()
            )  # a sample of the rows: a changed MSA changes the shape or these
    digest.update(repr((int(trunk_seed), bool(bucketing))).encode())
    return digest.hexdigest()


def _featurise(
    fold_input: Any,
    ccd: Any,
    database: Any,
    bucketing: bool,  # noqa: FBT001 - private helper, called positionally
    structural: bool,  # noqa: FBT001 - private helper, called positionally
    verbose: bool,  # noqa: FBT001 - private helper, called positionally
    glycan_leaving: str = "drop",
) -> tuple[list, list, list]:
    """Featurise one input; also the structural-layout captures and the bond orders.

    Returns (examples, captures, orders). ``ccd`` is the input's `ChemComps` (the
    database's records, its glycan sets and the input's user CCD); ``database`` is
    kept for the callers' signature. ``glycan_leaving`` is the family's
    ``DenseSpec.glycan_leaving_atoms``.
    """
    from foldjet.data.features import bond_orders
    from foldjet.data.featurise import pipeline
    from foldjet.models.bucketing import TOKEN_SHAPES

    del database
    with _FEATURISE_LOCK:
        done = pipeline.featurise(
            fold_input,
            ccd,
            buckets=TOKEN_SHAPES if bucketing else None,
            verbose=verbose,
            glycan_leaving=glycan_leaving,
        )
    examples = [item.example for item in done]
    captures = [item.capture for item in done] if structural else []
    orders = [
        bond_orders.ligand_ligand_orders(item.capture["all_tokens"], item.example, ccd)
        for item in done
    ]
    return examples, captures, orders


def _prefetch_job(
    target: Any,
    model: str,
    trunk_seed: int,
    ccd_db: str,
    bucketing: bool,  # noqa: FBT001 - submitted positionally to the executor
) -> tuple[str, tuple, Any]:
    """One prefetch: payload -> fold input -> featurisation.

    Runs in whichever thread or forked process the executor runs it. Module-level so
    it pickles.
    """
    from foldjet.data.ccd import CCDDatabase
    from foldjet.data.featurise.ccd import ChemComps
    from foldjet.data.featurise.query import FoldInput
    from foldjet.models import entry
    from foldjet.modules.dense.spec import SPECS

    payload = target.af3(trunk_seed)
    payload["modelSeeds"] = [trunk_seed]
    fold_input = FoldInput.from_json(json.dumps(payload), json_path=None)
    database = CCDDatabase(ccd_db)
    ccd = ChemComps.from_database(database, fold_input.user_ccd)
    spec = SPECS[entry(model).family or "alphafold3"]
    return (
        _payload_key(payload, bucketing, spec.glycan_leaving_atoms),
        _featurise(
            fold_input,
            ccd,
            database,
            bucketing,
            spec.structural_tokens,
            False,  # noqa: FBT003 - verbose, positional like the other call
            spec.glycan_leaving_atoms,
        ),
        (payload if os.environ.get("FF_PREFETCH_DEBUG") else None),
    )


def prefetch_features(
    executor: Any,
    inputs: Any,
    *,
    model: str,
    trunk_seed: int,
    ccd_db: Any,
    msa_depth: int,
    bucketing: bool = True,
) -> None:
    """Start featurising ``inputs`` for ``trunk_seed`` on ``executor``.

    ``executor`` has ``submit(fn, *args)``: a thread pool or a forked process pool (a
    process pool keeps the work off the GIL the GPU-driving thread needs); the next
    matching `_prepare` collects it.
    """
    from foldjet.data.inputs.build import limit_msa

    # the same cap `prepare_prediction` puts on the input `_prepare` featurises
    target = limit_msa(inputs.target, int(msa_depth))
    slot = (target.spec.name, int(trunk_seed), bool(bucketing))
    with _PREFETCH_LOCK:
        _PREFETCH[slot] = executor.submit(
            _prefetch_job, target, model, int(trunk_seed), str(ccd_db), bool(bucketing)
        )


def _language_features(
    name: str,
    checkpoint: Any,
    tensors: dict[str, Any],
    dtype: Any,
    cache: dict[str, Any] | None = None,
    plan: Any = None,
) -> dict[str, Any]:
    """Run the family's language model, as a pair or as per-token embeddings.

    ``plan`` is the model's backend plan, for the tower's engine modules.
    """
    from foldjet.models.io import language

    common = {
        "aatype": tensors["aatype"],
        "asym_id": tensors["asym_id"],
        "mask": tensors["seq_mask"],
        "dtype": dtype,
        "cache": cache,
    }
    if language.reads_pair(name):
        return {
            "lm_pair": language.pair_representation(
                name,
                checkpoint,
                residue_index=tensors["residue_index"],
                is_protein=tensors["is_protein"].bool(),
                plan=plan,
                **common,
            )
        }
    return {
        "lm_embeddings": language.token_embeddings(
            name, checkpoint, is_protein=tensors["is_protein"].bool(), **common
        )
    }


def _attach_chemistry(example: dict, orders: Any, spec: Any, ccd: Any) -> None:
    """Add what AF3's featurisation drops: bond orders, and chirality if read."""
    from foldjet.data.features import bond_orders, chirality

    example[bond_orders.KEY] = orders
    if spec.atom_chiral_features:
        example.update(chirality.chiral_features(example, ccd))


def _output_tokens(prediction: Any, keep: Any) -> Any:
    """``prediction`` with its per-token confidences at the ``keep`` tokens only."""
    import dataclasses

    import torch

    def select(value: Any, axes: tuple[int, ...]) -> Any:
        if value is None:
            return None
        index = torch.as_tensor(keep, device=value.device)
        for axis in axes:
            value = value.index_select(axis, index)
        return value

    return dataclasses.replace(
        prediction,
        plddt=select(prediction.plddt, (-1,)),
        pae=select(prediction.pae, (-2, -1)),
        pde=select(prediction.pde, (-2, -1)),
    )


def prepare(args: Request, database: CCDDatabase, runtime: Runtime) -> Iterator[Case]:
    """Featurise the request's input and yield one runnable case per trunk seed."""
    yield from _prepare(args, database, runtime)


def _log_checkpoint(model: str, report: Any, *, verbose: bool) -> None:
    """Keep adapter progress optional for library callers."""
    if not verbose:
        return
    if isinstance(report, dict) and "checkpoint" in report:
        # The full report (spec, per-module backends) is in the run's JSON report.
        # The name the user asked for: several models share one family.
        line = f"Loaded {model} weights: {report['checkpoint']}"
    else:
        line = f"Loaded {report}"
    print(line, flush=True)  # noqa: T201 - CLI progress


def _prepare(args: Request, database: CCDDatabase, runtime: Runtime) -> Iterator[Case]:  # noqa: PLR0915, C901, PLR0912 - case tensors stay alive through the decode closure
    import numpy as np
    import torch

    from foldjet.data.featurise.ccd import ChemComps
    from foldjet.data.featurise.layout import compute_gather_idxs, convert, unwrap
    from foldjet.data.featurise.query import FoldInput
    from foldjet.models.io.confidence import from_af3

    if args.input is None:
        message = "The checkpoint adapter requires an input origin path"
        raise ValueError(message)

    from copy import deepcopy

    _tp = time.perf_counter()
    provided = None
    if args.resolved_input is not None:
        with _PREFETCH_LOCK:
            provided = _PROVIDED.pop(
                _spec_signature(
                    args.resolved_input, args.trunk_seed, bool(args.execution.bucketing)
                ),
                None,
            )
    payload: dict[str, Any]
    # a worker featurised exactly this input: no payload, no JSON round trip (specs
    # carry no user CCD)
    if provided is not None:
        import types

        payload = {"name": args.resolved_input.spec.name}  # pyright: ignore[reportOptionalMemberAccess]  # provided implies resolved_input
        fold_input = types.SimpleNamespace(
            rng_seeds=[args.trunk_seed],
            user_ccd=None,
            name=args.resolved_input.spec.name,  # pyright: ignore[reportOptionalMemberAccess]  # provided implies resolved_input
        )
    else:
        payload = (
            args.resolved_input.af3(args.trunk_seed)
            if args.resolved_input is not None
            else deepcopy(args.input_data)
            if args.input_data is not None
            else json.loads(args.input.read_text())
        )
        # Input/feature seed is controlled by the request, including legacy JSON.
        payload["modelSeeds"] = [args.trunk_seed]
        fold_input = FoldInput.from_json(json.dumps(payload), json_path=args.input)
    ccd = ChemComps.from_database(database, fold_input.user_ccd)
    from foldjet.data.features import structural_tokens
    from foldjet.models import entry
    from foldjet.models.bucketing import bucket_af3
    from foldjet.modules.dense.spec import SPECS, spec_for

    # A family that folds on structural tokens needs the AtomLayouts the
    # featurisation keeps to itself, so take them from the one call that
    # already happens rather than featurising a second time. The family is
    # resolved without building the model: nothing here needs the weights yet.
    family = entry(args.model).family
    structural = SPECS[family or "alphafold3"].structural_tokens
    # featurisation takes the glycan rule of the spec the model will be built with
    glycan_leaving = (args.debug.dense_spec_override or {}).get(
        "glycan_leaving_atoms",
        spec_for(family or "alphafold3", args.mode).glycan_leaving_atoms,
    )
    with _PREFETCH_LOCK:
        ahead = (
            _PREFETCH.pop(
                (
                    payload.get("name"),
                    int(args.trunk_seed),
                    bool(args.execution.bucketing),
                ),
                None,
            )
            if provided is None
            else None
        )
    PREFETCH_TIMES["payload_ccd"] = (
        PREFETCH_TIMES.get("payload_ccd", 0.0) + time.perf_counter() - _tp
    )
    _tk = time.perf_counter()
    key = (
        _payload_key(payload, args.execution.bucketing, glycan_leaving)
        if provided is None
        else None
    )
    PREFETCH_TIMES["key"] = PREFETCH_TIMES.get("key", 0.0) + time.perf_counter() - _tk
    featurised = provided
    if provided is not None:
        PREFETCH_STATS["hit"] += 1
    # read only where `ahead` is not None, which binds both below
    ahead_result = ahead_payload = None
    if ahead is not None:
        try:
            _w = time.perf_counter()
            ahead_key, ahead_result, ahead_payload = ahead.result()
            PREFETCH_TIMES["wait"] += time.perf_counter() - _w
        except Exception:  # noqa: BLE001 - a failed prefetch only costs the featurisation it would have saved
            ahead_key = None
            ahead_payload = None
            PREFETCH_STATS["failed"] += 1
        if ahead_key == key:  # the prefetch was built from exactly this payload
            featurised = ahead_result
            PREFETCH_STATS["hit"] += 1
    if ahead is None and provided is None:
        PREFETCH_STATS["none"] += 1
    elif featurised is None and ahead is not None:
        PREFETCH_STATS["stale"] += 1
        if ahead_payload is not None:  # FF_PREFETCH_DEBUG: say what differed
            diff = [
                k
                for k in set(payload) | set(ahead_payload)
                if payload.get(k) != ahead_payload.get(k)
            ]
            for s_i, (a, b) in enumerate(
                zip(payload["sequences"], ahead_payload["sequences"], strict=False)
            ):
                if a != b:
                    diff.append(
                        f"sequences[{s_i}]:"
                        + ",".join(
                            k
                            for k in set(next(iter(a.values())))
                            | set(next(iter(b.values())))
                            if next(iter(a.values())).get(k)
                            != next(iter(b.values())).get(k)
                        )
                    )
            for s_i, (a, b) in enumerate(
                zip(payload["sequences"], ahead_payload["sequences"], strict=False)
            ):
                x, y = next(iter(a.values())), next(iter(b.values()))
                for k in ("unpairedMsa", "pairedMsa"):
                    if x.get(k) != y.get(k):
                        la, lb = x[k].splitlines(), y[k].splitlines()
                        j = next(
                            (
                                n
                                for n, (p, q) in enumerate(zip(la, lb, strict=False))
                                if p != q
                            ),
                            None,
                        )
                        main = la[j][:60] if j is not None else None
                        prefetch = lb[j][:60] if j is not None else None
                        print(  # noqa: T201 - FF_PREFETCH_DEBUG diagnostics
                            f"PREFETCH_STALE_DETAIL seq{s_i} {k}: lines {len(la)} vs "
                            f"{len(lb)}, first diff at line {j}: main={main!r} "
                            f"prefetch={prefetch!r}",
                            flush=True,
                        )
            print(  # noqa: T201 - FF_PREFETCH_DEBUG diagnostics
                f"PREFETCH_STALE {payload.get('name')} seed={args.trunk_seed}: "
                f"differs in {diff}",
                flush=True,
            )
    if featurised is None:
        _f = time.perf_counter()
        featurised = _featurise(
            fold_input,
            ccd,
            database,
            bool(args.execution.bucketing),
            structural,
            args.verbose,
            glycan_leaving,
        )
        PREFETCH_TIMES["featurise_here"] += time.perf_counter() - _f
    examples, captures, orders = featurised
    _tq = time.perf_counter()
    # the caller's cue to start the next trunk_seed's featurisation: the CPU is free
    # again, the GPU is about to be busy
    if ON_FEATURISED is not None:
        # the depth the caller must cap the next input at, as `prepare_prediction`
        # capped this one
        ON_FEATURISED(args.msa_depth)
    dtype = torch.float32 if args.precision == "fp32" else torch.bfloat16
    model = runtime.load_model()

    runtime.bind(model)

    _log_checkpoint(args.model, model.foldjet_load_report, verbose=args.verbose)
    from foldjet.data.features import dense_conventions

    for example_index, (seed, raw_example) in enumerate(
        zip(fold_input.rng_seeds, examples, strict=True)
    ):
        example = dense_conventions.apply(
            raw_example, model.spec, getattr(args, "ref_conformers", "ccd")
        )
        _attach_chemistry(example, orders[example_index], model.spec, ccd)
        bucket_shape = None
        if args.execution.bucketing:
            example, bucket_shape = bucket_af3(example)
            evoformer: Any = model.evoformer
            evoformer.foldjet_msa_bucketing = True
            # the MSA row draw happens before the (graphed) evoformer call, see
            # Evoformer.sample_msa
            evoformer.foldjet_msa_presampled = True
        if model.spec.structural_tokens:
            # The structural tokens join the bucketed residues; the engine's token DiT
            # serves only a
            # multiple of 128 tokens, so a bucketed run pads them to the residue
            # bucket's own granularity.
            example = structural_tokens.attach(
                example,
                captures[example_index],
                pad_multiple=128 if args.execution.bucketing else 32,
                random_seed=int(seed),
            )
        example = dense_conventions.apply_after_bucketing(example, model.spec)
        start = time.monotonic()
        tensors = {
            k: _to_device(k, v, runtime.device)
            for k, v in example.items()
            if isinstance(v, np.ndarray) and v.dtype.kind in "biuf"
        }
        tensors["deletion_mean"] = tensors["deletion_mean"].float()

        if model.spec.language_model is not None:
            # Most of this family's token stream; absent, the fold still runs
            # and is merely much worse, so a missing tower is an error. Some
            # families read the tower as one embedding per token and some as a
            # pair, which is a different graph rather than a different setting.
            tensors.update(
                _language_features(
                    model.spec.language_model,
                    args.checkpoint,
                    tensors,
                    dtype,
                    runtime.language_models,
                    getattr(model, "foldjet_backend_plan", None),
                )
            )

        constraint = getattr(
            getattr(args.resolved_input, "spec", None), "distance_constraint", None
        )
        if constraint is not None:
            # OpenDDE-v2's trained constraint embedder: its pair feature, resolved
            # on the (bucketed) residue tokens of this example
            if not model.spec.distance_constraint_channels:
                message = (
                    f"{args.model} has no distance-constraint embedder: remove "
                    "distance_constraint from the input (only opendde-v2 reads it)"
                )
                raise ValueError(message)
            from foldjet.data.features import distance_constraint

            tensors["distance_constraint"] = distance_constraint.build(
                tensors, constraint
            ).to(runtime.device)

        from foldjet.models.io.images import input_images

        image_inputs = input_images(example, args.output.image_names, gap_id=31)

        def decode(
            result: dict[str, Any],
            _measurements: dict[str, float],
            *,
            bucket_shape: BucketShape | None = bucket_shape,
            example: dict[str, Any] = example,
            seed: int = seed,
            start: float = start,
            tensors: dict[str, torch.Tensor] = tensors,
            image_inputs: dict[str, Any] = image_inputs,
        ) -> Decoded:
            # The optional full distogram is only used for its PNG.
            cpu = numpy_tree(
                {key: value for key, value in result.items() if key != "distogram"}
            )
            positions = cpu["diffusion_samples"]["atom_positions"]
            if not np.isfinite(positions).all():
                msg = "non-finite AF3 coordinates"
                raise FloatingPointError(msg)
            gather = compute_gather_idxs(
                source_layout=unwrap(example["token_atoms_layout"]),
                target_layout=unwrap(example["flat_output_layout"]),
            )
            if not np.all(gather.gather_mask):
                msg = "the output contains unmapped atoms"
                raise ValueError(msg)
            coords = convert(gather, positions, layout_axes=(-3, -2))
            plddt = convert(gather, cpu["predicted_lddt"], layout_axes=(-2, -1))
            empty = unwrap(example["empty_output_struc"])
            name = target_name(fold_input.name)
            canonical = from_af3(
                result,
                torch.from_numpy(coords),
                tensors["pred_dense_atom_mask"],
                asym_id=torch.from_numpy(np.asarray(example["asym_id"])),
                token_mask=torch.from_numpy(np.asarray(example["seq_mask"])),
            )
            from dataclasses import replace

            n_tokens = int(np.asarray(example["seq_mask"]).sum())
            canonical = replace(
                canonical,
                plddt=None
                if canonical.plddt is None
                else canonical.plddt[..., :n_tokens],
                pae=None
                if canonical.pae is None
                else canonical.pae[..., :n_tokens, :n_tokens],
                pde=None
                if canonical.pde is None
                else canonical.pde[..., :n_tokens, :n_tokens],
            )
            atoms = np.asarray(example["pred_dense_atom_mask"])[:n_tokens].any(-1)
            if not atoms.all():
                # A token without a predicted atom (a masked leaving atom's, see
                # DenseSpec.glycan_leaving_atoms) is a network token, not an output
                # one: pTM and ipTM counted it, as the release does; the per-token
                # outputs follow the structure's tokens.
                canonical = _output_tokens(canonical, np.flatnonzero(atoms))
            cifs = _sample_cifs(empty, coords, plddt)
            arrays = dict(
                coordinates=coords,
                plddt=plddt,
                **{k: v for k, v in cpu.items() if isinstance(v, np.ndarray)},
            )
            report = {
                "ccd": database.describe(),
                "buckets": None if bucket_shape is None else vars(bucket_shape),
                "trunk_seed": seed,
                "diffusion_seed": args.diffusion_seed,
                "recycles": args.recycles,
                "trunk_passes": model.num_recycles,
                "samples_per_denoiser_call": model.num_samples,
                "steps": args.steps,
                "samples": args.samples,
                "checkpoint": model.foldjet_load_report,
                "elapsed_seconds": time.monotonic() - start,
                "mean_plddt": float(plddt.mean()),
                # Whether this fold's coin put its recycles under MC dropout.
                "recycle_dropout_applied": getattr(
                    model, "recycle_dropout_applied", False
                ),
                "confidence_fields": [
                    k for k, v in cpu.items() if isinstance(v, np.ndarray)
                ],
            }
            logits = result.get("distogram", {}).get("logits")
            return Decoded(
                f"{name}-seed{seed}",
                canonical,
                cifs,
                report,
                arrays=arrays,
                image_inputs=image_inputs,
                image_distogram=None
                if logits is None
                else logits[:n_tokens, :n_tokens],
            )

        # no_grad, not inference_mode: the engine caches its pair bias across solver
        # steps by tensor version, which an inference tensor does not have.
        PREFETCH_TIMES["after_features"] = (
            PREFETCH_TIMES.get("after_features", 0.0) + time.perf_counter() - _tq
        )  # conventions, chemistry, bucket padding, tensors to device
        yield Case(
            lambda tensors=tensors: model(tensors),
            decode,
            inference_mode=False,
            run_trunk=lambda tensors=tensors: model.run_trunk(tensors),
            sample_diffusion=model.sample_diffusion,
        )


def install_msa_feature_cache(max_entries: int = 24) -> None:
    """Memoise the MSA row extraction (`featurise.msa.extract_features`) by content.

    It is a pure function of (the MSA sequences, the polymer type) and the dominant CPU
    cost of featurising a target with deep MSAs (a few seconds for 20k-row chains). One
    featurisation calls it several times with the same MSA, and every trunk_seed of a
    target calls it again with the same MSA. Returned arrays are copies, so nothing
    downstream can alter a cached entry. Call before forking featuriser processes so
    they inherit it.
    """
    import collections

    from foldjet.data.featurise import msa

    if getattr(msa.extract_features, "_ff_cached", False):
        return
    original = msa.extract_features
    cache: collections.OrderedDict = collections.OrderedDict()
    lock = threading.Lock()

    def cached(sequences: Any, chain_type: str) -> tuple:
        digest = hashlib.blake2b(digest_size=16)
        for sequence in sequences:
            digest.update(sequence.encode())
            digest.update(b"\n")
        key = (digest.digest(), chain_type, len(sequences))
        with lock:
            hit = cache.get(key)
            if hit is not None:
                cache.move_to_end(key)
        if hit is None:
            hit = original(sequences, chain_type)
            with lock:
                cache[key] = hit
                while len(cache) > max_entries:
                    cache.popitem(last=False)
        return hit[0].copy(), hit[1].copy()

    cached._ff_cached = True  # type: ignore[attr-defined]  # noqa: SLF001 - our own marker attribute on the patch
    msa.extract_features = cached


def provide_features(slot: tuple, key: str, result: tuple) -> None:
    """Hand `_prepare` an already featurised input (e.g. from a DataLoader worker).

    It is used only if its payload key matches.
    """
    from concurrent.futures import Future

    done: Future = Future()
    done.set_result((key, result, None))
    with _PREFETCH_LOCK:
        _PREFETCH[slot] = done


def _to_device(key: str, value: Any, device: Any) -> Any:
    """One feature array as the model's tensor, without making the host wait.

    A ``:input_shape`` (a gather's static source shape, read back as Python ints)
    stays on the host, as training keeps it: on the device every read is a sync. The
    rest is copied from pinned memory, asynchronously: a pageable copy waits for all
    the device's queued work (the previous fold's sampler), and the GPU then idles
    while this fold's inputs are still being prepared.
    """
    import numpy as np
    import torch

    tensor = torch.from_numpy(np.ascontiguousarray(value))
    if key.endswith(":input_shape"):
        return tensor
    if torch.device(device).type != "cuda":
        return tensor.to(device)
    return tensor.pin_memory().to(device, non_blocking=True)


def _sample_cif(job: tuple[Any, Any, Any]) -> str:
    """One sample's mmCIF: the empty output structure with its coordinates and pLDDT."""
    import numpy as np

    empty, xyz, b_factor = job
    if isinstance(empty, bytes):  # from a pool: pickled once per decode
        empty = pickle.loads(empty)  # noqa: S301 - our own process's bytes
    return empty.with_atoms(
        atom_x=xyz[:, 0],
        atom_y=xyz[:, 1],
        atom_z=xyz[:, 2],
        atom_b_factor=np.asarray(b_factor),
        atom_occupancy=np.ones(len(xyz)),
    ).to_mmcif()


def _sample_cifs(empty: Any, coords: Any, plddt: Any) -> list[str]:
    """Every sample's mmCIF, on the ranking executor when one is set.

    The text is the same either way. Writing it is pure Python: on a decode thread it
    holds the GIL that the GPU thread needs to launch the next fold's trunk, so a
    caller that ranks on a process pool (`eval.ranking.set_executor`: the batch worker,
    ``foldjet scaling``, ``predict``) writes the text there too.
    """
    from foldjet.eval import ranking

    executor = ranking.executor()
    if executor is None or len(coords) < 2:  # noqa: PLR2004 - one sample stays here
        return [_sample_cif((empty, xyz, plddt[i])) for i, xyz in enumerate(coords)]
    blob = pickle.dumps(empty, protocol=pickle.HIGHEST_PROTOCOL)
    jobs = [(blob, xyz, plddt[i]) for i, xyz in enumerate(coords)]
    return list(executor.map(_sample_cif, jobs))


def provide_features_by_signature(signature: str, result: tuple) -> None:
    """Hand `_prepare` features built from the input with this `_spec_signature`.

    The features are a DataLoader worker's; `_prepare` recomputes the signature of its
    own input and takes them only on a match, without building the AF3 payload at all.
    """
    with _PREFETCH_LOCK:
        _PROVIDED[signature] = result
