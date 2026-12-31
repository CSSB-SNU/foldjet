"""RFD4-Proteina training data: upstream's pipeline with less CPU work per example.

The data loader workers, not the GPU, set the pace of a graph training step: one
batch of four crops takes about half a second of one CPU core. Two upstream steps
take most of it, and these are replaced here by ones with the same results:

* the structure parse: upstream's file loaders carry a parse ``cache_dir`` but leave
  ``save_to_cache`` / ``load_from_cache`` off, so every example parses its mmCIF again
  (about half the time). With a cache directory configured, both are switched on
  (``design.rfd4.parse_cache=0``: upstream's setting). The cache holds the parse result
  only; cropping, noise and every later transform still run per example.
* hydra's target policy walks every loaded module for each transform result (a sixth of
  the time with the full environment imported); the namespaces are collected once.
* the batch invariant checks: one ``np.unique`` per residue and annotation (about
  200 000 calls per batch, a fifth of the time). The same test, every value of a
  segment equal to its first, is one comparison over the whole array.

The patches are made before the workers start: forked workers inherit them. The
training process itself runs torch's CPU ops on one thread (``design.rfd4.main_threads``):
its idle intra-op pool otherwise spins on the cores the workers need.
"""

from __future__ import annotations

import contextlib
import os
from typing import TYPE_CHECKING

import numpy as np

from foldjet.config import get_config

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


def segments_uniform(starts: np.ndarray, values: np.ndarray) -> np.ndarray | None:
    """Per segment ``[starts[i], starts[i + 1])``: whether all its values are equal.

    Equal as upstream's ``_segment_has_one_value``: ``np.unique(segment).size <= 1``
    for one value per entry (NaNs count as one value), all entries equal to the first
    (NaN equal to NaN) for vector values. None where the vectorized form does not
    apply (an empty segment, values without elementwise equality): ask upstream then.
    """
    starts = np.asarray(starts)
    lengths = np.diff(starts)
    if lengths.size == 0:
        return np.zeros(0, dtype=bool)
    if (lengths <= 0).any() or not isinstance(values, np.ndarray):
        return None
    segment = values[starts[0] : starts[-1]]
    first = np.repeat(values[starts[:-1]], lengths, axis=0)
    with np.errstate(invalid="ignore"):
        equal = segment == first
    if (
        not isinstance(equal, np.ndarray)
        or equal.shape != segment.shape
        or equal.dtype != bool
    ):
        return None
    if np.issubdtype(values.dtype, np.floating) or np.issubdtype(
        values.dtype, np.complexfloating
    ):
        equal |= np.isnan(segment) & np.isnan(first)
    if equal.ndim > 1:
        equal = equal.reshape(equal.shape[0], -1).all(axis=1)
    return np.logical_and.reduceat(equal, starts[:-1] - starts[0])


def _segments_any(starts: np.ndarray, values: np.ndarray) -> np.ndarray | None:
    """``np.any`` per segment of a boolean vector; None where that does not apply."""
    starts = np.asarray(starts)
    lengths = np.diff(starts)
    if lengths.size == 0:
        return np.zeros(0, dtype=bool)
    if (
        (lengths <= 0).any()
        or not isinstance(values, np.ndarray)
        or values.dtype != bool
        or values.ndim != 1
    ):
        return None
    return np.logical_or.reduceat(
        values[starts[0] : starts[-1]], starts[:-1] - starts[0]
    )


def _fast_segment_wise(upstream: Callable, one_value: Callable) -> Callable:
    def apply_segment_wise(starts, data, function, axis=None):
        if axis is None:
            fast = None
            if function is one_value:
                fast = segments_uniform(starts, data)
            elif function is np.any:
                fast = _segments_any(starts, data)
            if fast is not None:
                return fast
        return upstream(starts, data, function, axis)

    return apply_segment_wise


def _cached_namespaces(upstream: Callable) -> Callable:
    """Hydra's "is this dict a loaded module's namespace" without a walk over ``sys.modules``.

    Hydra's target policy asks it of every result of every transform call (three times
    each, ~2 ms per call with thousands of modules loaded: a sixth of a worker's time).
    The namespaces are collected once per set of loaded modules; the dicts are kept alive
    so that an id cannot be reused. The answer is the same as the walk's.
    """
    import sys

    state: list = [-1, frozenset(), []]

    def is_loaded_module_namespace(value) -> bool:
        if type(value) is not dict:
            return False
        modules = tuple(sys.modules.values())
        if state[0] != len(modules):
            spaces = [vars(m) for m in modules if hasattr(m, "__dict__")]
            state[:] = [len(modules), frozenset(map(id, spaces)), spaces]
        return id(value) in state[1] and upstream(value)

    return is_loaded_module_namespace


def _cached_examples(directory: str, variants: int) -> Callable:
    """The fallback wrapper of atomworks datasets, drawing from an on-disk pool of examples.

    Opt-in (``design.rfd4.example_cache=<directory>``, ``design.rfd4.example_variants=K``, default 4).
    A draw is the sampler's tuple of indices (the primary one, then its fallbacks). Its
    variant ``v`` is a function of the tuple only, and the example for ``(index, v)`` is
    built once, under a seed that is a function of ``(index, v)`` only, and stored. A later
    draw of the same index and variant reads the file: no parse, crop, unindex, feature or
    validation work, and the very same example. Each index thus has ``K`` crops/noise
    draws rather than a new one each time; that is what the cache trades for the loader's
    time, and why it is off by default.

    An index that fails (a crop with no atoms left) fails for its ``(index, v)`` under that
    seed, every time: the failure is stored as a marker next to the examples, and a draw
    meeting it moves on to its next index at once, as upstream's fallback does after the
    attempt. Which examples a run sees is thereby a function of the sampler's draws, not
    of the worker or the history that handled them.

    The directory is keyed by what the pool depends on: this module's version, the
    preprocessing sources' sizes and times, the dataset sizes and ends, and ``K``.
    ``design.rfd4.example_verify=N``: the first ``N`` hits of each worker are also rebuilt and
    compared byte for byte (``CACHE VERIFY`` lines).
    """
    import hashlib
    import logging
    import zlib
    from pathlib import Path

    import torch

    from foldjet.runtime.utils import seed as seeding

    log = logging.getLogger("datasets")
    verify = [get_config().design.rfd4.example_verify, 0, 0]  # left to check, ok, bad
    keyed: dict = {}

    def folder(self) -> Path:
        if "dir" not in keyed:
            digest = hashlib.sha256(b"foldjet-example-cache-1")
            try:
                import rfproteina

                for source in sorted(Path(rfproteina.__file__).parent.rglob("*.py")):
                    stat = source.stat()
                    digest.update(
                        f"{source.name}{stat.st_size}{int(stat.st_mtime)}".encode()
                    )
            except ImportError:
                pass
            for dataset in (self.dataset, self.fallback_dataset):
                size = len(dataset)
                ends = (
                    [dataset.idx_to_id(i) for i in (0, size - 1)]
                    if hasattr(dataset, "idx_to_id") and size
                    else []
                )
                digest.update(f"{size}{ends}".encode())
            digest.update(str(variants).encode())
            path = Path(directory).expanduser() / digest.hexdigest()[:16]
            path.mkdir(parents=True, exist_ok=True)
            keyed["dir"] = path
        return keyed["dir"]

    def _diff(a, b, path: str = "item"):
        """The path of the first difference between two examples (None: identical, bit for bit)."""
        import dataclasses

        import numpy as np

        if type(a) is not type(b):
            return f"{path}: {type(a).__name__} vs {type(b).__name__}"
        if isinstance(a, torch.Tensor):
            same = (
                a.shape == b.shape
                and a.dtype == b.dtype
                and (
                    a.cpu()
                    .view(torch.uint8)
                    .flatten()
                    .equal(b.cpu().view(torch.uint8).flatten())
                    if a.numel()
                    else True
                )
            )
            return None if same else f"{path}: tensor {tuple(a.shape)} {a.dtype}"
        if isinstance(a, np.ndarray):
            same = (
                a.shape == b.shape
                and a.dtype == b.dtype
                and (
                    a.tobytes() == b.tobytes()
                    if a.dtype != object
                    else all(
                        _diff(x, y, path) is None
                        for x, y in zip(a.flat, b.flat, strict=True)
                    )
                )
            )
            return None if same else f"{path}: array {a.shape} {a.dtype}"
        if isinstance(a, dict):
            if a.keys() != b.keys():
                return f"{path}: keys {set(a) ^ set(b)}"
            for key in a:
                found = _diff(a[key], b[key], f"{path}[{key!r}]")
                if found:
                    return found
            return None
        if isinstance(a, list | tuple):
            if len(a) != len(b):
                return f"{path}: length"
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                found = _diff(x, y, f"{path}[{i}]")
                if found:
                    return found
            return None
        if dataclasses.is_dataclass(a):
            for field in dataclasses.fields(a):
                found = _diff(
                    getattr(a, field.name),
                    getattr(b, field.name),
                    f"{path}.{field.name}",
                )
                if found:
                    return found
            return None
        if hasattr(a, "get_annotation_categories") and hasattr(
            a, "coord"
        ):  # a biotite atom array
            for name in ("coord", *a.get_annotation_categories()):
                found = _diff(getattr(a, name), getattr(b, name), f"{path}.{name}")
                if found:
                    return found
            return None
        try:
            return None if a == b else f"{path}: {type(a).__name__} differs"
        except (ValueError, TypeError):
            return f"{path}: {type(a).__name__} not comparable"

    def build(dataset, index: int, primary: bool, variant: int):
        with seeding.cpu_seed_context(
            seeding.derive(0, "rfd4-example", int(primary), index, variant)
        ):
            return dataset[index]

    def getitem(self, idxs):
        if not keyed.get("told"):
            keyed["told"] = True
            print(f"EXAMPLE CACHE getitem in pid {os.getpid()}", flush=True)
        variant = zlib.crc32(repr(tuple(idxs)).encode()) % variants
        errors: list = []
        for i, idx in enumerate(idxs):
            primary = i == 0
            dataset = self.dataset if primary else self.fallback_dataset
            stem = folder(self) / f"{int(primary)}_{idx}_{variant}"
            hit, miss = stem.with_suffix(".pkl"), stem.with_suffix(".fail")
            try:
                if miss.exists():
                    raise RuntimeError(miss.read_text())
                if hit.exists():
                    item = torch.load(hit, weights_only=False)
                    if verify[0] > 0:
                        verify[0] -= 1
                        found = _diff(build(dataset, idx, primary, variant), item)
                        same = found is None
                        verify[1 if same else 2] += 1
                        print(
                            f"CACHE VERIFY index {idx} variant {variant}: {'identical' if same else 'MISMATCH ' + str(found)} (ok {verify[1]}, bad {verify[2]})",
                            flush=True,
                        )
                    return item
                try:
                    item = build(dataset, idx, primary, variant)
                except (KeyboardInterrupt, StopIteration):
                    raise
                except Exception as error:
                    miss.write_text(f"{type(error).__name__}: {error}")
                    raise
                temporary = stem.with_suffix(f".tmp{os.getpid()}")
                torch.save(item, temporary)
                temporary.replace(hit)
                return item
            except (KeyboardInterrupt, StopIteration):
                raise
            except Exception as error:
                errors.append(error)
                log.exception(
                    "(%s): error at index %s.",
                    "Primary dataset" if primary else f"Fallback {i}",
                    idx,
                )
        msg = f"All attempts failed for indices {idxs}. See error_list for details."
        raise RuntimeError(msg) from ExceptionGroup(
            "All fallback attempts failed", errors
        )

    return getitem


def _sampled_validation(upstream: Callable, every: int, first: int = 16) -> Callable:
    """Upstream's batch invariant check on every ``every``-th example of a worker (after its first ``first``).

    The check only raises or warns; it never changes an example (a fifth of a worker's time).
    Opt-in: ``design.rfd4.validate_every=N``; the default checks every example.
    """
    count = [0]

    def forward(self, data):
        count[0] += 1
        if count[0] > first and count[0] % every:
            return data
        return upstream(self, data)

    return forward


def _cached_parse(resolve: Callable) -> Callable:
    def resolve_parse_config(*args, **kwargs):
        config = resolve(*args, **kwargs)
        if config.cache_dir and not (config.save_to_cache or config.load_from_cache):
            config = config.replace(save_to_cache=True, load_from_cache=True)
        return config

    return resolve_parse_config


def _fast_deepcopy_for_unindexing(orig_deepcopy: Callable) -> Callable:
    """Use native ``AtomArray.copy()`` instead of Python ``copy.deepcopy``."""

    def fast_deepcopy(obj, memo=None):
        if (
            memo is None
            and hasattr(obj, "coord")
            and hasattr(obj, "copy")
            and hasattr(obj, "array_length")
        ):
            return obj.copy()
        return orig_deepcopy(obj, memo)

    return fast_deepcopy


def _dedup_chirality_pack(orig_pack: Callable, chirality_mod: object) -> Callable:
    """Avoid running ``identify_stereogenic_centers`` twice per ``_pack_chirality_frames`` call.

    Upstream calls ``identify_stereogenic_centers(atom_array)`` once directly for
    tetrahedral vertices and a second time inside ``_iter_idealized_chiral_features``
    on the exact same ``atom_array``.
    """
    orig_identify = chirality_mod.identify_stereogenic_centers  # type: ignore[attr-defined]
    active: list[tuple[int, int, list] | None] = [None]

    def cached_identify(atom_array):
        if (
            "atomize" in atom_array.get_annotation_categories()
            and not atom_array.atomize.any()
        ):
            return []
        slot = active[0]
        key = (id(atom_array), atom_array.array_length())
        if slot is not None and slot[0] == key[0] and slot[1] == key[1]:
            return slot[2]
        result = list(orig_identify(atom_array))
        if slot is not None:
            active[0] = (key[0], key[1], result)
        return result

    def wrapped_pack(*args, **kwargs):
        prev = active[0]
        active[0] = (-1, -1, [])
        try:
            return orig_pack(*args, **kwargs)
        finally:
            active[0] = prev

    return cached_identify, wrapped_pack


def _fast_seq_prob_check(invariants_mod: object) -> Callable:
    """``check_sequence_probability_conditioning_violations`` without 56x ``get_residue_starts``."""
    as_aap = invariants_mod.as_atom_array_plus  # type: ignore[attr-defined]
    get_starts = invariants_mod.get_residue_starts  # type: ignore[attr-defined]
    seq_conds = invariants_mod.SEQUENCE_PROBABILITY_CONDITIONS  # type: ignore[attr-defined]
    c_seq = invariants_mod.C_SEQ  # type: ignore[attr-defined]
    violation_cls = invariants_mod.InvariantViolation  # type: ignore[attr-defined]
    ensure_ann = invariants_mod.ensure_annotations  # type: ignore[attr-defined]
    std_aa = invariants_mod.STANDARD_AA  # type: ignore[attr-defined]
    std_rna = invariants_mod.STANDARD_RNA  # type: ignore[attr-defined]
    std_dna = invariants_mod.STANDARD_DNA  # type: ignore[attr-defined]
    std_poly = list(invariants_mod.STANDARD_POLYMER_RESIDUES)  # type: ignore[attr-defined]

    def check(aa):
        aap = as_aap(aa)
        bounds = get_starts(aap, add_exclusive_stop=True)
        residue_starts = bounds[:-1]
        lengths = np.diff(bounds)
        n_residues = len(residue_starts)
        probabilities = np.zeros((n_residues, len(seq_conds)), dtype=np.float32)
        specified = np.zeros_like(probabilities, dtype=bool)
        violations: list = []

        for channel, condition in enumerate(seq_conds):
            if not condition.has_annotation(aap):
                continue
            atom_probabilities = condition.annotation(aap, default="raise")
            atom_mask = condition.mask(aap, default="raise")
            res_mask = atom_mask[residue_starts]
            expected_mask = np.repeat(res_mask, lengths)
            if (atom_mask != expected_mask).any():
                n_nonuniform_masks = int(
                    np.logical_or.reduceat(
                        atom_mask != expected_mask, residue_starts
                    ).sum()
                )
                violations.append(
                    violation_cls(
                        check="sequence_probability_nonuniform_residue_mask",
                        message=f"{condition.name} has a nonuniform mask in {n_nonuniform_masks} residue(s)",
                        count=n_nonuniform_masks,
                    )
                )
            res_prob = atom_probabilities[residue_starts]
            expected_values = np.repeat(res_prob, lengths)
            inconsistent = atom_mask & ~np.isclose(
                atom_probabilities, expected_values, equal_nan=True
            )
            if inconsistent.any():
                n_nonuniform_values = int(
                    np.maximum.reduceat(inconsistent, residue_starts).sum()
                )
                violations.append(
                    violation_cls(
                        check="sequence_probability_nonuniform_residue_value",
                        message=f"{condition.name} has nonuniform values in {n_nonuniform_values} residue(s)",
                        count=n_nonuniform_values,
                    )
                )
            probabilities[:, channel] = res_prob
            specified[:, channel] = res_mask

        seq_conditioned = c_seq.mask(aap, default="generate")[residue_starts]
        if not specified.any() and not seq_conditioned.any():
            return violations

        finite = np.isfinite(probabilities)
        n_nonfinite = int((specified & ~finite).sum())
        if n_nonfinite:
            violations.append(
                violation_cls(
                    check="sequence_probability_nonfinite",
                    message=f"{n_nonfinite} specified sequence probability value(s) are not finite",
                    count=n_nonfinite,
                )
            )
        out_of_range = (
            specified & finite & ((probabilities < 0.0) | (probabilities > 1.0))
        )
        n_out_of_range = int(out_of_range.sum())
        if n_out_of_range:
            violations.append(
                violation_cls(
                    check="sequence_probability_out_of_range",
                    message=f"{n_out_of_range} specified sequence probability value(s) fall outside [0, 1]",
                    count=n_out_of_range,
                )
            )
        ensure_ann(
            aap,
            "is_standard_unknown_or_masked_aa",
            "is_standard_unknown_or_masked_rna",
            "is_standard_unknown_or_masked_dna",
        )
        compatibility_by_token = {
            token: residue_mask
            for tokens, residue_mask in (
                (std_aa, aap.is_standard_unknown_or_masked_aa[residue_starts]),
                (std_rna, aap.is_standard_unknown_or_masked_rna[residue_starts]),
                (std_dna, aap.is_standard_unknown_or_masked_dna[residue_starts]),
            )
            for token in tokens
        }
        compatible = np.column_stack(
            [compatibility_by_token[condition.token_name] for condition in seq_conds]
        )
        wrong_token_type = specified & finite & (probabilities > 0.0) & ~compatible
        n_wrong_token_type = int(wrong_token_type.sum())
        if n_wrong_token_type:
            violations.append(
                violation_cls(
                    check="sequence_probability_wrong_token_type",
                    message=(
                        f"{n_wrong_token_type} positive sequence probability value(s) target identities "
                        "from a different polymer type"
                    ),
                    count=n_wrong_token_type,
                )
            )
        specified_mass = np.where(specified & finite, probabilities, 0.0).sum(axis=-1)
        exceeds_one = specified_mass > 1.0 + 1e-6
        n_exceeds_one = int(exceeds_one.sum())
        if n_exceeds_one:
            violations.append(
                violation_cls(
                    check="sequence_probability_sum_exceeds_one",
                    message=f"specified sequence probabilities sum above 1 on {n_exceeds_one} residue(s)",
                    count=n_exceeds_one,
                )
            )
        fully_specified = compatible.any(axis=-1) & (specified | ~compatible).all(
            axis=-1
        )
        sequence_targets = c_seq.annotation(aap, default="generate")[residue_starts]
        noncanonical_exact = seq_conditioned & ~np.isin(sequence_targets, std_poly)
        missing_mass = (
            fully_specified & ~noncanonical_exact & (specified_mass < 1.0 - 1e-6)
        )
        n_missing_mass = int(missing_mass.sum())
        if n_missing_mass:
            violations.append(
                violation_cls(
                    check="sequence_probability_sum_below_one",
                    message=f"fully specified sequence probabilities sum below 1 on {n_missing_mass} residue(s)",
                    count=n_missing_mass,
                )
            )
        incomplete = seq_conditioned & ~specified.all(axis=-1)
        n_incomplete = int(incomplete.sum())
        if n_incomplete:
            violations.append(
                violation_cls(
                    check="sequence_probability_incomplete_for_c_seq",
                    message=(
                        f"{n_incomplete} C_SEQ-conditioned residue(s) do not have all canonical-polymer "
                        "probabilities explicitly specified"
                    ),
                    count=n_incomplete,
                )
            )
        expected = np.zeros_like(probabilities)
        for channel, condition in enumerate(seq_conds):
            expected[:, channel] = sequence_targets == condition.token_name
        conflicts = (
            seq_conditioned[:, None] & specified & ~np.isclose(probabilities, expected)
        )
        n_conflicting = int(conflicts.any(axis=-1).sum())
        if n_conflicting:
            violations.append(
                violation_cls(
                    check="sequence_probability_conflicts_with_c_seq",
                    message=f"{n_conflicting} residue(s) have sequence probabilities that conflict with C_SEQ",
                    count=n_conflicting,
                )
            )
        return violations

    return check


#: Tensor keys read by AutoEncoder (encoder, decoder, supervision mask, losses).
_AE_TRAIN_KEYS: frozenset[str] = frozenset(
    {
        "atom37_mask",
        "canonical_polymer_ordering",
        "chain_iid",
        "charge",
        "condition_sequence_1_residue",
        "coord_cond_mask",
        "coords",
        "element",
        "ground_truth_element",
        "incident_bond_type_counts",
        "is_in_context_conditioning",
        "is_resolved_mask",
        "loss_weight",
        "molecule_entity_id",
        "molecule_iid",
        "residue_type",
        "supports_local_latent",
        "tok_idx",
        "token_bond_path_length",
        "token_type",
    }
)


def _fast_pad_and_stack(
    orig_pad_and_stack: Callable,
    proteina_cls: type,
    specs: dict,
    padded_cls: type,
    batch_recursive: Callable,
    *,
    allowed_keys: frozenset[str] | None = None,
) -> Callable:
    """Direct batch allocation for ``ProteinaDataSample`` without per-item ``F.pad`` + ``torch.stack``."""
    import torch

    spec_meta: dict[str, tuple[torch.dtype, object, tuple[str, ...]]] = {
        k: (dtype, default_val, tuple(dim_str.split()))
        for k, (dtype, default_val, dim_str) in specs.items()
    }

    def pad_and_stack(self):
        samples = self.data_samples
        if not samples or type(samples[0]) is not proteina_cls:
            return orig_pad_and_stack(self)
        max_lengths = self.get_max_lengths()
        padding_masks = self.get_padding_masks(max_lengths)
        batch_size = len(samples)
        # Filter to allowed_keys only for training batches where atom_array was dropped
        filter_keys = (
            allowed_keys
            if allowed_keys is not None and all(s.atom_array is None for s in samples)
            else None
        )
        all_keys: set[str] = set()
        for s in samples:
            all_keys.update(s.tensors.keys())
        if filter_keys is not None:
            all_keys &= filter_keys
            spec_keys = sorted(all_keys | (filter_keys & specs.keys()))
        else:
            spec_keys = sorted(all_keys | specs.keys())

        stacked_tensors: dict[str, torch.Tensor] = {}
        for name in spec_keys:
            meta = spec_meta.get(name)
            if meta is not None:
                dtype, default_val, dims = meta
                shape = (
                    batch_size,
                    *(int(d) if d.isdigit() else max_lengths.get(d, 0) for d in dims),
                )
                out = torch.full(shape, default_val, dtype=dtype)
                for b, s in enumerate(samples):
                    t = s.tensors.get(name)
                    if t is None:
                        continue
                    if t.ndim == 0:
                        out[b] = t
                    elif t.ndim == 1:
                        out[b, : t.shape[0]] = t
                    elif t.ndim == 2:
                        out[b, : t.shape[0], : t.shape[1]] = t
                    elif t.ndim == 3:
                        out[b, : t.shape[0], : t.shape[1], : t.shape[2]] = t
                    else:
                        slices = (b, *(slice(0, sz) for sz in t.shape))
                        out[slices] = t
                stacked_tensors[name] = out
            else:
                present = [s.tensors.get(name) for s in samples]
                first = next((t for t in present if t is not None), None)
                if first is None:
                    continue
                if first.ndim == 0:
                    stacked_tensors[name] = torch.stack(present, dim=0)
                else:
                    pv = False if first.dtype == torch.bool else 0
                    max_i = max_lengths.get("I", first.shape[0])
                    out = torch.full(
                        (batch_size, max_i, *first.shape[1:]), pv, dtype=first.dtype
                    )
                    for b, t in enumerate(present):
                        if t is not None:
                            out[b, : t.shape[0]] = t
                    stacked_tensors[name] = out

        stacked_sample = proteina_cls(
            example_id=[s.example_id for s in samples],
            tensors=stacked_tensors,
            atom_array=[s.atom_array for s in samples],
            task=batch_recursive([s.task for s in samples]),
            metrics_tags=[s.metrics_tags for s in samples],
            extra_info=batch_recursive([s.extra_info for s in samples]),
            specification=[s.specification for s in samples],
            dataset_name=[s.dataset_name for s in samples],
        )
        return padded_cls(data_samples=stacked_sample, padding_masks=padding_masks)

    return pad_and_stack


#: Deterministic pre-crop transforms that commute with RandomRotationTransform.
_DETERMINISTIC_PREFIX_NAMES: frozenset[str] = frozenset(
    {
        "AddSrcComponentAnnotation",
        "AddData",
        "RemoveKeys",
        "RemoveHydrogens",
        "RemoveTerminalOxygen",
        "RemoveNucleicAcidTerminalOxygen",
        "FilterToSpecifiedPNUnits",
        "RemoveUnresolvedPNUnits",
        "HandleUndesiredResTokens",
        "RemovePolymersWithTooFewResolvedResidues",
        "SetOccToZeroOnBfactor",
        "ValidateNonEmptyStructure",
        "AddGlobalAtomIdAnnotation",
        "AnnotateCovalentModifications",
    }
)


def _copy_prefix_val(v: object) -> object:
    if hasattr(v, "coord") and hasattr(v, "copy") and hasattr(v, "array_length"):
        return v.copy()
    if isinstance(v, np.ndarray):
        return v.copy()
    if isinstance(v, dict):
        return {k: _copy_prefix_val(val) for k, val in v.items()}
    if isinstance(v, list):
        return [_copy_prefix_val(item) for item in v]
    if isinstance(v, set):
        return set(v)
    return v


def _copy_prefix_data(data: dict) -> dict:
    """Copy a cached pre-crop data dict so downstream in-place transforms never mutate the cache."""
    out = type(data)({k: _copy_prefix_val(v) for k, v in data.items()})
    hist = getattr(data, "__transform_history__", None)
    if hist is not None:
        out.__transform_history__ = list(hist)
    return out


def _cached_prefix_getitem(
    orig_getitem: Callable, *, max_entries: int = 512
) -> Callable:
    """Cache loader + deterministic pre-crop filtering (stages 0..14) per worker process.

    ``RandomRotationTransform`` commutes with all deterministic filtering stages and is
    applied freshly on every cache hit to the smaller filtered ``AtomArray``. Deterministic
    filtering failures (e.g. empty structures after filtering) are cached too so fallback
    retries do not re-filter huge structures on every sample.
    """
    import collections

    cache: collections.OrderedDict[tuple[int, int], tuple[bool, object]] = (
        collections.OrderedDict()
    )
    split_cache: dict[int, tuple[list, list, list] | None] = {}

    def _split(transform: object) -> tuple[list, list, list] | None:
        tid = id(transform)
        if tid in split_cache:
            return split_cache[tid]
        transforms = getattr(transform, "transforms", None)
        if not transforms:
            split_cache[tid] = None
            return None
        det: list = []
        rot: list = []
        split_idx = len(transforms)
        for i, tr in enumerate(transforms):
            name = type(tr).__name__
            if name in _DETERMINISTIC_PREFIX_NAMES:
                det.append(tr)
            elif name == "RandomRotationTransform":
                rot.append(tr)
            else:
                split_idx = i
                break
        if len(det) < 4:
            split_cache[tid] = None
            return None
        res = (det, rot, list(transforms[split_idx:]))
        split_cache[tid] = res
        return res

    def getitem(self, idx: int):
        parts = _split(self.transform)
        if parts is None:
            return orig_getitem(self, idx)
        det, rot, rest = parts
        key = (id(self), int(idx))
        entry = cache.get(key)
        if entry is not None:
            cache.move_to_end(key)
            ok, payload = entry
            if not ok:
                raise ValueError(str(payload))
            data = _copy_prefix_data(payload)  # type: ignore[arg-type]
        else:
            row = self.data.iloc[idx]
            example_id = self.idx_to_id(idx)
            data = self.loader(row)
            if isinstance(data, dict) and "example_id" not in data:
                data["example_id"] = example_id
            stage = None
            try:
                for stage in det:
                    data = stage(data)
            except KeyboardInterrupt:
                raise
            except Exception as err:
                msg = f"Transforms failed at stage `{type(stage).__name__}`: {err}"
                if isinstance(data, dict) and "example_id" in data:
                    msg += f"\nFailure occurred for example ID: {data['example_id']}."
                cache[key] = (False, msg)
                while len(cache) > max_entries:
                    cache.popitem(last=False)
                err.args = (msg,)
                raise
            cache[key] = (True, _copy_prefix_data(data))
            while len(cache) > max_entries:
                cache.popitem(last=False)

        stage = None
        try:
            for stage in rot:
                data = stage(data)
            for stage in rest:
                data = stage(data)
        except KeyboardInterrupt:
            raise
        except Exception as err:
            msg = f"Transforms failed at stage `{type(stage).__name__}`: {err}"
            if isinstance(data, dict) and "example_id" in data:
                msg += f"\nFailure occurred for example ID: {data['example_id']}."
            err.args = (msg,)
            raise
        return data

    return getitem


@contextlib.contextmanager
def fast_data_pipeline(*, ae_only: bool = False) -> Iterator[None]:
    """Upstream's training data with the two replacements of the module docstring.

    ``design.rfd4.fast_data=0``: upstream's pipeline unchanged.
    """
    rfd4_cfg = get_config().design.rfd4
    if not rfd4_cfg.fast_data:
        yield
        return
    import torch

    # The training process's own CPU work is small (host features, batch hand-over), but each
    # torch CPU op wakes the intra-op pool: one OpenMP thread per core, which then spins and
    # takes the cores from the loader workers (8 cores, 7 workers: 180 ms steps instead of 65)
    threads = torch.get_num_threads()
    torch.set_num_threads(max(1, rfd4_cfg.main_threads))
    restore: list = []
    try:
        from rfproteina.transforms import invariants
    except ImportError:
        invariants = None
    if invariants is not None and hasattr(invariants, "_segment_has_one_value"):
        restore.append(
            (invariants, "apply_segment_wise", invariants.apply_segment_wise)
        )
        invariants.apply_segment_wise = _fast_segment_wise(
            invariants.apply_segment_wise,
            invariants._segment_has_one_value,
        )
    if invariants is not None and hasattr(
        invariants, "check_sequence_probability_conditioning_violations"
    ):
        restore.append(
            (
                invariants,
                "check_sequence_probability_conditioning_violations",
                invariants.check_sequence_probability_conditioning_violations,
            )
        )
        invariants.check_sequence_probability_conditioning_violations = (
            (lambda aa: []) if ae_only else _fast_seq_prob_check(invariants)
        )
    try:
        from rfproteina.transforms import chirality_feature
    except ImportError:
        chirality_feature = None
    if (
        chirality_feature is not None
        and ae_only
        and hasattr(chirality_feature, "AddChiralityFeature")
    ):
        restore.append(
            (
                chirality_feature.AddChiralityFeature,
                "forward",
                chirality_feature.AddChiralityFeature.forward,
            )
        )
        chirality_feature.AddChiralityFeature.forward = lambda self, data: data
    elif chirality_feature is not None and hasattr(
        chirality_feature, "_pack_chirality_frames"
    ):
        cached_id, wrapped_pack = _dedup_chirality_pack(
            chirality_feature._pack_chirality_frames,
            chirality_feature,
        )
        restore.append(
            (
                chirality_feature,
                "identify_stereogenic_centers",
                chirality_feature.identify_stereogenic_centers,
            )
        )
        restore.append(
            (
                chirality_feature,
                "_pack_chirality_frames",
                chirality_feature._pack_chirality_frames,
            )
        )
        chirality_feature.identify_stereogenic_centers = cached_id
        chirality_feature._pack_chirality_frames = wrapped_pack
    if ae_only:
        try:
            from rfproteina.datapipes import pipeline as rfd4_pipeline
        except ImportError:
            rfd4_pipeline = None
        if rfd4_pipeline is not None:
            for cls_name in (
                "CanonicalizeSequenceProbabilityConditions",
                "FeaturizeNucleicAcidSecondaryStructure",
                "DropoutCoordinationBonds",
                "DropoutAromaticFlag",
            ):
                cls = getattr(rfd4_pipeline, cls_name, None)
                if cls is not None and hasattr(cls, "forward"):
                    restore.append((cls, "forward", cls.forward))
                    cls.forward = lambda self, data: data
                    if hasattr(cls, "check_input"):
                        restore.append((cls, "check_input", cls.check_input))
                        cls.check_input = lambda self, data: None
    try:
        from rfproteina.datapipes.schema import base as schema_base
        from rfproteina.datapipes.schema import proteina as schema_proteina
    except ImportError:
        schema_base = schema_proteina = None
    if schema_base is not None and schema_proteina is not None:
        restore.append(
            (
                schema_base.BatchedDataSample,
                "pad_and_stack",
                schema_base.BatchedDataSample.pad_and_stack,
            )
        )
        schema_base.BatchedDataSample.pad_and_stack = _fast_pad_and_stack(
            schema_base.BatchedDataSample.pad_and_stack,
            schema_proteina.ProteinaDataSample,
            schema_proteina.SPECS,
            schema_base.PaddedBatchedDataSample,
            schema_base.batch_dataclass_recursive,
            allowed_keys=_AE_TRAIN_KEYS if ae_only else None,
        )
    try:
        from rfproteina.transforms import unindexing
    except ImportError:
        unindexing = None
    if unindexing is not None and hasattr(unindexing, "copy"):
        import types

        fake_copy = types.SimpleNamespace(
            deepcopy=_fast_deepcopy_for_unindexing(unindexing.copy.deepcopy)
        )
        restore.append((unindexing, "copy", unindexing.copy))
        unindexing.copy = fake_copy
    if unindexing is not None and hasattr(unindexing, "UnindexFlaggedTokens"):
        u_cls = unindexing.UnindexFlaggedTokens
        orig_u_fwd = u_cls.forward
        c_idx = unindexing.C_IDX
        check_idx_grp = unindexing._check_index_group_consistency
        add_tok_id = unindexing.add_global_token_id_annotation
        add_atom_id = unindexing.add_global_atom_id_annotation

        def _fast_unindex_forward(self, data: dict) -> dict:
            atom_array = data["atom_array"]
            is_unindexed = ~c_idx.mask(atom_array, default="generate")
            if not is_unindexed.any():
                if "feats" not in data:
                    data["feats"] = {}
                check_idx_grp(atom_array)
                n_atoms = atom_array.array_length()
                atom_array.set_annotation(
                    "is_unindexed_source", np.zeros(n_atoms, dtype=bool)
                )
                atom_array.set_annotation(
                    "insertion_source_idx", np.full(n_atoms, -1, dtype=np.int32)
                )
                atom_array = add_tok_id(atom_array)
                atom_array = add_atom_id(atom_array)
                data["atom_array"] = atom_array
                return data
            return orig_u_fwd(self, data)

        restore.append((u_cls, "forward", orig_u_fwd))
        u_cls.forward = _fast_unindex_forward
    from foldjet.data.structure import aw_datasets
    from foldjet.models.design.shared import dataloader as _dl

    try:
        from rfproteina.utils import datasets as rfd4_datasets
    except ImportError:
        rfd4_datasets = None
    if rfd4_datasets is not None and hasattr(rfd4_datasets, "DataLoader"):
        restore.append((rfd4_datasets, "DataLoader", rfd4_datasets.DataLoader))
        rfd4_datasets.DataLoader = _dl.configured_loader_factory(
            rfd4_datasets.DataLoader, cpu_prefetch=True
        )

    if rfd4_cfg.parse_cache and hasattr(aw_datasets, "_resolve_parse_config"):
        restore.append(
            (aw_datasets, "_resolve_parse_config", aw_datasets._resolve_parse_config)
        )
        aw_datasets._resolve_parse_config = _cached_parse(
            aw_datasets._resolve_parse_config
        )
    if rfd4_cfg.parse_cache and hasattr(aw_datasets, "PandasDataset"):
        restore.append(
            (
                aw_datasets.PandasDataset,
                "__getitem__",
                aw_datasets.PandasDataset.__getitem__,
            )
        )
        aw_datasets.PandasDataset.__getitem__ = _cached_prefix_getitem(
            aw_datasets.PandasDataset.__getitem__
        )
    try:
        from hydra._internal import target_policy
    except ImportError:
        target_policy = None
    if target_policy is not None and hasattr(
        target_policy, "_is_loaded_module_namespace"
    ):
        restore.append(
            (
                target_policy,
                "_is_loaded_module_namespace",
                target_policy._is_loaded_module_namespace,
            )
        )
        target_policy._is_loaded_module_namespace = _cached_namespaces(
            target_policy._is_loaded_module_namespace
        )
    every = rfd4_cfg.validate_every
    if (
        every > 1
        and invariants is not None
        and hasattr(invariants, "ValidateBatchInvariants")
    ):
        check = invariants.ValidateBatchInvariants
        restore.append((check, "forward", check.forward))
        check.forward = _sampled_validation(check.forward, every)
    cache = str(rfd4_cfg.example_cache) if rfd4_cfg.example_cache is not None else None
    if cache:
        wrapper = aw_datasets.FallbackDatasetWrapper
        restore.append((wrapper, "__getitem__", wrapper.__getitem__))
        print(f"EXAMPLE CACHE on: {cache}", flush=True)
        wrapper.__getitem__ = _cached_examples(cache, max(1, rfd4_cfg.example_variants))
    try:
        with _dl.file_system_sharing():
            yield
    finally:
        for owner, name, value in reversed(restore):
            setattr(owner, name, value)
        torch.set_num_threads(threads)
