"""RFD4-Proteina training data: upstream's pipeline with less CPU work per example.

The data loader workers, not the GPU, set the pace of a graph training step: one
batch of four crops takes about half a second of one CPU core. Two upstream steps
take most of it, and these are replaced here by ones with the same results:

* the structure parse: upstream's file loaders carry a parse ``cache_dir`` but leave
  ``save_to_cache`` / ``load_from_cache`` off, so every example parses its mmCIF again
  (about half the time). With a cache directory configured, both are switched on
  (``FOLDJET_PARSE_CACHE=0``: upstream's setting). The cache holds the parse result
  only; cropping, noise and every later transform still run per example.
* hydra's target policy walks every loaded module for each transform result (a sixth of
  the time with the full environment imported); the namespaces are collected once.
* the batch invariant checks: one ``np.unique`` per residue and annotation (about
  200 000 calls per batch, a fifth of the time). The same test, every value of a
  segment equal to its first, is one comparison over the whole array.

The patches are made before the workers start: forked workers inherit them. The
training process itself runs torch's CPU ops on one thread (``FOLDJET_MAIN_THREADS``):
its idle intra-op pool otherwise spins on the cores the workers need.
"""
# ruff: noqa: PLC0415 - the upstream package is optional

from __future__ import annotations

import contextlib
import os
from typing import TYPE_CHECKING

import numpy as np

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
    if not isinstance(equal, np.ndarray) or equal.shape != segment.shape or equal.dtype != bool:
        return None
    if np.issubdtype(values.dtype, np.floating) or np.issubdtype(values.dtype, np.complexfloating):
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
    if (lengths <= 0).any() or not isinstance(values, np.ndarray) or values.dtype != bool or values.ndim != 1:
        return None
    return np.logical_or.reduceat(values[starts[0] : starts[-1]], starts[:-1] - starts[0])


def _fast_segment_wise(upstream: Callable, one_value: Callable) -> Callable:
    def apply_segment_wise(starts, data, function, axis=None):  # noqa: ANN001, ANN202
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

    def is_loaded_module_namespace(value) -> bool:  # noqa: ANN001
        if type(value) is not dict:
            return False
        modules = tuple(sys.modules.values())
        if state[0] != len(modules):
            spaces = [vars(m) for m in modules if hasattr(m, "__dict__")]
            state[:] = [len(modules), frozenset(map(id, spaces)), spaces]
        return id(value) in state[1] and upstream(value)

    return is_loaded_module_namespace


def _skipping_failed(upstream: Callable, failures: int = 2) -> Callable:
    """The fallback wrapper of atomworks datasets, without retrying an index that always fails.

    A few examples of a dataset fail every time they are drawn (a crop with no atoms left);
    upstream pays the whole attempt, then falls back to the next index. Each loader worker
    remembers the indices that failed ``failures`` times and never succeeded, and tries the
    next index straight away: the same index the fallback would have used. The last index
    of a draw is always tried. ``FOLDJET_SKIP_FAILED=0``: upstream's behaviour.
    """
    import logging

    log = logging.getLogger("datasets")
    failed: dict = {}
    worked: set = set()

    def getitem(self, idxs):  # noqa: ANN001, ANN202
        errors: list = []
        ids: list = []
        order = list(enumerate(idxs))
        for position, (i, idx) in enumerate(order):
            key = (i == 0, idx)
            if position < len(order) - 1 and failed.get(key, 0) >= failures and key not in worked:
                continue
            dataset = self.dataset if i == 0 else self.fallback_dataset
            try:
                item = dataset[idx]
            except (KeyboardInterrupt, StopIteration):
                raise
            except Exception as error:  # noqa: BLE001 - upstream's own catch
                failed[key] = failed.get(key, 0) + 1
                errors.append(error)
                ids.append(f" ({dataset.idx_to_id(idx)})" if hasattr(dataset, "idx_to_id") else "")
                log.error("(%s): Error (%s) at index %s.%s", "Primary dataset" if i == 0 else f"Fallback {i}", error, idx, ids[-1])
                continue
            worked.add(key)
            return item
        msg = f"All attempts failed for indices {idxs}. See error_list for details."
        raise RuntimeError(msg) from ExceptionGroup("All fallback attempts failed", errors)

    return getitem


def _sampled_validation(upstream: Callable, every: int, first: int = 256) -> Callable:
    """Upstream's batch invariant check on every ``every``-th example of a worker (after its first ``first``).

    The check only raises or warns; it never changes an example (a fifth of a worker's time).
    Opt-in: ``FOLDJET_VALIDATE_EVERY=N``; the default checks every example.
    """
    count = [0]

    def forward(self, data):  # noqa: ANN001, ANN202
        count[0] += 1
        if count[0] > first and count[0] % every:
            return data
        return upstream(self, data)

    return forward


def _cached_parse(resolve: Callable) -> Callable:
    def resolve_parse_config(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        config = resolve(*args, **kwargs)
        if config.cache_dir and not (config.save_to_cache or config.load_from_cache):
            config = config.replace(save_to_cache=True, load_from_cache=True)
        return config

    return resolve_parse_config


@contextlib.contextmanager
def fast_data_pipeline() -> Iterator[None]:
    """Upstream's training data with the two replacements of the module docstring.

    ``FOLDJET_FAST_DATA=0``: upstream's pipeline unchanged.
    """
    if os.environ.get("FOLDJET_FAST_DATA") == "0":
        yield
        return
    import torch

    # The training process's own CPU work is small (host features, batch hand-over), but each
    # torch CPU op wakes the intra-op pool: one OpenMP thread per core, which then spins and
    # takes the cores from the loader workers (8 cores, 7 workers: 180 ms steps instead of 65)
    threads = torch.get_num_threads()
    torch.set_num_threads(max(1, int(os.environ.get("FOLDJET_MAIN_THREADS", "1"))))
    restore: list = []
    try:
        from rfproteina.transforms import invariants
    except ImportError:
        invariants = None
    if invariants is not None and hasattr(invariants, "_segment_has_one_value"):
        restore.append((invariants, "apply_segment_wise", invariants.apply_segment_wise))
        invariants.apply_segment_wise = _fast_segment_wise(
            invariants.apply_segment_wise, invariants._segment_has_one_value  # noqa: SLF001
        )
    if os.environ.get("FOLDJET_PARSE_CACHE") != "0":
        try:
            from atomworks.ml.datasets.loaders import cif
        except ImportError:
            cif = None
        if cif is not None and hasattr(cif, "_resolve_parse_config"):
            restore.append((cif, "_resolve_parse_config", cif._resolve_parse_config))  # noqa: SLF001
            cif._resolve_parse_config = _cached_parse(cif._resolve_parse_config)  # noqa: SLF001
    if os.environ.get("FOLDJET_HYDRA_POLICY_CACHE") != "0":
        try:
            from hydra._internal import target_policy
        except ImportError:
            target_policy = None
        if target_policy is not None and hasattr(target_policy, "_is_loaded_module_namespace"):
            restore.append((target_policy, "_is_loaded_module_namespace", target_policy._is_loaded_module_namespace))  # noqa: SLF001
            target_policy._is_loaded_module_namespace = _cached_namespaces(target_policy._is_loaded_module_namespace)  # noqa: SLF001
    every = int(os.environ.get("FOLDJET_VALIDATE_EVERY", "1"))
    if every > 1 and invariants is not None and hasattr(invariants, "ValidateBatchInvariants"):
        check = invariants.ValidateBatchInvariants
        restore.append((check, "forward", check.forward))
        check.forward = _sampled_validation(check.forward, every)
    if os.environ.get("FOLDJET_SKIP_FAILED") != "0":
        try:
            from atomworks.ml.datasets import concat_dataset
        except ImportError:
            concat_dataset = None
        wrapper = getattr(concat_dataset, "FallbackDatasetWrapper", None)  # noqa: E501
        if wrapper is not None:
            restore.append((wrapper, "__getitem__", wrapper.__getitem__))
            wrapper.__getitem__ = _skipping_failed(wrapper.__getitem__)
    try:
        yield
    finally:
        for owner, name, value in reversed(restore):
            setattr(owner, name, value)
        torch.set_num_threads(threads)
