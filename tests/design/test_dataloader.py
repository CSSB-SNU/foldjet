"""Unit tests for shared design DataLoader and Lightning host helpers."""

from __future__ import annotations

import types

import pytest
import torch

from foldjet.models.design.shared import dataloader as dl


def test_configure_loader_applies_fork_unpinned_and_prefetch() -> None:
    ds = torch.utils.data.TensorDataset(torch.arange(8))
    loader = torch.utils.data.DataLoader(
        ds, batch_size=2, num_workers=0, pin_memory=True
    )
    dl.configure_loader(
        loader,
        num_workers=2,
        prefetch_factor=4,
        fork=True,
        unpinned=True,
        seed_run=42,
        loader_ordinal=1,
    )
    assert loader.num_workers == 2
    assert loader.prefetch_factor == 4
    assert loader.multiprocessing_context.get_start_method() == dl.FORK_CONTEXT
    assert loader.pin_memory is False
    assert loader.worker_init_fn is not None
    assert loader.generator is not None


def test_file_system_sharing_restores_previous_strategy() -> None:
    before = torch.multiprocessing.get_sharing_strategy()
    with dl.file_system_sharing():
        if "file_system" in torch.multiprocessing.get_all_sharing_strategies():
            assert torch.multiprocessing.get_sharing_strategy() == "file_system"
    assert torch.multiprocessing.get_sharing_strategy() == before


def test_unpinned_loader_factory_overrides_pin_memory() -> None:
    seen: dict[str, object] = {}

    def fake_loader(*args: object, **kwargs: object) -> dict[str, object]:
        seen.update(kwargs)
        return dict(kwargs)

    wrapped = dl.unpinned_loader_factory(fake_loader)
    out = wrapped(pin_memory=True, num_workers=2)
    assert out["pin_memory"] is False
    assert seen["num_workers"] == 2


def test_side_stream_prefetch_delegates_len_and_attrs() -> None:
    source = types.SimpleNamespace(dataset=[1, 2, 3], batch_size=1)

    class _Sized:
        dataset = source.dataset
        batch_size = 1

        def __len__(self) -> int:
            return 3

        def __iter__(self):
            return iter(range(3))

    pref = dl.SideStreamPrefetch(_Sized(), lambda x: x, device=torch.device("cpu"))
    assert len(pref) == 3
    assert pref.batch_size == 1
    assert pref.dataset == [1, 2, 3]


def test_deferred_lightning_logging_cpu_noop_restores() -> None:
    pytest.importorskip("lightning.pytorch")
    from lightning.pytorch.trainer.connectors.logger_connector.logger_connector import (
        _LoggerConnector,
    )

    orig_log = _LoggerConnector.log_metrics
    orig_epoch = _LoggerConnector.update_train_epoch_metrics
    with dl.deferred_lightning_logging():
        assert _LoggerConnector.log_metrics is not orig_log
        assert _LoggerConnector.update_train_epoch_metrics is not orig_epoch
    assert _LoggerConnector.log_metrics is orig_log
    assert _LoggerConnector.update_train_epoch_metrics is orig_epoch


def test_configured_loader_factory_sets_fork_only_with_workers() -> None:
    factory = dl.configured_loader_factory(torch.utils.data.DataLoader)
    l0 = factory([1, 2, 3], num_workers=0, pin_memory=True)
    assert l0.pin_memory is False
    assert l0.multiprocessing_context is None
    l2 = factory(
        [1, 2, 3], num_workers=2, pin_memory=True, multiprocessing_context="spawn"
    )
    assert l2.pin_memory is False
    assert l2.multiprocessing_context.get_start_method() == dl.FORK_CONTEXT


def test_parsed_structure_cache_copies_on_read_and_evicts(tmp_path) -> None:
    p1 = tmp_path / "a.cif"
    p2 = tmp_path / "b.cif"
    p1.write_text("data_a\n")
    p2.write_text("data_b\n")
    cache = dl.ParsedStructureCache(max_entries=1)
    calls = 0

    def parse() -> list[int]:
        nonlocal calls
        calls += 1
        return [1, 2, 3]

    v1 = cache.get_or_parse(p1, "cfg", parse, list.copy)
    v1.append(99)
    v2 = cache.get_or_parse(p1, "cfg", parse, list.copy)
    assert v2 == [1, 2, 3]
    assert calls == 1
    assert cache.hits == 1
    cache.get_or_parse(p2, "cfg", parse, list.copy)
    assert calls == 2
    cache.get_or_parse(p1, "cfg", parse, list.copy)
    assert calls == 3


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="side-stream transfers need a card"
)
@pytest.mark.parametrize("threaded", [False, True])
def test_side_stream_prefetch_keeps_order_and_values(threaded: bool) -> None:
    source = [{"x": torch.full((4,), float(i))} for i in range(9)]
    pref = dl.SideStreamPrefetch(
        source, lambda b: {"x": b["x"].to("cuda")}, maxsize=2, threaded=threaded
    )
    got = [float(b["x"][0]) for b in pref]
    assert got == [float(i) for i in range(9)]
