"""Unit tests for shared design DataLoader and Lightning host helpers."""

from __future__ import annotations

import types

import pytest
import torch

from foldjet.design import dataloader as dl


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

        def __iter__(self):  # noqa: ANN204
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
