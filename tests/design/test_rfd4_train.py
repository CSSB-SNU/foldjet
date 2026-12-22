"""RFD4 training: the command line, and (with data) the loss curve of each trunk mode."""

import csv
import os
import subprocess
import sys

import pytest

rfd4_train = pytest.importorskip("foldjet.design.rfd4.train")

WEIGHTS = os.environ.get("FOLDJET_RFD4_WEIGHTS")
#: a directory that holds upstream's ``test_dataset/``
DATA = os.environ.get("FOLDJET_RFD4_DATA")


def test_arguments_name_the_weights_and_let_overrides_win(tmp_path):
    argv = rfd4_train.arguments(
        tmp_path / "w",
        tmp_path / "out",
        experiment=rfd4_train.TUTORIAL,
        overrides=["opt.lr=0.0"],
    )
    assert argv[0] == "rfd4-train"
    assert f"experiment={rfd4_train.TUTORIAL}" in argv
    assert argv[-1] == "opt.lr=0.0"


def test_arguments_place_one_process_per_gpu(tmp_path):
    one = rfd4_train.arguments(tmp_path / "w", tmp_path / "out")
    four = rfd4_train.arguments(tmp_path / "w", tmp_path / "out", gpus=4)
    assert "+single=true" in one
    assert "opt.dist_strategy=auto" in one
    assert "+single=true" not in four
    assert {"opt.dist_strategy=ddp", "hardware.ngpus_per_node_=4", "hardware.nnodes_=1"} <= set(four)


def test_recipes_keep_the_papers_global_batch(tmp_path):
    weights, out, init = tmp_path / "w", tmp_path / "out", tmp_path / "pre.ckpt"
    pre = rfd4_train.arguments(weights, out, recipe="pretrain", gpus=4)
    assert "experiment=sota" in pre
    assert "opt.accumulate_grad_batches=128" in pre  # 512 = 1 x 4 x 128
    assert {"hf_ckpt_path=null", "pretrain_ckpt_path=null"} <= set(pre)
    autoencoder = weights / "ae_checkpoints" / "rfd4_proteina_ae-ema.ckpt"
    assert f"autoencoder_ckpt_path='{autoencoder.resolve()}'" in pre
    # the paper's 320,000 updates: upstream's configs leave the run unbounded
    assert {"opt.steps_per_epoch=2000", "opt.max_epochs=160"} <= set(pre)
    # the batch the accumulation counts on
    assert {"dataloaders.batch_size=4", "training.exploration_k=4"} <= set(pre)
    fine = rfd4_train.arguments(
        weights, out, recipe="finetune", init=init, gpus=8, nodes=2
    )
    assert "experiment=sota_finetune" in fine
    assert "opt.accumulate_grad_batches=16" in fine  # 256 = 1 x 16 x 16
    assert f"pretrain_ckpt_path='{init.resolve()}'" in fine
    assert {"hardware.ngpus_per_node_=8", "hardware.nnodes_=2"} <= set(fine)
    assert {"opt.steps_per_epoch=1000", "opt.max_epochs=60"} <= set(fine)  # 60,000
    # the paper's four rows of crop 384 fit an 80 GB card only with recomputed pair
    # updates; one row fits as upstream has it, and keeps upstream's setting
    assert "nn.checkpointing=low" in fine
    assert not any(a.startswith("nn.checkpointing") for a in pre)
    one_row = rfd4_train.arguments(
        weights,
        out,
        recipe="finetune",
        init=init,
        overrides=["dataloaders.batch_size=1", "training.exploration_k=1"],
    )
    assert not any(a.startswith("nn.checkpointing") for a in one_row)
    assert rfd4_train._batch_rows(["dataloaders.batch_size=2"]) == 2
    assert rfd4_train._batch_rows([]) == 4
    # the paper's counts, as they are written in the paper
    assert [batch for _, batch, _ in rfd4_train.RECIPES.values()] == [512, 256]
    assert [n for _, _, n in rfd4_train.RECIPES.values()] == [320_000, 60_000]
    one = rfd4_train.arguments(weights, out, recipe="pretrain")
    assert "opt.accumulate_grad_batches=512" in one
    assert "+single=true" in one
    with pytest.raises(ValueError, match="init"):
        rfd4_train.arguments(weights, out, recipe="finetune")
    with pytest.raises(ValueError, match="init"):
        rfd4_train.arguments(weights, out, recipe="pretrain", init=init)
    with pytest.raises(ValueError, match="split"):
        rfd4_train.arguments(weights, out, recipe="pretrain", gpus=3)


def test_lora_adapter_reaches_the_tied_engine_layer():
    """The engine reads a projection's weight directly: the adapter must be in it."""
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    rfd4 = pytest.importorskip("foldjet.design.rfd4")

    class Attention(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.to_qkv = torch.nn.Linear(8, 24)
            self.other = torch.nn.Linear(8, 8)

    torch.manual_seed(0)
    source, target = Attention(), Attention()
    config = peft.LoraConfig(r=4, lora_alpha=8.0, target_modules=["to_qkv"])
    source.requires_grad_(False)
    peft.inject_adapter_in_model(config, source)
    with torch.no_grad():  # B starts at zero: make the adapter count
        source.to_qkv.lora_B["default"].weight.normal_()
    target.load_state_dict(rfd4.base_state_dict(source))
    assert rfd4.tie_parameters(target, source) == 4
    assert rfd4.attach_lora(target, source) == 1
    x = torch.randn(5, 8)
    expected = source.to_qkv(x)
    torch.testing.assert_close(target.to_qkv(x), expected, rtol=1e-4, atol=1e-4)
    # as the engine's kernels take it: the weight tensor itself
    got = torch.nn.functional.linear(x, target.to_qkv.weight, target.to_qkv.bias)
    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-4)
    a, b = source.to_qkv.lora_A["default"].weight, source.to_qkv.lora_B["default"].weight
    want = torch.autograd.grad(expected.square().sum(), (a, b))
    have = torch.autograd.grad(got.square().sum(), (a, b))
    for w, h in zip(want, have, strict=True):
        torch.testing.assert_close(h, w, rtol=1e-4, atol=1e-4)
    assert not target.to_qkv.parametrizations.weight.original.requires_grad


def _ranks(rank, world, port, results):  # a spawned rank
    import torch
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    torch.manual_seed(rank)  # different initial weights on each rank
    model = torch.nn.Sequential(torch.nn.Linear(6, 5), torch.nn.Linear(5, 3, bias=False)).cuda()
    model[0].weight.grad = torch.full_like(model[0].weight, float(rank + 1))
    model[0].bias.grad = torch.arange(5.0, device="cuda") * (rank + 1)
    # model[1].weight: no gradient on any rank
    rfd4_train._broadcast_parameters(model)
    old = rfd4_train._BUCKET
    rfd4_train._BUCKET = 64  # several buckets
    try:
        rfd4_train._all_reduce_gradients(model)
    finally:
        rfd4_train._BUCKET = old
    results[rank] = [t.detach().cpu() for t in model.parameters()] + [p.grad.cpu() for p in model.parameters()]
    dist.destroy_process_group()


def test_ranks_start_equal_and_average_their_gradients():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA tensors")
    import socket

    mp = torch.multiprocessing.get_context("spawn")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    world = 2
    results = mp.Manager().dict()
    procs = [mp.Process(target=_ranks, args=(r, world, port, results)) for r in range(world)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(120)
        assert p.exitcode == 0
    a, b = results[0], results[1]
    for x, y in zip(a, b, strict=True):
        assert torch.equal(x, y)  # rank 0's weights everywhere, the same averaged gradients
    grads = a[3:]
    assert torch.equal(grads[0], torch.full_like(grads[0], 1.5))  # (1 + 2) / 2
    assert torch.equal(grads[1], torch.arange(5.0) * 1.5)
    assert torch.equal(grads[2], torch.zeros_like(grads[2]))  # none anywhere -> zeros


def test_cached_average_update_matches_torch():
    torch = pytest.importorskip("torch")
    from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.BatchNorm1d(3))
    mine, theirs = (
        AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.9), use_buffers=True)
        for _ in range(2)
    )
    for _ in range(4):
        model(torch.randn(5, 4))
        with torch.no_grad():
            for parameter in model.parameters():
                parameter += torch.randn_like(parameter)
        rfd4_train._update_average(mine, model)
        theirs.update_parameters(model)
    assert mine.n_averaged == theirs.n_averaged == 4
    for a, b in zip(
        mine.module.state_dict().values(),
        theirs.module.state_dict().values(),
        strict=True,
    ):
        assert torch.equal(a, b)


def test_a_checkpoint_with_adapters_is_refused_as_the_finetune_start(tmp_path):
    """The released flow checkpoint is the fine-tuned model: upstream would fail on it
    minutes in, in hundreds of key errors."""
    torch = pytest.importorskip("torch")
    plain, adapted = tmp_path / "pre.ckpt", tmp_path / "done.ckpt"
    torch.save({"state_dict": {"nn.a.to_qkv.weight": torch.zeros(2, 2)}}, plain)
    torch.save(
        {
            "state_dict": {
                "nn.a.to_qkv.base_layer.weight": torch.zeros(2, 2),
                "nn.a.to_qkv.lora_A.default.weight": torch.zeros(1, 2),
            }
        },
        adapted,
    )
    rfd4_train.check_pretrain_checkpoint(plain)  # a pretrained checkpoint passes
    with pytest.raises(ValueError, match="already holds LoRA adapters"):
        rfd4_train.check_pretrain_checkpoint(adapted)


def test_one_norm_finds_a_nan_but_not_an_overflow():
    torch = pytest.importorskip("torch")
    clean = [torch.ones(3), torch.full((2, 2), 1e30)]
    assert not rfd4_train._has_nan(clean)
    assert rfd4_train._has_nan([*clean, torch.tensor([1.0, float("nan")])])


def _losses(out, *options, overrides=(), logged=True):
    """Run a short training and return its logged step losses.

    ``logged`` off: upstream's own logging and checkpointing (``nolog`` turns both off),
    for a run whose checkpoint is the result; nothing is returned.
    """
    command = [
        *(sys.executable, "-m", "foldjet.cli", "design", "train"),
        *("--weights", WEIGHTS, "--data", DATA, "--out", str(out), *options),
    ]
    fixed = (
        (
            "++nolog=true",
            "++log.log_every_n_steps=1",
            "opt.steps_per_epoch=5",
            "opt.max_epochs=1",
            # fixed weights: every mode then sees the same model at every step
            "opt.lr=0.0",
        )
        if logged
        else ()
    )
    for override in (
        "++opt.limit_val_batches=0",
        "++opt.num_sanity_val_steps=0",
        *fixed,
        *overrides,
    ):
        command += ["--set", override]
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(command, check=True, cwd=out.parent)
    if not logged:
        return None
    with next(out.rglob("metrics.csv")).open(newline="") as handle:
        rows = csv.DictReader(handle)
        return [float(r["train/loss_step"]) for r in rows if r["train/loss_step"]]


@pytest.mark.skipif(not (WEIGHTS and DATA), reason="needs the weights and the data")
def test_engine_training_follows_upstream(tmp_path):
    """Same examples, flow times and noise in all three modes, and the same loss."""
    upstream = _losses(tmp_path / "off", "--engine", "off", "--no-graph")
    eager = _losses(tmp_path / "eager", "--no-graph")
    graph = _losses(tmp_path / "graph")
    assert len(upstream) == 5
    # bf16 rounding, and the engine's own attention kernels
    assert eager == pytest.approx(upstream, rel=5e-3)
    # the same bf16 kernels; some reads differ in a replay (up to 1.2e-4 seen)
    assert graph == pytest.approx(eager, rel=5e-4)


@pytest.mark.skipif(not (WEIGHTS and DATA), reason="needs the weights and the data")
def test_optimizer_graph_follows_upstream_with_accumulation(tmp_path):
    """Accumulated micro-steps, then the optimizer graph's update and zeroing at the
    boundary: the weights move as upstream's optimizers move them."""
    # steps_per_epoch counts optimizer steps: 3 updates of 2 micro-steps
    overrides = ("opt.steps_per_epoch=3", "opt.accumulate_grad_batches=2", "opt.lr=1e-4")
    eager = _losses(tmp_path / "eager", "--no-graph", overrides=overrides)
    graph = _losses(tmp_path / "graph", overrides=overrides)
    assert len(graph) == 6
    assert graph == pytest.approx(eager, rel=5e-3)


#: The release recipes' own training and validation datasets, replaced by the test
#: dataset: everything else about the recipe (architecture, optimizers, crop, LoRA)
#: is upstream's own. ``_hero_streaming`` holds the shared streaming sources the
#: dropped datasets read, whose paths interpolate an environment variable.
_RELEASE_DATASETS = (
    *("afdb_monomer", "omol", "plinder", "pdb_interfaces", "ted_dimers"),
    *("tcr_interfaces_distill", "na_complex", "rna_monomer", "cpsea_pdb"),
    *("antibody_interfaces_distill", "tcr_interfaces_pdb", "cpsea_afdb"),
    *("antibody_interfaces_pdb", "pdb_dna_interface"),
)
_RELEASE_VALIDATION = (
    *("unconditional", "unindexed_motif_scaffold_subset", "disco_subset"),
    *("indexed_motif_scaffold_subset", "mcsa_subset", "mcsa_subset_no_ligand"),
    *("mcsa_subset_fixed_ligand", "ppi_bb_only_subset_12", "sequence_bias"),
    *("dna_binder_structure_context", "dna_binder_sequence_context"),
)
_TEST_DATASET = (
    *(f"datasets.train.{name}=null" for name in _RELEASE_DATASETS),
    *(f"datasets.val.{name}=null" for name in _RELEASE_VALIDATION),
    "~_hero_streaming",
    "+datasets/train@datasets.train.test_dataset=test_dataset",
    "datasets.train.test_dataset.probability=1.0",
    # two updates of two micro-steps, not the recipe's own 512 / 256 examples
    "opt.accumulate_grad_batches=2",
    "opt.steps_per_epoch=2",
    "opt.max_epochs=1",
    "log.last_ckpt_every_n_epochs=1",
    "dataloaders.num_workers=0",
    "dataloaders.prefetch_factor=null",
    "dataloaders.multiprocessing_context=null",
    "dataloaders.train.dataloader_params.persistent_workers=false",
)


@pytest.mark.skipif(not (WEIGHTS and DATA), reason="needs the weights and the data")
def test_the_release_recipes_run_and_the_adapters_train(tmp_path):
    """Both of the paper's stages, with only their datasets replaced: pretraining from
    scratch, then LoRA fine-tuning at crop 384 from the checkpoint it wrote."""
    torch = pytest.importorskip("torch")
    pre = tmp_path / "pre"
    _losses(pre, "--recipe", "pretrain", overrides=_TEST_DATASET, logged=False)
    start = pre / "checkpoints" / "last.ckpt"
    assert start.exists()
    out = tmp_path / "ft"
    _losses(out, "--recipe", "finetune", "--init", str(start), overrides=_TEST_DATASET, logged=False)
    state = torch.load(out / "checkpoints" / "last.ckpt", map_location="cpu", weights_only=False)
    adapters = {k: v for k, v in state["state_dict"].items() if ".lora_B." in k}
    # 14 blocks x (to_qkv, to_out_node); B starts at zero, so a nonzero one is a
    # gradient that reached it through the engine trunk
    assert len(adapters) == 28
    assert all(v.abs().max() > 0 for v in adapters.values())


@pytest.mark.skipif(not (WEIGHTS and DATA), reason="needs the weights and the data")
def test_lora_finetune_follows_upstream(tmp_path):
    """The finetune recipe's adapter (rank 32, scaling 64, attention projections) on the
    engine trunk trains as on upstream's: the adapted weights change the loss, as there."""
    lora = (
        "lora.r=32",
        "nn.attention_type=torch",
        "opt.steps_per_epoch=4",
        "++training.exploration_k=4",
        "++training.n_recycle_max=3",
        "++training.n_recycle_sampler=poisson",
        "++training.n_recycle_sync=true",
    )
    trained = (*lora, "opt.lr=1e-2")
    upstream = _losses(tmp_path / "off", "--engine", "off", "--no-graph", overrides=trained)
    graph = _losses(tmp_path / "graph", overrides=trained)
    frozen = _losses(tmp_path / "frozen", overrides=(*lora, "opt.lr=0.0"))
    print("upstream", upstream, "graph", graph, "frozen", frozen)  # noqa: T201
    assert len(graph) == 4
    apart = max(abs(g - u) / abs(u) for g, u in zip(graph, upstream, strict=True))
    assert apart < 5e-3
    # not vacuous: an engine that skipped the adapters would give the frozen losses;
    # the trained ones are far further from those than from upstream's
    moved = abs(graph[-1] - frozen[-1]) / abs(frozen[-1])
    assert moved > 3 * apart


@pytest.mark.skipif(not (WEIGHTS and DATA), reason="needs the weights and the data")
def test_graphs_follow_recycling_noise_candidates_and_checkpointing(tmp_path):
    """What changes a graph from step to step: the recycle depth and its condition."""
    overrides = (
        "++training.exploration_k=4",
        "++training.n_recycle_max=3",
        "dataloaders.batch_size=8",
        "++hf_bundle_overrides.nn.checkpointing=low",
    )
    options = ("--engine", "off", "--no-graph")
    upstream = _losses(tmp_path / "off", *options, overrides=overrides)
    graph = _losses(tmp_path / "graph", overrides=overrides)
    assert graph == pytest.approx(upstream, rel=5e-3)


def test_direct_checkpoint_write_matches_upstream_atomic_save(tmp_path):
    torch = pytest.importorskip("torch")
    cloud_io = pytest.importorskip("lightning.fabric.utilities.cloud_io")
    import zipfile

    state = {"state_dict": {"w": torch.arange(12.0).reshape(3, 4), "b": torch.ones(3)}, "epoch": 3}
    cloud_io._atomic_save(state, tmp_path / "upstream.ckpt")  # noqa: SLF001
    with rfd4_train._direct_checkpoint_write():  # noqa: SLF001
        from lightning.fabric.plugins.io import torch_io

        torch_io._atomic_save(state, tmp_path / "direct.ckpt")  # noqa: SLF001
    assert cloud_io._atomic_save.__name__ == "_atomic_save"  # noqa: SLF001  (restored)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["direct.ckpt", "upstream.ckpt"]  # no temporary left behind
    a, b = zipfile.ZipFile(tmp_path / "upstream.ckpt"), zipfile.ZipFile(tmp_path / "direct.ckpt")
    assert [(i.filename, i.file_size) for i in a.infolist()] == [(i.filename, i.file_size) for i in b.infolist()]
    crc = lambda z: {i.filename: i.CRC for i in z.infolist() if not i.filename.endswith("serialization_id")}  # noqa: E731
    assert crc(a) == crc(b)


def test_overwritten_init_skips_draws_only_when_a_strict_load_follows(monkeypatch):
    torch = pytest.importorskip("torch")
    import sys
    import types

    seen = []

    def build(cfg, *rest):
        seen.append(torch.nn.init.kaiming_uniform_.__name__)
        return cfg

    owner = types.ModuleType("fake_rfproteina_train")
    owner.get_model_n_ckpt_resume = build
    monkeypatch.setitem(sys.modules, "fake_rfproteina_train", owner)
    with rfd4_train.overwritten_init("fake_rfproteina_train"):
        owner.get_model_n_ckpt_resume({"hf_ckpt_path": "bundle"})  # strict full load follows
        owner.get_model_n_ckpt_resume({})  # from scratch: the draws are the weights
        owner.get_model_n_ckpt_resume({"hf_ckpt_path": "bundle", "lora": {"r": 8}})  # adapters are drawn
        owner.get_model_n_ckpt_resume({"pretrain_ckpt_path": "p", "weight_loading": {"x": 1}})  # policy re-initialises
    assert owner.get_model_n_ckpt_resume is build  # restored
    assert seen == ["_undrawn", "kaiming_uniform_", "kaiming_uniform_", "kaiming_uniform_"]


def _module_named(name, *, tied=False, frozen=()):
    """A tiny module whose class has the name of an upstream model (``Proteina`` / ``AutoEncoder``)."""
    torch = pytest.importorskip("torch")

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.first = torch.nn.Linear(3, 2)
            self.second = torch.nn.Linear(3, 2)
            if tied:
                self.second.weight = self.first.weight
            for parameter, flag in frozen:
                getattr(self, parameter.split(".")[0]).get_parameter(parameter.split(".")[1]).requires_grad_(flag)

    Model.__name__ = name
    return Model()


def _state(model):
    torch = pytest.importorskip("torch")
    return {k: torch.randn_like(v) for k, v in model.state_dict().items()}


def test_assigned_load_makes_the_parameters_the_checkpoint_tensors_and_keeps_requires_grad():
    model = _module_named("Proteina", frozen=[("first.bias", False)])
    state = _state(model)
    with rfd4_train._assigned_load():  # noqa: SLF001
        model.load_state_dict(state, strict=True)
    assert model.first.weight.data_ptr() == state["first.weight"].data_ptr()
    assert model.first.weight.requires_grad
    assert not model.first.bias.requires_grad  # the module's own flag, not the checkpoint tensor's
    assert [p.dtype for p in model.parameters()] == [state[k].dtype for k, _ in model.named_parameters()]
    assert type(model.first.weight).__name__ == "Parameter"


def test_assigned_load_copies_for_other_models_tied_parameters_and_non_strict_loads():
    torch = pytest.importorskip("torch")
    for model, kwargs in (
        (_module_named("Other"), {}),  # not one of the two models
        (_module_named("Proteina", tied=True), {}),  # an assigned tensor would break the tie
        (_module_named("Proteina"), {"strict": False}),  # a partial load is not the full load this is for
    ):
        state = _state(model)
        if model.second.weight is model.first.weight:
            state["second.weight"] = state["first.weight"].clone()  # a consistent checkpoint of a tied model
        before = {k: v.data_ptr() for k, v in model.named_parameters()}
        with rfd4_train._assigned_load():  # noqa: SLF001
            model.load_state_dict(state, **kwargs)
        assert {k: v.data_ptr() for k, v in model.named_parameters()} == before
        assert all(torch.equal(model.state_dict()[k], v) for k, v in state.items() if k in model.state_dict())
    assert torch.nn.Module.load_state_dict.__qualname__ == "Module.load_state_dict"  # restored


def test_deterministic_training_follows_the_config_switch(monkeypatch):
    torch = pytest.importorskip("torch")
    import types

    from foldjet import config

    before = torch.are_deterministic_algorithms_enabled()
    for flag in (False, True):
        monkeypatch.setattr(config, "get_config", lambda flag=flag: types.SimpleNamespace(runtime=types.SimpleNamespace(deterministic=flag)))
        with rfd4_train.deterministic_training():
            assert torch.are_deterministic_algorithms_enabled() == (before or flag)
            assert torch.is_deterministic_algorithms_warn_only_enabled() or not flag
        assert torch.are_deterministic_algorithms_enabled() == before
