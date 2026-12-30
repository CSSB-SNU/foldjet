"""BoltzGen's Pairformer stacks on the engine's pairformer blocks."""

import pytest
import torch

from foldjet.models.design.models import boltzgen
from foldjet.models.design.shared import connector

upstream = pytest.importorskip(
    "boltzgen.model.layers.pairformer",
    reason="BoltzGen's Pairformer is upstream's (docs/guides/DESIGN.md)",
)
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the engine blocks need a CUDA GPU"
)

#: Two blocks at the release's widths, and a token count that is not a whole tile.
BLOCKS, D_SINGLE, D_PAIR, HEADS, TOKENS = 2, 384, 128, 16, 37

#: The pair-only stack's widths (``token_distance_module``: d_pair 64).
D_SMALL = 64

#: The triangle attention's per-head width and head count.
TRI_WIDTH, TRI_HEADS = 32, 4


def _trunk() -> torch.nn.Module:
    module = upstream.PairformerModule(
        token_s=D_SINGLE,
        token_z=D_PAIR,
        num_blocks=BLOCKS,
        num_heads=HEADS,
        pairwise_head_width=TRI_WIDTH,
        pairwise_num_heads=TRI_HEADS,
    )
    return module.cuda().eval()


def _pair_only(token_z: int = D_SMALL) -> torch.nn.Module:
    module = upstream.PairformerNoSeqModule(
        token_z,
        num_blocks=BLOCKS,
        pairwise_head_width=TRI_WIDTH,
        pairwise_num_heads=TRI_HEADS,
    )
    return module.cuda().eval()


def _inputs(
    generator: torch.Generator, token_z: int = D_PAIR, tokens: int = TOKENS
) -> tuple[torch.Tensor, ...]:
    kw = {"device": "cuda", "generator": generator}
    single = torch.randn(1, tokens, D_SINGLE, **kw)
    pair = torch.randn(1, tokens, tokens, token_z, **kw)
    mask = torch.ones(1, tokens, device="cuda")
    mask[:, -3:] = 0  # the run's pad tokens: a mask the blocks must honour
    return single, pair, mask, mask[:, :, None] * mask[:, None, :]


def _relative(ours: torch.Tensor, theirs: torch.Tensor) -> float:
    ours, theirs = ours.float(), theirs.float()
    return float(((ours - theirs) ** 2).mean().sqrt() / (theirs**2).mean().sqrt())


def _on_meta(stack: torch.nn.Module) -> list[str]:
    """What the stack is still missing: it is built on the meta device and then tied."""
    return [
        name
        for name, tensor in (*stack.named_parameters(), *stack.named_buffers())
        if tensor.device.type == "meta"
    ]


def test_the_pair_only_blocks_are_upstreams():
    """The engine stack on upstream's own weights computes upstream's no-seq block."""
    module = _pair_only()
    _, pair, _, pair_mask = _inputs(torch.Generator("cuda").manual_seed(7), D_SMALL)
    with torch.no_grad():
        theirs = module(pair, pair_mask)
        stack = boltzgen.engine_pairformer(module, backend="pytorch")
        ours = boltzgen._engine_pair_forward(stack, module)(pair, pair_mask)
    assert ours.shape == theirs.shape
    assert _relative(ours, theirs) < 1e-6


def test_the_trunk_blocks_are_upstreams():
    """The engine stack computes upstream's full block, pair track and single."""
    module = _trunk()
    single, pair, mask, pair_mask = _inputs(torch.Generator("cuda").manual_seed(17))
    with torch.no_grad():
        their_single, their_pair = module(single, pair, mask, pair_mask)
        stack = boltzgen.engine_pairformer(module, backend="pytorch")
        our_single, our_pair = boltzgen._engine_forward(stack, module)(
            single, pair, mask, pair_mask
        )
    assert (our_single.shape, our_pair.shape) == (their_single.shape, their_pair.shape)
    assert _relative(our_pair, their_pair) < 1e-6
    assert _relative(our_single, their_single) < 1e-6


def test_the_parameters_are_upstreams_own():
    """Nothing is copied: every engine leaf lives in upstream's own storage."""
    module = _trunk()
    stack = boltzgen.engine_pairformer(module, backend="pytorch")
    theirs = {p.untyped_storage().data_ptr() for p in module.parameters()}
    ours = [p.untyped_storage().data_ptr() for p in stack.parameters()]
    assert _on_meta(stack) == []  # built on meta, every tensor tied to upstream's
    assert set(ours) <= theirs
    # one leaf per mapped name, plus the four halves of the two fused projections
    leaves = len(boltzgen.FULL_BLOCK) + 2 * len(boltzgen.PAIR_BLOCK_FUSED)
    assert len(ours) == leaves * BLOCKS, (leaves, BLOCKS)


def test_the_fused_projections_are_halves_of_upstreams_weight():
    """``p_in`` / ``g_in`` are read as ``[left | right]``, as views, not copies."""
    module = _pair_only()
    stack = boltzgen.engine_pairformer(module, backend="pytorch")
    theirs = module.layers[0].tri_mul_out.p_in.weight
    ours = stack.pairformer_blocks[0].tri_multi_outgoing
    half = theirs.shape[0] // 2
    assert ours.to_left.weight.data_ptr() == theirs.data_ptr()
    assert torch.equal(ours.to_left.weight, theirs[:half])
    assert torch.equal(ours.to_right.weight, theirs[half:])
    assert ours.to_left.weight.is_contiguous()
    assert ours.to_right.weight.is_contiguous()


def test_the_absorbed_pair_norm_bias_does_not_change_the_answer():
    """The single attention's pair-norm offset cancels in the softmax, so the engine's
    block, which has no parameter for it, still computes upstream's block."""
    module = _trunk()
    assert boltzgen.ABSORBED == ("attention.proj_z.0.bias",)
    with torch.no_grad():
        for layer in module.layers:
            layer.attention.proj_z[0].bias.normal_(mean=3.0, std=2.0)
    single, pair, mask, pair_mask = _inputs(torch.Generator("cuda").manual_seed(23))
    with torch.no_grad():
        their_single, _ = module(single, pair, mask, pair_mask)
        stack = boltzgen.engine_pairformer(module, backend="pytorch")
        our_single, _ = boltzgen._engine_forward(stack, module)(
            single, pair, mask, pair_mask
        )
    assert _relative(our_single, their_single) < 1e-6


def test_a_block_it_does_not_know_is_refused():
    """A module that is not BoltzGen's block raises rather than tying part of it."""
    module = _pair_only()
    del module.layers[0].tri_mul_out.g_out
    with pytest.raises(KeyError, match="not BoltzGen's"):
        boltzgen.engine_pairformer(module, backend="pytorch")


def test_a_post_layer_norm_block_is_refused():
    """``post_layer_norm`` adds a norm the engine's single track does not have."""
    module = upstream.PairformerModule(
        token_s=D_SINGLE,
        token_z=D_PAIR,
        num_blocks=1,
        num_heads=HEADS,
        pairwise_head_width=TRI_WIDTH,
        pairwise_num_heads=TRI_HEADS,
        post_layer_norm=True,
    ).cuda()
    with pytest.raises(ValueError, match="post-layer-norm"):
        boltzgen.engine_pairformer(module, backend="pytorch")


def test_a_pair_mask_that_is_not_an_outer_product_is_refused():
    """The engine's blocks take a ``[B, L]`` residue mask; another pair mask raises."""
    module = _pair_only()
    _, pair, _, pair_mask = _inputs(torch.Generator("cuda").manual_seed(29), D_SMALL)
    pair_mask = pair_mask.clone()
    pair_mask[0, 0, 1] = 0
    stack = boltzgen.engine_pairformer(module, backend="pytorch")
    call = boltzgen._engine_pair_forward(stack, module)
    call(
        pair, pair_mask
    )  # no host wait here: the disagreement is raised when the connection ends
    with pytest.raises(ValueError, match="outer product"):
        connector.check_masks()


def test_the_connected_model_runs_the_engine_and_gives_the_module_back():
    """``connect`` replaces only the forwards, and puts upstream's back afterwards."""

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.pairformer_module = _trunk()
            self.token_distance_module = torch.nn.Module()
            self.token_distance_module.pairformer = _pair_only()
            self.confidence_module = torch.nn.Module()
            self.confidence_module.pairformer_stack = _trunk()

    model = Model()
    trunk = model.pairformer_module
    small = model.token_distance_module.pairformer
    conf = model.confidence_module.pairformer_stack
    single, pair, mask, pair_mask = _inputs(torch.Generator("cuda").manual_seed(13))
    _, small_pair, _, small_mask = _inputs(
        torch.Generator("cuda").manual_seed(31), D_SMALL
    )
    with torch.no_grad():
        theirs = trunk(single, pair, mask, pair_mask)
        their_small = small(small_pair, small_mask)
        their_conf = conf(single, pair, mask, pair_mask)
        with boltzgen.connect(
            model,
            backend="pytorch",
            parts=[
                p for p in boltzgen.PARTS if p not in (boltzgen.DIFFUSION, boltzgen.MSA)
            ],
        ) as moved:
            # the diffusion step is only served on the H100 backend, on a model that has one
            assert moved == dict.fromkeys(
                [
                    part
                    for part in boltzgen.PARTS
                    if part not in (boltzgen.DIFFUSION, boltzgen.MSA)
                ],
                BLOCKS,
            )
            ours = trunk(single, pair, mask, pair_mask)
            assert _relative(ours[0], theirs[0]) < 1e-6
            assert _relative(ours[1], theirs[1]) < 1e-6
            assert _relative(small(small_pair, small_mask), their_small) < 1e-6
            assert (
                _relative(conf(single, pair, mask, pair_mask)[1], their_conf[1]) < 1e-6
            )
        assert _relative(trunk(single, pair, mask, pair_mask)[0], theirs[0]) == 0.0
        assert _relative(small(small_pair, small_mask), their_small) == 0.0


def test_only_the_parts_asked_for_are_moved():
    """``parts`` moves a subset; an unknown name raises before anything is moved."""

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.pairformer_module = _trunk()

    model = Model()
    with boltzgen.connect(model, backend="pytorch", parts=["trunk"]) as moved:
        assert moved == {"trunk": BLOCKS}
    with (
        pytest.raises(ValueError, match="no part"),
        boltzgen.connect(model, backend="pytorch", parts=["sampler"]),
    ):
        pass


def test_a_replayed_stack_computes_what_the_eager_one_does():
    """``_Graphed`` captures the stack once a shape repeats and replays it."""
    module = _pair_only()
    _, pair, _, pair_mask = _inputs(torch.Generator("cuda").manual_seed(41), D_SMALL)
    residue = pair_mask.diagonal(dim1=-2, dim2=-1) > 0
    stack = boltzgen.engine_pairformer(module, backend="pytorch")
    run = boltzgen._Graphed(stack)
    with torch.no_grad():
        eager = stack(pair, residue)
        # CAPTURE_AFTER calls of the same shape, then the replay
        for _ in range(boltzgen.CAPTURE_AFTER):
            run(pair.contiguous(), residue.contiguous())
        replayed = run(pair.contiguous(), residue.contiguous())
    if run.off:
        pytest.skip(f"this card declined the capture ({run.off})")
    assert run.graphs, "a repeated shape should have been captured"
    assert _relative(replayed, eager) < 1e-6
    # a second shape evicts nothing until MAX_GRAPHS is full, and never grows past it
    other = pair[:, :-8, :-8].contiguous()
    with torch.no_grad():
        for _ in range(boltzgen.CAPTURE_AFTER + 1):
            run(other, residue[:, :-8].contiguous())
    assert len(run.graphs) <= boltzgen.MAX_GRAPHS


def test_a_shape_pays_for_its_capture_before_it_is_made():
    """What the cache spends: a shape under :data:`boltzgen.CAPTURE_AFTER` calls is
    run eagerly and never captured, and only the FIRST capture of a stack pays the
    full warm-up -- a capture costs eager passes, which is what a short run cannot
    earn back."""
    module = _pair_only()
    _, pair, _, pair_mask = _inputs(torch.Generator("cuda").manual_seed(47), D_SMALL)
    residue = (pair_mask.diagonal(dim1=-2, dim2=-1) > 0).contiguous()
    stack = boltzgen.engine_pairformer(module, backend="pytorch")
    passes = 0

    class Counted(torch.nn.Module):
        """The stack, counting the passes the cache spends on it."""

        def __init__(self) -> None:
            super().__init__()
            self.inner = stack
            self.backend = stack.backend

        def forward(self, *args: torch.Tensor) -> object:
            nonlocal passes
            passes += 1
            return self.inner(*args)

    run = boltzgen._Graphed(Counted().eval())
    with torch.no_grad():
        for _ in range(boltzgen.CAPTURE_AFTER - 1):
            run(pair.contiguous(), residue)
    assert not run.graphs, "a shape seen too few times is not worth a capture"
    assert run.captured == 0
    assert passes == boltzgen.CAPTURE_AFTER - 1, "those calls ran eagerly, once each"

    with torch.no_grad():
        run(pair.contiguous(), residue)
    if run.off:
        pytest.skip(f"this card declined the capture ({run.off})")
    assert run.captured == 1
    first = passes - (boltzgen.CAPTURE_AFTER - 1)
    assert first == boltzgen._WARMUPS + 1, "the first capture warms up in full"

    passes = 0
    other = pair[:, :-8, :-8].contiguous()
    with torch.no_grad():
        for _ in range(boltzgen.CAPTURE_AFTER):
            run(other, residue[:, :-8].contiguous())
    assert run.captured == 2
    assert passes == (boltzgen.CAPTURE_AFTER - 1) + boltzgen._WARMUPS_AFTER + 1, (
        "the second capture of the same stack warms up once"
    )


def test_the_worker_count_comes_from_the_size_of_the_run():
    """A run with nothing to fetch ahead gets no worker, any other run gets one."""
    assert boltzgen.workers_for(0) == 0
    assert boltzgen.workers_for(boltzgen.WORKERS_FROM - 1) == 0
    assert boltzgen.workers_for(boltzgen.WORKERS_FROM) == boltzgen.WORKERS
    assert boltzgen.workers_for(10_000) == boltzgen.WORKERS
    # one, not more: the residual saturates with the first
    assert boltzgen.WORKERS == 1


def test_the_worker_is_forked_and_its_batches_are_not_pinned():
    """Upstream zeroes the count below five items because its worker is a spawn; this
    puts the count back on the loader it built and starts that worker by forking."""
    upstream = pytest.importorskip("boltzgen.task.predict.data_from_yaml")

    class Loader:
        """What upstream's own ``predict_dataloader`` gives back at four items."""

        num_workers = 0
        pin_memory = True
        prefetch_factor = None
        worker_init_fn = None
        multiprocessing_context = None

    class Module:
        predict_set = range(4)
        num_workers = 0

        def predict_dataloader(self):
            return Loader()

    saved = upstream.FromYamlDataModule.predict_dataloader
    upstream.FromYamlDataModule.predict_dataloader = Module.predict_dataloader
    try:
        with boltzgen.chosen_workers("auto"):
            loader = upstream.FromYamlDataModule.predict_dataloader(Module())
        assert loader.num_workers == boltzgen.WORKERS
        assert loader.multiprocessing_context == boltzgen.FORK
        assert loader.prefetch_factor == boltzgen.PREFETCH
        # upstream's own, so the mols a worker sends back keep their properties
        assert loader.worker_init_fn is upstream._spawn_rdkit_worker_init
        assert loader.pin_memory is False  # a pinned allocation and a capture collide
        # a release that wants none still gets none
        with boltzgen.chosen_workers(0):
            none = upstream.FromYamlDataModule.predict_dataloader(Module())
        assert none.num_workers == 0
        assert none.multiprocessing_context is None
    finally:
        upstream.FromYamlDataModule.predict_dataloader = saved


def test_the_warm_up_imports_what_the_first_step_imports():
    """The thread imports what it can and leaves what it cannot to the step."""
    import sys

    assert "cuequivariance_torch.primitives.triangle" in boltzgen.WARM_IMPORTS
    sys.modules.pop("wave", None)  # a stdlib module nothing here has imported
    with boltzgen.warmed_imports(("not.a.module.at.all", "wave")):
        pass
    assert "wave" in sys.modules  # the missing one did not stop the rest


def test_the_triton_cache_lookup_stats_before_it_makes(monkeypatch, tmp_path):
    """An existing kernel directory is not ``mkdir``-ed again; a missing one is made; Triton's manager comes back."""
    import os

    knobs = pytest.importorskip("triton").knobs
    from triton.runtime import cache as triton_cache

    monkeypatch.delenv("TRITON_CACHE_MANAGER", raising=False)
    monkeypatch.setattr(knobs.cache, "dir", str(tmp_path))
    (tmp_path / "kept").mkdir()
    made = []
    real = os.makedirs
    monkeypatch.setattr(
        os,
        "makedirs",
        lambda path, *a, **k: (made.append(path), real(path, *a, **k))[1],
    )
    before = knobs.cache.manager_class
    with boltzgen.stat_first_triton_cache():
        manager = knobs.cache.manager_class(
            "kept"
        )  # get_cache_manager's own call, its key already encoded
        assert made == []
        assert manager.cache_dir == str(tmp_path / "kept")
        assert manager.lock_path == str(tmp_path / "kept" / "lock")
        assert issubclass(knobs.cache.manager_class, triton_cache.FileCacheManager)
        knobs.cache.manager_class("fresh")
        assert made == [str(tmp_path / "fresh")]
    assert knobs.cache.manager_class is before


def test_the_artifacts_are_asked_of_the_cache_before_the_hub(monkeypatch):
    """A checkpoint the cache already holds is not an ETag request over the network."""
    hub = pytest.importorskip("huggingface_hub")
    asked = []

    def download(repo_id, filename, **options):
        asked.append(options.get("local_files_only", False))
        if options.get("local_files_only") and filename == "absent.ckpt":
            # what the hub raises for a file the cache has not got
            raise FileNotFoundError(filename)
        return f"/cache/{filename}"

    monkeypatch.setattr(hub, "hf_hub_download", download)
    with boltzgen.cached_artifacts():
        here = hub.hf_hub_download("boltzgen/boltzgen-1", "here.ckpt")
        assert here == "/cache/here.ckpt"
        assert asked == [True]  # the hub was never asked about a file we have
        absent = hub.hf_hub_download("boltzgen/boltzgen-1", "absent.ckpt")
        assert absent == "/cache/absent.ckpt"
        assert asked == [True, True, False]  # the cache first, then upstream's own call
        hub.hf_hub_download("boltzgen/boltzgen-1", "here.ckpt", force_download=True)
        assert asked[-1] is False  # --force-download asks for the download
    assert hub.hf_hub_download is download  # upstream's own function is put back


def test_a_checkpoint_swap_carries_into_the_connected_stack():
    """A design run swaps checkpoints mid-run with ``load_state_dict``, which writes
    into upstream's own parameters: the tied stack follows without re-connecting."""
    module = _pair_only()
    stack = boltzgen.engine_pairformer(module, backend="pytorch")
    other = _pair_only()
    module.load_state_dict(other.state_dict())
    _, pair, _, pair_mask = _inputs(torch.Generator("cuda").manual_seed(43), D_SMALL)
    with torch.no_grad():
        theirs = module(pair, pair_mask)
        ours = boltzgen._engine_pair_forward(stack, module)(pair, pair_mask)
    assert _relative(ours, theirs) < 1e-6


def test_the_stack_takes_upstreams_train_eval_mode():
    """nn.Module's default is train; upstream's stack is in eval, and so is ours."""
    module = _pair_only()
    assert not module.training
    assert not boltzgen.engine_pairformer(module, backend="pytorch").training
    module.train()
    assert boltzgen.engine_pairformer(module, backend="pytorch").training


def test_the_graphs_are_off_on_the_pytorch_backend_by_default():
    """``_runner`` only wraps a kernel backend: the reference path stays plain."""
    module = _pair_only()
    stack = boltzgen.engine_pairformer(module, backend="pytorch")
    assert boltzgen._runner(stack, graphs=True) is stack
    assert boltzgen._runner(stack, graphs=False) is stack


def test_the_backend_table_is_the_measured_cards():
    """``auto`` never silently falls back: an unmeasured card raises."""
    assert boltzgen._BACKENDS == {(9, 0): "cuda", (12, 0): "triton"}
    assert (
        boltzgen.backend_for_this_gpu()
        == boltzgen._BACKENDS[torch.cuda.get_device_capability()]
    )


def _diffusion_modules():
    """BoltzGen's score model and diffusion conditioning at the release's widths, one block each (the leaf maps do not depend on depth)."""
    diffusion = pytest.importorskip("boltzgen.model.modules.diffusion")
    conditioning = pytest.importorskip("boltzgen.model.modules.diffusion_conditioning")
    score = (
        diffusion.DiffusionModule(
            token_s=384,
            atom_s=128,
            atom_encoder_depth=3,
            atom_encoder_heads=4,
            token_transformer_depth=2,
            token_transformer_heads=16,
            atom_decoder_depth=3,
            atom_decoder_heads=4,
        )
        .cuda()
        .eval()
    )
    cond = (
        conditioning.DiffusionConditioning(
            token_s=384,
            token_z=128,
            atom_s=128,
            atom_z=16,
            atom_encoder_depth=3,
            atom_encoder_heads=4,
            token_transformer_depth=2,
            token_transformer_heads=16,
            atom_decoder_depth=3,
            atom_decoder_heads=4,
        )
        .cuda()
        .eval()
    )
    return score, cond


def test_the_diffusion_blocks_are_upstreams_own_parameters():
    """Every leaf of the engine's token / atom DiT blocks IS an upstream parameter (or a row view of ``swish_gate``), and the one
    upstream leaf with no engine slot is the pair LayerNorm's offset."""
    from foldjet.models.design import boltzgen_step

    score, cond = _diffusion_modules()
    token = boltzgen_step.engine_token_stack(
        score.token_transformer, cond.token_trans_proj_z, backend="pytorch"
    )
    atom = boltzgen_step.engine_atom_stack(
        score.atom_attention_encoder.atom_encoder,
        cond.atom_enc_proj_z,
        backend="pytorch",
    )
    layer, block = score.token_transformer.layers[1], token.blocks[1]
    assert block.attention.to_query.weight is layer.pair_bias_attn.proj_q.weight
    assert block.attention.to_scale.bias is layer.output_projection_linear.bias
    assert block.attention.to_bias.weight is cond.token_trans_proj_z[1][1].weight
    assert block.transition.up.weight is layer.transition.a_to_b.weight
    gate = layer.transition.swish_gate[0].weight  # [x | gates]: silu(gates) * x
    rows = gate.shape[0] // 2
    assert block.transition.expand_b.weight.data_ptr() == gate.data_ptr()
    assert block.transition.expand_a.weight.data_ptr() == gate[rows:].data_ptr()
    assert len(atom.blocks) == 3
    assert atom.blocks[2].attention.to_bias.weight is cond.atom_enc_proj_z[2][1].weight


def test_the_engine_blocks_compute_the_upstream_layer():
    """With the leaves tied, the engine's reference (``pytorch``) block equals upstream's own ``DiffusionTransformerLayer``."""
    from foldjet.models.design import boltzgen_step

    score, cond = _diffusion_modules()
    token = boltzgen_step.engine_token_stack(
        score.token_transformer, cond.token_trans_proj_z, backend="pytorch"
    ).cuda()
    g = torch.Generator("cuda").manual_seed(5)
    n = 24
    a = torch.randn(1, n, 768, device="cuda", generator=g)
    s = torch.randn(1, n, 768, device="cuda", generator=g)
    z = torch.randn(1, n, n, 128, device="cuda", generator=g)
    mask = torch.ones(1, n, device="cuda")
    bias = torch.cat([layer(z) for layer in cond.token_trans_proj_z], -1)
    with torch.no_grad():
        want = score.token_transformer(a, s=s, bias=bias, mask=mask)
        got = token(
            a[None].transpose(0, 1),
            s[None].transpose(0, 1),
            z,
            mask.bool(),
        )[:, 0]
    assert _relative(got, want) < 1e-4


def test_the_diffusion_part_is_off_unless_asked_for():
    from foldjet.config import scoped_config

    assert boltzgen.DIFFUSION not in boltzgen._default_parts()
    with scoped_config({"design.boltzgen.opt_in": ("diffusion",)}):
        assert boltzgen.DIFFUSION in boltzgen._default_parts()


def test_the_fused_optimizer_tells_the_engine_its_weights_changed():
    """torch's fused AdamW writes parameters without bumping ``_version``; the engine's weight packs and the recycle
    graphs' forms are keyed on it, so ``fast_optimizer`` registers ``weights_changed`` as a step hook."""
    layer = torch.nn.Linear(8, 8).cuda()
    optimizer = torch.optim.AdamW(layer.parameters(), lr=1e-2)
    boltzgen.fast_optimizer(optimizer)
    layer(torch.randn(4, 8, device="cuda")).sum().backward()
    before = layer.weight._version
    optimizer.step()
    assert layer.weight._version > before
    boltzgen.fast_optimizer(optimizer)  # a second call must not register a second hook
    assert len(optimizer._optimizer_step_post_hooks) == 1


def test_the_mini_triangular_counters_are_live():
    """The dict a connector yields is the one its forwards count into (it was a copy: every counter read 0)."""
    stats = {}
    with boltzgen.connect_mini_triangular(
        torch.nn.Linear(2, 2), stats=stats
    ) as yielded:
        assert yielded is stats
        assert stats == {"modules": 0, "engine": 0, "upstream": 0}
