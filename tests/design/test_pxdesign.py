"""PXDesign's token and atom diffusion transformers on the engine's blocks."""

import pytest
import torch

from foldjet.design import pxdesign

upstream = pytest.importorskip(
    "protenix.model.modules.transformer",
    reason="PXDesign's transformers are upstream's (docs/guides/DESIGN.md)",
)
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the engine blocks need a CUDA GPU"
)

#: Two blocks at the release's widths, and a token count that is not a whole tile.
BLOCKS, D_SINGLE, D_COND, D_PAIR, HEADS, TOKENS, SAMPLES = 2, 768, 384, 128, 16, 196, 3

#: The atom blocks' widths, and an atom count that is not a whole query window.
D_ATOM, D_ATOMPAIR, ATOM_HEADS, ATOMS = 128, 16, 4, 100

#: The conditioning's input single width (``InputFeatureEmbedder``'s).
D_INPUTS = 449


def _module() -> torch.nn.Module:
    module = upstream.DiffusionTransformer(
        c_a=D_SINGLE, c_s=D_COND, c_z=D_PAIR, n_blocks=BLOCKS, n_heads=HEADS
    )
    return module.cuda().eval()


def _atom_module(keys: int = pxdesign.KEYS) -> torch.nn.Module:
    module = upstream.AtomTransformer(
        c_atom=D_ATOM,
        c_atompair=D_ATOMPAIR,
        n_blocks=BLOCKS,
        n_heads=ATOM_HEADS,
        n_queries=pxdesign.QUERIES,
        n_keys=keys,
    )
    return module.cuda().eval()


def _conditioning() -> torch.nn.Module:
    from protenix.model.modules.diffusion import DiffusionConditioning

    module = DiffusionConditioning(c_z=D_PAIR, c_s=D_COND, c_s_inputs=D_INPUTS)
    return module.cuda().eval()


def _conditioning_inputs(
    generator: torch.Generator,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """What upstream's sampler hands the conditioning, once for all its steps."""
    kw = {"device": "cuda", "generator": generator}
    index = torch.arange(TOKENS, device="cuda")
    features = {
        "asym_id": index // 100,
        "entity_id": index // 100,
        "sym_id": torch.zeros_like(index),
        "residue_index": index,
        "token_index": index,
    }
    return (
        {k: v[None] for k, v in features.items()},
        torch.randn(1, TOKENS, D_INPUTS, **kw),
        torch.randn(1, TOKENS, D_COND, **kw),
        torch.randn(1, TOKENS, TOKENS, D_PAIR, **kw),
    )


def _inputs(generator: torch.Generator) -> tuple[torch.Tensor, ...]:
    kw = {"device": "cuda", "generator": generator}
    a = torch.randn(SAMPLES, TOKENS, D_SINGLE, **kw)
    s = torch.randn(SAMPLES, TOKENS, D_COND, **kw)
    pair = torch.randn(TOKENS, TOKENS, D_PAIR, **kw)
    return a, s, pair.expand(SAMPLES, TOKENS, TOKENS, D_PAIR)


def _atom_inputs(generator: torch.Generator) -> tuple[torch.Tensor, ...]:
    kw = {"device": "cuda", "generator": generator}
    windows = -(-ATOMS // pxdesign.QUERIES)
    q = torch.randn(SAMPLES, ATOMS, D_ATOM, **kw)
    c = torch.randn(SAMPLES, ATOMS, D_ATOM, **kw)
    shape = (windows, pxdesign.QUERIES, pxdesign.KEYS, D_ATOMPAIR)
    # upstream writes the same pair for every sample, as the encoder builds it
    return q, c, torch.randn(*shape, **kw).expand(SAMPLES, *shape).contiguous()


def _relative(ours: torch.Tensor, theirs: torch.Tensor) -> float:
    return float(((ours - theirs) ** 2).mean().sqrt() / (theirs**2).mean().sqrt())


def _on_meta(stack: torch.nn.Module) -> list[str]:
    """What the stack is still missing: it is built on the meta device and then tied."""
    return [
        name
        for name, tensor in (*stack.named_parameters(), *stack.named_buffers())
        if tensor.device.type == "meta"
    ]


def test_the_engine_blocks_are_upstreams():
    """The engine stack on upstream's own parameters computes upstream's block."""
    module = _module()
    a, s, z = _inputs(torch.Generator("cuda").manual_seed(7))
    with torch.no_grad():
        theirs = module(a, s, z)
        stack = pxdesign.engine_token_transformer(module, backend="pytorch")
        ours = pxdesign._engine_forward(stack, module)(a, s, z)
    assert ours.shape == theirs.shape  # the padding to a whole tile is sliced away
    assert _relative(ours, theirs) < 1e-5


def test_the_engine_atom_blocks_are_upstreams():
    """The engine atom stack computes upstream's windowed atom block."""
    module = _atom_module()
    q, c, p = _atom_inputs(torch.Generator("cuda").manual_seed(17))
    with torch.no_grad():
        theirs = module(q, c, p)
        stack = pxdesign.engine_atom_transformer(module, backend="pytorch")
        ours = pxdesign._engine_atom_forward(stack, module)(q, c, p)
    assert ours.shape == theirs.shape
    assert _relative(ours, theirs) < 1e-5


def test_the_parameters_are_upstreams_own():
    """Nothing is copied: the stack trains and runs on upstream's parameter objects."""
    module = _module()
    stack = pxdesign.engine_token_transformer(module, backend="pytorch")
    theirs = {p.data_ptr() for p in module.parameters()}
    ours = [p.data_ptr() for p in stack.parameters()]
    leaves = len(pxdesign.TOKEN_BLOCK)
    assert _on_meta(stack) == []  # built on meta, every tensor tied to upstream's
    assert len(ours) == leaves * BLOCKS, (leaves, BLOCKS)
    assert set(ours) <= theirs


def test_the_atom_parameters_are_upstreams_own():
    """The atom stack, with its K / V AdaLN, also runs upstream's own parameters."""
    module = _atom_module()
    stack = pxdesign.engine_atom_transformer(module, backend="pytorch")
    theirs = {p.data_ptr() for p in module.parameters()}
    ours = [p.data_ptr() for p in stack.parameters()]
    leaves = len(pxdesign.ATOM_BLOCK)
    assert _on_meta(stack) == []
    assert leaves == len(pxdesign.TOKEN_BLOCK) + 4  # the K / V AdaLN
    assert len(ours) == leaves * BLOCKS, (leaves, BLOCKS)
    assert set(ours) <= theirs


def test_a_block_it_does_not_know_is_refused():
    """A module that is not PXDesign's block raises rather than tying part of it."""
    module = _module()
    del module.blocks[0].attention_pair_bias.attention.linear_g
    with pytest.raises(KeyError, match="not PXDesign's token block"):
        pxdesign.engine_token_transformer(module, backend="pytorch")


def test_an_atom_window_it_does_not_know_is_refused():
    """The engine's atom blocks are the 32 x 128 window; another one raises."""
    module = _atom_module(keys=64)
    with pytest.raises(ValueError, match="32 x 128 window"):
        pxdesign.engine_atom_transformer(module, backend="pytorch")


def test_a_pair_that_differs_per_sample_is_refused():
    """The blocks take one pair for all samples; a per-sample pair is not cut."""
    module = _module()
    a, s, z = _inputs(torch.Generator("cuda").manual_seed(11))
    stack = pxdesign.engine_token_transformer(module, backend="pytorch")
    call = pxdesign._engine_forward(stack, module)
    with pytest.raises(ValueError, match="not a broadcast of one"):
        call(a, s, z.contiguous())


def test_one_sample_keeps_its_written_pair():
    """A single sample's pair is written, not broadcast (upstream's expand to one)."""
    module = _module()
    a, s, z = _inputs(torch.Generator("cuda").manual_seed(31))
    one = (a[:1], s[:1], z[:1].contiguous())
    stack = pxdesign.engine_token_transformer(module, backend="pytorch")
    with torch.no_grad():
        theirs = module(*one)
        ours = pxdesign._engine_forward(stack, module)(*one)
    assert _relative(ours, theirs) < 1e-5


def test_an_atom_pair_that_differs_per_sample_is_refused():
    """The atom blocks hoist one bias over the samples; a per-sample pair raises."""
    module = _atom_module()
    q, c, p = _atom_inputs(torch.Generator("cuda").manual_seed(29))
    p = p.clone()
    p[-1] += 1.0
    stack = pxdesign.engine_atom_transformer(module, backend="pytorch")
    call = pxdesign._engine_atom_forward(stack, module)
    with pytest.raises(ValueError, match="differs between them"):
        call(q, c, p)


def test_a_rounding_between_the_samples_pairs_is_taken():
    """Upstream's own pair is equal between samples only to its rounding."""
    module = _atom_module()
    q, c, p = _atom_inputs(torch.Generator("cuda").manual_seed(37))
    p = p.clone()
    ulp = torch.finfo(p.dtype).eps * float(p.abs().amax())
    p[-1, 0, 0, 0, 0] += ulp  # one element of one sample, one ULP out
    stack = pxdesign.engine_atom_transformer(module, backend="pytorch")
    with torch.no_grad():
        theirs = module(q, c, p)
        ours = pxdesign._engine_atom_forward(stack, module)(q, c, p)
    assert _relative(ours, theirs) < 1e-5


def test_an_atom_pair_of_the_wrong_trunk_is_refused():
    """A trunked atom pair whose windows do not go with the atoms raises."""
    module = _atom_module()
    q, c, p = _atom_inputs(torch.Generator("cuda").manual_seed(19))
    stack = pxdesign.engine_atom_transformer(module, backend="pytorch")
    call = pxdesign._engine_atom_forward(stack, module)
    with pytest.raises(ValueError, match="must be"):
        call(q, c, p[:, :-1])


def test_the_connected_model_runs_the_engine_and_gives_the_module_back():
    """``connect`` replaces only the forwards, and puts upstream's back afterwards."""

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.diffusion_module = torch.nn.Module()
            self.diffusion_module.diffusion_transformer = _module()
            self.diffusion_module.diffusion_conditioning = _conditioning()
            for side in ("encoder", "decoder"):
                part = torch.nn.Module()
                part.atom_transformer = _atom_module()
                setattr(self.diffusion_module, f"atom_attention_{side}", part)

    model = Model()
    module = model.diffusion_module.diffusion_transformer
    atom = model.diffusion_module.atom_attention_encoder.atom_transformer
    a, s, z = _inputs(torch.Generator("cuda").manual_seed(13))
    q, c, p = _atom_inputs(torch.Generator("cuda").manual_seed(23))
    with torch.no_grad():
        theirs, their_atoms = module(a, s, z), atom(q, c, p)
        with pxdesign.connect(model, backend="pytorch") as moved:
            assert moved == {
                "token": BLOCKS,
                "encoder_atom": BLOCKS,
                "decoder_atom": BLOCKS,
                "encoder_pair": 0,  # upstream's own encoder, over one sample
                "conditioning": 0,  # upstream's own conditioning, kept between steps
            }
            assert _relative(module(a, s, z), theirs) < 1e-5
            assert _relative(atom(q, c, p), their_atoms) < 1e-5
        assert _relative(module(a, s, z), theirs) == 0.0
        assert _relative(atom(q, c, p), their_atoms) == 0.0


def test_the_hoisted_conditioning_is_upstreams_at_every_noise_level():
    """Keeping the branch the noise level cannot reach changes no value.

    The sampler calls the conditioning once a step with one noise level each time and
    the same trunk throughout, so the pair branch and the single's first projection
    are the same tensors every step. Keeping them has to give, step by step, exactly
    what upstream's own forward gives -- the same modules in the same order on the
    same inputs, so bit-equal, not close -- and it has to build them once.
    """
    module = _conditioning()
    features, s_inputs, s_trunk, z_trunk = _conditioning_inputs(
        torch.Generator("cuda").manual_seed(53)
    )
    levels = [16.0, 4.21, 0.73, 0.004]
    with torch.no_grad():
        theirs = [
            module(
                t_hat_noise_level=torch.full((1, SAMPLES), t, device="cuda"),
                input_feature_dict=features,
                s_inputs=s_inputs,
                s_trunk=s_trunk,
                z_trunk=z_trunk,
            )
            for t in levels
        ]

    built = 0
    inner_relpe = module.relpe.forward

    def relpe(*args: object, **kwargs: object) -> torch.Tensor:
        nonlocal built
        built += 1
        return inner_relpe(*args, **kwargs)

    module.relpe.forward = relpe
    hoisted = pxdesign._hoisted_conditioning(module)
    with torch.no_grad():
        for (their_single, their_pair), t in zip(theirs, levels, strict=True):
            single, pair = hoisted(
                t_hat_noise_level=torch.full((1, SAMPLES), t, device="cuda"),
                input_feature_dict=features,
                s_inputs=s_inputs,
                s_trunk=s_trunk,
                z_trunk=z_trunk,
            )
            assert torch.equal(single, their_single)
            assert torch.equal(pair, their_pair)
    assert built == 1, "the pair branch is built once for the whole call, not per step"

    # a new call -- another trunk -- builds it again rather than reusing the old one
    _, other_inputs, other_trunk, other_pair = _conditioning_inputs(
        torch.Generator("cuda").manual_seed(59)
    )
    with torch.no_grad():
        single, pair = hoisted(
            t_hat_noise_level=torch.full((1, SAMPLES), 1.0, device="cuda"),
            input_feature_dict=features,
            s_inputs=other_inputs,
            s_trunk=other_trunk,
            z_trunk=other_pair,
        )
        their_single, their_pair = module(
            t_hat_noise_level=torch.full((1, SAMPLES), 1.0, device="cuda"),
            input_feature_dict=features,
            s_inputs=other_inputs,
            s_trunk=other_trunk,
            z_trunk=other_pair,
        )
    assert built == 3, "a different trunk is a different call"
    assert torch.equal(single, their_single)
    assert torch.equal(pair, their_pair)


def test_the_torch_draw_is_protenixs_draw():
    """``drawn_by_torch`` swaps the generator, not the distribution: the same
    truncated normal, the same standard deviation, the same bounds."""
    from protenix.openfold_local.model import primitives as openfold

    original = openfold.trunc_normal_init_
    with pxdesign.drawn_by_torch():
        assert openfold.trunc_normal_init_ is not original
        weights = torch.empty(512, 256, device="cuda")
        openfold.trunc_normal_init_(weights, scale=1.0)
    assert openfold.trunc_normal_init_ is original

    # Protenix divides by the standard deviation of a standard normal truncated to
    # [-2, 2] exactly so that what comes OUT has standard deviation sqrt(scale/fan):
    # the parameter it hands the draw is larger than that by the same factor, and the
    # support is +-2 of the parameter. Both halves of that are checked here, because
    # getting the division the wrong way round is the one way this could be wrong.
    spread = (1.0 / 256) ** 0.5
    parameter = spread / pxdesign._TRUNCATED_STD
    assert weights.abs().max().item() <= 2.0 * parameter + 1e-6
    assert abs(weights.std().item() - spread) < 0.05 * spread
    assert abs(weights.mean().item()) < 0.02 * spread
    # the number SciPy would have given for truncnorm.std(a=-2, b=2)
    assert abs(pxdesign._TRUNCATED_STD - 0.879626) < 1e-5


def test_only_the_parts_asked_for_are_moved():
    """``parts`` moves a subset; an unknown name raises before anything is moved."""

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.diffusion_module = torch.nn.Module()
            self.diffusion_module.diffusion_transformer = _module()

    model = Model()
    with pxdesign.connect(model, backend="pytorch", parts=["token"]) as moved:
        assert moved == {"token": BLOCKS}
    with pytest.raises(ValueError, match="no part"), pxdesign.connect(
        model, backend="pytorch", parts=["trunk"]
    ):
        pass
    with pytest.raises(ValueError, match="encoder_pair part needs"), pxdesign.connect(
        model, backend="pytorch", parts=["encoder_pair"]
    ):
        pass


def test_the_trunk_is_narrowed_to_one_sample_only_when_it_is_broadcast():
    """The encoder builds its pair once, from the one trunk the samples share."""
    pair = torch.randn(TOKENS, TOKENS, D_PAIR, device="cuda")
    shared = pair.expand(SAMPLES, TOKENS, TOKENS, D_PAIR)
    assert pxdesign._one_sample(shared, "z").shape[0] == 1
    assert pxdesign._one_sample(None, "z") is None
    with pytest.raises(ValueError, match="not one broadcast over the samples"):
        pxdesign._one_sample(shared.contiguous(), "z")
