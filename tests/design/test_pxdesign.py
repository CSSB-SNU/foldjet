"""PXDesign's token and atom diffusion transformers on the engine's blocks."""

import pytest
import torch

from foldjet import config
from foldjet.models.design.models import pxdesign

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


class _Tiles(torch.nn.Module):
    """A stand-in stack of ``backend``, recording the padded length it is handed."""

    def __init__(self, backend: str) -> None:
        super().__init__()
        self.lengths: list[int] = []
        self._backend = backend

    @property
    def backend(self) -> str:
        return self._backend

    def forward(
        self,
        single: torch.Tensor,
        cond: torch.Tensor,
        pair: torch.Tensor,
        mask: torch.Tensor | None = None,
    ):
        assert cond.shape[-2] == single.shape[-2]
        assert pair.shape[-2] == single.shape[-2]
        assert mask is None or int(mask.sum()) == TILED_TOKENS
        self.lengths.append(single.shape[-2])
        return single


#: A token count that is a whole design bucket (64) and not a whole tile (128), so the
#: two padding rules are told apart: 192 + 64 of bucket against 256 of tile.
TILED_TOKENS = 140


@pytest.mark.parametrize(("backend", "tile"), [("pytorch", 64), ("cuda", 128)])
def test_the_tokens_are_padded_to_the_tile_the_backend_needs(backend: str, tile: int):
    """The bucket this module publishes is the design bucket, 64.

    A backend whose kernels run whole 128-query tiles pads up to them inside the
    forward (:func:`pxdesign.token_tile`) rather than in the bucket, because the tile
    is that backend's, not PXDesign's: the fused H100 inference block's gate ends in
    ``L % 128 == 0``, and the torch and Triton paths tile nothing.
    """
    stack = _Tiles(backend)
    lead = (SAMPLES, TILED_TOKENS)
    a = torch.zeros(*lead, 8)
    s = torch.zeros(*lead, 4)
    z = torch.zeros(TILED_TOKENS, TILED_TOKENS, 3)
    out = pxdesign._engine_forward(stack, torch.nn.Identity())(a, s, z)
    assert pxdesign.BUCKET == 64
    assert pxdesign.token_tile(stack) == tile
    whole = TILED_TOKENS + pxdesign.connector.pad_to(TILED_TOKENS, tile)
    assert stack.lengths == [whole]
    assert out.shape == a.shape


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="the bf16 H100 token block's tile (64)",
)
@pytest.mark.parametrize(("dtype", "tile"), [(torch.bfloat16, 64), (torch.float32, 64)])
def test_the_h100_block_pads_to_the_bucket_only(dtype: torch.dtype, tile: int):
    """The fused H100 inference block serves bf16 and fp32 at L % 64.

    (Its last 128-row tile may hold 64 real rows.)
    """
    stack = _Tiles("cuda")
    lead = (SAMPLES, TILED_TOKENS)
    a = torch.zeros(*lead, 8, dtype=dtype, device="cuda")
    s = torch.zeros(*lead, 4, dtype=dtype, device="cuda")
    z = torch.zeros(TILED_TOKENS, TILED_TOKENS, 3, dtype=dtype, device="cuda")
    pxdesign._engine_forward(stack, torch.nn.Identity())(a, s, z)
    assert pxdesign.token_tile(stack, dtype, a.device) == tile
    assert stack.lengths == [
        TILED_TOKENS + pxdesign.connector.pad_to(TILED_TOKENS, tile)
    ]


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
                "graph": 0,  # the step itself, replayed once the loop has settled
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


def test_one_noise_row_is_upstreams_single_for_the_samples_of_a_step(monkeypatch):
    """The samples of a step share one noise level: the single is built once.

    Inside the sampler's denoiser call (:func:`pxdesign._same_noise_level`) the
    conditioning's single runs on one sample row, which every consumer broadcasts, and
    gives upstream's values (fp32 rounding apart: a GEMM of one row's size); outside it,
    and with ``design.pxdesign.one_noise`` off, it is the per-sample tensor as before.
    """
    module = _conditioning()
    features, s_inputs, s_trunk, z_trunk = _conditioning_inputs(
        torch.Generator("cuda").manual_seed(61)
    )
    hoisted = pxdesign._hoisted_conditioning(module)
    kwargs = {
        "input_feature_dict": features,
        "s_inputs": s_inputs,
        "s_trunk": s_trunk,
        "z_trunk": z_trunk,
    }
    with torch.no_grad():
        for t in (16.0, 0.73):
            level = torch.full((1, SAMPLES), t, device="cuda")
            theirs, their_pair = module(t_hat_noise_level=level, **kwargs)
            with pxdesign._same_noise_level():
                one, pair = hoisted(t_hat_noise_level=level, **kwargs)
            assert one.shape == (1, 1, TOKENS, D_COND)
            assert theirs.shape == (1, SAMPLES, TOKENS, D_COND)
            assert _relative(one.expand_as(theirs), theirs) < 1e-6
            assert torch.equal(pair, their_pair)
            full, _ = hoisted(t_hat_noise_level=level, **kwargs)
            assert torch.equal(full, theirs), "outside the sampler: every sample row"
            with (
                config.scoped_config({"design.pxdesign.one_noise": False}),
                pxdesign._same_noise_level(),
            ):
                off, _ = hoisted(t_hat_noise_level=level, **kwargs)
            assert torch.equal(off, theirs), "the switch off: every sample row"


def _encoder_model() -> torch.nn.Module:
    """A model with upstream's atom attention encoder (small, every weight random: its zero-initialised projections would make the trunk terms vanish) and the parts ``connect`` needs around it."""

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.diffusion_module = torch.nn.Module()
            encoder = upstream.AtomAttentionEncoder(
                has_coords=True,
                c_token=32,
                c_atom=D_ATOM,
                c_atompair=D_ATOMPAIR,
                c_s=16,
                c_z=12,
                n_blocks=BLOCKS,
                n_heads=ATOM_HEADS,
            )
            generator = torch.Generator("cuda").manual_seed(71)
            self.diffusion_module.atom_attention_encoder = encoder.cuda()
            for parameter in encoder.parameters():
                parameter.data = 0.3 * torch.randn(
                    parameter.shape, device="cuda", generator=generator
                )
            decoder = torch.nn.Module()
            decoder.atom_transformer = _atom_module()
            self.diffusion_module.atom_attention_decoder = decoder

    return Model().eval()


def _encoder_inputs(seed: int, atoms: int = 96, tokens: int = 24):
    generator = torch.Generator("cuda").manual_seed(seed)
    kw = {"device": "cuda", "generator": generator}
    features = {
        "ref_pos": torch.randn(atoms, 3, **kw),
        "ref_charge": torch.randn(atoms, **kw),
        "ref_mask": torch.ones(atoms, device="cuda"),
        "ref_element": torch.randn(atoms, 128, **kw),
        "ref_atom_name_chars": torch.randn(atoms, 256, **kw),
        "ref_space_uid": torch.arange(atoms, device="cuda") // 40,
        "atom_to_token_idx": torch.arange(atoms, device="cuda") * tokens // atoms,
    }
    single = torch.randn(1, tokens, 16, **kw)
    pair = torch.randn(1, tokens, tokens, 12, **kw)
    return features, single, pair


def test_the_encoders_trunk_terms_are_built_once_a_call(monkeypatch):
    """The atom conditioning and trunked pair of the encoder do not see the noisy coordinates.

    From the second step of a call the encoder runs its tail (noisy positions, atom
    transformer, aggregation) on the kept ``c_l`` / ``p_lm``: the four outputs are
    those of the encoder run whole at every step (``design.pxdesign.encoder_once`` off), bit for bit,
    and the trunk terms are built once. A new trunk, a write into the old one, and the
    switch off each build them again.
    """
    model = _encoder_model()
    encoder = model.diffusion_module.atom_attention_encoder
    built = 0
    inner_z = encoder.linear_no_bias_z.forward

    def counting(*args: object, **kwargs: object) -> torch.Tensor:
        nonlocal built
        built += 1
        return inner_z(*args, **kwargs)

    encoder.linear_no_bias_z.forward = counting
    generator = torch.Generator("cuda").manual_seed(79)

    def step(trunk: tuple, r_l: torch.Tensor) -> tuple[torch.Tensor, ...]:
        features, single, pair = trunk
        # fresh broadcast views every step, as the sampler's expand_at_dim makes them
        args = (features, r_l, single.expand(SAMPLES, -1, -1))
        return encoder(*args, pair.expand(SAMPLES, -1, -1, -1))

    def whole(trunk: tuple, r_ls: list[torch.Tensor]) -> list[tuple[torch.Tensor, ...]]:
        """The steps with the encoder run whole each time (what upstream does)."""
        with config.scoped_config({"design.pxdesign.encoder_once": False}):
            return [step(trunk, r_l) for r_l in r_ls]

    def noisy(n: int) -> list[torch.Tensor]:
        return [
            torch.randn(SAMPLES, 96, 3, device="cuda", generator=generator)
            for _ in range(n)
        ]

    def same(ours: list, theirs: list) -> bool:
        """The kept conditioning and pair are the whole run's bit for bit; the token
        and atom outputs sit on the atomics of the aggregation and the engine's
        pytorch blocks, so they are compared to rounding."""
        return all(
            torch.equal(a[2], b[2])
            and torch.equal(a[3], b[3])
            and _relative(a[0], b[0]) < 1e-5
            and _relative(a[1], b[1]) < 1e-5
            for a, b in zip(ours, theirs, strict=True)
        )

    trunk, r_ls = _encoder_inputs(73), noisy(4)
    with (
        torch.no_grad(),
        pxdesign.connect(
            model,
            backend="pytorch",
            parts=["encoder_atom", "decoder_atom", "encoder_pair"],
        ),
    ):
        theirs = whole(trunk, r_ls)
        assert built == 4
        ours = [step(trunk, r_l) for r_l in r_ls]
        assert built == 5, "one build for the 4 steps"
        assert same(ours, theirs)

        other, r_ls = _encoder_inputs(83), noisy(2)
        built = 0
        ours = [step(other, r_l) for r_l in r_ls]
        assert built == 1, "another trunk is another call, built once"
        assert same(ours, whole(other, r_ls))

        other[1].add_(0.5)  # a write into the trunk single
        built = 0
        ours = [step(other, r_l) for r_l in r_ls]
        assert built == 1, "a written trunk is built again"
        assert same(ours, whole(other, r_ls))


def test_a_replayed_step_is_the_eager_step(monkeypatch):
    """``_graphed_step`` replays the module call and nothing else.

    The sampler's random draws are outside it, so a replay has to be the eager call's
    arithmetic on the eager call's data -- and a new trunk has to re-capture rather
    than replay a graph that points at the old one.
    """
    monkeypatch.setattr(
        pxdesign.core, "config_reuse", lambda: False
    )  # with the reuse on a new trunk is refilled (tests/design/test_pxdesign_graph_reuse.py)

    class Step(torch.nn.Module):
        """A stand-in with the diffusion module's signature and no randomness."""

        def __init__(self) -> None:
            super().__init__()
            self.project = torch.nn.Linear(3, 3)
            self.calls = 0

        def forward(
            self,
            x_noisy: torch.Tensor,
            t_hat_noise_level: torch.Tensor,
            input_feature_dict: dict,
            s_inputs: torch.Tensor,
            s_trunk: torch.Tensor,
            z_trunk: torch.Tensor,
            inplace_safe: bool = False,
            chunk_size: int | None = None,
            use_conditioning: bool = True,
        ) -> torch.Tensor:
            del input_feature_dict, inplace_safe, chunk_size, use_conditioning
            self.calls += 1
            level = (
                t_hat_noise_level[..., None, None]
                if isinstance(t_hat_noise_level, torch.Tensor)
                else t_hat_noise_level  # a release that hands over a plain float
            )
            scaled = self.project(x_noisy) * level
            return scaled + s_trunk.sum() + z_trunk.sum() + s_inputs.sum()

    module = Step().cuda().eval()
    graphed = pxdesign._graphed_step(module)
    generator = torch.Generator("cuda").manual_seed(67)
    kw = {"device": "cuda", "generator": generator}
    fixed = {
        "input_feature_dict": {},
        "s_inputs": torch.randn(1, 8, 4, **kw),
        "s_trunk": torch.randn(1, 8, 4, **kw),
        "z_trunk": torch.randn(1, 8, 8, 4, **kw),
    }
    coords = [torch.randn(1, SAMPLES, 20, 3, **kw) for _ in range(6)]
    levels = [torch.full((1, SAMPLES), t, device="cuda") for t in (9.0, 4.0, 1.0)]

    with torch.no_grad():
        for i in range(pxdesign.STEP_CAPTURE_AFTER + 1):
            graphed(coords[i], levels[0], **fixed)
        if graphed.engine_runner.off:
            pytest.skip(f"this card declined the capture ({graphed.engine_runner.off})")
        assert graphed.engine_runner.captured == 1
        # a replayed step against the same step run eagerly
        replayed = graphed(coords[3], levels[1], **fixed)
        eager = module(coords[3], levels[1], **fixed)
    assert torch.equal(replayed, eager)

    # a new sampler call -- another trunk -- captures again instead of replaying
    other = dict(fixed, z_trunk=torch.randn(1, 8, 8, 4, **kw))
    with torch.no_grad():
        for i in range(pxdesign.STEP_CAPTURE_AFTER + 1):
            graphed(coords[i], levels[2], **other)
        assert graphed.engine_runner.captured == 2
        again = graphed(coords[4], levels[2], **other)
        assert torch.equal(again, module(coords[4], levels[2], **other))

    # a noise level that is a plain float has nothing to copy into a static buffer:
    # that call goes to upstream's forward eagerly and captures nothing
    with torch.no_grad():
        plain = graphed(coords[5], 2.0, **other)
        assert graphed.engine_runner.captured == 2
        assert torch.equal(plain, module(coords[5], 2.0, **other))


def test_a_pair_check_that_reads_the_host_is_answered_once_a_shape():
    """The trunked-pair check ends in a ``float``, which is a host read; on the
    per-step path it is answered once a shape and the verdict kept."""
    # upstream's own pair: one sample's values, written out over the samples
    whole = torch.randn(1, 2, pxdesign.QUERIES, pxdesign.KEYS, 4, device="cuda")
    pair = whole.expand(SAMPLES, -1, -1, -1, -1).contiguous()
    bad = pair.clone()
    bad[1] += 1.0
    # with no memory it refuses every time, which is what the other tests rely on
    with pytest.raises(ValueError, match="differs between them"):
        pxdesign._one_trunked_pair(bad)
    # with one, a shape already answered for is not read back again
    seen: set[tuple] = set()
    assert pxdesign._one_trunked_pair(pair, seen).shape[0] == 1
    assert len(seen) == 1
    assert pxdesign._one_trunked_pair(bad, seen).shape[0] == 1
    # a shape that has not been answered for still refuses
    with pytest.raises(ValueError, match="differs between them"):
        pxdesign._one_trunked_pair(bad[:, :1].contiguous(), seen)


def test_the_worker_count_comes_from_the_number_of_targets(monkeypatch):
    """The inference dataset holds one item a target, and upstream asks for 16 workers
    whatever the run is: a one-target run forks sixteen to read one JSON entry."""
    assert pxdesign.UPSTREAM_WORKERS == 16
    assert pxdesign.workers_for(0) == 0
    assert pxdesign.workers_for(1) == 0
    assert pxdesign.workers_for(pxdesign.WORKERS_FROM - 1) == 0
    assert pxdesign.workers_for(pxdesign.WORKERS_FROM) == pxdesign.WORKERS
    assert pxdesign.workers_for(10_000) == pxdesign.WORKERS

    from pxdesign.runner import inference

    class Loader:
        def __init__(self, items: int) -> None:
            self.num_workers = pxdesign.UPSTREAM_WORKERS
            self.dataset = list(range(items))

    for items, count in ((1, 0), (pxdesign.WORKERS_FROM, pxdesign.WORKERS)):
        loader = Loader(items)
        monkeypatch.setattr(
            inference,
            "get_inference_dataloader",
            lambda configs=None, loader=loader: loader,
        )
        with pxdesign.chosen_workers():
            assert inference.get_inference_dataloader(configs=None) is loader
        assert loader.num_workers == count
        # upstream's own count, asked for by name
        with pxdesign.chosen_workers("upstream"):
            inference.get_inference_dataloader(configs=None)
        assert loader.num_workers == count  # unchanged: upstream's flag is its own
        with pxdesign.chosen_workers(3):
            inference.get_inference_dataloader(configs=None)
        assert loader.num_workers == 3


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
    with (
        pytest.raises(ValueError, match="no part"),
        pxdesign.connect(model, backend="pytorch", parts=["trunk"]),
    ):
        pass
    with (
        pytest.raises(ValueError, match="encoder_pair part needs"),
        pxdesign.connect(model, backend="pytorch", parts=["encoder_pair"]),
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


def test_ccd_by_the_block_is_the_parsed_files_answers(tmp_path, monkeypatch):
    """``ccd_by_the_block`` parses each asked-for block alone, and ``get_mol_type`` /
    ``get_one_letter_code`` / ``get_all_ccd_code`` answer as they do from the full parse."""
    from biotite.structure.io.pdbx import CIFFile
    from protenix.data import ccd

    types = {
        "ALA": "L-PEPTIDE LINKING",
        "GLY": "PEPTIDE-LIKE",
        "DA": "DNA LINKING",
        "A": "RNA linking",
        "HOH": "NON-POLYMER",
        "XYZ": "L-peptide COOH carboxy terminus",
    }
    path = tmp_path / "components.cif"
    path.write_text(
        "".join(
            f"data_{code}\n_chem_comp.id {code}\n_chem_comp.type '{kind}'\n"
            f"_chem_comp.one_letter_code {'?' if code == 'HOH' else code[0]}\n#\n"
            for code, kind in types.items()
        )
    )
    monkeypatch.setenv("FOLDJET_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(ccd, "COMPONENTS_FILE", str(path))
    full = CIFFile.read(str(path))
    monkeypatch.setattr(ccd, "biotite_load_ccd_cif", lambda: full)
    probes = [*types, "NOPE", ""]
    expected = {
        "type": {c: ccd.get_mol_type.__wrapped__(c) for c in probes},
        "letter": {c: ccd.get_one_letter_code.__wrapped__(c) for c in probes},
        "codes": ccd.get_all_ccd_code(),
    }
    assert set(expected["type"].values()) == {"protein", "dna", "rna", "ligand"}
    held = ccd.biotite_load_ccd_cif

    for _ in range(2):  # the first builds and writes the index, the second reads it
        with pxdesign.ccd_by_the_block():
            assert ccd.biotite_load_ccd_cif is not held
            ccd.get_mol_type.cache_clear()
            ccd.get_one_letter_code.cache_clear()
            assert {c: ccd.get_mol_type(c) for c in probes} == expected["type"]
            assert {c: ccd.get_one_letter_code(c) for c in probes} == expected["letter"]
            assert ccd.get_all_ccd_code() == expected["codes"]
        assert ccd.biotite_load_ccd_cif is held
    assert len(list((tmp_path / "home" / "ccd").glob("block_index.*.npz"))) == 1


def _toy_denoiser(x_noisy, t_hat_noise_level, **_kwargs):
    return 0.9 * x_noisy + 0.01 * t_hat_noise_level[..., None, None] * torch.tanh(
        x_noisy
    )


def _sampled(
    sampler, seed: int, sync_debug: str = "default", n_sample: int = 25, chunk: int = 10
):
    from protenix.model.generator import InferenceNoiseScheduler

    pxdesign._RUN["seed"] = seed  # what the runner's seed_everything records
    schedule = InferenceNoiseScheduler()(N_step=24, device=torch.device("cuda"))
    single = torch.zeros(1, 4, device="cuda")
    features = {"atom_to_token_idx": torch.zeros(37, dtype=torch.long, device="cuda")}
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode(sync_debug)
    try:
        return _run(sampler, schedule, features, single, n_sample, chunk)
    finally:
        torch.cuda.set_sync_debug_mode("default")


def _run(sampler, schedule, features, single, n_sample=25, chunk=10):
    return sampler(
        denoise_net=_toy_denoiser,
        input_feature_dict=features,
        s_inputs=single,
        s_trunk=single,
        z_trunk=single,
        noise_schedule=schedule,
        N_sample=n_sample,
        diffusion_chunk_size=chunk,
        step_scale_eta={"type": "const", "min": 2.5, "max": 2.5},
    )


def _waits(sampler) -> int:
    """How many times ``sampler`` stops for the card (torch's sync debug mode, counted)."""
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _sampled(sampler, 5, "warn")
    return sum("synchronizing" in str(w.message) for w in caught)


def test_unblocked_sampler_waits_for_the_card_once_and_each_sample_is_its_own_stream():
    """Same seed, same coordinates; sample i does not depend on N or on the chunks; one wait."""
    released = pytest.importorskip("pxdesign.model.pxdesign")
    original = released.sample_diffusion
    upstream_waits = _waits(original)
    with pxdesign.unblocked_sampler():
        assert released.sample_diffusion is not original
        got = _sampled(released.sample_diffusion, 5)
        again = _sampled(released.sample_diffusion, 5)
        other = _sampled(released.sample_diffusion, 6)
        two = _sampled(released.sample_diffusion, 5, n_sample=2, chunk=4)
        four = _sampled(released.sample_diffusion, 5, n_sample=4, chunk=4)
        ragged = _sampled(released.sample_diffusion, 5, n_sample=6, chunk=4)
        waits = _waits(released.sample_diffusion)
    assert released.sample_diffusion is original
    assert torch.equal(got, again)
    assert not torch.equal(got, other)
    assert got.shape == (25, 37, 3)
    assert torch.equal(two, four[:2])
    assert torch.equal(got[:4], four)
    assert not torch.equal(got[0], got[1])
    assert torch.equal(ragged[:4], four)
    # three chunks of 24 steps: upstream waits at least once a step; here the one read
    # of the schedule is the only wait
    assert upstream_waits >= 3 * 24
    assert waits <= 1


def test_rotation_from_quaternion_is_a_rotation():
    q = torch.randn(64, 4, dtype=torch.float64)
    r = pxdesign.rotation_from_quaternion(q)
    eye = torch.eye(3, dtype=torch.float64).expand(64, 3, 3)
    assert torch.allclose(r @ r.transpose(-1, -2), eye, atol=1e-12)
    assert torch.allclose(
        torch.linalg.det(r), torch.ones(64, dtype=torch.float64), atol=1e-12
    )
    identity = pxdesign.rotation_from_quaternion(torch.tensor([[2.0, 0, 0, 0]]))
    assert torch.allclose(identity[0], torch.eye(3))


def test_augmentation_centres_rotates_and_translates_each_row_by_its_own_draws():
    x = torch.randn(3, 11, 3)
    draws = torch.randn(3, 7 + 33)
    rotation = pxdesign.rotation_from_quaternion(draws[:, :4])
    out = pxdesign._augmented(x, rotation, draws[:, 4:7])
    centred = x - x.mean(dim=-2, keepdim=True)
    # a rigid map: pairwise distances of the centred coordinates are kept
    assert torch.allclose(
        torch.cdist(out, out), torch.cdist(centred, centred), atol=1e-5
    )
    assert torch.allclose(out.mean(dim=-2), draws[:, 4:7], atol=1e-5)
    assert torch.equal(
        pxdesign._augmented(x[1:2], rotation[1:2], draws[1:2, 4:7]), out[1:2]
    )


def test_a_denoiser_that_rounds_by_batch_size_still_gives_the_same_sample(monkeypatch):
    """Every call has the chunk's width, so the rounding of a row does not depend on N."""
    released = pytest.importorskip("pxdesign.model.pxdesign")

    def by_size(x_noisy, t_hat_noise_level, **_kwargs):
        return _toy_denoiser(x_noisy, t_hat_noise_level) * (
            1 + 1e-3 * x_noisy.shape[-3]
        )

    def sampled(n_sample: int, chunk: int = 4):
        pxdesign._RUN["seed"] = 9
        from protenix.model.generator import InferenceNoiseScheduler

        schedule = InferenceNoiseScheduler()(N_step=8, device=torch.device("cuda"))
        single = torch.zeros(1, 4, device="cuda")
        features = {
            "atom_to_token_idx": torch.zeros(5, dtype=torch.long, device="cuda")
        }
        return released.sample_diffusion(
            denoise_net=by_size,
            input_feature_dict=features,
            s_inputs=single,
            s_trunk=single,
            z_trunk=single,
            noise_schedule=schedule,
            N_sample=n_sample,
            diffusion_chunk_size=chunk,
            step_scale_eta={"type": "const", "min": 2.5, "max": 2.5},
        )

    with pxdesign.unblocked_sampler():
        assert torch.equal(sampled(2), sampled(4)[:2])
        assert torch.equal(sampled(3, chunk=16), sampled(12, chunk=2)[:3])
        from foldjet.config import scoped_config

        with scoped_config({"design.pxdesign.pad_chunks": False}):
            assert not torch.equal(sampled(2), sampled(4)[:2])


class _GraphedToy:
    """A denoiser object as ``connect`` leaves one: a module whose ``forward`` is the graphed step (``engine_runner`` / ``engine_step_program``)."""

    def __init__(self) -> None:
        class Toy(torch.nn.Module):
            def forward(
                self,
                x_noisy,
                t_hat_noise_level,
                input_feature_dict,
                s_inputs,
                s_trunk,
                z_trunk,
                inplace_safe=False,
                chunk_size=None,
                use_conditioning=True,
            ):
                return _toy_denoiser(x_noisy, t_hat_noise_level) + 1e-3 * s_trunk.sum()

        self.module = Toy().cuda().eval()
        self.forward = pxdesign._graphed_step(self.module)

    def __call__(self, **kwargs):
        return self.forward(**kwargs)


def test_the_fused_step_is_the_eager_loops_step_bit_for_bit():
    """Augmentation, noise and the Euler update held in the step graph give the loop's own sample, across the draw blocks, chunks and a second call."""
    released = pytest.importorskip("pxdesign.model.pxdesign")

    def run(fused: bool, den, n_sample: int = 14):
        pxdesign._RUN["seed"] = 7
        # 39 steps (two full draw blocks and a partial one) from 160 down through the noise-adding branch (above 1.0) to 0
        schedule = torch.cat(
            (
                torch.logspace(2.2, -0.5, 39, device="cuda"),
                torch.zeros(1, device="cuda"),
            )
        )
        single = torch.linspace(-1, 1, 4, device="cuda")[None]
        features = {
            "atom_to_token_idx": torch.zeros(37, dtype=torch.long, device="cuda")
        }
        with (
            config.scoped_config({"design.pxdesign.fused_step": fused}),
            torch.no_grad(),
        ):
            return released.sample_diffusion(
                denoise_net=den,
                input_feature_dict=features,
                s_inputs=single,
                s_trunk=single,
                z_trunk=single,
                noise_schedule=schedule,
                N_sample=n_sample,
                diffusion_chunk_size=10,
                step_scale_eta={"type": "linear", "min": 1.0, "max": 2.5},
            )

    with pxdesign.unblocked_sampler():
        eager = run(False, _GraphedToy())
        den = _GraphedToy()
        fused = run(True, den)
        assert den.forward.engine_runner.program is not None, (
            den.forward.engine_runner.off
        )
        again = run(True, den)  # the same graph, written with a new call's inputs
        assert den.forward.engine_runner.captured == 1
        assert torch.equal(eager, fused)
        assert torch.equal(eager, again)
        assert torch.isfinite(fused).all()


def test_the_two_chunks_of_a_seed_in_one_graph_are_the_single_chunks_bit_for_bit():
    """``design.pxdesign.pair_graph``: two chunks as two branches of one step graph (two streams) give the chunks' own samples, for 2 and 4 chunks and a
    second call; an odd number of chunks runs unpaired."""
    released = pytest.importorskip("pxdesign.model.pxdesign")

    def run(options: dict, den, n_sample: int):
        pxdesign._RUN["seed"] = 7
        schedule = torch.cat(
            (
                torch.logspace(2.2, -0.5, 39, device="cuda"),
                torch.zeros(1, device="cuda"),
            )
        )
        single = torch.linspace(-1, 1, 4, device="cuda")[None]
        features = {
            "atom_to_token_idx": torch.zeros(37, dtype=torch.long, device="cuda")
        }
        with config.scoped_config(options), torch.no_grad():
            return released.sample_diffusion(
                denoise_net=den,
                input_feature_dict=features,
                s_inputs=single,
                s_trunk=single,
                z_trunk=single,
                noise_schedule=schedule,
                N_sample=n_sample,
                diffusion_chunk_size=10,
                step_scale_eta={"type": "linear", "min": 1.0, "max": 2.5},
            )

    with pxdesign.unblocked_sampler():
        for n_sample in (14, 40, 25):
            single = run({"design.pxdesign.pair_graph": False}, _GraphedToy(), n_sample)
            den = _GraphedToy()
            paired = run({"design.pxdesign.pair_graph": True}, den, n_sample)
            runner = den.forward.engine_runner
            if n_sample == 25:
                assert runner.program_b is None  # three chunks: unpaired
            else:
                assert runner.program_b is not None, runner.off
                again = run({"design.pxdesign.pair_graph": True}, den, n_sample)
                assert runner.captured == 1
                assert torch.equal(single, again)
            assert torch.equal(single, paired)
            assert torch.isfinite(paired).all()
