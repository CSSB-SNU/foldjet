"""PXDesign (ByteDance, Apache-2.0) with its diffusion transformers on the engine.

PXDesign designs a binder by diffusion alone: its release holds no trunk, only the
condition embedder (1.2 M parameters, once a design) and a Protenix diffusion module
(137.8 M), which the sampler runs ``N_step`` times for every batch of samples. Measured
on an H100 at the quick-start target (196 tokens, 1,250 atoms, 16 samples), one call of
that module takes 58.1 ms: the token transformer 28.0 ms (48 %), the atom attention
encoder 15.1 and the decoder 12.8 (of which their atom transformers are 12.8 and 12.8),
the conditioning 1.9.

The connector puts all three transformers on the engine's stacks -- the same blocks the
engine runs for Protenix folding, with its kernels:

* :func:`engine_token_transformer`: the 16 token blocks on
  ``TokenDiTStack("protenix", ...)``, the pair the sampler broadcasts over the samples
  taken once and its bias hoisted over them;
* :func:`engine_atom_transformer`: the 3 + 3 atom blocks of the encoder and the decoder
  on ``AtomDiTStack("protenix", ...)``, over the trunked atom pair the encoder builds
  (``[n_window, 32, 128, 16]``, the clipped 128-key window: ``AtomDiTProtenix``'s own),
  the one pair of the samples hoisted over them (:func:`_one_trunked_pair`).

The blocks share upstream's parameters (no copy), so the release's weights are what they
run, and :func:`connect` only replaces the modules' ``forward``: upstream's data
pipeline, conditioning, pair construction, sampler and output files are untouched.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

#: One block's parameters: PXDesign's own leaf names (Protenix's
#: ``DiffusionTransformerBlock``) and the engine block's (``TokenDiTProtenix``). The
#: adaptive LayerNorms keep their three parts (the cond LayerNorm, the scale with its
#: bias, the shift); ``linear_a_last`` and the transition's ``linear_s`` are the
#: sigmoid output gates.
_ATTENTION = {
    # the adaptive LayerNorm on the single input
    "layernorm_a.layernorm_s.weight": "ada_ln_in.ln_cond.weight",
    "layernorm_a.linear_s.weight": "ada_ln_in.to_scale.weight",
    "layernorm_a.linear_s.bias": "ada_ln_in.to_scale.bias",
    "layernorm_a.linear_nobias_s.weight": "ada_ln_in.to_bias.weight",
    # the projections
    "attention.linear_q.weight": "to_query.weight",
    "attention.linear_q.bias": "to_query.bias",
    "attention.linear_k.weight": "to_key.weight",
    "attention.linear_v.weight": "to_value.weight",
    "attention.linear_g.weight": "to_gate.weight",
    "attention.linear_o.weight": "to_out.weight",
    # this block's own pair bias, and the output gate from the conditioning
    "layernorm_z.weight": "ln_pair.weight",
    "linear_nobias_z.weight": "to_bias.weight",
    "linear_a_last.weight": "to_scale.weight",
    "linear_a_last.bias": "to_scale.bias",
}

#: An atom block's second adaptive LayerNorm, on the keys and values. Protenix chains it
#: after the query's (``kv = layernorm_kv(a=layernorm_a(a, s), s)``), which is what
#: ``AtomDiTProtenix`` does (``kv_norm = "chained"``).
_ATTENTION_KV = {
    "layernorm_kv.layernorm_s.weight": "ada_ln_kv.ln_cond.weight",
    "layernorm_kv.linear_s.weight": "ada_ln_kv.to_scale.weight",
    "layernorm_kv.linear_s.bias": "ada_ln_kv.to_scale.bias",
    "layernorm_kv.linear_nobias_s.weight": "ada_ln_kv.to_bias.weight",
}

_TRANSITION = {
    "adaln.layernorm_s.weight": "ada_ln_in.ln_cond.weight",
    "adaln.linear_s.weight": "ada_ln_in.to_scale.weight",
    "adaln.linear_s.bias": "ada_ln_in.to_scale.bias",
    "adaln.linear_nobias_s.weight": "ada_ln_in.to_bias.weight",
    "linear_nobias_a1.weight": "expand_a.weight",
    "linear_nobias_a2.weight": "expand_b.weight",
    "linear_nobias_b.weight": "squeeze.weight",
    "linear_s.weight": "to_scale.weight",
    "linear_s.bias": "to_scale.bias",
}


def _block_map(attention: Mapping[str, str]) -> dict[str, str]:
    return {
        **{
            f"attention_pair_bias.{theirs}": f"attention.{ours}"
            for theirs, ours in attention.items()
        },
        **{
            f"conditioned_transition_block.{theirs}": f"transition.{ours}"
            for theirs, ours in _TRANSITION.items()
        },
    }


#: The token block's leaves (``DiffusionTransformerBlock``, self attention).
TOKEN_BLOCK = _block_map(_ATTENTION)

#: The atom block's leaves: the token block's, and the K / V AdaLN that
#: ``cross_attention_mode`` adds.
ATOM_BLOCK = _block_map({**_ATTENTION, **_ATTENTION_KV})


#: Tokens are padded up to a multiple of this before the token blocks: the H100
#: inference kernels run whole tiles of 128 queries.
BUCKET = 128

#: What a pair holds without a leading sample axis: ``(L, L, d_pair)``.
_PAIR_DIMS = 3

#: What the trunked atom pair holds without a leading sample axis:
#: ``(n_window, 32, 128, d_pair)``.
_ATOM_PAIR_DIMS = 4

#: The atom blocks' window: 32 queries attending to 128 keys.
QUERIES, KEYS = 32, 128


def _shape(module: torch.nn.Module) -> tuple[int, int, int, int, int]:
    """``(n_blocks, d_single, d_cond, d_pair, n_head)`` read off upstream's blocks."""
    blocks = list(module.blocks)
    first = blocks[0]
    bias = first.attention_pair_bias.linear_nobias_z.weight  # [n_head, d_pair]
    query = first.attention_pair_bias.attention.linear_q.weight  # [d_single, d_single]
    cond = first.attention_pair_bias.layernorm_a.linear_s.weight  # [d_single, d_cond]
    return len(blocks), query.shape[0], cond.shape[1], bias.shape[1], bias.shape[0]


#: CUDA capability -> the engine backend of the blocks. The same table the RFD4 trunk
#: keeps (:data:`foldjet.design.rfd4._BACKENDS`): the cards these blocks were measured
#: on.
_BACKENDS = {(9, 0): "cuda", (12, 0): "triton"}


def backend_for_this_gpu() -> str:
    """The engine backend measured for the visible card (H100, RTX 5090)."""
    if not torch.cuda.is_available():
        msg = "the engine diffusion transformers need a CUDA GPU"
        raise ValueError(msg)
    capability = torch.cuda.get_device_capability()
    if capability not in _BACKENDS:
        msg = (
            f"no engine diffusion transformer for CUDA capability {capability} "
            "(supported: H100, RTX 5090)"
        )
        raise ValueError(msg)
    return _BACKENDS[capability]


def _tie(
    stack: torch.nn.Module,
    blocks: Sequence[torch.nn.Module],
    leaves: Mapping[str, str],
    what: str,
) -> None:
    """Make every parameter of ``stack``'s blocks upstream's own object (no copy).

    The stack comes from :func:`_on_meta`, so every one of its parameters is a meta
    tensor until this replaces it; what is left on meta afterwards would be a parameter
    the map does not name, which is why :func:`_on_meta` checks for one.
    """
    for index, block in enumerate(blocks):
        theirs = dict(block.named_parameters())
        ours = stack.blocks[index]
        named = dict(ours.named_parameters())
        if set(theirs) != set(leaves):
            unknown = sorted(set(theirs) - set(leaves))
            missing = sorted(set(leaves) - set(theirs))
            msg = (
                f"block {index} is not PXDesign's {what} block: "
                f"unmapped {unknown}, absent {missing}"
            )
            raise KeyError(msg)
        for their_name, our_name in leaves.items():
            source, target = theirs[their_name], named[our_name]
            if source.shape != target.shape:
                msg = (
                    f"block {index} {their_name} -> {our_name}: "
                    f"{tuple(source.shape)} against {tuple(target.shape)}"
                )
                raise ValueError(msg)
            owner, _, leaf = our_name.rpartition(".")
            ours.get_submodule(owner)._parameters[leaf] = source  # noqa: SLF001


def _on_meta(build: Callable[[], torch.nn.Module]) -> torch.nn.Module:
    """Build a stack whose tensors are all meta, for :func:`_tie` to replace.

    The blocks are only a place to hang upstream's parameters, and drawing 132 M of
    them to throw away costs ~12 s (the engine's truncated normal is scipy's). Built on
    the meta device there is nothing to draw.
    """
    with torch.device("meta"):
        return build()


def _real(stack: torch.nn.Module, what: str) -> torch.nn.Module:
    """``stack`` once :func:`_tie` has run: nothing of it may be left on meta."""
    left = [
        name
        for name, tensor in (*stack.named_parameters(), *stack.named_buffers())
        if tensor.device.type == "meta"
    ]
    if left:
        msg = f"the engine {what} stack kept nothing for {left}"
        raise ValueError(msg)
    return stack


def engine_token_transformer(
    module: torch.nn.Module, *, backend: str = "auto"
) -> torch.nn.Module:
    """The engine stack for upstream's ``DiffusionTransformer``, sharing its parameters.

    ``module``: PXDesign's ``diffusion_module.diffusion_transformer``. Every parameter
    of the returned stack IS upstream's parameter object, so the release's weights are
    what runs and nothing is copied; a leaf either module has and the other does not
    raises. ``backend``: ``"auto"`` is :func:`backend_for_this_gpu`, else an engine
    backend.
    """
    from foldjet_engine.modules.dit_stack import TokenDiTStack

    n_blocks, d_single, d_cond, d_pair, n_head = _shape(module)
    stack = _on_meta(
        lambda: TokenDiTStack(
            "protenix",
            n_blocks,
            d_single=d_single,
            d_cond=d_cond,
            d_pair=d_pair,
            n_head=n_head,
            backend=backend_for_this_gpu() if backend == "auto" else backend,
        )
    )
    _tie(stack, module.blocks, TOKEN_BLOCK, "token")
    return _real(stack, "token")


def engine_atom_transformer(
    module: torch.nn.Module, *, backend: str = "auto"
) -> torch.nn.Module:
    """The engine stack for upstream's ``AtomTransformer``, sharing its parameters.

    ``module``: the ``atom_transformer`` of PXDesign's atom attention encoder or
    decoder. Its window must be Protenix's 32 x 128, which is what the engine's
    ``AtomDiTProtenix`` block has (with its clipped key window, ``key_window="pad"``).
    As in :func:`engine_token_transformer`, the stack runs upstream's own parameters.
    """
    from foldjet_engine.modules.dit_stack import AtomDiTStack

    if (module.n_queries, module.n_keys) != (QUERIES, KEYS):
        msg = (
            f"the engine atom blocks take a {QUERIES} x {KEYS} window, upstream's is "
            f"{module.n_queries} x {module.n_keys}"
        )
        raise ValueError(msg)
    inner = module.diffusion_transformer
    n_blocks, d_single, d_cond, d_pair, n_head = _shape(inner)
    stack = _on_meta(
        lambda: AtomDiTStack(
            "protenix",
            n_blocks,
            d_single=d_single,
            d_cond=d_cond,
            d_pair=d_pair,
            n_head=n_head,
            backend=backend_for_this_gpu() if backend == "auto" else backend,
        )
    )
    _tie(stack, inner.blocks, ATOM_BLOCK, "atom")
    return _real(stack, "atom")


def _engine_forward(stack: torch.nn.Module, upstream: torch.nn.Module):
    """Upstream's ``forward(a, s, z, ...)`` on the engine's ``(single, cond, pair)``."""

    def forward(a, s, z, *args, **kwargs):  # noqa: ANN001, ANN202
        del args, kwargs  # chunking and in-place flags are the torch path's own
        # the sampler hands every sample the same pair, as a broadcast view (stride 0
        # over the sample axes, or an axis of one sample, which upstream's expand to a
        # single sample leaves written): the engine's blocks take that one pair and
        # hoist its bias over the samples, which is what makes them worth the swap
        while z.dim() > _PAIR_DIMS:
            if z.shape[0] != 1 and z.stride(0) != 0:
                msg = (
                    "the engine stack takes one pair for all samples; this call's pair "
                    f"{tuple(z.shape)} is not a broadcast of one ({z.stride()})"
                )
                raise ValueError(msg)
            z = z[0]
        if a.shape[-2] != z.shape[0] or z.shape[0] != z.shape[1]:
            msg = f"pair {tuple(z.shape)} does not match the single {tuple(a.shape)}"
            raise ValueError(msg)
        lead, length, width = a.shape[:-2], a.shape[-2], a.shape[-1]
        single = a.reshape(-1, 1, length, width)  # [A, B=1, L, d]
        cond = s.expand(*a.shape[:-1], s.shape[-1]).reshape(-1, 1, length, s.shape[-1])
        pair = z.unsqueeze(0)
        padded = -length % BUCKET
        mask = None
        if padded:
            # the fused blocks run whole tiles: the tokens are padded up to a tile and
            # the padding masked out of the keys, as the folding path pads its buckets
            single = torch.nn.functional.pad(single, (0, 0, 0, padded))
            cond = torch.nn.functional.pad(cond, (0, 0, 0, padded))
            pair = torch.nn.functional.pad(pair, (0, 0, 0, padded, 0, padded))
            mask = torch.zeros(
                1, length + padded, dtype=torch.bool, device=single.device
            )
            mask[:, :length] = True
        out = stack(single, cond, pair, mask)
        return out[:, 0, :length].reshape(*lead, length, width)

    del upstream
    return forward


#: How far apart, in units of the pair's own rounding (ULPs), the samples' trunked pairs
#: may be and still count as the one pair. Upstream's own arithmetic is not bit-equal
#: across the samples of a large chunk: at ``--sample_diffusion_chunk_size 32`` one row
#: of 32 came out one ULP from the rest (the GEMM over the chunk splits its work by the
#: chunk's size). A pair that really differed between samples would be whole parts away,
#: not a rounding.
_SAMPLE_ULPS = 8


def _one_trunked_pair(pair: torch.Tensor) -> torch.Tensor:
    """The one ``[1, n_window, 32, 128, d_pair]`` the samples of a call share.

    Upstream builds the trunked atom pair from the reference features, the trunk single
    and the trunk pair, all of which the sampler expands over the samples: the pair that
    comes out repeats over them, but as a written tensor, not as a broadcast view, and
    only to its own rounding (:data:`_SAMPLE_ULPS`). The engine's blocks hoist one
    pair's bias for all the samples, so the repetition is checked here, on every call,
    rather than assumed.
    """
    if pair.shape[0] == 1 or pair.stride(0) == 0:
        return pair[:1]
    one = pair[:1]
    tolerance = _SAMPLE_ULPS * torch.finfo(pair.dtype).eps
    apart = (pair - one).abs().amax()
    scale = one.abs().amax()
    if float(apart) > tolerance * float(scale):
        msg = (
            "the engine atom blocks hoist one pair bias for all the samples, and this "
            f"call's trunked pair {tuple(pair.shape)} differs between them by "
            f"{float(apart):.3e}, past the {tolerance * float(scale):.3e} that is "
            f"rounding on {float(scale):.3e}"
        )
        raise ValueError(msg)
    return one


def _engine_atom_forward(stack: torch.nn.Module, upstream: torch.nn.Module):
    """Upstream's ``AtomTransformer.forward(q, c, p)`` on the engine's atom stack.

    The samples are the engine's augmentation axis ``A`` over one fold, whose trunked
    pair is :func:`_one_trunked_pair`. The atoms need no padding (the blocks window
    them themselves, ``n_window = ceil(N / 32)``), and the keys a window's clip leaves
    out are off without a mask, as upstream's local bias has them.
    """

    def forward(q, c, p, *args, **kwargs):  # noqa: ANN001, ANN202
        del args, kwargs  # chunking and in-place flags are the torch path's own
        if p.dim() != q.dim() + _PAIR_DIMS - 1:
            msg = (
                f"the trunked atom pair {tuple(p.shape)} does not go with the atoms "
                f"{tuple(q.shape)}"
            )
            raise ValueError(msg)
        lead, atoms, width = q.shape[:-2], q.shape[-2], q.shape[-1]
        windows = -(-atoms // QUERIES)
        if tuple(p.shape[-_ATOM_PAIR_DIMS:-1]) != (windows, QUERIES, KEYS):
            msg = (
                f"the trunked atom pair must be [..., {windows}, {QUERIES}, {KEYS}, "
                f"d_pair] for {atoms} atoms, got {tuple(p.shape)}"
            )
            raise ValueError(msg)
        pair = _one_trunked_pair(p.reshape(-1, *p.shape[-_ATOM_PAIR_DIMS:]))
        single = q.reshape(-1, 1, atoms, width)  # [A=sample, B=1, N, d]
        cond = c.expand(*q.shape[:-1], c.shape[-1])
        cond = cond.reshape(-1, 1, atoms, cond.shape[-1])
        out = stack(single, cond, pair)
        return out[:, 0].reshape(*lead, atoms, width)

    del upstream
    return forward


def _one_sample_encoder(encoder: torch.nn.Module):
    """Upstream's atom attention encoder over ONE sample's trunk single and pair.

    The sampler hands the encoder the trunk single and pair expanded over the samples
    (``expand_at_dim``: a stride-0 view), and the encoder then norms, projects and
    broadcasts them into the atom pair once per sample -- the same values written
    ``N_sample`` times. At 64 designs a call that was 14.6 ms of a 56 ms step, over a
    2.4 GiB read of the same pair.

    Taking the one sample back out of those two inputs computes them once. What comes
    out keeps the samples wherever they differ: the token representation and the atom
    single are built from the noisy coordinates, which are per sample. The atom
    conditioning and the trunked atom pair come back with one sample, which is what the
    engine's atom blocks take (:func:`_one_trunked_pair`) -- so this part needs
    ``encoder_atom`` and ``decoder_atom``, the two that read them.
    """
    inner = encoder.forward

    def forward(input_feature_dict, r_l=None, s=None, z=None, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        return inner(
            input_feature_dict,
            r_l,
            _one_sample(s, "the trunk single"),
            _one_sample(z, "the trunk pair"),
            *args,
            **kwargs,
        )

    return forward


def _one_sample(x: torch.Tensor | None, what: str) -> torch.Tensor | None:
    """``x`` with its sample axis narrowed to one, if the samples share it."""
    if x is None or x.dim() < _PAIR_DIMS or x.shape[0] == 1:
        return x
    if x.stride(0) != 0:
        msg = (
            f"{what} {tuple(x.shape)} is not one broadcast over the samples "
            f"({x.stride()}): the encoder cannot build its pair once for them"
        )
        raise ValueError(msg)
    return x[:1]


#: The transformers :func:`connect` moves: ``name -> (where the module sits under the
#: diffusion module, the stack builder, the forward)``.
_PARTS = (
    ("token", ("diffusion_transformer",), engine_token_transformer, _engine_forward),
    (
        "encoder_atom",
        ("atom_attention_encoder", "atom_transformer"),
        engine_atom_transformer,
        _engine_atom_forward,
    ),
    (
        "decoder_atom",
        ("atom_attention_decoder", "atom_transformer"),
        engine_atom_transformer,
        _engine_atom_forward,
    ),
    # no stack of its own: upstream's encoder, over one sample of the trunk
    ("encoder_pair", ("atom_attention_encoder",), None, _one_sample_encoder),
)

#: The names :func:`connect` takes.
PARTS = tuple(name for name, *_ in _PARTS)

#: A part that only works with others (the two that read what it narrows).
_NEEDS = {"encoder_pair": ("encoder_atom", "decoder_atom")}


@contextlib.contextmanager
def connect(
    model: torch.nn.Module,
    *,
    backend: str = "auto",
    parts: Sequence[str] | None = None,
) -> Iterator[dict[str, int]]:
    """Run ``model``'s diffusion transformers on the engine for the duration.

    ``model``: PXDesign's ``ProtenixDesign``. ``parts``: which of :data:`PARTS` to move
    (all of them by default). Yields ``{part: blocks moved}``, 0 for a part that moves
    no blocks (``encoder_pair``). The module objects stay upstream's (their parameters,
    their place in the model): only the ``forward`` the sampler calls is the engine's,
    so upstream's conditioning, sampler and dumper are untouched.
    """
    wanted = set(PARTS) if parts is None else set(parts)
    unknown = sorted(wanted - set(PARTS))
    if unknown:
        msg = f"PXDesign has no part {unknown}; known: {list(PARTS)}"
        raise ValueError(msg)
    for name, needs in _NEEDS.items():
        if name in wanted and not wanted.issuperset(needs):
            msg = f"the {name} part needs {list(needs)}, which this call does not move"
            raise ValueError(msg)
    moved: dict[str, int] = {}
    restore: list[tuple[torch.nn.Module, object]] = []
    try:
        for name, path, build, wrap in _PARTS:
            if name not in wanted:
                continue
            module = model.diffusion_module
            for step in path:
                module = getattr(module, step)
            stack = None if build is None else build(module, backend=backend)
            restore.append((module, module.forward))
            module.forward = wrap(module) if stack is None else wrap(stack, module)
            moved[name] = 0 if stack is None else len(stack.blocks)
        yield moved
    finally:
        for module, original in restore:
            module.forward = original


@contextlib.contextmanager
def connected_models(
    *, backend: str = "auto", parts: Sequence[str] | None = None
) -> Iterator[list[dict[str, int]]]:
    """Connect (:func:`connect`) every PXDesign model a run builds, as it is first used.

    Upstream's runner builds its ``ProtenixDesign`` itself, so there is no model to hand
    :func:`connect` before the run: this puts the engine's stacks on each one at its
    first call and takes them off again at the end. Yields the list the moves are
    appended to, one entry per model.
    """
    from pxdesign.model import pxdesign as released

    inner = released.ProtenixDesign.forward
    moves: list[dict[str, int]] = []
    seen: set[int] = set()
    held = contextlib.ExitStack()

    def forward(self, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        if id(self) not in seen:
            seen.add(id(self))
            moves.append(
                held.enter_context(connect(self, backend=backend, parts=parts))
            )
        return inner(self, *args, **kwargs)

    released.ProtenixDesign.forward = forward
    try:
        with held:
            yield moves
    finally:
        released.ProtenixDesign.forward = inner


def design(argv: Sequence[str], *, backend: str = "auto") -> list[dict[str, int]]:
    """Run upstream's ``pxdesign`` CLI with ``argv``, its transformers on the engine.

    ``argv``: upstream's own ``infer`` arguments (``-i``, ``-o``, ``--N_sample`` ...),
    which this neither reads nor rewrites, so a release's options stay its own. Returns
    what :func:`connected_models` moved.
    """
    from pxdesign.runner.cli import cli

    with connected_models(backend=backend) as moves:
        cli.main(args=list(argv), standalone_mode=False)
    return moves
