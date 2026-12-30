"""ef2inv (ESMFold2 binder design, the Biohub ``esm`` cookbook, MIT) on the engine.

ef2inv designs a binder by **gradient descent on a soft sequence**: every step folds
the target-plus-binder complex with ESMFold2-Experimental, reads a loss off the
distogram and back-propagates it into ``res_type_soft``. Upstream's own forward says
so -- ``torch.set_grad_enabled(res_type_soft is not None)`` opens the trunk region,
and ``FoldingTrunk.forward`` wraps every block in ``torch.utils.checkpoint`` exactly
when ``torch.is_grad_enabled()``. A connector with only a forward is useless here.

The trunk is the step. Measured on an H100 at a 210-token complex (a 150-residue
target and a 60-mer binder, the Fast family's 24 ``PairUpdateBlock`` at ``d_pair``
256), one design step is 358 ms on upstream's own best settings
(``set_chunk_size(None)`` + ``set_kernel_backend("cuequivariance")``), and the
trunk's forward and backward are about 90 % of it; the embedder, the one-step
diffusion sample and the confidence head are no-grad and together under 11 %.

ESMFold2's trunk block is a pair-only Pairformer block with **no triangle attention
and no single track** (``tri_mul_out``, ``tri_mul_in``, ``pair_transition``), which
the engine has as :class:`~foldjet_engine.modules.pairformer.PairformerBlock` with
``use_triangle_attention=False`` and ``d_single=0``:

* the two triangle multiplications on ``TriangleMultiplication(model="esmfold2")``
  at ``d_pair = d_hidden = 256`` -- upstream's ``latent_channels`` IS its
  ``input_channels``, not AF3's 128, and that width is what the H100 TriMul kernel
  has to take (:data:`GRANULE`);
* the pair transition on ``Transition(256, n=4)`` (LayerNorm + SwiGLU, no biases),
  upstream's packed ``w12`` split into the engine's ``expand_a`` / ``expand_b``.

Nothing is copied: every engine leaf is upstream's own ``Parameter``, or a contiguous
row view of one where upstream packs several projections into one matrix
(``proj_bundle``'s four quarters, ``w12``'s two halves), so the release's storage is
what runs. :func:`connect` only replaces ``FoldingTrunk.forward`` and restores it at
exit, so upstream's design loop, its loss, its sampler and its output files are
untouched.

The tying, the backend choice, the bucket and the ``connect`` contextmanager itself are
:mod:`foldjet.models.design.shared.connector`, the contract every design connector shares; what is
here is ESMFold2's own: the leaf maps, the grad-route length contract and the memory
plan (``recompute``).
"""

from __future__ import annotations

import contextlib
import functools
from typing import TYPE_CHECKING, Any

import torch

from foldjet.config import get_config
from foldjet.models.design.shared import connector

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

#: One triangle multiplication's leaves that map one-to-one (ESMFold2's
#: ``TriangleMultiplicativeBlock`` -> the engine's ``TriangleMultiplication``).
#: ``norm_start`` is the input LayerNorm, ``norm_mix`` the one over the contraction
#: (width ``latent_channels``), ``proj_emit`` the output projection and ``proj_gate``
#: the output gate.
_TRIMUL = {
    "norm_start.weight": "ln_pair.weight",
    "norm_start.bias": "ln_pair.bias",
    "norm_mix.weight": "ln_out.weight",
    "norm_mix.bias": "ln_out.bias",
    "proj_emit.weight": "to_out.weight",
    "proj_gate.weight": "to_gate.weight",
}

#: ESMFold2 packs the whole front of the triangle multiplication into one
#: ``Linear(c, 4c)``: ``bundled.split(2c)`` is ``(signal, gate_logits)`` and each of
#: those ``chunk(2)`` into the left and the right stream. So the four quarters of
#: ``proj_bundle``, in rows, are ``left``, ``right``, ``left_gate``, ``right_gate``
#: -- the engine's four separate ``Linear(c, c)``, each a contiguous row view of
#: upstream's weight.
_TRIMUL_QUARTERS = (
    "to_left.weight",
    "to_right.weight",
    "to_left_gate.weight",
    "to_right_gate.weight",
)

#: The pair transition's leaves. ``ffn.w12`` is the packed
#: ``[silu half | gate half]`` of upstream's SwiGLU (``silu(x1) * x2``), which is the
#: engine's ``expand_a`` / ``expand_b``.
_TRANSITION = {
    "norm.weight": "ln_in.weight",
    "norm.bias": "ln_in.bias",
    "ffn.w3.weight": "squeeze.weight",
}

_TRANSITION_HALVES = ("expand_a.weight", "expand_b.weight")


#: A ``PairUpdateBlock``'s one-to-one leaves -> the engine ``PairformerBlock``'s. The
#: two triangle multiplications sit under the ``_engine`` attribute of upstream's thin
#: wrapper.
BLOCK: dict[str, str] = {
    **connector.under("tri_mul_out._engine", _TRIMUL, "tri_multi_outgoing"),
    **connector.under("tri_mul_in._engine", _TRIMUL, "tri_multi_incoming"),
    **connector.under("pair_transition", _TRANSITION, "transition_pair"),
}

#: ``theirs -> (ours, ...)`` for the packed projections: the four quarters of each
#: ``proj_bundle`` and the two halves of ``w12``, in upstream's own order.
BLOCK_PACKED: dict[str, tuple[str, ...]] = {
    "tri_mul_out._engine.proj_bundle.weight": tuple(
        f"tri_multi_outgoing.{name}" for name in _TRIMUL_QUARTERS
    ),
    "tri_mul_in._engine.proj_bundle.weight": tuple(
        f"tri_multi_incoming.{name}" for name in _TRIMUL_QUARTERS
    ),
    "pair_transition.ffn.w12.weight": tuple(
        f"transition_pair.{name}" for name in _TRANSITION_HALVES
    ),
}

#: CUDA capability -> the engine backend of these blocks: the diffusion models' one table
#: (:data:`foldjet.models.design.shared.connector.GENERATIVE_BACKENDS`), the cards the blocks were measured on.
_BACKENDS = connector.GENERATIVE_BACKENDS

#: The design bucket: tokens are padded up to a multiple of this before the blocks.
BUCKET = connector.BUCKET

#: The H100 TriMul training path at ``d_pair = d_hidden = 256`` tiles whole rows of 128
#: (``trimul_h100.TRAINING_GRANULE``), but a grad-enabled call is NOT padded to it here: it
#: buckets at :data:`BUCKET` (64, the design rule) like every other call, and the engine pads
#: the key axis to the granule itself (``trimul_h100.update_rowpadded``: ``R x Lp`` planes, not
#: ``Lp x Lp``). Measured under a CUDA graph (24 blocks, fwd + recompute + bwd, H100) that is
#: 6-22 % faster than padding to 128 here at 64, 130-190 and 270-300 tokens and the same
#: elsewhere. ``tests/design/test_ef2inv.py::test_grad_route_takes_any_length_by_padding_to_the_granule``.
GRANULE = connector.GRANULE

#: Tokens past which the H100 TriMul training path stops serving ``d_pair`` 256
#: (``trimul_h100._serves_one``: D256 beyond L 1024 is inference only).
MAX_GRAD_TOKENS = 1024


def backend_for_this_gpu() -> str:
    """Give the engine backend measured for the visible card (H100, RTX 5090)."""
    return connector.backend_for_gpu(_BACKENDS, blocks="trunk blocks", kind="trunk")


def _widths(block: torch.nn.Module) -> dict[str, int]:
    """Read the widths of one upstream ``PairUpdateBlock`` off its own parameters."""
    bundle = block.tri_mul_out._engine.proj_bundle.weight
    d_pair = int(bundle.shape[1])  # [4 * latent, d_pair]
    hidden = int(block.pair_transition.ffn.w12.weight.shape[0]) // 2
    return {
        "d_pair": d_pair,
        "d_hidden_tri_multi": int(bundle.shape[0]) // 4,
        "pair_transition_n": hidden // d_pair,
    }


def engine_trunk(module: torch.nn.Module, *, backend: str = "auto") -> torch.nn.Module:
    """Build the engine stack for one ESMFold2 ``FoldingTrunk``, sharing its weights.

    ``module``: a ``FoldingTrunk`` (the design trunk, or the confidence head's). Every
    parameter of the returned stack IS upstream's parameter object, or a contiguous
    view of one for the packed projections, so the release's weights are what runs. A
    leaf either module has and the other does not raises. ``backend``: ``"auto"`` is
    :func:`backend_for_this_gpu`, else an engine backend.
    """
    from foldjet_engine.modules.pairformer import Pairformer, PairformerConfig

    blocks = list(module.blocks)
    if not blocks:
        msg = "upstream's trunk has no blocks"
        raise ValueError(msg)
    first = blocks[0]
    for name in ("tri_mul_out", "tri_mul_in", "pair_transition"):
        if not hasattr(first, name):
            msg = (
                f"upstream's trunk block has no {name}: it is not an ESMFold2 "
                "PairUpdateBlock"
            )
            raise ValueError(msg)
    config = PairformerConfig(
        model="esmfold2",
        n_block=len(blocks),
        p_drop=0.0,  # ESMFold2's trunk is DropoutResidual(0.0): no dropout anywhere
        use_triangle_attention=False,  # ESMFold2's trunk has none
        d_single=0,  # nor a single track
        **_widths(first),
    )
    stack = connector.on_meta(
        lambda: Pairformer(
            config, backend=backend_for_this_gpu() if backend == "auto" else backend
        )
    )
    connector.tie(
        stack.pairformer_blocks,
        blocks,
        connector.Leaves(BLOCK, packed=BLOCK_PACKED),
        upstream_is="an ESMFold2 trunk block",
        engine_is="trunk",
    )
    stack.train(module.training)  # upstream's mode, not nn.Module's default
    return connector.real(stack, "trunk")


#: Pair masks :func:`_residue_mask` has already checked, by identity -- see there.
#: The value keeps a reference to the tensor, so its storage cannot be freed and its
#: address reused by another one while the entry stands.
_CHECKED_MASKS: dict[tuple[int, int, tuple[int, ...]], torch.Tensor] = {}

#: How many of those to hold before dropping the lot. A run folds one complex, so this
#: is never reached; it is there so a caller that builds a fresh mask every call pays
#: the check again rather than growing this dictionary without end.
_CHECKED_MASKS_MAX = 8


def _residue_mask(
    pair_mask: torch.Tensor | None, pair: torch.Tensor
) -> torch.Tensor | None:
    """Read upstream's ``[B, L, L]`` pair mask as the engine's ``[B, L]`` bool mask.

    ESMFold2 builds it as the outer product of the token mask
    (``tok_mask[:, :, None] * tok_mask[:, None, :]``), so its diagonal is that mask; a
    pair mask that is not such an outer product is refused rather than squeezed.

    That refusal is :func:`connector.residue_mask`'s ``torch.equal``, and a
    ``torch.equal`` on CUDA tensors is a **device-to-device-then-host read**: it
    synchronises. Run on every trunk call it costs little time and one thing that
    cannot be bought back -- a step holding a synchronisation **cannot be captured as
    a CUDA graph** (measured: one connected block refuses with
    ``cudaErrorStreamCaptureInvalidated`` with the mask and captures without it, on
    both backends, forward alone and forward+backward). A trajectory folds the same
    complex a few hundred times, so the mask is checked **once per tensor** and
    remembered by identity (address, version, shape); a mask this process has not seen
    is checked as before, blocking once. The refusal is the same refusal, and after
    the warm-up the steady state holds no host read at all.
    """
    if pair_mask is None:
        return None
    if pair_mask.dim() != pair.dim() - 1 or pair_mask.shape[:3] != pair.shape[:3]:
        msg = (
            f"the pair mask {tuple(pair_mask.shape)} does not go with the pair "
            f"{tuple(pair.shape)}"
        )
        raise ValueError(msg)
    version = pair_mask._version
    key = (pair_mask.data_ptr(), version, tuple(pair_mask.shape))
    seen = _CHECKED_MASKS.get(key)
    if seen is not None:
        return seen.diagonal(dim1=-2, dim2=-1) > 0
    residue = connector.residue_mask(pair_mask)
    if len(_CHECKED_MASKS) >= _CHECKED_MASKS_MAX:
        # a run folds one complex; this is a leak guard, not a cache
        _CHECKED_MASKS.clear()
    _CHECKED_MASKS[key] = pair_mask
    return residue


def _bucket(*, grad: bool) -> int:
    """Give the multiple this call's tokens are padded up to (bucket or granule)."""
    del grad  # a grad call buckets like any other: the engine pads to its own granule
    return BUCKET


def _prepare(
    stack: torch.nn.Module,
    pair: torch.Tensor,
    residue: torch.Tensor | None,
    *,
    grad: bool,
) -> connector.Padded:
    """Cast and pad the pair and the mask as the stack's backend wants them.

    A kernel backend's kernels compute in bfloat16 -- on them the WHOLE block is
    bf16, including the residual chain, where upstream's bf16 autocast region rounds
    the updates but adds them into the pair in the dtype it was handed (see
    ``docs/guides/DESIGN.md`` for what that costs) -- and they take whole tiles of
    rows, so the pair and the mask are padded up to :func:`_bucket` and the padding
    masked out of every update's keys, as the folding path masks its buckets. The
    ``pytorch`` backend takes the call as it comes.
    """
    return connector.cast_and_pad(
        pair,
        residue,
        dtype=connector.activation_dtype(stack.backend),
        multiple=1 if stack.backend == "pytorch" else _bucket(grad=grad),
    )


def _engine_forward(
    stack: torch.nn.Module,
    upstream: torch.nn.Module,
    *,
    recompute: bool = True,
):
    """Run upstream's ``FoldingTrunk.forward(pair, pair_attention_mask=...)`` here.

    ``recompute``: keep upstream's memory plan, which checkpoints every block and
    recomputes it in backward (``FoldingTrunk.forward``). ``False`` keeps the
    activations instead: the engine's blocks save less than upstream's statements do,
    so the trunk fits without the second forward. The pad and the dtype cast happen
    ONCE per trunk call, not once per block.
    """
    from torch.utils.checkpoint import checkpoint

    def forward(
        pair: torch.Tensor, pair_attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        out_dtype = pair.dtype
        grad = torch.is_grad_enabled()
        length = pair.shape[1]
        if grad and length > MAX_GRAD_TOKENS and stack.backend != "pytorch":
            msg = (
                f"{length} tokens with grad enabled: the H100 TriMul training path "
                f"serves d_pair 256 up to {MAX_GRAD_TOKENS} tokens "
                "(foldjet.models.design.hallucination.ef2inv.MAX_GRAD_TOKENS); run it on the torch path"
            )
            raise ValueError(msg)
        residue = _residue_mask(pair_attention_mask, pair)
        ready = _prepare(stack, pair, residue, grad=grad)
        pair, residue = ready.pair, ready.mask
        for block in stack.pairformer_blocks:
            if grad and recompute:
                pair = checkpoint(block, pair, residue, use_reentrant=False)
            else:
                pair = block(pair, residue)
        if ready.pad:
            pair = pair[:, :length, :length]
        return pair if pair.dtype == out_dtype else pair.to(out_dtype)

    del upstream
    return forward


#: The trunks :func:`connect` moves, each on :func:`engine_trunk`.
_PARTS = (
    connector.Part("trunk", ("folding_trunk",), engine_trunk, _engine_forward),
    connector.Part(
        "confidence",
        ("confidence_head", "folding_trunk"),
        engine_trunk,
        _engine_forward,
    ),
    # the released (non-experimental) model's two extra pair stacks
    connector.Part("lm_encoder", ("lm_encoder",), engine_trunk, _engine_forward),
    connector.Part("coda", ("parcae_coda",), engine_trunk, _engine_forward),
)

#: The names :func:`connect` takes.
PARTS = connector.names(_PARTS)


def connect(
    model: torch.nn.Module,
    *,
    backend: str = "auto",
    parts: Sequence[str] | None = None,
    recompute: bool = True,
) -> contextlib.AbstractContextManager[dict[str, int]]:
    """Run ``model``'s folding trunks on the engine for the duration.

    ``model``: an ``ESMFold2ExperimentalModel`` (what ef2inv designs with) or an
    ``ESMFold2Model``. ``parts``: which of :data:`PARTS` to move (all the model has,
    by default); a part this model does not carry is skipped. ``recompute``: keep
    upstream's per-block checkpointing in backward (:func:`_engine_forward`). Yields
    ``{part: blocks moved}``. The module objects stay upstream's (their parameters,
    their place in the model): only the ``forward`` the loop calls is the engine's, so
    upstream's design loop, loss and sampler are untouched.
    """
    return connector.connected(
        model,
        _PARTS,
        parts=parts,
        backend=backend,
        upstream="ESMFold2",
        noun="trunk",
        # a model that has the attribute but no blocks is not one of these trunks
        holds=lambda module: hasattr(module, "blocks"),
        require_one="trunks",
        recompute=recompute,
    )


# --------------------------------------------------------------------------------
# the shared loop's predictor
# --------------------------------------------------------------------------------
#: Where the 20 designable amino acids sit in ESMFold2's 33-token vocabulary. The
#: cookbook pads its ``[B, L, 20]`` design by ``(2, 11)`` (``binder_design.py`` l.676),
#: and columns 2..22 of ``PROTEIN_RESIDUE_TO_RES_TYPE`` are ALA, ARG, ASN, ASP, CYS,
#: GLN, ... -- alphabetical by three-letter code, which **is** AlphaFold's ``restypes``
#: order. So the spec's ``[L, 20]`` over :data:`~foldjet.models.design.hallucination.spec
#: .AA_ALPHABET` is already in the model's own order and only has to be padded.
DESIGN_PAD = (2, 11)


def predictor(
    model: torch.nn.Module,
    *,
    num_sampling_steps: int = 1,
    seed: int = 0,
) -> object:
    """Give ESMFold2 the interface the shared hallucination loop folds with.

    The loop hands ``[L, 20]`` over AlphaFold's restypes and asks for something that
    satisfies :class:`foldjet.models.design.shared.readout.Predicted`; this is the two statements
    between those -- :data:`DESIGN_PAD` onto the model's vocabulary, and the model's
    output dictionary read as a :class:`~foldjet.models.design.shared.readout.Prediction`.

    ``num_recycles`` is ESMFold2's ``num_loops``, which is what the cookbook varies
    (``fold_and_get_distogram(..., num_loops=1)``). ``num_sampling_steps`` and ``seed``
    are the sampler's and are fixed for a run, so they are bound here rather than
    crossing the loop's interface.

    What is NOT here is the ESM-C pseudo-perplexity gradient the cookbook adds beside
    the structure one: it is a second *gradient*, separately normalised, not a second
    loss term (see :func:`pseudo_perplexity_gradient`).
    """
    from foldjet.models.design.shared.readout import Prediction

    def fold(
        feats: dict[str, torch.Tensor],
        *,
        soft_sequence: torch.Tensor,
        num_recycles: int = 1,
    ) -> Prediction:
        res_type_soft = torch.nn.functional.pad(soft_sequence, DESIGN_PAD).unsqueeze(0)
        out = model(
            **feats,
            res_type_soft=res_type_soft,
            num_diffusion_samples=1,
            num_sampling_steps=num_sampling_steps,
            num_loops=num_recycles,
            seed=seed,
        )

        def head(name: str) -> torch.Tensor | None:
            value = out.get(name)
            return None if value is None else value[0]

        plddt = head("plddt")
        return Prediction(
            distogram_logits=out["distogram_logits"][0].float(),
            positions=head("sample_atom_coords"),
            plddt=None if plddt is None else plddt.float(),
            ptm=out.get("ptm"),
            iptm=out.get("iptm"),
        )

    return fold


#: ``runtime.off=ef2prefixgrad``: the joint batch's backward GEMMs run on every row again.
PREFIX_GRAD = "ef2prefixgrad" not in get_config().runtime.off

#: The cookbook's pseudo-perplexity constants (``binder_design.py`` l.101-103) and the
#: weight it gives that gradient beside the structure one (l.1098: 0.05 for an antibody
#: design, 0.15 otherwise).
ESMC_MASK_FRACTION = 0.15
LM_LOSS_BATCH_SIZE = 128
LM_MASK_PASSES = 4
PLM_WEIGHT = 0.15

#: ESM-C's ``<cls>`` and ``<eos>`` ids, and where the 20 amino acids sit in its vocabulary (ids 4..23, in ESM-C's own order, not AlphaFold's: the design
#: columns are taken there by :func:`design_to_lm_matrix`).
_LM_CLS, _LM_EOS, _LM_AA = 0, 2, slice(4, 24)


@functools.cache
def design_to_lm_matrix(device: torch.device) -> torch.Tensor:
    """``[20, 20]`` 0/1 matrix taking the design's columns (:data:`foldjet.models.design.hallucination.spec.AA_ALPHABET`, AlphaFold's order) to ESM-C's amino-acid
    ids 4..23 (``<cls> <pad> <eos> <unk> L A G V S E R T ...``): the cookbook's ``_folding_trunk_to_lm_aa_vocab_matrix``.
    """
    from foldjet.models.design.hallucination.spec import AA_ALPHABET
    from foldjet.models.modules.language_model import ESMC_VOCAB

    matrix = torch.zeros(20, 20)
    for column, letter in enumerate(AA_ALPHABET):
        matrix[column, ESMC_VOCAB.index(letter) - 4] = 1
    return matrix.to(device)


def pseudo_perplexity_gradient(
    esmc_model: torch.nn.Module,
    *,
    weight: float = PLM_WEIGHT,
    passes: int = LM_MASK_PASSES,
    batch_size: int = LM_LOSS_BATCH_SIZE,
    mask_fraction: float = ESMC_MASK_FRACTION,
) -> object:
    """Give ef2inv's second gradient as an ``extra_gradients`` term of the loop.

    ``compute_esmc_pseudoperplexity_nll`` (``binder_design.py`` l.853-947, Algorithm
    14): ``passes`` masked copies of the **binder** are run through ESM-C and the
    negative log-likelihood of the designed residues at the masked positions is
    averaged. The cookbook then takes ``autograd.grad`` of it into the logits and adds
    it to the structure gradient, each normalised on its own -- which is why this is a
    gradient term and not a loss term.

    The entry point is upstream's own: ``ESMCForMaskedLM.forward`` takes ``input_ids``
    and no ``inputs_embeds``, so a soft sequence cannot go through it; the cookbook
    calls the inner stack, ``esmc.transformer(x @ esmc.embed.weight, ...)`` followed by
    ``lm_head`` (l.919-931), which is how a relaxed one-hot reaches an embedding table.

    Measured on an H100 at a 60-mer binder: 116.8 ms forward+backward, against 45.3 ms
    for the trunk's own ESM-C feature pass, so this is the larger of ef2inv's two
    language-model terms and about a quarter of a design step.
    """
    import math

    import torch.nn.functional as F

    vocab = esmc_model.config.vocab_size
    mask_id = int(esmc_model.config.mask_token_id)
    esmc = esmc_model.esmc

    held: dict[str, Any] = {"joint": None, "loss": None, "rows": None, "index": None}

    def inputs(
        loop: object, params: torch.Tensor, values: object
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        soft = loop.sequence(params, values)["soft"].unsqueeze(0)
        held["index"] = soft.detach().argmax(-1)[0]
        design = (
            soft @ design_to_lm_matrix(soft.device)
        )  # the 20 design columns (AlphaFold order) onto ESM-C's ids 4..23 (the cookbook's `_folding_trunk_to_lm_aa_vocab_matrix`)
        dtype = esmc.embed.weight.dtype
        device = design.device
        n_pos = design.shape[1]

        onehot = F.one_hot(design.argmax(-1), design.shape[-1]).to(design.dtype)
        straight_through = (onehot - design).detach() + design
        ids = torch.zeros((1, n_pos + 2, vocab), dtype=dtype, device=device)
        ids[:, 0, _LM_CLS] = 1
        ids[:, -1, _LM_EOS] = 1
        ids[:, 1:-1, _LM_AA] = straight_through.to(dtype)

        n_masked = max(1, math.ceil(mask_fraction * n_pos))
        rows = torch.arange(passes, device=device)[:, None]
        drawn = torch.rand((passes, n_pos), device=device)
        cols = drawn.topk(n_masked, dim=-1, largest=False).indices
        masked = torch.zeros((passes, n_pos), dtype=torch.bool, device=device)
        # `masked[rows, cols] = True` would write a host scalar into a device tensor,
        # which is a host-to-device copy and the one thing a CUDA graph capture of
        # this term refuses by name; the source of the scatter is on the device
        masked.scatter_(-1, cols, torch.ones_like(cols, dtype=torch.bool))
        mask_token = (torch.arange(vocab, device=device) == mask_id).to(dtype)
        copies = ids.repeat(passes, 1, 1)
        copies = torch.where(F.pad(masked, (1, 1))[:, :, None], mask_token, copies)
        return design, copies, rows, cols

    def loss_of(
        design: torch.Tensor,
        logits: torch.Tensor,
        rows: torch.Tensor,
        cols: torch.Tensor,
    ) -> torch.Tensor:
        log_probs = logits.log_softmax(dim=-1)[:, 1:-1, _LM_AA]
        nll = -(log_probs * design[0].to(log_probs.dtype).unsqueeze(0)).sum(-1)
        return nll[rows, cols.sort(dim=-1).values].reshape(-1).mean()

    def attach(tower: torch.nn.Module, complex_: object, shim: torch.nn.Module) -> None:
        """Run this term's masked copies and the step's unmasked binder through the folding tower in ONE batch (see :func:`prepare`)."""
        held["joint"] = (tower, complex_, shim)

    def prepare(loop: object, params: torch.Tensor, values: object) -> None:
        """The first half of the step when :func:`attach` was called: the ``passes`` masked copies of the binder and the unmasked binder (the sequence the
        fold's ESM-C pair is read from) go through the folding tower as one batch, so its weights are read once; the pair's binder rows are kept for
        :func:`take_pair` and the loss for the term's gradient. Nothing is done (the term then runs on its own) inside a capture that has no held target yet.

        The tower is the masked LM's stack on the same weights, with the LayerNorm values the checkpoint stores (fp32) where the masked LM holds them rounded
        to bf16. Rows of the batch are independent; the unmasked row carries no gradient, and the backward GEMMs run on the masked copies only (``grad_batch``).
        """
        held["loss"] = held["rows"] = None
        if held["joint"] is None:
            return
        tower, complex_, shim = held["joint"]
        if not complex_.lm_target_ready(tower, shim):
            return
        design, copies, rows, cols = inputs(loop, params, values)
        lb = design.shape[1]
        index = held[
            "index"
        ]  # the binder in the design's own column order: the fold's letter table reads it
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=design.device.type == "cuda"
        ):
            ids = torch.cat(
                [complex_.lm_prefix[:1], complex_.binder_ids[index], complex_.lm_suffix]
            )[None].to(torch.long)
            x = torch.cat(
                [copies @ esmc.embed.weight.to(copies.dtype), tower.embed(ids)]
            )
            hidden, _, collected, _ = tower.transformer(
                x,
                sequence_id=None,
                layers_to_collect=list(range(len(tower.transformer.blocks) + 1)),
                output_attentions=False,
                grad_batch=passes if PREFIX_GRAD else None,
            )
            logits = esmc_model.lm_head(hidden[:passes])
        held["rows"] = [h[passes, 1 : lb + 1].detach() for h in collected]
        held["loss"] = loss_of(design, logits, rows, cols)

    def take_pair(dtype: torch.dtype) -> torch.Tensor | None:
        """The fold's ESM-C pair from the binder rows :func:`prepare` kept (``None``: none were kept, the caller runs its own pass)."""
        rows_kept = held["rows"]
        if rows_kept is None:
            return None
        held["rows"] = None
        _, complex_, shim = held["joint"]
        with torch.no_grad():
            return complex_.pair_from_binder_rows(rows_kept, shim, dtype)

    def term(
        loop: object, params: torch.Tensor, values: object
    ) -> list[tuple[float, torch.Tensor]]:
        loss = held["loss"]
        if loss is not None:
            held["loss"] = None
            return [(weight, torch.autograd.grad(loss, params)[0])]
        design, copies, rows, cols = inputs(loop, params, values)
        chunks = []
        for start in range(0, copies.shape[0], batch_size):
            chunk = copies[start : start + batch_size]
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=design.device.type == "cuda"
            ):
                hidden, *_ = esmc.transformer(
                    chunk @ esmc.embed.weight.to(chunk.dtype),
                    sequence_id=None,
                    layers_to_collect=[],
                    output_attentions=False,
                )
                chunks.append(esmc_model.lm_head(hidden))
        loss = loss_of(design, torch.cat(chunks, dim=0), rows, cols)
        return [(weight, torch.autograd.grad(loss, params)[0])]

    term.inputs = inputs  # type: ignore[attr-defined]
    term.held_index = lambda: held["index"]  # type: ignore[attr-defined]
    term.loss_of = loss_of  # type: ignore[attr-defined]
    term.attach = attach  # type: ignore[attr-defined]
    term.prepare = prepare  # type: ignore[attr-defined]
    term.take_pair = take_pair  # type: ignore[attr-defined]
    return term


# --------------------------------------------------------------------------------
# a lean import of upstream's ESMFold2
# --------------------------------------------------------------------------------
def _verify_tp_plan_without_plan(expected_keys: object, tp_plan: object) -> None:
    if tp_plan is not None:
        msg = "tensor-parallel loading was asked for under ef2inv.lean_imports"
        raise RuntimeError(msg)


#: What ``import transformers`` (the parent of ``transformers.models.esmfold2``) loads
#: that this command never calls, measured on the H100 nodes' pixi env (``-X importtime``,
#: cumulative, warm): the flex-attention integration 0.68 s (it is ``torch._dynamo`` and
#: ``torch._inductor``; only ``attn_implementation="flex_attention"`` calls it, ESMFold2
#: runs on sdpa), the debugging helper 0.54 s (``torch.distributed.tensor`` + ``sympy``;
#: only ``model_addition_debugger_context`` calls it), the five object-detection losses
#: 0.28 s (``scipy.optimize``; only DETR-family heads call them). Each is a name the
#: importer binds and never calls here, and the tensor-parallel integration 0.45 s (the same
#: two again; only a ``tp_plan`` uses it).
_STUBS = {
    "transformers.integrations.flex_attention": ["flex_attention_forward"],
    "transformers.model_debugging_utils": ["model_addition_debugger_context"],
    "transformers.integrations.tensor_parallel": {
        # called by `from_pretrained` on every load, and returns at once when no
        # tensor-parallel plan is given (its first statement)
        "verify_tp_plan": _verify_tp_plan_without_plan,
        "_get_parameter_tp_plan": None,
        "distribute_model": None,
        "initialize_tensor_parallelism": None,
        "repack_weights": None,
        "replace_state_dict_local_with_dtensor": None,
        "shard_and_distribute_module": None,
    },
    "transformers.loss.loss_d_fine": ["DFineForObjectDetectionLoss"],
    "transformers.loss.loss_deformable_detr": [
        "DeformableDetrForObjectDetectionLoss",
        "DeformableDetrForSegmentationLoss",
    ],
    "transformers.loss.loss_for_object_detection": [
        "ForObjectDetectionLoss",
        "ForSegmentationLoss",
    ],
    "transformers.loss.loss_grounding_dino": ["GroundingDinoForObjectDetectionLoss"],
    "transformers.loss.loss_rt_detr": ["RTDetrForObjectDetectionLoss"],
}

#: Imported by ESMFold2's modelling file (``cuequivariance_torch``, 1.75 s, 2.6 s with the
#: operator package) and by ESM-C's (``transformer_engine``): both behind
#: ``try/except ImportError`` and used only when a kernel backend is selected that this
#: connector replaces. ``transformer_engine`` is not installed in these envs (ESM-C says
#: so itself); what ``import`` found of it was a partial namespace.
_ABSENT = ("cuequivariance_torch", "cuequivariance_ops_torch", "transformer_engine")


@contextlib.contextmanager
def lean_imports(*, cueq: bool = False) -> Iterator[None]:
    """Import upstream's ESMFold2 / ESM-C without what ef2inv never calls.

    Wrap the first ``import transformers...`` of the process in it::

        with ef2inv.lean_imports():
            from transformers.models.esmfold2.modeling_esmfold2_experimental import ...

    ``cueq=True`` keeps ``cuequivariance_torch`` (needed for upstream's own
    ``set_kernel_backend("cuequivariance")``, the baseline this connector is measured
    against). Without it ``CUE_AVAILABLE`` is False in upstream's modelling file and
    selecting that backend raises upstream's "not installed" error. See
    :mod:`foldjet.models.design.shared.lean_imports` for what is stubbed and how a wrong claim fails.
    """
    from foldjet.models.design.shared import lean_imports as lean

    with contextlib.ExitStack() as stack:
        stack.enter_context(lean.stubbed(_STUBS))
        stack.enter_context(lean.blocked(*(_ABSENT[2:] if cueq else _ABSENT)))
        yield
