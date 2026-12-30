"""AlphaFold2-Multimer in PyTorch, differentiable with respect to a soft sequence.

The network is OpenFold's (``_openfold/``, Apache-2.0, see ``_openfold/NOTICE.md``),
loaded with the released AlphaFold-Multimer v3 parameters through OpenFold's own
converter. What this module adds is the design path: a soft-sequence input gradients
flow through, an explicit recycling loop, and one output dataclass that carries
everything BindCraft's losses descend.
"""

from __future__ import annotations

import contextlib
import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import nn

from foldjet.models.design.shared.connector import af2_extent as _fine_bucket

from . import features as _features
from ._openfold.model import primitives as _primitives
from ._openfold.model.model import AlphaFold
from ._openfold.utils.import_weights import import_jax_weights_
from ._openfold.utils.loss import compute_tm as _compute_tm
from .config import MODEL_NAMES, design_config

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, Sequence
    from concurrent.futures import Future

    import ml_collections

__all__ = [
    "AF2FlatBank",
    "AF2Multimer",
    "AF2Output",
    "AF2ParamBank",
    "read_released_arrays",
]


@dataclasses.dataclass
class AF2Output:
    """One AlphaFold2-Multimer prediction, with the autograd graph intact.

    Every float field below is a real part of the graph whenever the input was: the
    coordinates through the structure module, ``plddt``/``pae``/``ptm``/``iptm`` through
    their heads' softmaxes, and ``single``/``pair`` straight out of the trunk.
    ``atom_mask`` is a lookup on the residue types and carries no gradient.
    """

    positions: torch.Tensor
    """``[L, 37, 3]`` atom37 coordinates, angstrom, float32."""

    atom_mask: torch.Tensor
    """``[L, 37]`` bool, which atom37 slots are real."""

    plddt: torch.Tensor
    """``[L]``, 0..1."""

    pae: torch.Tensor
    """``[L, L]``, angstrom."""

    ptm: torch.Tensor
    """Scalar."""

    iptm: torch.Tensor
    """Scalar."""

    distogram_logits: torch.Tensor
    """``[L, L, 64]``."""

    aligned_error_logits: torch.Tensor
    """``[L, L, 64]``."""

    single: torch.Tensor
    """``[L, d_single]``."""

    pair: torch.Tensor
    """``[L, L, d_pair]``."""

    def detach(self) -> AF2Output:
        """Return a copy off the autograd graph (for logging a trajectory)."""
        return AF2Output(
            **{f.name: getattr(self, f.name).detach() for f in dataclasses.fields(self)}
        )


class AF2Multimer(nn.Module):
    """AlphaFold2-Multimer for sequence hallucination.

    Args:
        model_name: which released model, ``model_{1..5}_multimer_v3``.
        config: an explicit config; by default
            :func:`~foldjet.models.design.models.af2.config.design_config` of ``model_name``.
        mask_template_interchain: see
            :func:`~foldjet.models.design.models.af2.config.design_config`. The default, ``False``, is
            ColabDesign's and so BindCraft's.
        stop_rot_gradient: see
            :func:`~foldjet.models.design.models.af2.config.design_config`. The default, ``False``, is
            ColabDesign's; it changes the backward only.

    """

    def __init__(
        self,
        model_name: str = "model_1_multimer_v3",
        *,
        config: ml_collections.ConfigDict | None = None,
        mask_template_interchain: bool = False,
        stop_rot_gradient: bool = False,
    ) -> None:
        """Build the network, randomly initialised; see :meth:`from_released_params`."""
        super().__init__()
        self.model_name = model_name
        self.config = (
            config
            if config is not None
            else design_config(
                model_name,
                mask_template_interchain=mask_template_interchain,
                stop_rot_gradient=stop_rot_gradient,
            )
        )
        self.af = AlphaFold(self.config)
        #: pad the complex to a multiple of this many residues (0 = run at its own
        #: length); see :func:`pad_features`
        self.length_bucket = 0
        # a design run descends the sequence only: no weight gradient is ever read, and a
        # parameter that requires grad makes every connected engine op compute it anyway
        # (the weight-gradient GEMMs and reductions of the triangle attention, the MSA
        # pair bias, the transitions, the outer product mean, ...)
        self.requires_grad_(requires_grad=False)
        # read by the vendored structure module; see config.design_config
        self.af.structure_module.stop_rot_gradient = bool(
            self.config.globals.get("stop_rot_gradient", True)
        )

    @classmethod
    def from_released_params(
        cls,
        npz_path: str | Path,
        model_name: str = "model_1_multimer_v3",
        *,
        arrays: Mapping[str, Any] | Future[Mapping[str, Any]] | None = None,
        **kwargs: Any,
    ) -> AF2Multimer:
        """Build the model and load one released ``params_model_*_multimer_v3.npz``.

        The parameter names map one to one: all 330 leaves of the release are consumed
        and nothing in the model is left uninitialised.

        Args:
            npz_path: the released parameter file.
            model_name: which released model it is.
            arrays: the file already read (:func:`read_released_arrays`).
            **kwargs: passed to the constructor.

        Returns:
            The model, in ``eval`` mode, on the CPU.

        """
        with _released_weights_follow():
            model = cls(model_name, **kwargs)
        model.load_params(npz_path, model_name, arrays=arrays)
        model.eval()
        return model

    def load_params(
        self,
        source: str | Path | Mapping[str, torch.Tensor],
        model_name: str | None = None,
        *,
        arrays: Mapping[str, Any] | Future[Mapping[str, Any]] | None = None,
    ) -> None:
        """Swap which released parameter set is live, without rebuilding anything.

        The five released multimer v3 models share one architecture, so a design loop
        that samples a model per step (BindCraft's ``sample_models``) keeps a single
        module and swaps its tensors. From a ``state_dict`` already on the module's
        device that is a device-to-device copy of the 93.2 M parameters (373 MiB, about
        a millisecond on an H100); from an ``.npz`` it is a read and a host-to-device
        copy, so :class:`AF2ParamBank` holds the five sets instead of re-reading them.

        Args:
            source: a released ``params_model_*_multimer_v3.npz``, or a ``state_dict``
                as :meth:`torch.nn.Module.state_dict` returns it for ``self.af``.
            model_name: which released model an ``.npz`` is; defaults to the name this
                module was built with.
            arrays: the ``.npz`` already read (:func:`read_released_arrays`) or a future of it, so the file
                can be read on a thread while the network is being built.

        """
        if isinstance(source, (str, Path)):
            name = model_name or self.model_name
            # the released parameters are the user's own copy and carry their own licence:
            # printed once per process, from the one registry (foldjet.models.design.shared.terms)
            from foldjet.models.design.shared import terms

            terms.require("af2", accepted=True, weights=Path(source).parent, once=True)
            if hasattr(
                arrays, "result"
            ):  # a Future of the read: waited for here, after the build
                arrays = arrays.result()
            import_jax_weights_(
                self.af, arrays if arrays is not None else str(source), version=name
            )
            self.model_name = name
        else:
            self.af.load_state_dict(dict(source))
            if model_name is not None:
                self.model_name = model_name

    def set_activation_checkpointing(self, blocks_per_ckpt: int | None) -> None:
        """Trade memory for recomputation in the three pair stacks.

        Args:
            blocks_per_ckpt: ``None`` (what this package builds with) keeps one plain
                autograd graph; an integer checkpoints that many blocks at a time, which
                changes nothing numerically but makes a long complex's backward fit.

        """
        self.af.evoformer.blocks_per_ckpt = blocks_per_ckpt
        self.af.template_embedder.template_pair_stack.blocks_per_ckpt = blocks_per_ckpt
        for block in self.af.extra_msa_stack.blocks:
            block.ckpt = blocks_per_ckpt is not None

    def dropout_scope(
        self, enabled: bool = True
    ) -> contextlib.AbstractContextManager[None]:
        """Keep dropout on (or off) across a forward *and* its backward.

        With activation checkpointing the backward recomputes the blocks after
        :meth:`forward` has returned, so ``forward(dropout=True)`` alone would let the
        recomputation run in eval mode -- a different graph, which the checkpoint
        refuses. Wrap the whole forward + ``autograd.grad`` in this.
        """
        return _dropout_mode(self.af, enabled=enabled)

    def forward(
        self,
        feats: Mapping[str, torch.Tensor],
        *,
        soft_sequence: torch.Tensor | None = None,
        hard_sequence: torch.Tensor | None = None,
        num_recycles: int = 1,
        dropout: bool = False,
        recycle_backprop: bool = False,
        update_aatype: bool = True,
    ) -> AF2Output:
        """Run the model.

        Args:
            feats: the multimer feature dict of :mod:`foldjet.models.design.models.af2.features`,
                without a batch dimension. Required keys: ``aatype``, ``residue_index``,
                ``seq_mask``, ``msa_mask``, ``asym_id``, ``entity_id``, ``sym_id``,
                ``extra_msa``, ``extra_deletion_matrix``, ``extra_msa_mask``,
                ``template_aatype``, ``template_all_atom_positions``,
                ``template_all_atom_mask``, ``atom14_atom_exists``,
                ``atom37_atom_exists``, ``residx_atom14_to_atom37``,
                ``residx_atom37_to_atom14``, and -- unless ``soft_sequence`` is given --
                ``target_feat`` and ``msa_feat``.
            soft_sequence: ``[L, 20]``, the whole complex's sequence as a distribution
                over the 20 amino acids, in AlphaFold's restype order. When given it
                replaces ``feats["target_feat"]`` and ``feats["msa_feat"]``, and the
                one-hot lookup becomes a matrix product with the embedding weight, so
                gradients reach it. A chain held fixed is passed as its one-hot.
            hard_sequence: ``[L, 20]`` for the MSA profile block, which ColabDesign
                fills from a *different* sequence than the cluster-MSA block: with
                ``pssm_hard`` -- always set for multimer -- that is the straight-through
                one-hot, :func:`~foldjet.models.design.models.af2.features.straight_through_onehot`.
                Defaults to ``soft_sequence``, so pass it to match ColabDesign. It stays
                on the autograd graph.
            num_recycles: extra trunk passes. ``num_recycles=N`` runs the trunk
                ``N + 1`` times, AlphaFold's convention.
            dropout: run the trunk with AlphaFold's dropout on, as BindCraft's soft
                stages do. It puts the dropout layers in training mode for this call
                only; nothing else about the module changes.
            recycle_backprop: keep the graph through every recycling pass. The default,
                ``False``, backpropagates through the last pass only -- ColabDesign's
                ``recycle_mode="last"``, which is what BindCraft trains with.
            update_aatype: with ``soft_sequence``, set ``aatype`` (and the atom14/atom37
                tables that hang off it) from its argmax, so the structure module builds
                the sidechains of the sequence being designed. ColabDesign does this on
                every step; turn it off to hold ``feats["aatype"]`` fixed.

        Returns:
            An :class:`AF2Output`.

        """
        if num_recycles < 0:
            msg = f"num_recycles must be >= 0, got {num_recycles}"
            raise ValueError(msg)

        feats = dict(feats)
        length = int(feats["seq_mask"].shape[-1])
        padded = _features.padded_length(length, _fine_bucket(self.length_bucket))
        if padded > length:
            feats = _features.pad_features(feats, padded)
            if soft_sequence is not None:
                soft_sequence = _features.pad_rows(soft_sequence, padded)
            if hard_sequence is not None:
                hard_sequence = _features.pad_rows(hard_sequence, padded)
        if soft_sequence is not None:
            feats.update(_features.sequence_features(soft_sequence, hard_sequence))
            if update_aatype:
                # ColabDesign's update_aatype: the residue types the structure module
                # builds sidechains for follow the sequence being designed.
                feats.update(
                    _features.aatype_features(
                        soft_sequence.argmax(-1), feats["seq_mask"]
                    )
                )
        for key in ("target_feat", "msa_feat"):
            if key not in feats:
                msg = (
                    f"feats is missing {key!r}; pass soft_sequence, or build it with "
                    "foldjet.models.design.models.af2.features"
                )
                raise KeyError(msg)

        batch = {k: v[None] for k, v in feats.items()}

        grad_enabled = torch.is_grad_enabled()
        prevs = [None, None, None]
        outputs = None
        with _dropout_mode(self.af, enabled=dropout):
            for cycle in range(num_recycles + 1):
                is_last = cycle == num_recycles
                keep = grad_enabled and (is_last or recycle_backprop)
                with torch.set_grad_enabled(keep):
                    # iteration() casts the dict it is handed, so give it a copy.
                    outputs, m_1_prev, z_prev, x_prev, _ = self.af.iteration(
                        dict(batch), prevs, _recycle=num_recycles > 0
                    )
                if not is_last:
                    prevs = [m_1_prev, z_prev, x_prev]
                    del outputs, m_1_prev, z_prev, x_prev
                    outputs = None

            outputs["asym_id"] = batch["asym_id"]
            outputs.update(self.af.aux_heads(outputs))
        result = _collect(outputs, batch)
        if padded > length:
            result = _unpad(
                result, length, batch["asym_id"][0], self.af.aux_heads.config.tm
            )
        return result


def _unpad(
    out: AF2Output, length: int, asym_id: torch.Tensor, tm: Mapping[str, Any]
) -> AF2Output:
    """Cut a padded prediction back to the complex's own residues.

    The per-residue and per-pair fields are sliced; ``ptm`` and ``iptm`` are taken from
    the sliced TM logits so that the padding is not one of the residues their ``d0`` and
    their normalisation count.
    """
    keep = slice(0, length)
    logits = out.aligned_error_logits[keep, keep]
    ids = asym_id[keep]
    kwargs = dict(tm)
    return AF2Output(
        positions=out.positions[keep],
        atom_mask=out.atom_mask[keep],
        plddt=out.plddt[keep],
        pae=out.pae[keep, keep],
        ptm=_compute_tm(logits, **kwargs).reshape(()),
        iptm=_compute_tm(logits, asym_id=ids, interface=True, **kwargs).reshape(()),
        distogram_logits=out.distogram_logits[keep, keep],
        aligned_error_logits=logits,
        single=out.single[keep],
        pair=out.pair[keep, keep],
    )


class AF2FlatBank:
    """The released parameter sets as one contiguous buffer each: a swap is ONE copy.

    BindCraft draws a parameter set per design step (``sample_models``), and the step
    itself is a CUDA graph that reads the module's live storage -- so the draw is a
    device-to-device copy into that storage before every replay. Doing it through
    :meth:`torch.nn.Module.load_state_dict` is 93.2 M parameters in about a thousand
    tensors: a thousand small copies, each with its own launch, and the host cannot
    issue them faster than the card drains them. Measured on an H100 (hPDL1, binder
    100, L = 215): **74 ms per step**, against 305 ms of device work in the step
    itself -- a fifth of the trajectory, with the card idle for all of it.

    Here the module's parameters are made views into one flat buffer, each released
    set is held in a buffer of that same layout, and a swap is a single ``copy_`` of
    373 MiB -- one kernel, about 0.2 ms.

    The rebinding has to happen **before** anything takes a view of a parameter: the
    engine connector ties its leaves to the module's own ``Parameter`` objects, and to
    row views of the fused ones (:mod:`foldjet.models.design.models.af2.connect`), and a view taken
    before the rebinding would point at the old storage. Build this right after the
    model is loaded and before ``connect``; the ``Parameter`` objects themselves are
    not replaced, only the storage behind them, so ties made afterwards stay valid.

    Args:
        model: the module whose live storage the sets are swapped into.
        sets: one ``state_dict`` per released model, in the order
            :meth:`activate` indexes them.
        names: the released model name of each set, for
            :attr:`AF2Multimer.model_name`.

    """

    def __init__(
        self,
        model: AF2Multimer,
        sets: Sequence[Mapping[str, torch.Tensor]],
        names: Sequence[str] | None = None,
    ) -> None:
        """Flatten the module's storage and hold every set in that layout."""
        self.model = model
        self.names = (
            list(names) if names is not None else [model.model_name] * len(sets)
        )
        entries = [(k, v) for k, v in model.af.named_parameters()]
        entries += [
            (k, v) for k, v in model.af.named_buffers() if v.is_floating_point()
        ]
        missing = [k for k, _ in entries if any(k not in s for s in sets)]
        if missing:
            msg = f"parameter sets do not all carry {missing[:3]}"
            raise KeyError(msg)
        first = entries[0][1]
        self.layout = [(k, v.shape, v.numel()) for k, v in entries]
        total = sum(n for _, _, n in self.layout)
        self.live = torch.empty(total, dtype=first.dtype, device=first.device)
        offset = 0
        for (_, tensor), (_, _shape, count) in zip(entries, self.layout, strict=True):
            piece = self.live[offset : offset + count]
            piece.copy_(tensor.detach().reshape(-1))
            # the Parameter object stays; only the storage behind it moves
            tensor.data = piece.view(tensor.shape)
            offset += count
        self.banks = []
        for state in sets:
            bank = torch.empty_like(self.live)
            offset = 0
            for name, shape, count in self.layout:
                value = state[name]
                if tuple(value.shape) != tuple(shape):
                    msg = f"{name}: set has {tuple(value.shape)}, model has {tuple(shape)}"
                    raise ValueError(msg)
                bank[offset : offset + count].copy_(value.reshape(-1))
                offset += count
            self.banks.append(bank)
        #: which set is live, so a repeat draw costs nothing
        self.index = 0
        self.activate(0)

    def activate(self, index: int) -> None:
        """Make set ``index`` the live one (one copy; a no-op when it already is)."""
        if index == self.index:
            return
        self.live.copy_(self.banks[index])
        self.index = index
        self.model.model_name = self.names[index]


class AF2ParamBank:
    """The five released multimer v3 parameter sets, ready to swap into one module.

    BindCraft draws a model per design step. Reading an ``.npz`` every step would cost
    a file read and a host-to-device copy; this holds the five ``state_dict``s --
    on the GPU by default, 5 x 373 MiB -- so a swap is a device-to-device copy of
    93.2 M parameters, about a millisecond on an H100.

    Args:
        params_dir: the directory holding ``params_model_*_multimer_v3.npz``.
        names: which models to hold; by default all five, in the released order.
        device: where to hold them. ``None`` keeps them on the CPU, which makes each
            swap a host-to-device copy instead.

    """

    def __init__(
        self,
        params_dir: str | Path,
        names: Iterable[str] = MODEL_NAMES,
        device: torch.device | str | None = None,
    ) -> None:
        """Read each model's parameters once."""
        self.names = tuple(names)
        self.params: dict[str, dict[str, torch.Tensor]] = {}
        loader = AF2Multimer(self.names[0])
        for name in self.names:
            import_jax_weights_(
                loader.af, str(Path(params_dir) / f"params_{name}.npz"), version=name
            )
            self.params[name] = {
                k: v.detach().clone().to(device)
                for k, v in loader.af.state_dict().items()
            }

    def activate(self, model: AF2Multimer, name: str) -> None:
        """Make ``name``'s parameters the live ones of ``model``.

        Args:
            model: the module to write into.
            name: which released model.

        """
        model.load_params(self.params[name], model_name=name)


@contextlib.contextmanager
def _released_weights_follow() -> Iterator[None]:
    """Build the network without drawing its random initial weights.

    OpenFold initialises every linear layer from a truncated normal through SciPy, 4.3 s
    of the 5.7 s it takes to build this network on the CPU, and the released
    parameters then overwrite every one of them (all 330 leaves are consumed). Only the
    draw is skipped: the shapes, the buffers and the layers' other initialisers are as
    ever, so a model built here and one built with the draw have the same state after
    :meth:`AF2Multimer.load_params`.
    """
    saved = _primitives.trunc_normal_init_
    _primitives.trunc_normal_init_ = lambda weights, scale=1.0, fan="fan_in": None
    # ``nn.Linear.reset_parameters`` draws its own uniform default (12 215 layers: 2.6 s of
    # a 13.9 s start-up), which the released parameters overwrite just the same
    initialisers = {name: getattr(nn.init, name) for name in _DEFAULT_DRAWS}
    for name in initialisers:
        setattr(nn.init, name, lambda tensor, *args, **kwargs: tensor)
    try:
        yield
    finally:
        _primitives.trunc_normal_init_ = saved
        for name, function in initialisers.items():
            setattr(nn.init, name, function)


#: The ``torch.nn.init`` draws of ``nn.Linear``'s default initialisation.
_DEFAULT_DRAWS = ("kaiming_uniform_", "uniform_")


@contextlib.contextmanager
def _dropout_mode(module: nn.Module, *, enabled: bool) -> Iterator[None]:
    """Run the block with AlphaFold's dropout on or off.

    Two flags, not one. The dropout layers follow their own ``training`` flag, but
    OpenFold also *skips* them wherever it is allowed to update an activation in place,
    and it decides that from the top module's ``training`` flag
    (``inplace_safe = not (self.training or torch.is_grad_enabled())``). So turning
    dropout on means turning the in-place path off as well. AlphaFold has no other
    mode-dependent layer, so nothing else moves.
    """
    layers = [m for m in module.modules() if isinstance(m, nn.Dropout)]
    was = [m.training for m in layers]
    was_training = module.training
    for m in layers:
        m.training = enabled
    if enabled:
        module.training = True
    try:
        yield
    finally:
        for m, state in zip(layers, was, strict=True):
            m.training = state
        module.training = was_training


def _collect(
    outputs: Mapping[str, torch.Tensor],
    batch: Mapping[str, torch.Tensor],
) -> AF2Output:
    """Strip the batch dimension and put the heads into the output contract."""
    return AF2Output(
        positions=outputs["final_atom_positions"][0],
        atom_mask=batch["atom37_atom_exists"][0].bool(),
        # OpenFold's compute_plddt is 0..100; the contract (and ColabDesign) is 0..1.
        plddt=outputs["plddt"][0] / 100.0,
        pae=outputs["predicted_aligned_error"][0],
        ptm=outputs["ptm_score"].reshape(()),
        iptm=outputs["iptm_score"].reshape(()),
        distogram_logits=outputs["distogram_logits"][0],
        aligned_error_logits=outputs["tm_logits"][0],
        single=outputs["single"][0],
        pair=outputs["pair"][0],
    )


def read_released_arrays(path: str | Path) -> dict[str, np.ndarray]:
    """Every array of a released ``params_model_*_multimer_v3.npz``, read into memory.

    The zip read and its CRC check release the GIL, so five of these run side by side on
    threads while the main thread builds the network (``AF2Multimer.load_params(...,
    arrays=...)`` takes the result).
    """
    with np.load(path) as data:
        return {key: data[key] for key in data.files}
