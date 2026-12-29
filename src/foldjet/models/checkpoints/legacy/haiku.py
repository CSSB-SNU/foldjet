"""Released Haiku parameter files -> the released-layout torch graph (converter).

The released parameters are a stream of records, optionally zstd-compressed
and split into numbered shards. One record, all integers little-endian int32:

    header   5 x int32: len(scope), len(name), len(dtype), ndim, len(data)
    payload  scope, name, dtype (utf-8), shape (ndim x int32), data (C order)

``get_translation_dict`` maps every record key ``scope/name`` to the torch
parameter it fills (with the layout transform it needs), ``assign`` copies.
"""

from __future__ import annotations

import bisect
import collections
import contextlib
import io
import logging
import operator
import os
import pathlib
import re
import struct
import sys
from dataclasses import dataclass
from enum import Enum
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import torch
import zstandard

from foldjet.models.config.fourier import _BIAS, _WEIGHT

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from _typeshed import WriteableBuffer


logger = logging.getLogger(__name__)


class BinaryReader(Protocol):
    """A blocking binary input stream used by checkpoint records."""

    def read(self, size: int = -1, /) -> bytes | None:
        """Read bytes, returning empty bytes at end of stream."""
        ...


class ParameterModule(Protocol):
    """Expose named children and parameters used by checkpoint translation."""

    def __getattr__(self, name: str, /) -> Any:
        """Read a checkpoint-specific parameter or child module."""
        ...


type ParamTree = dict[str, Any]


class RecordError(Exception):
    """A truncated or malformed parameter record."""


_HEADER = struct.Struct("<5i")


def encode_record(scope: str, name: str, arr: np.ndarray) -> bytes:
    """Encode one parameter as a record (dtype by name, so bfloat16 survives)."""
    data = np.ascontiguousarray(arr)
    if sys.byteorder == "big":
        data = data.byteswap()
    raw = data.tobytes("C")
    texts = [s.encode("utf-8") for s in (scope, name, str(arr.dtype))]
    shape = struct.pack(f"<{arr.ndim}i", *arr.shape)
    header = _HEADER.pack(*(len(t) for t in texts), arr.ndim, len(raw))
    return header + b"".join((*texts, shape, raw))


_DTYPE_MAP = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "uint8": torch.uint8,
    "int32": torch.int32,
    "int64": torch.int64,
}


def _read_exactly(stream: BinaryReader, size: int, what: str) -> bytes:
    chunk = stream.read(size)
    if chunk is None:
        message = "Checkpoint stream returned no data while reading a record"
        raise RecordError(message)
    if len(chunk) < size:
        message = f"Incomplete {what}: {len(chunk)} of {size} bytes"
        raise RecordError(message)
    return chunk


def _read_record(stream: BinaryReader) -> tuple[str, str, torch.Tensor] | None:
    """Read the next ``(scope, name, tensor)``; None at the end of the stream."""
    first = stream.read(_HEADER.size)
    if not first:
        return None
    if len(first) < _HEADER.size:
        message = f"Incomplete header: {len(first)} of {_HEADER.size} bytes"
        raise RecordError(message)
    n_scope, n_name, n_dtype, ndim, n_data = _HEADER.unpack(first)
    layout = struct.Struct(f"<{n_scope}s{n_name}s{n_dtype}s{ndim}i")
    body = _read_exactly(stream, layout.size + n_data, "payload")
    scope, name, dtype, *shape = layout.unpack_from(body)
    values = torch.frombuffer(
        bytearray(body[layout.size :]), dtype=_DTYPE_MAP[dtype.decode("utf-8")]
    )
    return scope.decode("utf-8"), name.decode("utf-8"), values.reshape(shape)


def read_records(stream: BinaryReader) -> Iterator[tuple[str, str, torch.Tensor]]:
    """Every record of the stream, in order."""
    while (record := _read_record(stream)) is not None:
        yield record


class _MultiFileIO(io.RawIOBase):
    """The shards of one parameter file read as one seekable stream."""

    def __init__(self, files: list[pathlib.Path]) -> None:
        if not files:
            message = "At least one checkpoint shard is required"
            raise ValueError(message)
        self._files = files
        self._stack = contextlib.ExitStack()
        self._handles = [self._stack.enter_context(f.open("rb")) for f in files]
        self._sizes = [h.seek(0, os.SEEK_END) for h in self._handles]
        self._length = sum(self._sizes)
        #: Absolute offset at which each shard starts.
        self._offsets = [0]
        for size in self._sizes[:-1]:
            self._offsets.append(self._offsets[-1] + size)
        self._abspos = 0
        self._relpos = self._abs_to_rel(0)

    def _abs_to_rel(self, pos: int) -> tuple[int, int]:
        """``(shard, offset in it)`` of an absolute position."""
        shard = bisect.bisect_right(self._offsets, pos) - 1
        return shard, pos - self._offsets[shard]

    def _check_open(self) -> None:
        if self.closed:
            message = "I/O operation on a closed checkpoint stream"
            raise ValueError(message)

    def close(self) -> None:
        """Close every shard and mark the stream closed."""
        try:
            self._stack.close()
        finally:
            super().close()

    def fileno(self) -> int:
        """Refuse: the stream spans several files."""
        message = "A concatenated checkpoint has no single file descriptor"
        raise io.UnsupportedOperation(message)

    def readable(self) -> bool:
        """Return True (file-object protocol)."""
        return True

    def seekable(self) -> bool:
        """Return True: io.BufferedReader calls this (file-object protocol)."""
        return True

    def tell(self) -> int:
        """Return the absolute position."""
        self._check_open()
        return self._abspos

    def seek(self, pos: int, whence: int = os.SEEK_SET, /) -> int:
        """Move within the concatenated shards and return the absolute position."""
        self._check_open()
        base = {os.SEEK_SET: 0, os.SEEK_CUR: self._abspos, os.SEEK_END: self._length}
        if whence not in base:
            message = f"Invalid whence: {whence}"
            raise ValueError(message)
        position = base[whence] + operator.index(pos)
        if position < 0:
            message = "Checkpoint stream position cannot be negative"
            raise ValueError(message)
        self._abspos = position
        self._relpos = self._abs_to_rel(position)
        return position

    def readinto(self, b: WriteableBuffer, /) -> int:
        """Read across shard boundaries, including empty shards and end-of-file."""
        self._check_open()
        view = memoryview(b).cast("B")
        done = 0
        while done < len(view) and self._abspos < self._length:
            shard, offset = self._relpos
            handle = self._handles[shard]
            handle.seek(offset)
            count = handle.readinto(view[done:])
            if not count:
                message = "Checkpoint shard ended before its recorded size"
                raise EOFError(message)
            done += count
            self._abspos += count
            self._relpos = self._abs_to_rel(self._abspos)
        return done


@contextlib.contextmanager
def open_for_reading(
    model_files: list[pathlib.Path], *, is_compressed: bool
) -> Iterator[BinaryReader]:
    """Open the (ordered) shards as one stream, decompressed if ``is_compressed``."""
    with io.BufferedReader(_MultiFileIO(model_files)) as raw:
        yield zstandard.ZstdDecompressor().stream_reader(raw) if is_compressed else raw


def _match_model(
    paths: list[pathlib.Path], pattern: re.Pattern[str]
) -> dict[str, list[pathlib.Path]]:
    """Files matching ``pattern`` per ``model_name`` group, shards in numeric order."""
    groups: dict[str, list[pathlib.Path]] = collections.defaultdict(list)
    for path in paths:
        if found := pattern.fullmatch(path.name):
            groups[found.group("model_name")].append(path)

    def shard_number(path: pathlib.Path) -> int:
        return int(re.findall(r"\d+", path.name)[-1])

    return {name: sorted(files, key=shard_number) for name, files in groups.items()}


#: Accepted file names, most specific first: ``(pattern, compressed)``.
_MODEL_FILE_PATTERNS = (
    (r"(?P<model_name>.*)\.[0-9]+\.bin\.zst$", True),
    (r"(?P<model_name>.*)\.bin\.zst\.[0-9]+$", True),
    (r"(?P<model_name>.*)\.[0-9]+\.bin$", False),
    (r"(?P<model_name>.*)\.bin\.[0-9]+$", False),
    (r"(?P<model_name>.*)\.bin\.zst$", True),
    (r"(?P<model_name>.*)\.bin$", False),
)


def select_model_files(
    model_dir: pathlib.Path, model_name: str | None = None
) -> tuple[list[pathlib.Path], bool]:
    """Return ``(shards, compressed)`` of the parameter file in ``model_dir``.

    The file named ``model_name``, or the only one there.
    """
    files = [path for path in model_dir.iterdir() if path.is_file()]
    for pattern, compressed in _MODEL_FILE_PATTERNS:
        groups = _match_model(files, re.compile(pattern))
        if model_name is not None:
            if model_name in groups:
                return groups[model_name], compressed
            continue
        if len(groups) > 1:
            message = f"Multiple models matched in {model_dir}"
            raise RuntimeError(message)
        if groups:
            return next(iter(groups.values())), compressed
    message = f"No models matched in {model_dir}"
    raise FileNotFoundError(message)


def get_alphafold3_params(checkpoint_path: pathlib.Path) -> dict[str, torch.Tensor]:
    """Read one (possibly ``.zst``) file as ``{"scope/name": tensor}``."""
    if not Path(checkpoint_path).exists():
        message = f"Given checkpoint path not exist [{checkpoint_path}]"
        raise RuntimeError(message)
    logger.info("Loading from %s", checkpoint_path)
    path = pathlib.Path(checkpoint_path)
    with open_for_reading([path], is_compressed=path.suffix == ".zst") as stream:
        return {f"{scope}/{name}": arr for scope, name, arr in read_records(stream)}


def stacked(
    param_dict_list: list[ParamTree], out: ParamTree | None = None
) -> ParamTree:
    """Merge trees into one whose leaves stack the trees' leaves (a layer stack).

    The trees must share their keys; a ``Param`` leaf becomes a stacked
    ``Param`` over the list of the trees' tensors, a dict recurses.
    """
    out = {} if out is None else out
    for key, first in param_dict_list[0].items():
        column = [tree[key] for tree in param_dict_list]
        if type(first) is dict:
            out[key] = stacked(column, out={})
        elif type(first) is Param:
            out[key] = Param(
                param=[leaf.param for leaf in column],
                param_type=first.param_type,
                stacked=True,
            )
    return out


def _process_translations_dict(
    d: ParamTree, _key_prefix: str, *, top_layer: bool = True
) -> dict[str, Param]:
    """Flatten a translation tree into ``{"<prefix><scope>/<name>": Param}``."""
    lead = _key_prefix if top_layer else ""
    flat: dict[str, Param] = {}
    for key, value in d.items():
        if type(value) is dict:
            inner = _process_translations_dict(value, _key_prefix, top_layer=False)
            for sub, leaf in inner.items():
                flat[f"{lead}{key}/{sub}"] = leaf
        else:
            flat[lead + key] = value
    return flat


def _copy_parameter(target: torch.Tensor, weight: torch.Tensor) -> None:
    target.copy_(weight)


def _source_slices(key: str, param: Param, source: torch.Tensor) -> list[torch.Tensor]:
    """Split the record into one array per target slot."""
    if not param.stacked:
        if not isinstance(param.param, torch.Tensor):
            message = f"{key}: an unstacked parameter requires a Tensor"
            raise TypeError(message)
        return [source]
    if not isinstance(param.param, list):
        message = f"{key}: a stacked parameter requires a Tensor list"
        raise TypeError(message)
    slots = len(param.param)
    if slots == source.shape[0]:
        return list(torch.unbind(source, 0))
    # A stack of stacks (two leading layer axes) fills the slots in order.
    if source.ndim > 1 and slots == source.shape[0] * source.shape[1]:
        return list(torch.unbind(source.reshape(-1, *source.shape[2:]), 0))
    message = f"{key}: stacked parameter count mismatch"
    raise ValueError(message)


def assign(
    translation_dict: dict[str, Param],
    param_to_load: dict[str, torch.Tensor],
) -> None:
    """Copy validated checkpoint arrays into matching single or stacked parameters."""
    with torch.no_grad():
        for key, param in translation_dict.items():
            pieces = _source_slices(key, param, torch.as_tensor(param_to_load[key]))
            targets = param.param if param.stacked else [param.param]
            weights = [param.param_type.transformation(piece) for piece in pieces]
            if len(targets) != len(weights):
                message = f"{key}: stacked parameter count mismatch"
                raise ValueError(message)
            _copy_slots(key, targets, weights)  # pyright: ignore[reportArgumentType]


def _copy_slots(
    key: str, targets: list[torch.Tensor], weights: list[torch.Tensor]
) -> None:
    """Copy each slot's weight into its target, shape-checked.

    A module shared under several stack slots (``spec.msa_shared_block``) is one
    target: its released slices must be equal, never last-wins.
    """
    seen: dict[int, torch.Tensor] = {}
    for target, weight in zip(targets, weights, strict=True):
        if target.shape != weight.shape:
            message = f"{key}: {target.shape} != {weight.shape}"
            raise ValueError(message)
        if id(target) in seen:
            if not torch.equal(seen[id(target)], weight):
                message = (
                    f"{key}: stack slots share one parameter, but the released "
                    "slices differ"
                )
                raise ValueError(message)
            continue
        seen[id(target)] = weight
        _copy_parameter(target, weight)


class ParamType(Enum):
    """Layout of a released array against its torch parameter (value = transform)."""

    #: [in, out] -> [out, in]
    linear_weight = partial(lambda w: w.transpose(-1, -2))
    #: [in, heads, per_head] -> [heads * per_head, in]
    linear_weight_mha = partial(
        lambda w: w.reshape(*w.shape[:-2], -1).transpose(-1, -2)
    )
    #: [heads, per_head, out] -> [heads * per_head, out], already transposed
    LinearWeightNoTransposeMHA = partial(lambda w: w.reshape(-1, w.shape[-1]))
    #: Per-atom logits written ATOM-axis first, (atoms, channels, bins), where
    #: the multi-axis form above puts the channels there.
    atom_major_logits = partial(
        lambda w: w.permute(1, 0, 2).reshape(w.shape[1], -1).transpose(-1, -2)
    )
    #: [heads, per_head] -> [heads * per_head]
    linear_bias_mha = partial(lambda w: w.reshape(*w.shape[:-2], -1))
    #: [out] -> [out, 1] (a projection from one feature)
    LinearFlat = partial(lambda w: w.unsqueeze(-1))
    Other = partial(lambda w: w)

    # ``partial`` keeps the callables as members (a bare lambda would be a method).
    def __init__(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> None:
        self.transformation = fn


def cat_params(params: ParamTree, prefix: str) -> ParamTree:
    """Prefix every key of ``params``."""
    return {prefix + key: value for key, value in params.items()}


@dataclass
class Param:
    """A torch parameter (or a stack slot list of them) and the layout of its record."""

    param: torch.Tensor | list[torch.Tensor]
    param_type: ParamType = ParamType.Other
    stacked: bool = False


def build_linear_weight(
    l: torch.Tensor, *, already_transpose_weights: bool = False
) -> Param:
    """Map a Linear weight, released [in, out] unless ``already_transpose_weights``."""
    kind = ParamType.Other if already_transpose_weights else ParamType.linear_weight
    return Param(l, param_type=kind)


def build_linear_weight_mha(
    l: torch.Tensor, *, already_transpose_weights: bool = False
) -> Param:
    """Map a Linear weight released with a split head axis."""
    kind = (
        ParamType.LinearWeightNoTransposeMHA
        if already_transpose_weights
        else ParamType.linear_weight_mha
    )
    return Param(l, param_type=kind)


def build_linear_bias_mha(b: torch.Tensor) -> Param:
    """Map a Linear bias released with a split head axis."""
    return Param(b, param_type=ParamType.linear_bias_mha)


def _with_bias(tree: ParamTree, bias: Param | None) -> ParamTree:
    if bias is not None:
        tree["bias"] = bias
    return tree


def build_linear_params(
    l: ParameterModule,
    *,
    use_bias: bool = False,
    already_transpose_weights: bool = False,
) -> ParamTree:
    """``{"weights"[, "bias"]}`` of a Linear."""
    weights = build_linear_weight(
        l=l.weight, already_transpose_weights=already_transpose_weights
    )
    return _with_bias({"weights": weights}, Param(l.bias) if use_bias else None)


def build_flat_linear(l: ParameterModule, *, use_bias: bool = False) -> ParamTree:
    """Return ``{"weights"[, "bias"]}`` of a one-input Linear released as a vector."""
    weights = Param(l.weight, param_type=ParamType.LinearFlat)
    return _with_bias({"weights": weights}, Param(l.bias) if use_bias else None)


def build_linear_hma_params(
    l: ParameterModule,
    *,
    use_bias: bool = False,
    already_transpose_weights: bool = False,
) -> ParamTree:
    """``{"weights"[, "bias"]}`` of a Linear released with a split head axis."""
    weights = build_linear_weight_mha(
        l=l.weight, already_transpose_weights=already_transpose_weights
    )
    bias = build_linear_bias_mha(l.bias) if use_bias else None
    return _with_bias({"weights": weights}, bias)


def build_layer_norm_params(l: ParameterModule, *, use_bias: bool = True) -> ParamTree:
    """``{"scale"[, "offset"]}`` of a LayerNorm."""
    tree = {"scale": Param(l.weight)}
    if use_bias:
        tree["offset"] = Param(l.bias)
    return tree


def build_scale_norm_params(l: ParameterModule) -> ParamTree:
    """Map a norm that is scale-only in AF3 and affine in some families."""
    return build_layer_norm_params(l=l, use_bias=l.bias is not None)


def build_adaptive_layer_norm_params(
    aln: ParameterModule, *, use_single_cond: bool = False
) -> ParamTree:
    """Compute adaptive layer norm params."""
    if use_single_cond is False:
        return {
            "layer_norm": build_layer_norm_params(l=aln.layer_norm),
        }
    return {
        # The identity-centred form normalises neither the conditioning nor its
        # scale, so it has neither record to map.
        **(
            {
                "single_cond_layer_norm": build_layer_norm_params(
                    l=aln.single_cond_layer_norm, use_bias=False
                )
            }
            if hasattr(aln, "single_cond_layer_norm")
            else {}
        ),
        "single_cond_scale": build_linear_params(
            l=aln.single_cond_scale, use_bias=aln.single_cond_scale.bias is not None
        ),
        "single_cond_bias": build_linear_params(l=aln.single_cond_bias),
    }


def build_ada_ln_zero_params(
    ada_ln_zero: ParameterModule, *, use_single_cond: bool = False
) -> ParamTree:
    """Compute ada l n zero params."""
    d = (
        {"transition2": build_linear_params(l=ada_ln_zero.transition2)}
        if ada_ln_zero.project
        else {}
    )

    if use_single_cond is True:
        d.update(
            {
                "adaptive_zero_cond": build_linear_params(
                    l=ada_ln_zero.adaptive_zero_cond,
                    use_bias=ada_ln_zero.adaptive_zero_cond.bias is not None,
                ),
            }
        )

    return d


def build_tri_mul_params(tri_mul: ParameterModule) -> ParamTree:
    """Compute tri mul params."""
    return {
        "left_norm_input": build_layer_norm_params(l=tri_mul.left_norm_input),
        "projection": build_linear_params(l=tri_mul.projection),
        "gate": build_linear_params(l=tri_mul.gate),
        "center_norm": build_layer_norm_params(l=tri_mul.center_norm),
        "output_projection": build_linear_params(l=tri_mul.output_projection),
        "gating_linear": build_linear_params(l=tri_mul.gating_linear),
    }


def build_outer_product_mean_params(outer_product_mean: ParameterModule) -> ParamTree:
    """Compute outer product mean params."""
    return {
        "layer_norm_input": build_layer_norm_params(
            l=outer_product_mean.layer_norm_input
        ),
        "left_projection": build_linear_params(
            l=outer_product_mean.left_projection,
            use_bias=outer_product_mean.left_projection.bias is not None,
        ),
        "right_projection": build_linear_params(
            l=outer_product_mean.right_projection,
            use_bias=outer_product_mean.right_projection.bias is not None,
        ),
        **(
            {"product_norm": build_layer_norm_params(l=outer_product_mean.product_norm)}
            if hasattr(outer_product_mean, "product_norm")
            else {}
        ),
        "output_w": Param(outer_product_mean.output_w),
        "output_b": Param(outer_product_mean.output_b),
    }


def build_transition_params(transition: ParameterModule) -> ParamTree:
    """Compute transition params."""
    return {
        "input_layer_norm": build_layer_norm_params(l=transition.input_layer_norm),
        "transition1": build_linear_params(l=transition.transition1),
        "transition2": build_linear_params(l=transition.transition2),
    }


def build_grid_self_attention_params(pair_attention: ParameterModule) -> ParamTree:
    """Compute grid self attention params."""
    return {
        "act_norm": build_layer_norm_params(l=pair_attention.act_norm),
        "pair_bias_projection": build_linear_params(
            l=pair_attention.pair_bias_projection
        ),
        "q_projection": build_linear_hma_params(
            l=pair_attention.q_projection, already_transpose_weights=True
        ),
        "k_projection": build_linear_hma_params(
            l=pair_attention.k_projection, already_transpose_weights=True
        ),
        "v_projection": build_linear_hma_params(l=pair_attention.v_projection),
        "gating_query": build_linear_params(
            l=pair_attention.gating_query,
            already_transpose_weights=True,
            use_bias=pair_attention.gating_query.bias is not None,
        ),
        "output_projection": build_linear_params(
            l=pair_attention.output_projection,
            use_bias=pair_attention.output_projection.bias is not None,
        ),
        **(
            {
                "output_projection_transposed": build_linear_params(
                    l=pair_attention.output_projection_transposed,
                    use_bias=pair_attention.output_projection_transposed.bias
                    is not None,
                )
            }
            if pair_attention.dual_output
            else {}
        ),
    }


def build_kq_norm_params(attention: ParameterModule) -> ParamTree:
    """Map the query and key norms of a diffusion attention that has them."""
    if not getattr(attention, "kq_norm", False):
        return {}
    return {
        "query_layer_norm": build_layer_norm_params(l=attention.query_layer_norm),
        "key_layer_norm": build_layer_norm_params(l=attention.key_layer_norm),
    }


def build_self_attention_params(
    self_attention: ParameterModule, *, use_single_cond: bool = False
) -> ParamTree:
    """Compute self attention params."""
    return {
        "q_projection": build_linear_hma_params(
            l=self_attention.q_projection, use_bias=True
        ),
        "k_projection": build_linear_hma_params(l=self_attention.k_projection),
        "v_projection": build_linear_hma_params(l=self_attention.v_projection),
        **(
            {"gating_query": build_linear_params(l=self_attention.gating_query)}
            if self_attention.use_gating_query
            else {}
        ),
        **build_kq_norm_params(self_attention),
        **build_adaptive_layer_norm_params(
            aln=self_attention.adaptive_layernorm, use_single_cond=use_single_cond
        ),
        **build_ada_ln_zero_params(
            ada_ln_zero=self_attention.adaptive_zero_init,
            use_single_cond=use_single_cond,
        ),
    }


def build_cross_attention_params(cross_attention: ParameterModule) -> ParamTree:
    """Compute cross attention params."""
    return {
        **cat_params(
            build_adaptive_layer_norm_params(
                aln=cross_attention.q_adaptive_layernorm, use_single_cond=True
            ),
            "q",
        ),
        **cat_params(
            build_adaptive_layer_norm_params(
                aln=cross_attention.k_adaptive_layernorm, use_single_cond=True
            ),
            "k",
        ),
        "q_projection": build_linear_hma_params(
            l=cross_attention.q_projection, use_bias=True
        ),
        "k_projection": build_linear_hma_params(l=cross_attention.k_projection),
        "v_projection": build_linear_hma_params(l=cross_attention.v_projection),
        **(
            {"gating_query": build_linear_params(l=cross_attention.gating_query)}
            if cross_attention.use_gating_query
            else {}
        ),
        **build_kq_norm_params(cross_attention),
        **build_ada_ln_zero_params(
            ada_ln_zero=cross_attention.adaptive_zero_init, use_single_cond=True
        ),
    }


def build_msa_attention_params(msa_attention: ParameterModule) -> ParamTree:
    """Compute m s a attention params."""
    return {
        "act_norm": build_layer_norm_params(l=msa_attention.act_norm),
        "pair_norm": build_layer_norm_params(l=msa_attention.pair_norm),
        "pair_logits": build_linear_params(l=msa_attention.pair_logits),
        "v_projection": build_linear_hma_params(l=msa_attention.v_projection),
        "gating_query": build_linear_params(l=msa_attention.gating_query),
        "output_projection": build_linear_params(l=msa_attention.output_projection),
    }


def build_diffusion_transition_params(
    transition: ParameterModule, *, use_single_cond: bool = False
) -> ParamTree:
    """Compute diffusion transition params."""
    return {
        **build_adaptive_layer_norm_params(
            aln=transition.adaptive_layernorm, use_single_cond=use_single_cond
        ),
        "transition1": build_linear_params(l=transition.transition1),
        **(
            {"a_to_b": build_linear_params(l=transition.a_to_b)}
            if hasattr(transition, "a_to_b")
            else {}
        ),
        **build_ada_ln_zero_params(
            ada_ln_zero=transition.adaptive_zero_init, use_single_cond=use_single_cond
        ),
    }


def build_diffusion_transformer_params(transformer: ParameterModule) -> ParamTree:
    """Compute diffusion transformer params."""
    self_attention_params = stacked(
        [
            build_self_attention_params(self_attention=l, use_single_cond=True)
            for l in transformer.self_attention
        ]
    )
    transistion_params = stacked(
        [
            build_diffusion_transition_params(transition=l, use_single_cond=True)
            for l in transformer.transition_block
        ]
    )

    if getattr(transformer, "per_block_pair", False):
        stack = "__layer_stack_no_per_layer/__layer_stack_no_per_layer/"
        return {
            stack + "pair_input_layer_norm": stacked(
                [
                    build_layer_norm_params(l=l, use_bias=l.bias is not None)
                    for l in transformer.pair_input_layer_norm
                ]
            ),
            stack + "pair_logits_projection": stacked(
                [build_linear_params(l=l) for l in transformer.pair_logits_projection]
            ),
            **cat_params(self_attention_params, stack + "transformer"),
            **cat_params(transistion_params, stack + "transformerffw_"),
        }
    return {
        "pair_input_layer_norm": build_layer_norm_params(
            l=transformer.pair_input_layer_norm,
            use_bias=transformer.pair_input_layer_norm.bias is not None,
        ),
        "__layer_stack_with_per_layer/pair_logits_projection": stacked(
            [build_linear_hma_params(l=l) for l in transformer.pair_logits_projection]
        ),
        **cat_params(
            self_attention_params,
            "__layer_stack_with_per_layer/__layer_stack_with_per_layer/transformer",
        ),
        **cat_params(
            transistion_params,
            "__layer_stack_with_per_layer/__layer_stack_with_per_layer/transformerffw_",
        ),
    }


def build_diffusion_cross_att_transformer_params(
    transformer: ParameterModule, prefix: str = "diffusion_atom_transformer_encoder"
) -> ParamTree:
    """Compute diffusion cross att transformer params."""
    cross_attention_params = stacked(
        [build_cross_attention_params(l) for l in transformer.cross_attention]
    )
    transistion_params = stacked(
        [
            build_diffusion_transition_params(transition=l, use_single_cond=True)
            for l in transformer.transition_block
        ]
    )

    if getattr(transformer, "per_block_pair", False):
        stack = "__layer_stack_no_per_layer/"
        return {
            stack + "pair_input_layer_norm": stacked(
                [
                    build_layer_norm_params(l=l, use_bias=l.bias is not None)
                    for l in transformer.pair_input_layer_norm
                ]
            ),
            stack + "pair_logits_projection": stacked(
                [build_linear_params(l=l) for l in transformer.pair_logits_projection]
            ),
            **cat_params(cross_attention_params, stack + prefix),
            **cat_params(transistion_params, f"{stack}{prefix}ffw_"),
        }
    return {
        "pair_input_layer_norm": build_layer_norm_params(
            l=transformer.pair_input_layer_norm,
            use_bias=transformer.pair_input_layer_norm.bias is not None,
        ),
        "pair_logits_projection": build_linear_hma_params(
            l=transformer.pair_logits_projection
        ),
        **cat_params(cross_attention_params, f"__layer_stack_with_per_layer/{prefix}"),
        **cat_params(transistion_params, f"__layer_stack_with_per_layer/{prefix}ffw_"),
    }


def build_atom_cross_att_encoder_params(
    encoder: ParameterModule,
    *,
    with_token_atoms_act: bool = False,
    with_trunk_single_cond: bool = False,
    with_trunk_pair_cond: bool = False,
    prefix: str = "evoformer_conditioning_atom_transformer_encoder",
) -> ParamTree:
    """Compute atom cross att encoder params."""
    d: ParamTree = {
        "embed_ref_pos": build_linear_params(l=encoder.embed_ref_pos),
        "embed_ref_mask": build_linear_params(l=encoder.embed_ref_mask),
        "embed_ref_element": build_linear_params(l=encoder.embed_ref_element),
        "embed_ref_charge": build_linear_params(l=encoder.embed_ref_charge),
        "embed_ref_atom_name": build_linear_params(l=encoder.embed_ref_atom_name),
        "single_to_pair_cond_row": build_linear_params(
            l=encoder.single_to_pair_cond_row
        ),
        "single_to_pair_cond_col": build_linear_params(
            l=encoder.single_to_pair_cond_col
        ),
        **(
            {}
            if encoder.atom_pair_distogram
            else {
                "embed_pair_offsets": build_linear_params(l=encoder.embed_pair_offsets),
                "embed_pair_distances": build_linear_params(
                    l=encoder.embed_pair_distances
                ),
            }
        ),
        "single_to_pair_cond_row_1": build_linear_params(
            l=encoder.single_to_pair_cond_row_1
        ),
        "single_to_pair_cond_col_1": build_linear_params(
            l=encoder.single_to_pair_cond_col_1
        ),
        **(
            {
                "embed_atom_pair_feat": build_linear_params(
                    l=encoder.embed_atom_pair_feat, use_bias=True
                )
            }
            if encoder.atom_pair_distogram
            else {
                "embed_pair_offsets_1": build_linear_params(
                    l=encoder.embed_pair_offsets_1
                ),
                "embed_pair_distances_1": build_linear_params(
                    l=encoder.embed_pair_distances_1
                ),
                "embed_pair_offsets_valid": build_linear_params(
                    l=encoder.embed_pair_offsets_valid
                ),
            }
        ),
        "pair_mlp_1": build_linear_params(l=encoder.pair_mlp_1),
        "pair_mlp_2": build_linear_params(l=encoder.pair_mlp_2),
        **(
            {}
            if encoder.atom_pair_distogram
            else {"pair_mlp_3": build_linear_params(l=encoder.pair_mlp_3)}
        ),
        "atom_transformer_encoder": build_diffusion_cross_att_transformer_params(
            encoder.atom_transformer_encoder, prefix=prefix
        ),
        "project_atom_features_for_aggr": build_linear_params(
            l=encoder.project_atom_features_for_aggr
        ),
    }

    if encoder.atom_features_norm is not None:
        d["atom_features_norm"] = build_layer_norm_params(l=encoder.atom_features_norm)
    if hasattr(encoder, "embed_atom_features_bias"):
        d["embed_atom_features_bias"] = Param(encoder.embed_atom_features_bias)
    if hasattr(encoder, "conformer_embedding_bias"):
        d["conformer_embedding_bias"] = Param(encoder.conformer_embedding_bias)
    if hasattr(encoder, "atom_chiral_to_features"):
        d["atom_chiral_to_features"] = build_linear_params(
            l=encoder.atom_chiral_to_features
        )

    if with_token_atoms_act is True:
        d.update(
            {
                "atom_positions_to_features": build_linear_params(
                    l=encoder.atom_positions_to_features
                ),
            }
        )

    if with_trunk_single_cond is True:
        d.update(
            {
                "lnorm_trunk_single_cond": build_scale_norm_params(
                    encoder.lnorm_trunk_single_cond
                ),
                "embed_trunk_single_cond": build_linear_params(
                    l=encoder.embed_trunk_single_cond
                ),
            }
        )

    if with_trunk_pair_cond:
        d.update(
            {
                "lnorm_trunk_pair_cond": build_scale_norm_params(
                    encoder.lnorm_trunk_pair_cond
                ),
                "embed_trunk_pair_cond": build_linear_params(
                    l=encoder.embed_trunk_pair_cond
                ),
            }
        )

    return d


def build_atom_cross_att_decoder_params(decoder: ParameterModule) -> ParamTree:
    """Compute atom cross att decoder params."""
    return {
        "project_token_features_for_broadcast": build_linear_params(
            l=decoder.project_token_features_for_broadcast
        ),
        "atom_transformer_decoder": build_diffusion_cross_att_transformer_params(
            decoder.atom_transformer_decoder,
            prefix="diffusion_atom_transformer_decoder",
        ),
        **(
            {
                "post_atom_cond_layer_norm": build_layer_norm_params(
                    l=decoder.post_atom_cond_layer_norm
                )
            }
            if decoder.post_atom_cond_layer_norm is not None
            else {}
        ),
        "atom_features_layer_norm": build_scale_norm_params(
            decoder.atom_features_layer_norm
        ),
        "atom_features_to_position_update": build_linear_params(
            l=decoder.atom_features_to_position_update
        ),
    }


def build_template_embedding_params(template_embedding: ParameterModule) -> ParamTree:
    """Compute template embedding params."""
    pairformer_params = stacked(
        [
            build_pairformer_block_params(b=b, with_single=False)
            for b in (
                template_embedding.single_template_embedding.template_embedding_iteration
            )
        ]
    )

    return {
        **(
            {
                "single_template_embedding/template_feature_bias": Param(
                    template_embedding.single_template_embedding.template_feature_bias
                )
            }
            if template_embedding.single_template_embedding.template_feature_bias
            is not None
            else {}
        ),
        "single_template_embedding/query_embedding_norm": build_layer_norm_params(
            l=template_embedding.single_template_embedding.query_embedding_norm
        ),
        "single_template_embedding/template_pair_embedding_0": build_linear_params(
            l=template_embedding.single_template_embedding.template_pair_embedding_0
        ),
        "single_template_embedding/template_pair_embedding_1": build_flat_linear(
            l=template_embedding.single_template_embedding.template_pair_embedding_1
        ),
        "single_template_embedding/template_pair_embedding_2": build_linear_params(
            l=template_embedding.single_template_embedding.template_pair_embedding_2
        ),
        "single_template_embedding/template_pair_embedding_3": build_linear_params(
            l=template_embedding.single_template_embedding.template_pair_embedding_3
        ),
        "single_template_embedding/template_pair_embedding_4": build_flat_linear(
            l=template_embedding.single_template_embedding.template_pair_embedding_4
        ),
        "single_template_embedding/template_pair_embedding_5": build_flat_linear(
            l=template_embedding.single_template_embedding.template_pair_embedding_5
        ),
        "single_template_embedding/template_pair_embedding_6": build_flat_linear(
            l=template_embedding.single_template_embedding.template_pair_embedding_6
        ),
        "single_template_embedding/template_pair_embedding_7": build_flat_linear(
            l=template_embedding.single_template_embedding.template_pair_embedding_7
        ),
        "single_template_embedding/template_pair_embedding_8": build_linear_params(
            l=template_embedding.single_template_embedding.template_pair_embedding_8
        ),
        **cat_params(
            pairformer_params,
            (
                "single_template_embedding/__layer_stack_no_per_layer/template_em"
                "bedding_iteration/"
            ),
        ),
        "single_template_embedding/output_layer_norm": build_layer_norm_params(
            l=template_embedding.single_template_embedding.output_layer_norm
        ),
        "output_linear": build_linear_params(l=template_embedding.output_linear),
    }


def build_contact_conditioning_params(module: ParameterModule) -> ParamTree:
    """Contact conditioning; the two class constants are bare parameters."""
    return {
        "contact_fourier": build_linear_params(l=module.contact_fourier, use_bias=True),
        "contact_encoder": build_linear_params(l=module.contact_encoder, use_bias=True),
    }


def build_fused_template_params(template: ParameterModule) -> ParamTree:
    """Fused template embedder shared by the Boltz-2, Protenix and RF3 weights."""
    tree = {
        "z_norm": build_layer_norm_params(l=template.z_norm),
        "z_proj": build_linear_params(l=template.z_proj),
        "a_proj": build_linear_params(l=template.a_proj),
        "v_norm": build_layer_norm_params(l=template.v_norm),
        "u_proj": build_linear_params(l=template.u_proj),
    }
    if len(template.tmpl_pairformer):
        tree.update(
            cat_params(
                stacked(
                    [
                        build_pairformer_block_params(b=b, with_single=False)
                        for b in template.tmpl_pairformer
                    ]
                ),
                "__layer_stack_no_per_layer/tmpl_pairformer/",
            )
        )
    return tree


def build_pairformer_block_params(
    b: ParameterModule, *, with_single: bool = False
) -> ParamTree:
    """Compute pairformer block params."""
    d: dict[str, Any] = {
        "triangle_multiplication_outgoing": build_tri_mul_params(
            b.triangle_multiplication_outgoing
        ),
        "triangle_multiplication_incoming": build_tri_mul_params(
            b.triangle_multiplication_incoming
        ),
        "pair_transition": build_transition_params(b.pair_transition),
    }
    if b.with_pair_attention:
        d.update(
            {
                "pair_attention1": build_grid_self_attention_params(b.pair_attention1),
                "pair_attention2": build_grid_self_attention_params(b.pair_attention2),
            }
        )

    if with_single is True:
        d.update(
            {
                "single_pair_logits_norm": build_layer_norm_params(
                    l=b.single_pair_logits_norm
                ),
                "single_pair_logits_projection": build_linear_params(
                    l=b.single_pair_logits_projection
                ),
                **cat_params(
                    build_self_attention_params(self_attention=b.single_attention_),
                    "single_attention_",
                ),
                "single_transition": build_transition_params(b.single_transition),
            }
        )

    return d


def build_evoformer_block_params(b: ParameterModule) -> ParamTree:
    """Compute evoformer block params."""
    return {
        "outer_product_mean": build_outer_product_mean_params(b.outer_product_mean),
        "msa_attention1": build_msa_attention_params(b.msa_attention1),
        "msa_transition": build_transition_params(b.msa_transition),
        "triangle_multiplication_outgoing": build_tri_mul_params(
            b.triangle_multiplication_outgoing
        ),
        "triangle_multiplication_incoming": build_tri_mul_params(
            b.triangle_multiplication_incoming
        ),
        **(
            {
                "pair_attention1": build_grid_self_attention_params(b.pair_attention1),
                "pair_attention2": build_grid_self_attention_params(b.pair_attention2),
            }
            if b.with_pair_attention
            else {}
        ),
        "pair_transition": build_transition_params(b.pair_transition),
    }


def build_diffusion_head_params(head: ParameterModule) -> ParamTree:
    """Compute diffusion head params."""
    return {
        "pair_cond_initial_norm": build_scale_norm_params(head.pair_cond_initial_norm),
        "pair_cond_initial_projection": build_linear_params(
            l=head.pair_cond_initial_projection
        ),
        **cat_params(
            build_diffusion_transition_params(transition=head.pair_transition_0),
            "pair_transition_0ffw_",
        ),
        **cat_params(
            build_diffusion_transition_params(transition=head.pair_transition_1),
            "pair_transition_1ffw_",
        ),
        "single_cond_initial_norm": build_scale_norm_params(
            head.single_cond_initial_norm
        ),
        "single_cond_initial_projection": build_linear_params(
            l=head.single_cond_initial_projection,
            use_bias=head.single_cond_initial_projection.bias is not None,
        ),
        **(
            {"relpe_projection": build_linear_params(l=head.relpe_projection)}
            if head.relpe_projection is not None
            else {}
        ),
        **(
            {
                "z_trunk_norm": build_scale_norm_params(head.z_trunk_norm),
                "z_trunk_projection": build_linear_params(l=head.z_trunk_projection),
            }
            if head.compress_trunk_pair
            else {}
        ),
        "noise_embedding_initial_norm": build_scale_norm_params(
            head.noise_embedding_initial_norm
        ),
        "noise_embedding_initial_projection": build_linear_params(
            l=head.noise_embedding_initial_projection
        ),
        **cat_params(
            build_diffusion_transition_params(transition=head.single_transition_0),
            "single_transition_0ffw_",
        ),
        **cat_params(
            build_diffusion_transition_params(transition=head.single_transition_1),
            "single_transition_1ffw_",
        ),
        **cat_params(
            build_atom_cross_att_encoder_params(
                head.atom_cross_att_encoder,
                with_token_atoms_act=True,
                with_trunk_pair_cond=True,
                with_trunk_single_cond=True,
                prefix="diffusion_atom_transformer_encoder",
            ),
            "diffusion_",
        ),
        **(
            {
                "single_cond_embedding_norm": build_scale_norm_params(
                    head.single_cond_embedding_norm
                )
            }
            if head.single_cond_embedding_norm is not None
            else {}
        ),
        **(
            {
                "pair_cond_final_norm": build_layer_norm_params(
                    l=head.pair_cond_final_norm
                ),
                "single_cond_final_norm": build_layer_norm_params(
                    l=head.single_cond_final_norm
                ),
            }
            if head.cond_final_norm
            else {}
        ),
        "single_cond_embedding_projection": build_linear_params(
            l=head.single_cond_embedding_projection
        ),
        "transformer": build_diffusion_transformer_params(head.transformer),
        "output_norm": build_scale_norm_params(head.output_norm),
        **cat_params(
            build_atom_cross_att_decoder_params(head.atom_cross_att_decoder),
            "diffusion_",
        ),
    }


def build_distogram_head_params(head: ParameterModule) -> ParamTree:
    """Compute distogram head params."""
    return {
        "half_logits": build_linear_params(
            l=head.half_logits, use_bias=head.half_logits.bias is not None
        )
    }


def rename_records(tree: ParamTree, names: dict[str, str]) -> ParamTree:
    """Re-key a record tree into another dialect's names."""
    return {names.get(key, key): value for key, value in tree.items()}


#: Chai-1's diffusion token-pair input under the evoformer scope: the structure
#: halves of its TOKEN_PAIR projection (relative columns, constants in the bias)
#: and of its bond projection.
CHAI1_STRUCTURE_PAIR = "chai1_structure_pair"
CHAI1_STRUCTURE_BOND = "chai1_structure_bond"


#: Record names of the confidence head, by the dialect its weights were written
#: in. One family carries the same head under the vendor's own names; the
#: mapping is a rename, not a different graph, and stating it here keeps the
#: builder below from having to know which family it is serving.
CONFIDENCE_RECORDS = {
    "opendde": {
        "__layer_stack_no_per_layer/confidence_pairformer": (
            "pairformer_stack/trunk_pairformer"
        ),
        "input_single_norm": "input_strunk_ln",
        "~_embed_features/left_target_feat_project": "linear_no_bias_s1",
        "~_embed_features/right_target_feat_project": "linear_no_bias_s2",
        "~_embed_features/distogram_feat_project": "linear_no_bias_d",
        "~_embed_features/distance_feat_project": "linear_no_bias_d_wo_onehot",
        "logits_ln": "pde_ln",
        "left_half_distance_logits": "linear_no_bias_pde",
        "pae_logits_ln": "pae_ln",
        "pae_logits": "linear_no_bias_pae",
        "plddt_logits_ln": "plddt_ln",
        "experimentally_resolved_ln": "resolved_ln",
    }
}


def build_confidence_head_params(head: ParameterModule) -> ParamTree:
    """Compute confidence head params."""
    pairformer_blocks_params = stacked(
        [
            build_pairformer_block_params(b=b, with_single=True)
            for b in head.confidence_pairformer
        ]
    )
    atom_major = head.spec.confidence_records == "opendde"
    resolved_params: ParamTree = {}
    if head.resolved_head:
        resolved_params = (
            # This dialect writes the per-atom logits as a bare parameter at the
            # head's own scope, atom axis first.
            {
                "resolved_weight": Param(
                    head.experimentally_resolved_logits.weight,
                    param_type=ParamType.atom_major_logits,
                )
            }
            if atom_major
            else {
                "experimentally_resolved_logits": build_linear_hma_params(
                    l=head.experimentally_resolved_logits
                )
            }
        )

    if getattr(head, "reembed_pair", False):
        re = head.reembedding
        scope = "~_boltz2_reembed/"
        stack = "__layer_stack_no_per_layer/confidence_pairformer"
        linears = (
            "s_input_to_s",
            "rel_pos_project",
            "token_bonds_project",
            "token_bonds_type_embed",
            "left_target_feat_project",
            "right_target_feat_project",
            "s_to_z_prod_in1",
            "s_to_z_prod_in2",
            "s_to_z_prod_out",
            "distogram_feat_project",
        )
        return {
            **{
                scope + name: build_layer_norm_params(l=getattr(re, name))
                for name in ("s_inputs_norm", "s_norm", "z_norm")
            },
            **{
                scope + name: build_linear_params(l=getattr(re, name))
                for name in linears
            },
            **cat_params(
                build_contact_conditioning_params(re.contact_conditioning), scope
            ),
            "contact_encoding_unspecified": Param(
                re.contact_conditioning.encoding_unspecified
            ),
            "contact_encoding_unselected": Param(
                re.contact_conditioning.encoding_unselected
            ),
            **(
                {"distogram_boundaries": Param(re.distogram_boundaries)}
                if re.learned_bins is not None
                else {}
            ),
            stack: pairformer_blocks_params,
            "left_half_distance_logits": build_linear_params(
                l=head.left_half_distance_logits
            ),
            "pae_logits": build_linear_params(l=head.pae_logits),
            "plddt_logits": build_linear_hma_params(l=head.plddt_logits),
            **(
                {
                    "row_pool_attn": build_linear_params(l=head.row_pool_attn),
                    "row_pool_out": build_linear_params(l=head.row_pool_out),
                }
                if head.row_pool_attn is not None
                else {}
            ),
            **(
                {
                    "inter_half_distance_logits": build_linear_params(
                        l=head.inter_half_distance_logits
                    ),
                    "pae_inter_logits": build_linear_params(l=head.pae_inter_logits),
                }
                if head.split_heads
                else {}
            ),
            **(
                {
                    "logits_ln": build_layer_norm_params(l=head.logits_ln),
                    "pae_logits_ln": build_layer_norm_params(l=head.pae_logits_ln),
                    "plddt_logits_ln": build_layer_norm_params(l=head.plddt_logits_ln),
                    **(
                        {
                            "experimentally_resolved_ln": build_layer_norm_params(
                                l=head.experimentally_resolved_ln
                            )
                        }
                        if hasattr(head, "experimentally_resolved_ln")
                        else {}
                    ),
                }
                if head.spec.confidence_head_norms
                else {}
            ),
            **resolved_params,
        }
    return {
        "~_embed_features/left_target_feat_project": build_linear_params(
            l=head.left_target_feat_project
        ),
        "~_embed_features/right_target_feat_project": build_linear_params(
            l=head.right_target_feat_project
        ),
        "~_embed_features/distogram_feat_project": build_linear_params(
            l=head.distogram_feat_project
        ),
        **(
            {
                "~_embed_features/distance_feat_project": build_linear_params(
                    l=head.distance_feat_project
                )
            }
            if head.spec.confidence_raw_distance
            else {}
        ),
        **(
            {"input_single_norm": build_layer_norm_params(l=head.input_single_norm)}
            if head.spec.confidence_single_clamp
            else {}
        ),
        "__layer_stack_no_per_layer/confidence_pairformer": pairformer_blocks_params,
        "logits_ln": build_layer_norm_params(l=head.logits_ln),
        "left_half_distance_logits": build_linear_params(
            l=head.left_half_distance_logits
        ),
        "pae_logits_ln": build_layer_norm_params(l=head.pae_logits_ln),
        "pae_logits": build_linear_params(l=head.pae_logits),
        "plddt_logits_ln": build_layer_norm_params(l=head.plddt_logits_ln),
        **(
            {
                "plddt_weight": Param(
                    head.plddt_logits.weight, param_type=ParamType.atom_major_logits
                )
            }
            if atom_major
            else {"plddt_logits": build_linear_hma_params(l=head.plddt_logits)}
        ),
        **(
            {
                "experimentally_resolved_ln": build_layer_norm_params(
                    l=head.experimentally_resolved_ln
                ),
            }
            if head.resolved_head
            else {}
        ),
        **resolved_params,
    }


def build_structural_expander_params(expander: ParameterModule) -> ParamTree:
    """Compute structural-token expander params."""
    return {
        "single_input_role_embedding": Param(
            expander.single_input_role_embedding.weight
        ),
        "single_role_embedding": Param(expander.single_role_embedding.weight),
        "single_split_norm": build_layer_norm_params(l=expander.single_split_norm),
        "single_split_1": build_linear_params(l=expander.single_split_1),
        "single_split_2": build_linear_params(l=expander.single_split_2),
        "pair_block_proj": Param(expander.pair_block_proj),
        "same_parent_embedding": Param(expander.same_parent_embedding.weight),
        "same_residue_twin_embedding": Param(
            expander.same_residue_twin_embedding.weight
        ),
        "prev_bb_chain_embedding": Param(expander.prev_bb_chain_embedding.weight),
        "next_bb_chain_embedding": Param(expander.next_bb_chain_embedding.weight),
        "role_pair_type_embedding": Param(expander.role_pair_type_embedding.weight),
        "attn_bias_same_parent": Param(expander.attn_bias_same_parent),
        "attn_bias_same_residue_twin": Param(expander.attn_bias_same_residue_twin),
        "attn_bias_prev_bb_chain": Param(expander.attn_bias_prev_bb_chain),
        "attn_bias_next_bb_chain": Param(expander.attn_bias_next_bb_chain),
        "attn_bias_role_pair_type": Param(expander.attn_bias_role_pair_type),
    }


def build_evoformer_params(evoformer: ParameterModule) -> ParamTree:
    """Compute evoformer params."""
    # Layer-stack scope names are POSITIONAL within their enclosing scope, so
    # a family with no MSA stack shifts the trunk and the coda down one. The
    # blob is written that way, and a name is all this is.
    stack = 0 if evoformer.msa_stack is None else 1

    def suffix(index: int) -> str:
        """Haiku numbers the first stack in a scope bare, the rest from one."""
        return "" if index == 0 else f"_{index}"

    msa_params: ParamTree = {}
    if evoformer.msa_stack is not None:
        msa_params = {
            "msa_activations": build_linear_params(
                l=evoformer.msa_activations,
                use_bias=evoformer.msa_activations.bias is not None,
            ),
            "extra_msa_target_feat": build_linear_params(
                l=evoformer.extra_msa_target_feat
            ),
            **cat_params(
                stacked([build_evoformer_block_params(b) for b in evoformer.msa_stack]),
                "__layer_stack_no_per_layer/msa_stack/",
            ),
        }

    trunk_pairformer_params = stacked(
        [
            build_pairformer_block_params(b=b, with_single=b.with_single)
            for b in evoformer.trunk_pairformer
        ]
    )
    # Mol-1: the PairMixer stack takes the trunk's stack position and the
    # pairformer the next; the width adapters are plain projections.
    pairmixer_params: ParamTree = {}
    if evoformer.trunk_pairmixer is not None:
        pairmixer_params = cat_params(
            stacked(
                [
                    build_pairformer_block_params(b=b, with_single=b.with_single)
                    for b in evoformer.trunk_pairmixer
                ]
            ),
            f"__layer_stack_no_per_layer{suffix(stack)}/trunk_pairmixer/",
        )
        stack += 1
    if evoformer.trunk_pair_down is not None:
        pairmixer_params["trunk_pair_down"] = build_linear_params(
            l=evoformer.trunk_pair_down
        )
        pairmixer_params["trunk_pair_up"] = build_linear_params(
            l=evoformer.trunk_pair_up
        )

    return {
        "left_single": build_linear_params(l=evoformer.left_single),
        "right_single": build_linear_params(l=evoformer.right_single),
        "prev_embedding_layer_norm": build_layer_norm_params(
            l=evoformer.prev_embedding_layer_norm
        ),
        "prev_embedding": build_linear_params(l=evoformer.prev_embedding),
        "~_relative_encoding/position_activations": build_linear_params(
            l=evoformer.position_activations,
            use_bias=evoformer.position_activations.bias is not None,
        ),
        **(
            {"bond_embedding": build_linear_params(l=evoformer.bond_embedding)}
            if hasattr(evoformer, "bond_embedding")
            else {}
        ),
        **(
            {
                CHAI1_STRUCTURE_PAIR: build_linear_params(
                    l=evoformer.structure_pair_projection, use_bias=True
                ),
                CHAI1_STRUCTURE_BOND: build_linear_params(
                    l=evoformer.structure_bond_embedding
                ),
            }
            if hasattr(evoformer, "structure_pair_projection")
            else {}
        ),
        **(
            {
                "distance_constraint_embedding": build_linear_params(
                    l=evoformer.distance_constraint_embedding
                )
            }
            if hasattr(evoformer, "distance_constraint_embedding")
            else {}
        ),
        **(
            {"recycle_decay": Param(evoformer.recycle_decay)}
            if hasattr(evoformer, "recycle_decay")
            else {}
        ),
        **(
            {
                "parcae_readout": build_linear_params(l=evoformer.parcae_readout),
                **cat_params(
                    stacked(
                        [
                            build_pairformer_block_params(b=b, with_single=False)
                            for b in evoformer.trunk_coda
                        ]
                    ),
                    f"__layer_stack_no_per_layer{suffix(stack + 1)}/trunk_coda/",
                ),
            }
            if evoformer.parcae_readout is not None
            else {}
        ),
        **(
            cat_params(
                stacked(
                    [
                        build_pairformer_block_params(b=b, with_single=False)
                        for b in evoformer.lm_encoder
                    ]
                ),
                "~_embed_lm_pair/__layer_stack_no_per_layer/lm_encoder/",
            )
            if evoformer.lm_encoder is not None
            else {}
        ),
        **(
            {
                "template_embedding": (
                    build_fused_template_params(evoformer.template_embedding)
                    if hasattr(evoformer.template_embedding, "tmpl_pairformer")
                    else build_template_embedding_params(evoformer.template_embedding)
                )
            }
            if evoformer.template_embedding is not None
            else {}
        ),
        **(
            {
                "token_bonds_type_embed": build_linear_params(
                    l=evoformer.token_bonds_type_embed
                ),
                **build_contact_conditioning_params(evoformer.contact_conditioning),
                "contact_encoding_unspecified": Param(
                    evoformer.contact_conditioning.encoding_unspecified
                ),
                "contact_encoding_unselected": Param(
                    evoformer.contact_conditioning.encoding_unselected
                ),
            }
            if hasattr(evoformer, "contact_conditioning")
            else {}
        ),
        **msa_params,
        "single_activations": build_linear_params(l=evoformer.single_activations),
        "prev_single_embedding_layer_norm": build_layer_norm_params(
            l=evoformer.prev_single_embedding_layer_norm
        ),
        "prev_single_embedding": build_linear_params(l=evoformer.prev_single_embedding),
        **pairmixer_params,
        **cat_params(
            trunk_pairformer_params,
            f"__layer_stack_no_per_layer{suffix(stack)}/trunk_pairformer/",
        ),
    }


def get_translation_dict(model: ParameterModule) -> ParamTree:
    """Return translation dict."""
    return {
        **cat_params(
            build_atom_cross_att_encoder_params(model.evoformer_conditioning),
            "evoformer_conditioning_",
        ),
        "evoformer": build_evoformer_params(model.evoformer),
        **(
            {
                "structural_token_expander": build_structural_expander_params(
                    model.evoformer.structural_token_expander
                ),
                # The blob keeps the refiner's blocks under the trunk block's own
                # scope, because they ARE that block.
                "structural_token_refiner/trunk_pairformer": stacked(
                    [
                        build_pairformer_block_params(b=b, with_single=True)
                        for b in model.evoformer.structural_token_refiner
                    ]
                ),
            }
            if getattr(model.evoformer, "structural_token_expander", None) is not None
            else {}
        ),
        "~/diffusion_head": build_diffusion_head_params(model.diffusion_head),
        **(
            {
                f"distogram_head/{name}": params
                for name, params in build_distogram_head_params(
                    model.distogram_head
                ).items()
            }
            if model.distogram_head is not None
            else {}
        ),
        "confidence_head": rename_records(
            build_confidence_head_params(model.confidence_head),
            CONFIDENCE_RECORDS.get(model.spec.confidence_records, {}),
        ),
        **(
            {
                record: build_linear_params(l=l, use_bias=l.bias is not None)
                for record, l in model.input_embedder.records().items()
            }
            if hasattr(model, "input_embedder")
            else {}
        ),
    }


def import_jax_weights_(
    model: ParameterModule, model_path: pathlib.Path | dict[str, torch.Tensor]
) -> dict[str, int]:
    """Compute import jax weights."""
    if isinstance(model_path, dict):  # records already in memory (first-use download)
        params = model_path
    else:
        checkpoint = model_path / "af3.bin.zst" if model_path.is_dir() else model_path
        params = get_alphafold3_params(checkpoint)
    # AF3's noise Fourier features are fixed constants; ported families train
    # theirs and carry them in the blob.
    trained_fourier = {
        name: params.pop(f"diffuser/~/diffusion_head/fourier_embedding_{name}")
        for name in ("weight", "bias")
        if f"diffuser/~/diffusion_head/fourier_embedding_{name}" in params
    }
    if len(trained_fourier) == 1:
        msg = f"Checkpoint carries only one Fourier record: {sorted(trained_fourier)}"
        raise ValueError(msg)

    translations = get_translation_dict(model)

    flat = _process_translations_dict(d=translations, _key_prefix="diffuser/")

    missing = sorted(set(flat) - set(params))
    extra = sorted(name for name in set(params) - set(flat) if "__meta__/" not in name)
    if missing or extra:
        msg = f"AF3 checkpoint mapping mismatch: missing={missing}, extra={extra}"
        raise ValueError(msg)
    assign(flat, params)
    setattr(model, "__identifier__", params["__meta__/__identifier__"])  # noqa: B010 - dynamic checkpoint metadata

    fourier = model.diffusion_head.fourier_embeddings
    fourier.register_buffer(
        "weight",
        trained_fourier["weight"].to(torch.float32).reshape(-1)
        if trained_fourier
        else torch.tensor(_WEIGHT, dtype=torch.float32),
    )
    fourier.register_buffer(
        "bias",
        trained_fourier["bias"].to(torch.float32).reshape(-1)
        if trained_fourier
        else torch.tensor(_BIAS, dtype=torch.float32),
    )
    return {
        "source_records": len(params) + len(trained_fourier),
        "mapped_records": len(flat),
        "trained_fourier": bool(trained_fourier),
    }
