# ruff: noqa: D209
"""Caliby's network and the Potts model it writes, natively on the engine's MPNN modules.

Caliby (R. Shuai et al., Generate Biomedicines' Chroma Potts layers with an atom-level MPNN in front; github.com/ProteinDesignLab/caliby,
Apache-2.0) is not an autoregressive decoder. Its network is a ProteinMPNN-shaped encoder / decoder over the residue graph that, instead of a
logit per residue, emits the parameters of a Potts model: fields ``h_i(a)`` and couplings ``J_ij(a, b)`` over 22 states (the 20 amino acids,
``X`` and a gap). A sequence is then a draw from that model (:mod:`foldjet.models.design.models.caliby.sampler`).

What it shares with ProteinMPNN / LigandMPNN, and reuses from the engine without a copy: the three encoder layers are
:class:`foldjet_engine.modules.mpnn.module.MPNNEncoder` (leaf for leaf, the released tensors loaded into its parameters); the three decoder
layers are built from :class:`~foldjet_engine.modules.mpnn.layers.NodeMessageUpdate`, :class:`~foldjet_engine.modules.mpnn.layers.ResidualTransition`
and :class:`~foldjet_engine.modules.mpnn.layers.EdgeMessageUpdate` (their widths are Caliby's: the decoder's edge is 384 wide, ``[h_E, h_S_j, h_V_j]``,
and it is updated, which ProteinMPNN's decoder does not). What is Caliby's own: the edge features (below), the gap-token sequence embedding, the
Potts head (``factor`` parameterisation, zero-sum gauge, symmetric ``J``), and everything in :mod:`~foldjet.models.design.models.caliby.sampler`.

**Edge features.** The released model embeds, per graph edge, the 16-bin RBFs of the distances between all 23 x 23 atom slots of the two residues
(8481 inputs). The slots that are not conditioned on are put on the residue's C-alpha, so for a backbone-only input (this port: the sidechains are
never given) slot ``i >= 4`` *is* C-alpha, and the 529 distances are 16 distinct ones (N, CA, C, O of one residue against those of the other). The
embedding matrix is folded once at load (the columns of equal slots summed), which is the same product with 272 instead of 8481 inputs.

Not in this port: ligand / nucleic-acid tokens in the graph, sidechain conditioning (``fixed_pos_scn``), the sidechain packer
(``caliby_packer``), the distilled student checkpoints. A structure's protein residues are the graph.
"""

from __future__ import annotations

import io
import math
import pickle
import re
import types
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

from foldjet.runtime.utils import seed as seeds

try:
    from foldjet_engine.modules.mpnn.layers import (
        EdgeMessageUpdate,
        NodeMessageUpdate,
        ResidualTransition,
    )
    from foldjet_engine.modules.mpnn.module import MPNNEncoder, ProteinMPNNConfig
    from foldjet_engine.modules.primitives import BackendModule
except ImportError as error:  # pragma: no cover - depends on the installed engine
    _MESSAGE = "Caliby needs a foldjet-engine with modules.mpnn (its `design` branch): see docs/guides/DESIGN.md"
    raise ImportError(_MESSAGE) from error

#: AlphaFold 3's residue order (three-letter names alphabetical): the order of the 20 amino acids in the released model's token axis.
AF3_AMINO_ACIDS = "ARNDCQEGHILKMFPSTWYV"
#: Token axis of the released embedding ``W_s``: 20 amino acids, ``UNK``, 4 + 1 RNA, 4 + 1 DNA, gap.
N_TOKENS = 32
UNKNOWN = 20
GAP = 31
#: The Potts alphabet: the 20 amino acids, ``X`` and the gap, as indices of the token axis.
POTTS_TOKENS = (*range(21), GAP)
N_STATES = len(POTTS_TOKENS)
_KEEP: dict[torch.device, torch.Tensor] = {}


def _potts_keep(device: torch.device) -> torch.Tensor:
    """:data:`POTTS_TOKENS` on ``device``, uploaded once (a pageable copy per call would wait for the card to drain)."""
    if device not in _KEEP:
        _KEEP[device] = torch.as_tensor(POTTS_TOKENS, device=device)
    return _KEEP[device]


#: Letters of the Potts states (``ALPHABET`` of the sampler's output); the gap has none.
STATE_LETTERS = AF3_AMINO_ACIDS + "X-"
_LETTER_TO_TOKEN = {letter: index for index, letter in enumerate(AF3_AMINO_ACIDS)}

K_NEIGHBORS = 48
WIDTH = 128
EDGE_WIDTH = 3 * WIDTH
RBF_BINS = 16
N_SLOTS = 23
_BACKBONE = 4
_POSITION_BINS = 32  # max_relative_feature
_NEIGHBOR_SCALE = 30
_EPS = 1e-6


def tokens_of(sequence: str) -> list[int]:
    """The token-axis index of each letter of ``sequence`` (``X`` and anything unknown: ``UNK``)."""
    return [_LETTER_TO_TOKEN.get(letter, UNKNOWN) for letter in sequence]


# --------------------------------------------------------------------------------------------------------------------------------------
# the released checkpoint


class _Opaque:
    """What a pickled object of a library the loader does not import becomes (configs of the training run: nothing in them is wanted)."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def __setstate__(self, state: object) -> None:
        pass

    def __setitem__(self, key: object, value: object) -> None:
        pass

    def append(self, value: object) -> None:
        pass

    def extend(self, values: object) -> None:
        pass

    def update(self, *args: object, **kwargs: object) -> None:
        pass

    def __call__(self, *args: object, **kwargs: object) -> _Opaque:
        return self


_PLAIN_BUILTINS = {
    "set",
    "frozenset",
    "dict",
    "list",
    "tuple",
    "int",
    "float",
    "str",
    "bytes",
    "object",
    "slice",
    "complex",
    "bool",
    "range",
}
_TENSOR_GLOBALS = {
    ("collections", "OrderedDict"),
    ("torch._utils", "_rebuild_tensor_v2"),
    ("torch._utils", "_rebuild_parameter"),
    ("torch", "Size"),
    ("torch.storage", "UntypedStorage"),
    ("copyreg", "_reconstructor"),
}


class _TensorsOnly(pickle.Unpickler):
    """Read a Lightning checkpoint without importing anything: tensors and containers are real, every other global becomes :class:`_Opaque`.

    The released file is a Lightning checkpoint, a pickle that also holds the run's OmegaConf configuration. ``weights_only`` refuses it and
    ``weights_only=False`` would import (and run) whatever the file names; this reads only the state dict.
    """

    def find_class(self, module: str, name: str) -> object:
        if module == "builtins" and name in _PLAIN_BUILTINS:
            return super().find_class(module, name)
        if (module, name) in _TENSOR_GLOBALS or (
            module == "torch" and name.endswith("Storage")
        ):
            return super().find_class(module, name)
        if module == "torch" and name in {
            "float32",
            "float64",
            "bfloat16",
            "float16",
            "int64",
            "int32",
            "bool",
            "uint8",
        }:
            return super().find_class(module, name)
        return _Opaque


def _restricted_pickle() -> types.ModuleType:
    module = types.ModuleType("foldjet_tensors_only_pickle")
    for attribute in dir(pickle):
        if not attribute.startswith("__"):
            setattr(module, attribute, getattr(pickle, attribute))
    module.Unpickler = _TensorsOnly
    module.load = lambda file, **kwargs: _TensorsOnly(file, **kwargs).load()
    module.loads = lambda data, **kwargs: _TensorsOnly(
        io.BytesIO(data), **kwargs
    ).load()
    return module


_PREFIX = re.compile(
    r"^(?:model\.)?(?:_orig_mod\.)?(?:denoiser\.)?(?:atom_mpnn|mpnn)\."
)


def read_state(checkpoint: str | Path) -> dict[str, torch.Tensor]:
    """The released model's tensors, keyed ``token_features.*``, ``encoder_layers.*``, ``decoder_layers.*``, ``decoder_S_potts.*``, ``W_*``.

    ``checkpoint`` is a Lightning ``.ckpt`` (the released ``caliby.ckpt``; the optimiser state, the run's configuration and every other
    pickled object are skipped, see :class:`_TensorsOnly`) or a plain ``torch.save`` of the state dict.
    """
    loaded = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=False,
        pickle_module=_restricted_pickle(),
    )
    state = loaded.get("state_dict", loaded) if isinstance(loaded, dict) else loaded
    out = {}
    for key, value in state.items():
        if isinstance(value, torch.Tensor) and _PREFIX.match(key):
            out[_PREFIX.sub("", key)] = value
    if "decoder_S_potts.W_h.weight" not in out:
        message = (
            f"{checkpoint}: not a Caliby checkpoint (no Potts head in its state dict)"
        )
        raise ValueError(message)
    return out


# --------------------------------------------------------------------------------------------------------------------------------------
# the network

#: Caliby's ``EncLayer`` / ``DecLayer`` leaf -> the engine's layer leaf.
LAYER_LEAVES = {
    "W1.weight": "node_message.input_projection.weight",
    "W1.bias": "node_message.input_projection.bias",
    "W2.weight": "node_message.hidden_projection.weight",
    "W2.bias": "node_message.hidden_projection.bias",
    "W3.weight": "node_message.output_projection.weight",
    "W3.bias": "node_message.output_projection.bias",
    "norm1.weight": "node_message.norm.weight",
    "norm1.bias": "node_message.norm.bias",
    "dense.W_in.weight": "node_transition.expand_projection.weight",
    "dense.W_in.bias": "node_transition.expand_projection.bias",
    "dense.W_out.weight": "node_transition.output_projection.weight",
    "dense.W_out.bias": "node_transition.output_projection.bias",
    "norm2.weight": "node_transition.norm.weight",
    "norm2.bias": "node_transition.norm.bias",
    "W11.weight": "edge_message.input_projection.weight",
    "W11.bias": "edge_message.input_projection.bias",
    "W12.weight": "edge_message.hidden_projection.weight",
    "W12.bias": "edge_message.hidden_projection.bias",
    "W13.weight": "edge_message.output_projection.weight",
    "W13.bias": "edge_message.output_projection.bias",
    "norm3.weight": "edge_message.norm.weight",
    "norm3.bias": "edge_message.norm.bias",
}


class DecoderLayer(nn.Module):
    """One of Caliby's decoder layers: the engine's node message, residual transition and edge message at Caliby's widths.

    The edge ``[B, L, K, 384]`` is ``[h_E, h_S_j, h_V_j]`` of the encoder's output and is updated in every layer; the node message runs on
    ``[h_V_i, edge]`` (512 in) and the edge message on ``[h_V_i, edge, h_V_j]`` (640 in, 384 out). Every edge counts (no neighbour mask), as
    the original calls its layer without one.
    """

    def __init__(self) -> None:
        super().__init__()
        self.node_message = NodeMessageUpdate(
            nn.Linear(WIDTH + EDGE_WIDTH, WIDTH), WIDTH, WIDTH, 0.0
        )
        self.node_transition = ResidualTransition(WIDTH, 0.0)
        self.edge_message = EdgeMessageUpdate(
            nn.Linear(2 * WIDTH + EDGE_WIDTH, WIDTH), WIDTH, EDGE_WIDTH, 0.0
        )

    def forward(
        self,
        nodes: torch.Tensor,
        edges: torch.Tensor,
        residue_mask: torch.Tensor,
        neighbor_indices: torch.Tensor,
        every_edge: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k = edges.shape[-2]
        pre = self.node_message.input_projection(
            torch.cat([nodes.unsqueeze(-2).expand(-1, -1, k, -1), edges], -1)
        )
        nodes = self.node_message(nodes, pre, every_edge, _NEIGHBOR_SCALE)
        nodes = self.node_transition(nodes, residue_mask)
        neighbors = gather_nodes(nodes, neighbor_indices)
        pre = self.edge_message.input_projection(
            torch.cat([nodes.unsqueeze(-2).expand(-1, -1, k, -1), edges, neighbors], -1)
        )
        return nodes, self.edge_message(edges, pre)


def gather_nodes(nodes: torch.Tensor, neighbor_indices: torch.Tensor) -> torch.Tensor:
    """``[B, L, C]`` at ``[B, L, K]`` -> ``[B, L, K, C]``."""
    batch, length, k = neighbor_indices.shape
    flat = neighbor_indices.reshape(batch, length * k, 1).expand(
        -1, -1, nodes.shape[-1]
    )
    return torch.gather(nodes, 1, flat).view(batch, length, k, -1)


def transpose_edges(
    neighbor_indices: torch.Tensor, edge_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flat index of the reversed edge ``j -> i`` at every edge ``i -> j``, and the mask of the edges whose reverse exists.

    Chroma's ``transpose_edge_idx``: ``ij_to_ji [B, L * K]`` indexes ``[B, L * K, ...]`` features, ``mask_ji [B, L, K]``.
    """
    batch, length, k = neighbor_indices.shape
    flat = neighbor_indices.reshape(batch, length * k, 1).expand(-1, -1, k)
    of_neighbors = torch.gather(neighbor_indices, 1, flat).reshape(batch, length, k, k)
    own = torch.arange(length, device=neighbor_indices.device).reshape(1, -1, 1, 1)
    match = (of_neighbors == own).to(edge_mask.dtype)
    back, back_index = torch.max(match, -1)
    ij_to_ji = (neighbor_indices * k + back_index).reshape(batch, -1)
    mask_ji = torch.gather(edge_mask.reshape(batch, -1), -1, ij_to_ji).reshape(
        batch, length, k
    )
    return ij_to_ji, edge_mask * back * mask_ji


class PottsHead(nn.Module):
    """Chroma's ``GraphPotts`` in the ``factor`` parameterisation the released model uses: fields from the nodes, couplings from the edges.

    ``J_ij = A_ij B_ij`` with ``A``, ``B`` 32 x 32 maps of the edge, zero-sum gauge (rows, columns and the grand mean removed) on ``h`` and
    ``J``, then the 22 states of the Potts alphabet are kept and ``J`` is made symmetric (``J_ij(a, b) = J_ji(b, a)``). Returned
    transposed, ``JT[i, k, b, a] = J_ij(a, b)``, so the row a sampler picks at its neighbour's state ``b`` is one contiguous vector over ``a``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.log_scale = nn.Parameter(torch.zeros(1))
        self.W_h = nn.Linear(WIDTH, N_TOKENS)
        self.W_J_left = nn.Linear(EDGE_WIDTH, N_TOKENS * N_TOKENS)
        self.W_J_right = nn.Linear(EDGE_WIDTH, N_TOKENS * N_TOKENS)

    def forward(
        self,
        nodes: torch.Tensor,
        edges: torch.Tensor,
        neighbor_indices: torch.Tensor,
        node_mask: torch.Tensor,
        edge_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, length, k = neighbor_indices.shape
        not_self = (
            neighbor_indices != torch.arange(length, device=nodes.device).view(1, -1, 1)
        ).to(nodes.dtype)
        neighbor_present = gather_nodes(
            node_mask.unsqueeze(-1), neighbor_indices
        ).squeeze(-1)
        coupling_mask = (
            edge_mask * not_self * node_mask.unsqueeze(-1) * neighbor_present
        )
        scale = torch.exp(self.log_scale)
        field = scale * node_mask.unsqueeze(-1) * self.W_h(nodes)
        coupling_scale = (scale * coupling_mask).unsqueeze(-1)
        shape = (batch, length, k, N_TOKENS, N_TOKENS)
        left = (coupling_scale * self.W_J_left(edges)).view(shape)
        right = (coupling_scale * self.W_J_right(edges)).view(shape)
        coupling = torch.matmul(left, right)
        field = field - field.mean(-1, keepdim=True)
        coupling = (
            coupling
            - coupling.mean(-1, keepdim=True)
            - coupling.mean(-2, keepdim=True)
            + coupling.mean((-1, -2), keepdim=True)
        )
        keep = _potts_keep(nodes.device)
        field = field.index_select(-1, keep)
        coupling = coupling.index_select(-2, keep).index_select(-1, keep)
        # symmetrise: J_ij(a, b) <- (J_ij(a, b) + J_ji(b, a)) / 2 where the reverse edge exists
        ij_to_ji, mask_ji = transpose_edges(neighbor_indices, edge_mask)
        flat = coupling.reshape(batch, length * k, N_STATES * N_STATES)
        reverse = torch.gather(
            flat, 1, ij_to_ji.unsqueeze(-1).expand(-1, -1, flat.shape[-1])
        ).reshape(batch, length, k, N_STATES, N_STATES)
        reverse = mask_ji[..., None, None] * reverse.transpose(-2, -1)
        symmetric = 0.5 * mask_ji[..., None, None] * (coupling + reverse)
        return field, symmetric.transpose(-2, -1).contiguous()


@dataclass
class PottsParameters:
    """The Potts model of one backbone (or the aggregate of an ensemble).

    ``field [B, L, 22]`` (masked by ``node_mask``), ``coupling_t [B, L, K, 22, 22]`` with ``coupling_t[b, i, k, s_j, s_i] = J_ij(s_i, s_j)``
    (masked by ``edge_mask``), ``neighbor_indices [B, L, K]``, ``node_mask [B, L]``, ``edge_mask [B, L, K]``.
    """

    field: torch.Tensor
    coupling_t: torch.Tensor
    neighbor_indices: torch.Tensor
    node_mask: torch.Tensor
    edge_mask: torch.Tensor


class CalibyNetwork(nn.Module):
    """The released Caliby network (``CalibyMPNN``, ``model_version`` 0, 3.9 M parameters), backbone-only inputs, evaluation only."""

    def __init__(
        self, *, k_neighbors: int = K_NEIGHBORS, backend: str = "pytorch"
    ) -> None:
        super().__init__()
        self.k_neighbors = k_neighbors
        self.position = nn.Linear(2 * _POSITION_BINS + 2, 16)
        # [position 16 | the 16 distinct backbone-atom pairs x 16 RBF bins]; the released matrix has 8481 columns (see the module docstring)
        self.edge_embedding = nn.Linear(
            16 + _BACKBONE * _BACKBONE * RBF_BINS, WIDTH, bias=False
        )
        self.norm_edges = nn.LayerNorm(WIDTH)
        self.W_e = nn.Linear(WIDTH, WIDTH, bias=False)
        self.W_s = nn.Linear(N_TOKENS, WIDTH, bias=False)
        config = ProteinMPNNConfig(
            k_neighbors=k_neighbors,
            neighbor_scale=_NEIGHBOR_SCALE,
            dropout=0.0,
            coordinate_noise=0.0,
        )
        self.encoder = MPNNEncoder(config)
        self.decoder_layers = nn.ModuleList(
            [DecoderLayer() for _ in range(config.decoder_depth)]
        )
        self.decoder_S_potts = PottsHead()
        self.register_buffer(
            "rbf_centers", torch.linspace(2.0, 22.0, RBF_BINS), persistent=False
        )
        self.set_backend(backend)
        self.eval().requires_grad_(False)

    # -- backend ---------------------------------------------------------------------------------------------------------------------

    def set_backend(self, backend: str) -> CalibyNetwork:
        """``"triton"`` / ``"cuda"``: the encoder layers run the engine's MPNN kernels (bf16, 128 wide, 48 neighbours); the decoder and the Potts head are
        GEMMs and elementwise ops either way."""
        self.backend = backend
        for module in self.encoder.modules():
            if module is not self.encoder and isinstance(module, BackendModule):
                module.set_backend(
                    backend if module.has_backend(backend) else "pytorch"
                )
        return self

    # -- weights ---------------------------------------------------------------------------------------------------------------------

    def load_released(self, state: dict[str, torch.Tensor]) -> CalibyNetwork:
        """Copy the released tensors in (``read_state``); the 8481-column edge embedding is folded to its 272 distinct columns."""
        own = dict(self.named_parameters())
        taken: set[str] = set()

        def put(name: str, value: torch.Tensor) -> None:
            if name not in own:
                message = f"no parameter {name} for released tensor"
                raise KeyError(message)
            if own[name].shape != value.shape:
                message = f"{name}: released {tuple(value.shape)}, module {tuple(own[name].shape)}"
                raise ValueError(message)
            own[name].data.copy_(value)
            taken.add(name)

        for source, value in state.items():
            if source.startswith(("encoder_layers.", "decoder_layers.")):
                kind, index, leaf = source.split(".", 2)
                if leaf not in LAYER_LEAVES:
                    message = f"unmapped released tensor {source}"
                    raise KeyError(message)
                name = (
                    f"encoder.layers.{index}.{LAYER_LEAVES[leaf]}"
                    if kind == "encoder_layers"
                    else f"decoder_layers.{index}.{LAYER_LEAVES[leaf]}"
                )
                put(name, value)
            elif source.startswith("decoder_S_potts."):
                put(source, value)
            elif source == "token_features.embeddings.linear.weight":
                put("position.weight", value)
            elif source == "token_features.embeddings.linear.bias":
                put("position.bias", value)
            elif source == "token_features.edge_embedding.weight":
                put("edge_embedding.weight", fold_edge_embedding(value))
            elif source.startswith("token_features.norm_edges."):
                put(source.replace("token_features.", ""), value)
            elif source in {"W_e.weight", "W_s.weight"}:
                put(source, value)
            # W_out (the per-residue logits of the unused head) is not part of Potts sampling
        missing = set(own) - taken
        if missing:
            message = (
                f"parameters the released model did not provide: {sorted(missing)}"
            )
            raise KeyError(message)
        return self

    # -- forward ---------------------------------------------------------------------------------------------------------------------

    def neighbor_graph(
        self, backbone: torch.Tensor, residue_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The ``K`` nearest residues by C-alpha distance (self included, nearest first) and their distances.

        A residue that is masked is placed at the row's largest distance, as the original does (it never outranks a real neighbour while the
        real residues outnumber ``K``).
        """
        ca = backbone[:, :, 1]
        pair = residue_mask.unsqueeze(1) * residue_mask.unsqueeze(2)
        distance = pair * torch.sqrt(
            ((ca.unsqueeze(1) - ca.unsqueeze(2)) ** 2).sum(-1) + _EPS
        )
        adjusted = distance + (1.0 - pair) * distance.amax(-1, keepdim=True)
        nearest, indices = torch.topk(
            adjusted,
            min(self.k_neighbors, ca.shape[1]),
            dim=-1,
            largest=False,
            sorted=True,
        )
        return nearest, indices

    def edge_features(
        self,
        backbone: torch.Tensor,
        neighbor_indices: torch.Tensor,
        residue_index: torch.Tensor,
        chain_index: torch.Tensor,
    ) -> torch.Tensor:
        """The input of the edge embedding: the position code and the RBFs of the 16 backbone-atom distances of each edge, ``[B, L, K, 272]``."""
        batch, length, k = neighbor_indices.shape
        neighbor_atoms = torch.gather(
            backbone.reshape(batch, length, -1),
            1,
            neighbor_indices.reshape(batch, -1, 1).expand(-1, -1, 12),
        ).reshape(batch, length, k, _BACKBONE, 3)
        own = backbone.unsqueeze(2).unsqueeze(4)  # [B, L, 1, 4, 1, 3]
        other = neighbor_atoms.unsqueeze(3)  # [B, L, K, 1, 4, 3]
        distance = torch.sqrt(((own - other) ** 2).sum(-1) + _EPS)  # [B, L, K, 4, 4]
        centers = self.rbf_centers.to(distance.dtype)
        sigma = 20.0 / RBF_BINS
        rbf = torch.exp(-(((distance.unsqueeze(-1) - centers) / sigma) ** 2)).reshape(
            batch, length, k, -1
        )
        # the relative position of the residues: chains are a whole span apart, so a cross-chain pair clips to the same bin
        span = residue_index.amax(dim=1, keepdim=True) + 101
        shifted = residue_index + chain_index * span
        offset = gather_nodes(shifted.unsqueeze(-1), neighbor_indices).squeeze(-1)
        offset = shifted.unsqueeze(-1) - offset
        bins = torch.clamp(offset + _POSITION_BINS, 0, 2 * _POSITION_BINS)
        table = (
            self.position.weight[:, : 2 * _POSITION_BINS + 1].t() + self.position.bias
        ).to(distance.dtype)
        return torch.cat([table[bins], rbf], -1)

    def potts_parameters(
        self,
        backbone: torch.Tensor,
        residue_mask: torch.Tensor,
        residue_index: torch.Tensor,
        chain_index: torch.Tensor,
        sequence: torch.Tensor,
        conditioned: torch.Tensor,
    ) -> PottsParameters:
        """The Potts model of ``B`` conformations of one chain set.

        ``backbone [B, L, 4, 3]``, ``residue_mask [B, L]`` (float; padding is 0), ``residue_index`` / ``chain_index [B, L]`` (long),
        ``sequence [B, L]`` token indices (:func:`tokens_of`), ``conditioned [B, L]`` (float): where 1 the residue's identity is an input
        (a fixed position), where 0 it is the gap token.
        """
        dtype = self.W_e.weight.dtype
        backbone, residue_mask = backbone.to(dtype), residue_mask.to(dtype)
        _, neighbor_indices = self.neighbor_graph(backbone, residue_mask)
        features = self.edge_features(
            backbone, neighbor_indices, residue_index, chain_index
        )
        edges = self.W_e(self.norm_edges(self.edge_embedding(features)))
        tokens = torch.where(
            conditioned.bool(), sequence, torch.full_like(sequence, GAP)
        )
        embedded = self.W_s.weight.t()[
            tokens
        ]  # [B, L, 128]: the one-hot product, a lookup
        edge_mask = residue_mask.unsqueeze(-1) * gather_nodes(
            residue_mask.unsqueeze(-1), neighbor_indices
        ).squeeze(-1)

        nodes = embedded
        low = self.backend != "pytorch"
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=low and nodes.is_cuda
        ):
            enc_nodes, enc_edges = self.encoder(
                nodes,
                edges.to(torch.bfloat16) if low else edges,
                neighbor_indices,
                residue_mask,
                edge_mask,
                training_messages=False,
                checkpoint_layers=False,
            )
        enc_nodes, enc_edges = enc_nodes.to(dtype), enc_edges.to(dtype)
        wide = torch.cat(
            [
                enc_edges,
                gather_nodes(embedded, neighbor_indices),
                gather_nodes(enc_nodes, neighbor_indices),
            ],
            -1,
        )
        every_edge = torch.ones_like(edge_mask)
        for layer in self.decoder_layers:
            enc_nodes, wide = layer(
                enc_nodes, wide, residue_mask, neighbor_indices, every_edge
            )
        field, coupling_t = self.decoder_S_potts(
            enc_nodes, wide, neighbor_indices, residue_mask, edge_mask
        )
        return PottsParameters(
            field=field * residue_mask.unsqueeze(-1),
            coupling_t=coupling_t * edge_mask[..., None, None],
            neighbor_indices=neighbor_indices,
            node_mask=residue_mask,
            edge_mask=edge_mask,
        )


def fold_edge_embedding(weight: torch.Tensor) -> torch.Tensor:
    """The released ``[128, 8481]`` edge embedding as ``[128, 16 + 256]``: position code, then the 16 distinct atom pairs.

    Columns ``16 + (i * 23 + j) * 16 + r`` belong to atom slot ``i`` of one residue against slot ``j`` of the other, RBF bin ``r``. Slots ``0..3`` are
    N, CA, C, O; every other slot is C-alpha when no sidechain atom is conditioned on, so the columns of equal slots add. The last column (the
    token-bond feature, zero for a protein) is dropped.
    """
    width = weight.shape[0]
    pairs = weight[:, 16 : 16 + N_SLOTS * N_SLOTS * RBF_BINS].reshape(
        width, N_SLOTS, N_SLOTS, RBF_BINS
    )
    slot = torch.tensor(
        [0, 1, 2, 3] + [1] * (N_SLOTS - _BACKBONE), device=weight.device
    )
    rows = weight.new_zeros(width, _BACKBONE, N_SLOTS, RBF_BINS).index_add_(
        1, slot, pairs
    )
    folded = weight.new_zeros(width, _BACKBONE, _BACKBONE, RBF_BINS).index_add_(
        2, slot, rows
    )
    return torch.cat([weight[:, :16], folded.reshape(width, -1)], -1)


def random_released_state(
    seed: int = 0, *, dtype: torch.dtype = torch.float32
) -> dict[str, torch.Tensor]:
    """A state dict with the released tensors' names and shapes and random values: what the tests and a weights-free run use.

    The couplings are given a scale at which the Potts model is neither flat nor a hard constraint. Not a trained model.
    """
    generator = seeds.sample_generator(seed, 0)

    def normal(*shape: int, scale: float) -> torch.Tensor:
        return (
            torch.randn(*shape, generator=generator, dtype=torch.float64) * scale
        ).to(dtype)

    def layer(
        num_in: int, edge_out: int | None, *, edge_in: int | None = None
    ) -> dict[str, torch.Tensor]:
        out = {
            "norm1.weight": 1 + normal(WIDTH, scale=0.1),
            "norm1.bias": normal(WIDTH, scale=0.1),
            "norm2.weight": 1 + normal(WIDTH, scale=0.1),
            "norm2.bias": normal(WIDTH, scale=0.1),
            "W1.weight": normal(WIDTH, WIDTH + num_in, scale=0.05),
            "W1.bias": normal(WIDTH, scale=0.05),
            "W2.weight": normal(WIDTH, WIDTH, scale=0.08),
            "W2.bias": normal(WIDTH, scale=0.05),
            "W3.weight": normal(WIDTH, WIDTH, scale=0.08),
            "W3.bias": normal(WIDTH, scale=0.05),
            "dense.W_in.weight": normal(4 * WIDTH, WIDTH, scale=0.08),
            "dense.W_in.bias": normal(4 * WIDTH, scale=0.05),
            "dense.W_out.weight": normal(WIDTH, 4 * WIDTH, scale=0.04),
            "dense.W_out.bias": normal(WIDTH, scale=0.05),
        }
        if edge_out is not None:
            edge_in = edge_in or WIDTH + num_in
            out |= {
                "W11.weight": normal(WIDTH, edge_in, scale=0.05),
                "W11.bias": normal(WIDTH, scale=0.05),
                "W12.weight": normal(WIDTH, WIDTH, scale=0.08),
                "W12.bias": normal(WIDTH, scale=0.05),
                "W13.weight": normal(edge_out, WIDTH, scale=0.08),
                "W13.bias": normal(edge_out, scale=0.05),
                "norm3.weight": 1 + normal(edge_out, scale=0.1),
                "norm3.bias": normal(edge_out, scale=0.1),
            }
        return out

    state = {
        "token_features.embeddings.linear.weight": normal(
            16, 2 * _POSITION_BINS + 2, scale=0.3
        ),
        "token_features.embeddings.linear.bias": normal(16, scale=0.1),
        "token_features.edge_embedding.weight": normal(
            WIDTH, 16 + N_SLOTS * N_SLOTS * RBF_BINS + 1, scale=0.02
        ),
        "token_features.norm_edges.weight": 1 + normal(WIDTH, scale=0.1),
        "token_features.norm_edges.bias": normal(WIDTH, scale=0.1),
        "W_e.weight": normal(WIDTH, WIDTH, scale=0.1),
        "W_s.weight": normal(WIDTH, N_TOKENS, scale=0.3),
        "decoder_S_potts.log_scale": torch.full((1,), math.log(0.1), dtype=dtype),
        "decoder_S_potts.W_h.weight": normal(N_TOKENS, WIDTH, scale=0.1),
        "decoder_S_potts.W_h.bias": normal(N_TOKENS, scale=0.1),
        "decoder_S_potts.W_J_left.weight": normal(
            N_TOKENS * N_TOKENS, EDGE_WIDTH, scale=0.05
        ),
        "decoder_S_potts.W_J_left.bias": normal(N_TOKENS * N_TOKENS, scale=0.1),
        "decoder_S_potts.W_J_right.weight": normal(
            N_TOKENS * N_TOKENS, EDGE_WIDTH, scale=0.05
        ),
        "decoder_S_potts.W_J_right.bias": normal(N_TOKENS * N_TOKENS, scale=0.1),
        "W_out.weight": normal(N_TOKENS, WIDTH, scale=0.1),
        "W_out.bias": normal(N_TOKENS, scale=0.1),
    }
    for index in range(3):
        for leaf, value in layer(2 * WIDTH, WIDTH).items():
            state[f"encoder_layers.{index}.{leaf}"] = value
        for leaf, value in layer(
            EDGE_WIDTH, EDGE_WIDTH, edge_in=2 * WIDTH + EDGE_WIDTH
        ).items():
            state[f"decoder_layers.{index}.{leaf}"] = value
    return state
