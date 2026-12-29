"""Token ids and tables of ESM3 (``esm.utils.constants.esm3``, MIT), written out."""

from __future__ import annotations

SEQUENCE_BOS, SEQUENCE_PAD, SEQUENCE_EOS = 0, 1, 2
SEQUENCE_UNK = 3
SEQUENCE_CHAINBREAK = 31
SEQUENCE_MASK = 32

#: The 33 sequence tokens; the standard residues are ids 4..23.
SEQUENCE_VOCAB = (
    "<cls>", "<pad>", "<eos>", "<unk>",
    "L", "A", "G", "V", "S", "E", "R", "T", "I", "D", "P", "K",
    "Q", "N", "F", "Y", "M", "H", "W", "C", "X", "B", "U", "Z",
    "O", ".", "-", "|",
    "<mask>",
)  # fmt: skip
SEQUENCE_SPECIAL_IDS = (
    SEQUENCE_BOS,
    SEQUENCE_PAD,
    SEQUENCE_EOS,
    SEQUENCE_UNK,
    SEQUENCE_CHAINBREAK,
    SEQUENCE_MASK,
)

CODEBOOK = 4096
STRUCTURE_MASK, STRUCTURE_EOS, STRUCTURE_BOS, STRUCTURE_PAD, STRUCTURE_CHAINBREAK = (
    CODEBOOK,
    CODEBOOK + 1,
    CODEBOOK + 2,
    CODEBOOK + 3,
    CODEBOOK + 4,
)
STRUCTURE_SPECIAL_IDS = (
    STRUCTURE_MASK,
    STRUCTURE_EOS,
    STRUCTURE_BOS,
    STRUCTURE_PAD,
    STRUCTURE_CHAINBREAK,
)
VQVAE_MAX_PAE_BIN = 31.0
VQVAE_PLDDT_BINS = 50
VQVAE_PAE_BINS = 64
VQVAE_DIRECTION_LOSS_BINS = 16

#: Secondary structure (8 classes) and SASA tokens: id 0 is ``<pad>`` and doubles as
#: mask, BOS and EOS; 1 is ``<motif>``, 2 ``<unk>``; the classes follow.
SS8_VOCAB = "GHITEBSC"
SS8_PAD = 0
SS8_TOKENS = 3 + len(SS8_VOCAB)
SASA_PAD = 0
SASA_BOUNDARIES = (
    0.8,
    4.0,
    9.6,
    16.4,
    24.5,
    32.9,
    42.0,
    51.5,
    61.2,
    70.9,
    81.6,
    93.3,
    107.2,
    125.4,
    151.4,
)
SASA_TOKENS = 3 + len(SASA_BOUNDARIES) + 1

INTERPRO_PAD = 0
RESIDUE_PAD = 0
MASK_STR = "_"

#: Local backbone atoms (N, CA, C) in a residue frame, from ``esm.utils.constants.physics``.
BB_COORDINATES = ((0.5256, 1.3612, 0.0), (0.0, 0.0, 0.0), (-1.5251, 0.0, 0.0))

#: The released checkpoints, by file name below the weights directory.
WEIGHT_FILES = {
    "trunk": "data/weights/esm3_sm_open_v1.pth",
    "encoder": "data/weights/esm3_structure_encoder_v0.pth",
    "decoder": "data/weights/esm3_structure_decoder_v0.pth",
}
#: Open small model: d_model, heads, geometric heads, layers.
TRUNK_CONFIG = {"d_model": 1536, "n_heads": 24, "v_heads": 256, "n_layers": 48}
ENCODER_CONFIG = {
    "d_model": 1024,
    "n_heads": 1,
    "v_heads": 128,
    "n_layers": 2,
    "d_out": 128,
    "n_codes": CODEBOOK,
}
DECODER_CONFIG = {"d_model": 1280, "n_heads": 20, "n_layers": 30}
