# Copyright 2026 Biohub. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified for FoldJet (2026): no dependency on Hugging Face Transformers; a plain
# class reading config.json replaces PretrainedConfig; the classifier option is gone.
# Source: Biohub/transformers b435f1f92dd5b4a653be57157d4f4f5ddba4f145,
# src/transformers/models/esmc/.
"""ESMC model configuration."""

import json
from pathlib import Path


class ESMCConfig:
    """Architecture of an :class:`ESMCModel`.

    Args:
        vocab_size: Number of tokens ``input_ids`` can take.
        d_model: Hidden dimension.
        n_heads: Attention heads per layer.
        n_layers: Number of Transformer blocks.
        pad_token_id: Index of ``"<pad>"``.
        mask_token_id: Index of ``"<mask>"``.
        initializer_range: Standard deviation of the Linear weight initialisation.

    Other ``config.json`` entries are kept as attributes and not read.
    """

    model_type = "esmc"

    def __init__(
        self,
        vocab_size: int = 64,
        d_model: int = 2560,
        n_heads: int = 40,
        n_layers: int = 80,
        pad_token_id: int = 1,
        mask_token_id: int = 32,
        initializer_range: float = 0.02,
        **kwargs,
    ):
        self.output_hidden_states = False
        self.output_attentions = False
        for key, value in kwargs.items():
            setattr(self, key, value)
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.pad_token_id = pad_token_id
        self.mask_token_id = mask_token_id
        self.initializer_range = initializer_range

    @classmethod
    def from_pretrained(cls, path: str | Path) -> "ESMCConfig":
        """Read ``config.json`` of a local checkpoint directory."""
        return cls(**json.loads((Path(path) / "config.json").read_text()))

    def save_pretrained(self, directory: str | Path) -> None:
        """Write ``config.json`` into ``directory``."""
        values = {"model_type": self.model_type, **vars(self)}
        (Path(directory) / "config.json").write_text(json.dumps(values, indent=2) + "\n")


__all__ = ["ESMCConfig"]
