"""Block 3 — Feature-Space Autoencoder Architecture (Branch B3).

Lightweight MLP Autoencoder tailored to pooled MobileNetV3 embeddings
(960-dim for MobileNetV3-Large, 576-dim for MobileNetV3-Small):
    Encoder: D -> 256 -> 128 -> 64 (bottleneck)
    Decoder: 64 -> 128 -> 256 -> D

Two independent instances (Real Feature AE and AI Feature AE) are trained
separately on class-specific feature representations without joint backbone training.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn


@dataclass
class FeatureAEConfig:
    """Serializable configuration for FeatureAutoencoder."""

    input_dim: int = 960
    hidden_dims: Tuple[int, ...] = (256, 128)
    latent_dim: int = 64
    dropout: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["hidden_dims"] = list(self.hidden_dims)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FeatureAEConfig":
        cfg = dict(data)
        if "hidden_dims" in cfg:
            cfg["hidden_dims"] = tuple(int(v) for v in cfg["hidden_dims"])
        return cls(**cfg)


class FeatureAutoencoder(nn.Module):
    """Lightweight symmetric MLP Autoencoder for 1D global visual embeddings."""

    def __init__(self, config: FeatureAEConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else FeatureAEConfig()

        enc_dims: List[int] = (
            [self.config.input_dim] + list(self.config.hidden_dims) + [self.config.latent_dim]
        )
        enc_layers: List[nn.Module] = []
        for idx in range(len(enc_dims) - 1):
            d_in, d_out = enc_dims[idx], enc_dims[idx + 1]
            enc_layers.append(nn.Linear(d_in, d_out))
            enc_layers.append(nn.LayerNorm(d_out))
            enc_layers.append(nn.SiLU(inplace=True))
            if self.config.dropout > 0 and idx < len(enc_dims) - 2:
                enc_layers.append(nn.Dropout(self.config.dropout))
        self.encoder = nn.Sequential(*enc_layers)

        dec_dims: List[int] = (
            [self.config.latent_dim]
            + list(reversed(self.config.hidden_dims))
            + [self.config.input_dim]
        )
        dec_layers: List[nn.Module] = []
        for idx in range(len(dec_dims) - 1):
            d_in, d_out = dec_dims[idx], dec_dims[idx + 1]
            is_last = idx == (len(dec_dims) - 2)
            dec_layers.append(nn.Linear(d_in, d_out))
            if not is_last:
                dec_layers.append(nn.LayerNorm(d_out))
                dec_layers.append(nn.SiLU(inplace=True))
                if self.config.dropout > 0:
                    dec_layers.append(nn.Dropout(self.config.dropout))
        self.decoder = nn.Sequential(*dec_layers)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode [B, D] feature vectors into [B, latent_dim] bottleneck."""
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode [B, latent_dim] bottleneck into [B, D] reconstructed features."""
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
