"""Block 3 — Convolutional Autoencoder (CAE) Architecture.

Implements a lightweight, PyTorch-only Convolutional Autoencoder for 256x256 RGB
images with a strict 256x8x8 spatial bottleneck and no encoder-decoder skip
connections.

Two independent instances of this identical architecture are trained:
- Real AE (trained exclusively on label_a == 0)
- AI AE (trained exclusively on label_a == 1)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn


def _choose_num_groups(num_channels: int, max_groups: int = 8) -> int:
    """Return the largest valid GroupNorm group count <= max_groups dividing num_channels."""
    for g in range(min(max_groups, num_channels), 0, -1):
        if num_channels % g == 0:
            return g
    return 1


@dataclass
class CAEConfig:
    """Serializable configuration for ConvolutionalAutoencoder."""

    in_channels: int = 3
    input_size: int = 256
    encoder_channels: Tuple[int, ...] = (32, 64, 128, 192, 256)
    max_norm_groups: int = 8

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["encoder_channels"] = list(self.encoder_channels)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CAEConfig":
        cfg = dict(data)
        if "encoder_channels" in cfg:
            cfg["encoder_channels"] = tuple(int(c) for c in cfg["encoder_channels"])
        return cls(**cfg)


class ConvolutionalAutoencoder(nn.Module):
    """Symmetric 5-stage Convolutional Autoencoder with resize-convolution decoder.

    Encoder:
        5 downsampling Conv2d(k=4, s=2, p=1) + GroupNorm + SiLU stages:
        [B, 3, 256, 256] -> [B, 256, 8, 8]

    Decoder:
        5 bilinear Upsample(scale_factor=2) + Conv2d(k=3, s=1, p=1) stages:
        [B, 256, 8, 8] -> [B, 3, 256, 256] with final Sigmoid activation.
    """

    def __init__(self, config: CAEConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else CAEConfig()
        channels: Sequence[int] = self.config.encoder_channels
        if len(channels) < 1:
            raise ValueError("encoder_channels must contain at least one stage.")

        # Build encoder
        enc_layers: List[nn.Module] = []
        in_ch = self.config.in_channels
        for out_ch in channels:
            enc_layers.extend([
                nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False),
                nn.GroupNorm(
                    num_groups=_choose_num_groups(out_ch, self.config.max_norm_groups),
                    num_channels=out_ch,
                ),
                nn.SiLU(inplace=True),
            ])
            in_ch = out_ch
        self.encoder = nn.Sequential(*enc_layers)

        # Build decoder (mirror channel progression back to in_channels)
        dec_channels = list(reversed(channels)) + [self.config.in_channels]
        dec_layers: List[nn.Module] = []
        for idx in range(len(dec_channels) - 1):
            c_in = dec_channels[idx]
            c_out = dec_channels[idx + 1]
            is_last = idx == (len(dec_channels) - 2)
            dec_layers.append(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
            )
            dec_layers.append(
                nn.Conv2d(c_in, c_out, kernel_size=3, stride=1, padding=1, bias=is_last)
            )
            if not is_last:
                dec_layers.append(
                    nn.GroupNorm(
                        num_groups=_choose_num_groups(c_out, self.config.max_norm_groups),
                        num_channels=c_out,
                    )
                )
                dec_layers.append(nn.SiLU(inplace=True))
            else:
                dec_layers.append(nn.Sigmoid())
        self.decoder = nn.Sequential(*dec_layers)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input images [B, 3, 256, 256] into bottleneck [B, 256, 8, 8]."""
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent bottleneck [B, 256, 8, 8] into reconstructed images [B, 3, 256, 256]."""
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct input images with output values in [0, 1]."""
        z = self.encode(x)
        return self.decode(z)

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
