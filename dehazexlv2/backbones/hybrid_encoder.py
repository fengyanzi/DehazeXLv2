"""Hybrid convolution-window encoder with scale-dependent interaction ranges."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dehazexlv2.modules.conv_block import ConvNeXtBlock, LayerNorm2d
from dehazexlv2.modules.window_attention import WindowTransformerBlock

__all__ = ["HybridEncoder"]


class HybridEncoder(nn.Module):
    """Use convolutions for fine details and window attention for coarse structure."""

    output_stride = 16
    stage_strides = (2, 4, 8, 16)

    def __init__(
        self,
        in_channels: int = 3,
        dims: Sequence[int] = (64, 96, 192, 384),
        depths: Sequence[int] = (2, 2, 4, 2),
        num_heads: Sequence[int] = (2, 3, 6, 8),
        window_size: int = 8,
        mlp_ratio: float = 3.0,
        drop_path_rate: float = 0.1,
    ):
        super().__init__()
        if not (len(dims) == len(depths) == len(num_heads) == 4):
            raise ValueError("HybridEncoder requires four dims, depths, and num_heads")
        self.dims = tuple(dims)

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, dims[0], 3, stride=2, padding=1),
            LayerNorm2d(dims[0]),
        )
        self.downsamples = nn.ModuleList(
            [
                nn.Sequential(
                    LayerNorm2d(dims[index]),
                    nn.Conv2d(dims[index], dims[index + 1], 3, stride=2, padding=1),
                )
                for index in range(3)
            ]
        )

        drop_rates = torch.linspace(0, drop_path_rate, sum(depths)).tolist()
        stages = []
        offset = 0
        for stage_index, (dim, depth) in enumerate(zip(dims, depths)):
            blocks = []
            for block_index in range(depth):
                drop_path = drop_rates[offset + block_index]
                if stage_index < 2:
                    blocks.append(
                        ConvNeXtBlock(
                            dim,
                            expansion=mlp_ratio,
                            drop_path=drop_path,
                        )
                    )
                else:
                    blocks.append(
                        WindowTransformerBlock(
                            dim,
                            num_heads=num_heads[stage_index],
                            window_size=window_size,
                            mlp_ratio=mlp_ratio,
                            drop_path=drop_path,
                        )
                    )
            stages.append(nn.Sequential(*blocks))
            offset += depth
        self.stages = nn.ModuleList(stages)

    def forward(self, x: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        x = self.stem(x)
        skips = []
        for stage_index, stage in enumerate(self.stages):
            x = stage(x)
            if stage_index < len(self.stages) - 1:
                skips.append(x)
                x = self.downsamples[stage_index](x)
        return skips, x


def _test() -> None:
    torch.manual_seed(0)
    encoder = HybridEncoder(
        dims=(24, 32, 48, 64),
        depths=(1, 1, 1, 1),
        num_heads=(2, 2, 4, 4),
        window_size=4,
        drop_path_rate=0.0,
    )
    x = torch.randn(2, 3, 80, 96, requires_grad=True)
    skips, deep = encoder(x)
    assert [feature.shape[-2:] for feature in skips] == [(40, 48), (20, 24), (10, 12)]
    assert deep.shape == (2, 64, 5, 6)
    (deep.mean() + sum(skip.mean() for skip in skips)).backward()
    assert x.grad is not None
    print(f"hybrid_encoder OK: {[tuple(s.shape) for s in skips]} -> {tuple(deep.shape)}")


if __name__ == "__main__":
    _test()
