"""非对称卷积解码器。

同尺度交互在进入解码器前已经分别精炼 deep 和对应 skip。
"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dehazexlv2.modules.conv_block import ConvNeXtBlock, LayerNorm2d

__all__ = ["LightweightDecoder"]


class _DecodeStage(nn.Module):
    def __init__(self, in_dim: int, skip_dim: int, depth: int):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(in_dim + skip_dim, skip_dim, 1),
            LayerNorm2d(skip_dim),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            *[
                ConvNeXtBlock(skip_dim, expansion=2.0, kernel_size=5)
                for _ in range(depth)
            ]
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.blocks(self.fuse(torch.cat((x, skip), dim=1)))


class LightweightDecoder(nn.Module):
    """A convolution-dominant decoder, lighter than a mirrored Transformer."""

    def __init__(
        self,
        dims: Sequence[int] = (64, 96, 192, 384),
        depths: Sequence[int] = (1, 1, 1),
        out_channels: int = 3,
    ):
        super().__init__()
        if len(dims) != 4 or len(depths) != 3:
            raise ValueError("Expected four encoder dims and three decoder depths")
        reversed_skips = list(reversed(dims[:-1]))
        stages = []
        current_dim = dims[-1]
        for skip_dim, depth in zip(reversed_skips, depths):
            stages.append(_DecodeStage(current_dim, skip_dim, depth))
            current_dim = skip_dim
        self.stages = nn.ModuleList(stages)
        self.output = nn.Sequential(
            ConvNeXtBlock(dims[0], expansion=2.0, kernel_size=5),
            nn.Conv2d(dims[0], out_channels, 3, padding=1),
        )

    def forward(
        self,
        deep: torch.Tensor,
        skips: Sequence[torch.Tensor],
        output_size: Tuple[int, int],
    ) -> torch.Tensor:
        if len(skips) != len(self.stages):
            raise ValueError(f"Expected {len(self.stages)} skips, got {len(skips)}")
        x = deep
        for stage, skip in zip(self.stages, reversed(skips)):
            x = stage(x, skip)
        x = F.interpolate(x, size=output_size, mode="bilinear", align_corners=False)
        return self.output(x)


def _test() -> None:
    torch.manual_seed(0)
    decoder = LightweightDecoder(
        dims=(24, 32, 48, 64),
        depths=(1, 1, 1),
        out_channels=3,
    )
    deep = torch.randn(2, 64, 5, 6, requires_grad=True)
    skips = [
        torch.randn(2, 24, 40, 48),
        torch.randn(2, 32, 20, 24),
        torch.randn(2, 48, 10, 12),
    ]
    output = decoder(deep, skips, output_size=(80, 96))
    assert output.shape == (2, 3, 80, 96)
    output.mean().backward()
    assert deep.grad is not None
    print(f"lightweight_decoder OK: {tuple(deep.shape)} -> {tuple(output.shape)}")


if __name__ == "__main__":
    _test()
