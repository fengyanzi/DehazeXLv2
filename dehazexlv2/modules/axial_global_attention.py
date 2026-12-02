"""同尺度 region map 的行列轴向全局交互。

先沿整图水平方向、再沿垂直方向传播信息。复杂度为
``O(H*W*(H+W))``，避免对 ``H*W`` 个 region 做完整平方注意力，同时
每个 token 始终代表相同空间粒度。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dehazexlv2.modules.conv_block import DropPath, LayerNorm2d

__all__ = ["AxialGlobalInteraction"]


class _LineAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch, length, dim = tokens.shape
        qkv = self.qkv(tokens).view(
            batch,
            length,
            3,
            self.num_heads,
            self.head_dim,
        )
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        output = F.scaled_dot_product_attention(q, k, v)
        output = output.transpose(1, 2).reshape(batch, length, dim)
        return self.proj(output)


class _AxialBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float,
        drop_path: float,
        layer_scale_init: float = 1e-4,
    ):
        super().__init__()
        hidden_dim = int(dim * mlp_ratio)
        self.local_position = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.row_norm = LayerNorm2d(dim)
        self.row_attention = _LineAttention(dim, num_heads)
        self.column_norm = LayerNorm2d(dim)
        self.column_attention = _LineAttention(dim, num_heads)
        self.ffn_norm = LayerNorm2d(dim)
        self.ffn = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, 1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, groups=hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, dim, 1),
        )
        self.gamma_row = nn.Parameter(layer_scale_init * torch.ones(dim))
        self.gamma_column = nn.Parameter(layer_scale_init * torch.ones(dim))
        self.gamma_ffn = nn.Parameter(layer_scale_init * torch.ones(dim))
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.local_position(x)
        batch, channels, height, width = x.shape

        rows = self.row_norm(x).permute(0, 2, 3, 1).reshape(
            batch * height,
            width,
            channels,
        )
        rows = self.row_attention(rows)
        rows = (
            rows.view(batch, height, width, channels)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        x = x + self.drop_path(rows * self.gamma_row[:, None, None])

        columns = self.column_norm(x).permute(0, 3, 2, 1).reshape(
            batch * width,
            height,
            channels,
        )
        columns = self.column_attention(columns)
        columns = (
            columns.view(batch, width, height, channels)
            .permute(0, 3, 2, 1)
            .contiguous()
        )
        x = x + self.drop_path(columns * self.gamma_column[:, None, None])

        feed_forward = self.ffn(self.ffn_norm(x))
        return x + self.drop_path(feed_forward * self.gamma_ffn[:, None, None])


class AxialGlobalInteraction(nn.Module):
    """堆叠轴向块，在统一region粒度上实现整图信息传播。"""

    def __init__(
        self,
        dim: int,
        depth: int = 2,
        num_heads: int = 8,
        mlp_ratio: float = 3.0,
        drop_path: float = 0.0,
    ):
        super().__init__()
        if depth <= 0:
            raise ValueError("depth must be positive")
        self.blocks = nn.Sequential(
            *[
                _AxialBlock(
                    dim=dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    drop_path=drop_path,
                )
                for _ in range(depth)
            ]
        )

    def forward(self, region_map: torch.Tensor) -> torch.Tensor:
        return self.blocks(region_map)


def _test() -> None:
    """检查矩形region map、全局轴向传播、反向与有限值。"""

    torch.manual_seed(0)
    module = AxialGlobalInteraction(
        dim=48,
        depth=2,
        num_heads=4,
        mlp_ratio=2.0,
    )
    x = torch.randn(2, 48, 9, 13, requires_grad=True)
    output = module(x)
    assert output.shape == x.shape and torch.isfinite(output).all()
    output.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    print(f"axial_global_attention OK: {tuple(x.shape)} -> {tuple(output.shape)}")


if __name__ == "__main__":
    _test()
