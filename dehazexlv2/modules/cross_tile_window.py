"""全局 region map 上的非循环移位窗口交互。

窗口划分发生在所有 tile 的同尺度 region 已按原图位置重组之后，因此一个
窗口可以覆盖多个 tile。移位通过在左/上侧真实 padding 实现，不使用
``torch.roll``，从而不会错误连接整图的相对边界。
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

__all__ = ["CrossTileWindowInteraction", "ShiftedWindowAttention2d"]


def _partition(x: torch.Tensor, window: int) -> torch.Tensor:
    batch, channels, height, width = x.shape
    return (
        x.view(
            batch,
            channels,
            height // window,
            window,
            width // window,
            window,
        )
        .permute(0, 2, 4, 3, 5, 1)
        .contiguous()
        .view(-1, window * window, channels)
    )


def _reverse(
    windows: torch.Tensor,
    window: int,
    batch: int,
    height: int,
    width: int,
) -> torch.Tensor:
    channels = windows.shape[-1]
    return (
        windows.view(
            batch,
            height // window,
            width // window,
            window,
            window,
            channels,
        )
        .permute(0, 5, 1, 3, 2, 4)
        .contiguous()
        .view(batch, channels, height, width)
    )


class ShiftedWindowAttention2d(nn.Module):
    """支持非循环移位与有效区 mask 的二维窗口注意力。"""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int = 8,
        shift_size: int = 0,
    ):
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        if window_size <= 0:
            raise ValueError("window_size must be positive")
        if not 0 <= shift_size < window_size:
            raise ValueError("shift_size must be in [0, window_size)")
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = x.shape
        window = min(self.window_size, max(height, width))
        shift = min(self.shift_size, max(window - 1, 0))
        pad_left = shift
        pad_top = shift
        pad_right = (-(width + pad_left)) % window
        pad_bottom = (-(height + pad_top)) % window
        padding = (pad_left, pad_right, pad_top, pad_bottom)
        padded = F.pad(x, padding)
        padded_h, padded_w = padded.shape[-2:]

        tokens = _partition(padded, window)
        qkv = self.qkv(tokens).view(
            tokens.shape[0],
            tokens.shape[1],
            3,
            self.num_heads,
            self.head_dim,
        )
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)

        attention_mask = None
        if any(padding):
            valid = x.new_ones(1, 1, height, width)
            valid = F.pad(valid, padding, value=0)
            valid_windows = _partition(valid, window).squeeze(-1).bool()
            valid_windows = valid_windows.repeat(batch, 1)
            attention_mask = torch.zeros(
                valid_windows.shape[0],
                1,
                1,
                valid_windows.shape[1],
                dtype=q.dtype,
                device=q.device,
            )
            attention_mask.masked_fill_(
                ~valid_windows[:, None, None, :],
                torch.finfo(q.dtype).min,
            )

        output = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)
        output = output.transpose(1, 2).reshape(tokens.shape)
        output = self.proj(output)
        output = _reverse(output, window, batch, padded_h, padded_w)
        return output[
            :,
            :,
            pad_top : pad_top + height,
            pad_left : pad_left + width,
        ]


class _CrossTileWindowBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int,
        shift_size: int,
        mlp_ratio: float,
        drop_path: float,
        layer_scale_init: float = 1e-4,
    ):
        super().__init__()
        hidden_dim = int(dim * mlp_ratio)
        self.local_position = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.norm1 = LayerNorm2d(dim)
        self.attention = ShiftedWindowAttention2d(
            dim,
            num_heads,
            window_size,
            shift_size,
        )
        self.norm2 = LayerNorm2d(dim)
        self.ffn = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, 1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, groups=hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, dim, 1),
        )
        self.gamma1 = nn.Parameter(layer_scale_init * torch.ones(dim))
        self.gamma2 = nn.Parameter(layer_scale_init * torch.ones(dim))
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.local_position(x)
        attention = self.attention(self.norm1(x)) * self.gamma1[:, None, None]
        x = x + self.drop_path(attention)
        feed_forward = self.ffn(self.norm2(x)) * self.gamma2[:, None, None]
        return x + self.drop_path(feed_forward)


class CrossTileWindowInteraction(nn.Module):
    """在同尺度全局 region map 上交替执行普通窗和移位窗。"""

    def __init__(
        self,
        dim: int,
        depth: int = 2,
        num_heads: int = 6,
        window_size: int = 8,
        mlp_ratio: float = 2.0,
        drop_path: float = 0.0,
    ):
        super().__init__()
        if depth <= 0:
            raise ValueError("depth must be positive")
        shift = window_size // 2
        self.blocks = nn.Sequential(
            *[
                _CrossTileWindowBlock(
                    dim=dim,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=0 if index % 2 == 0 else shift,
                    mlp_ratio=mlp_ratio,
                    drop_path=drop_path,
                )
                for index in range(depth)
            ]
        )

    def forward(self, region_map: torch.Tensor) -> torch.Tensor:
        return self.blocks(region_map)


def _test() -> None:
    """检查非整除矩形region map、移位窗、反向与有限值。"""

    torch.manual_seed(0)
    module = CrossTileWindowInteraction(
        dim=48,
        depth=2,
        num_heads=4,
        window_size=6,
    )
    x = torch.randn(2, 48, 11, 17, requires_grad=True)
    output = module(x)
    assert output.shape == x.shape and torch.isfinite(output).all()
    output.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    print(f"cross_tile_window OK: {tuple(x.shape)} -> {tuple(output.shape)}")


if __name__ == "__main__":
    _test()
