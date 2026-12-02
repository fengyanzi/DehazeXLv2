"""低分辨率编码器阶段使用的确定性窗口注意力。

与全局注意力不同，这里只在固定大小的局部窗口内做自注意力，
计算量随窗口大小平方增长，而不是整图分辨率平方。
路由完全由窗口划分决定，不含随机采样或动态 token 选择。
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

__all__ = ["WindowAttention2d", "WindowTransformerBlock"]


def _partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """把 ``NCHW`` 特征切成不重叠窗口，并展成 token 序列。

    输入 ``(B, C, H, W)`` 必须能被 ``window_size`` 整除。
    输出 ``(B * nH * nW, window_size * window_size, C)``，
    其中 ``nH = H / window_size``、``nW = W / window_size``。
    """
    batch, channels, height, width = x.shape
    # (B, C, nH, ws, nW, ws) -> (B, nH, nW, ws, ws, C) -> (B*nH*nW, ws*ws, C)
    x = x.view(
        batch,
        channels,
        height // window_size,
        window_size,
        width // window_size,
        window_size,
    )
    return (
        x.permute(0, 2, 4, 3, 5, 1)
        .contiguous()
        .view(-1, window_size * window_size, channels)
    )


def _reverse(
    windows: torch.Tensor,
    window_size: int,
    batch: int,
    height: int,
    width: int,
) -> torch.Tensor:
    """把窗口 token 还原为 ``NCHW`` 特征图，是 ``_partition`` 的逆操作。

    ``height`` / ``width`` 是划分前的 padded 尺寸，必须能被 ``window_size`` 整除。
    """
    channels = windows.shape[-1]
    # (B*nH*nW, ws*ws, C) -> (B, nH, nW, ws, ws, C) -> (B, C, H, W)
    x = windows.view(
        batch,
        height // window_size,
        width // window_size,
        window_size,
        window_size,
        channels,
    )
    return (
        x.permute(0, 5, 1, 3, 2, 4)
        .contiguous()
        .view(batch, channels, height, width)
    )


class WindowAttention2d(nn.Module):
    """带 padding mask 的窗口自注意力，不含随机路由。

    分辨率不能被窗口整除时会先 pad，再对 pad 区域写入极小注意力分数，
    避免虚假像素参与 softmax。输出会裁回原始 ``H×W``。
    """

    def __init__(self, dim: int, num_heads: int, window_size: int = 8):
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = x.shape
        # 特征图比设定窗口还小时，窗口收缩到当前最大边，避免空窗口。
        window = min(self.window_size, max(height, width))
        pad_h = (-height) % window
        pad_w = (-width) % window
        x = F.pad(x, (0, pad_w, 0, pad_h))
        padded_h, padded_w = x.shape[-2:]

        tokens = _partition(x, window)
        qkv = self.qkv(tokens).view(
            tokens.shape[0],
            tokens.shape[1],
            3,
            self.num_heads,
            self.head_dim,
        )
        # q/k/v: (num_windows, num_heads, tokens, head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)

        attention_mask = None
        if pad_h or pad_w:
            # 有效像素为 1、pad 像素为 0；mask 后 pad token 不再被 attend。
            valid = x.new_ones(1, 1, height, width)
            valid = F.pad(valid, (0, pad_w, 0, pad_h), value=0)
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
        return output[:, :, :height, :width]


class WindowTransformerBlock(nn.Module):
    """局部位置混合 + 窗口注意力 + 卷积 FFN。

    残差路径使用 LayerScale（``gamma1`` / ``gamma2``）和可选 DropPath，
    方便在深层编码器中稳定训练。
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int = 8,
        mlp_ratio: float = 3.0,
        drop_path: float = 0.0,
        layer_scale_init: float = 1e-5,
    ):
        super().__init__()
        hidden_dim = int(dim * mlp_ratio)
        # 深度可分离 3×3，给窗口注意力补局部位置信息。
        self.local_position = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.norm1 = LayerNorm2d(dim)
        self.attention = WindowAttention2d(dim, num_heads, window_size)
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


def _test() -> None:
    """用非对齐分辨率检查 pad/mask/裁剪，并确认梯度可回传。"""
    torch.manual_seed(0)
    block = WindowTransformerBlock(48, num_heads=4, window_size=8)
    x = torch.randn(2, 48, 15, 23, requires_grad=True)
    y = block(x)
    assert y.shape == x.shape
    y.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    print(f"window_attention OK: {tuple(x.shape)} -> {tuple(y.shape)}")


if __name__ == "__main__":
    _test()
