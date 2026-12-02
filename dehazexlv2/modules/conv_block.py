"""高分辨率、细节敏感阶段使用的卷积模块。

编码器前两级用这些块代替注意力：深度可分离卷积保局部纹理，
通道 MLP 做特征混合，计算量随分辨率线性增长。
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["DropPath", "LayerNorm2d", "ConvNeXtBlock"]


class DropPath(nn.Module):
    """按样本丢弃整条残差路径（Stochastic Depth），不依赖 timm。

    训练时以 ``drop_prob`` 把部分样本的残差置零，并按 ``1 / keep_prob``
    缩放，保证期望不变；推理时原样返回。
    """

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        # 只在 batch 维采样，空间/通道维共享同一 mask。
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep_prob)
        return x * mask / keep_prob


class LayerNorm2d(nn.Module):
    """``NCHW`` 特征图上的通道维 LayerNorm。

    对每个空间位置，在 ``C`` 上求均值和方差，再做仿射变换。
    权重/偏置形状为 ``(C,)``，广播到 ``(C, 1, 1)``。
    """

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        # 自定义NCHW归一化不在autocast的自动升精度名单中；显式用fp32
        # 计算可防止fp16方差与eps下溢，输出再还原原dtype。
        compute = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        mean = compute.mean(dim=1, keepdim=True)
        variance = (compute - mean).square().mean(dim=1, keepdim=True)
        compute = (compute - mean) * torch.rsqrt(variance + self.eps)
        output = (
            compute * self.weight.to(compute.dtype)[:, None, None]
            + self.bias.to(compute.dtype)[:, None, None]
        )
        return output.to(input_dtype)


class ConvNeXtBlock(nn.Module):
    """深度可分离局部混合 + 通道 MLP，结构对齐 ConvNeXt。

    流程：``DWConv → LayerNorm2d → 1×1 升维 → GELU → 1×1 降维``，
    再用 LayerScale（``gamma``）和 DropPath 加回残差。
    """

    def __init__(
        self,
        dim: int,
        expansion: float = 3.0,
        kernel_size: int = 7,
        drop_path: float = 0.0,
        layer_scale_init: float = 1e-6,
    ):
        super().__init__()
        hidden_dim = int(dim * expansion)
        self.depthwise = nn.Conv2d(
            dim,
            dim,
            kernel_size,
            padding=kernel_size // 2,
            groups=dim,
        )
        self.norm = LayerNorm2d(dim)
        self.expand = nn.Conv2d(dim, hidden_dim, 1)
        self.act = nn.GELU()
        self.project = nn.Conv2d(hidden_dim, dim, 1)
        self.gamma = nn.Parameter(layer_scale_init * torch.ones(dim))
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.depthwise(x)
        residual = self.project(self.act(self.expand(self.norm(residual))))
        residual = residual * self.gamma[:, None, None]
        return x + self.drop_path(residual)


def _test() -> None:
    """检查形状保持不变，且残差路径梯度可回传。"""
    torch.manual_seed(0)
    block = ConvNeXtBlock(32, expansion=2.0, drop_path=0.1)
    x = torch.randn(2, 32, 31, 47, requires_grad=True)
    y = block(x)
    assert y.shape == x.shape
    y.mean().backward()
    assert x.grad is not None
    print(f"conv_block OK: {tuple(x.shape)} -> {tuple(y.shape)}")


if __name__ == "__main__":
    _test()
