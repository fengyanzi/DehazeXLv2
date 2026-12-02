"""瓶颈处由全局引导的确定性局部混合。

局部多尺度卷积抓纹理，全局引导提供结构先验，门控在二者之间按位置加权。
不含动态 token 选择或随机路由，输入输出空间尺寸保持不变。
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dehazexlv2.modules.conv_block import LayerNorm2d

__all__ = ["GlobalGuidedLocalMixer"]


class GlobalGuidedLocalMixer(nn.Module):
    """融合多尺度局部细节与紧凑全局引导。

    对每个空间位置：``gate`` 接近 1 时更信全局引导，接近 0 时更信局部卷积。
    混合后再用小型卷积 FFN  refinement，两段残差都带 LayerScale。
    """

    def __init__(
        self,
        dim: int,
        expansion: float = 2.0,
        kernel_sizes: Sequence[int] = (3, 5),
        layer_scale_init: float = 0.1,
    ):
        super().__init__()
        if any(kernel % 2 == 0 for kernel in kernel_sizes):
            raise ValueError("Local kernel sizes must be odd")
        hidden_dim = int(dim * expansion)
        self.norm = LayerNorm2d(dim)
        # 多尺度深度可分离卷积，核必须为奇数以保持分辨率。
        self.local_branches = nn.ModuleList(
            [
                nn.Conv2d(
                    dim,
                    dim,
                    kernel,
                    padding=kernel // 2,
                    groups=dim,
                )
                for kernel in kernel_sizes
            ]
        )
        # 原始特征与各尺度分支拼接后再压回 dim。
        self.local_fusion = nn.Sequential(
            nn.Conv2d(dim * (len(kernel_sizes) + 1), hidden_dim, 1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, dim, 1),
        )
        self.global_projection = nn.Sequential(
            LayerNorm2d(dim),
            nn.Conv2d(dim, dim, 1),
            nn.GELU(),
        )
        gate_hidden = max(dim // 4, 16)
        self.gate = nn.Sequential(
            nn.Conv2d(dim * 2, gate_hidden, 1),
            nn.GELU(),
            nn.Conv2d(gate_hidden, dim, 1),
            nn.Sigmoid(),
        )
        self.refine = nn.Sequential(
            LayerNorm2d(dim),
            nn.Conv2d(dim, hidden_dim, 1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, groups=hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, dim, 1),
        )
        self.gamma_mix = nn.Parameter(layer_scale_init * torch.ones(dim))
        # refine 残差初始化更小，避免一开始冲掉混合结果。
        self.gamma_refine = nn.Parameter(1e-6 * torch.ones(dim))

    def forward(
        self,
        x: torch.Tensor,
        global_guidance: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """返回混合后的特征，以及 ``[0, 1]`` 的逐位置门控图。"""
        if x.shape != global_guidance.shape:
            raise ValueError(
                f"x and global_guidance must match, got {tuple(x.shape)} and "
                f"{tuple(global_guidance.shape)}"
            )
        normalized = self.norm(x)
        local = self.local_fusion(
            torch.cat([normalized] + [branch(normalized) for branch in self.local_branches], dim=1)
        )
        global_feature = self.global_projection(global_guidance)
        gate = self.gate(torch.cat((local, global_feature), dim=1))
        mixed = gate * global_feature + (1.0 - gate) * local
        x = x + mixed * self.gamma_mix[:, None, None]
        x = x + self.refine(x) * self.gamma_refine[:, None, None]
        return x, gate


def _test() -> None:
    """检查输出/门控形状，并确认门控落在 ``[0, 1]``。"""
    torch.manual_seed(0)
    module = GlobalGuidedLocalMixer(64, expansion=1.5, kernel_sizes=(3, 5))
    x = torch.randn(4, 64, 12, 16, requires_grad=True)
    guidance = torch.randn_like(x, requires_grad=True)
    output, gate = module(x, guidance)
    assert output.shape == x.shape and gate.shape == x.shape
    assert 0 <= gate.min() and gate.max() <= 1
    output.mean().backward()
    assert x.grad is not None and guidance.grad is not None
    print(
        f"local_mixer OK: {tuple(output.shape)}, "
        f"gate_mean={gate.detach().mean().item():.4f}"
    )


if __name__ == "__main__":
    _test()
