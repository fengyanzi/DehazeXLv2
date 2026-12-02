"""分层但不混尺度的跨 tile 信息交互。

中分辨率特征在全局同尺度 region map 上执行大窗口/移位窗口交互；
低分辨率特征在另一张独立 region map 上执行轴向全局交互。两个分支不拼接
token，生成的 guidance 也只返回各自对应的特征层级。
"""

from __future__ import annotations

from typing import Any, Mapping, Tuple

import torch
import torch.nn as nn

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dehazexlv2.modules.axial_global_attention import AxialGlobalInteraction
from dehazexlv2.modules.cross_tile_window import CrossTileWindowInteraction
from dehazexlv2.modules.region_ops import (
    RegionLayout,
    accumulate_region_summaries,
    finalize_region_map,
    make_region_layout,
    sample_region_map,
)

__all__ = ["SameScaleContextFusion", "SameScaleFusionBranch"]


class SameScaleFusionBranch(nn.Module):
    """一个特征层级上的region摘要、交互和稠密回注。"""

    def __init__(
        self,
        in_dim: int,
        context_dim: int,
        region_size: int,
        interaction: nn.Module,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.context_dim = context_dim
        self.region_size = int(region_size)
        if self.region_size <= 0:
            raise ValueError("region_size must be positive")
        self.summary_projection = nn.Sequential(
            nn.Conv2d(in_dim, context_dim, 1),
            nn.GELU(),
            nn.Conv2d(context_dim, context_dim, 3, padding=1, groups=context_dim),
        )
        self.interaction = interaction
        self.guidance_projection = nn.Conv2d(context_dim, in_dim, 1)

    def make_layout(
        self,
        tile_features: torch.Tensor,
        batch_size: int,
        grid_size: Tuple[int, int],
        core_margin: int,
    ) -> RegionLayout:
        return make_region_layout(
            tile_features,
            batch_size,
            grid_size,
            core_margin,
            self.region_size,
        )

    def accumulate(
        self,
        tile_features: torch.Tensor,
        tile_indices: torch.Tensor,
        layout: RegionLayout,
        core_margin: int,
        sums: torch.Tensor | None = None,
        counts: torch.Tensor | None = None,
        deterministic_cpu: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """投影一批tile，并累加到流式region统计。"""

        projected = self.summary_projection(tile_features)
        if deterministic_cpu:
            # 非整除tile的region会跨tile边界；在CPU/fp32上顺序累加，
            # 避免CUDA atomic index_add的非确定性。
            projected = projected.float().cpu()
            tile_indices = tile_indices.cpu()
        return accumulate_region_summaries(
            projected,
            tile_indices,
            layout,
            sums=sums,
            counts=counts,
            core_margin=core_margin,
        )

    def finish(
        self,
        sums: torch.Tensor,
        counts: torch.Tensor,
        layout: RegionLayout,
        output_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """归一化region统计并执行该层级的跨tile交互。"""

        region_map = finalize_region_map(sums, counts, layout)
        parameter = next(self.interaction.parameters())
        region_map = region_map.to(
            device=parameter.device,
            dtype=output_dtype or parameter.dtype,
        )
        return self.interaction(region_map)

    def guidance_for_tiles(
        self,
        refined_regions: torch.Tensor,
        tile_indices: torch.Tensor,
        layout: RegionLayout,
        tile_feature_size: Tuple[int, int],
        core_margin: int,
    ) -> torch.Tensor:
        dense = sample_region_map(
            refined_regions,
            tile_indices,
            layout,
            tile_feature_size,
            core_margin,
        )
        return self.guidance_projection(dense)


class SameScaleContextFusion(nn.Module):
    """中层区域交互与深层全局交互彼此独立的context模块。"""

    def __init__(
        self,
        mid_dim: int,
        deep_dim: int,
        mid_cfg: Mapping[str, Any] | None = None,
        global_cfg: Mapping[str, Any] | None = None,
    ):
        super().__init__()
        mid_cfg = dict(mid_cfg or {})
        global_cfg = dict(global_cfg or {})

        mid_context_dim = int(mid_cfg.get("context_dim", mid_dim))
        mid_heads = int(mid_cfg.get("num_heads", 6))
        mid_window = int(mid_cfg.get("window_size", 8))
        self.mid = SameScaleFusionBranch(
            in_dim=mid_dim,
            context_dim=mid_context_dim,
            region_size=int(mid_cfg.get("region_size", 8)),
            interaction=CrossTileWindowInteraction(
                dim=mid_context_dim,
                depth=int(mid_cfg.get("depth", 2)),
                num_heads=mid_heads,
                window_size=mid_window,
                mlp_ratio=float(mid_cfg.get("mlp_ratio", 2.0)),
                drop_path=float(mid_cfg.get("drop_path", 0.0)),
            ),
        )

        global_context_dim = int(global_cfg.get("context_dim", 256))
        global_heads = int(global_cfg.get("num_heads", 8))
        self.global_branch = SameScaleFusionBranch(
            in_dim=deep_dim,
            context_dim=global_context_dim,
            region_size=int(global_cfg.get("region_size", 8)),
            interaction=AxialGlobalInteraction(
                dim=global_context_dim,
                depth=int(global_cfg.get("depth", 2)),
                num_heads=global_heads,
                mlp_ratio=float(global_cfg.get("mlp_ratio", 3.0)),
                drop_path=float(global_cfg.get("drop_path", 0.0)),
            ),
        )


def _guide(
    module: SameScaleContextFusion,
    mid: torch.Tensor,
    deep: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    grid_size = (2, 3)
    mid_layout = module.mid.make_layout(mid, 1, grid_size, 1)
    deep_layout = module.global_branch.make_layout(deep, 1, grid_size, 1)
    indices = torch.arange(mid.shape[0], device=mid.device)
    mid_sums, mid_counts = module.mid.accumulate(mid, indices, mid_layout, 1)
    deep_sums, deep_counts = module.global_branch.accumulate(deep, indices, deep_layout, 1)
    mid_regions = module.mid.finish(mid_sums, mid_counts, mid_layout)
    global_regions = module.global_branch.finish(deep_sums, deep_counts, deep_layout)
    mid_guidance = module.mid.guidance_for_tiles(
        mid_regions,
        indices,
        mid_layout,
        mid.shape[-2:],
        1,
    )
    global_guidance = module.global_branch.guidance_for_tiles(
        global_regions,
        indices,
        deep_layout,
        deep.shape[-2:],
        1,
    )
    return mid_guidance, global_guidance, mid_regions, global_regions


def _test() -> None:
    """检查两个尺度不混合、矩形tile网格、反向和有限值。"""

    torch.manual_seed(0)
    module = SameScaleContextFusion(
        mid_dim=32,
        deep_dim=48,
        mid_cfg={
            "context_dim": 32,
            "region_size": 2,
            "window_size": 4,
            "depth": 2,
            "num_heads": 4,
        },
        global_cfg={
            "context_dim": 32,
            "region_size": 2,
            "depth": 1,
            "num_heads": 4,
        },
    )
    mid = torch.randn(6, 32, 10, 14, requires_grad=True)
    deep = torch.randn(6, 48, 6, 8, requires_grad=True)
    mid_guidance, global_guidance, mid_regions, global_regions = _guide(module, mid, deep)
    assert mid_guidance.shape == mid.shape
    assert global_guidance.shape == deep.shape
    assert mid_regions.shape[-2:] == (8, 18)
    assert global_regions.shape[-2:] == (4, 9)
    module.eval()
    with torch.no_grad():
        baseline = _guide(module, mid.detach(), deep.detach())[0]
        perturbed_mid = mid.detach().clone()
        perturbed_mid[0].add_(1.0)
        changed = _guide(module, perturbed_mid, deep.detach())[0]
    # tile 0的变化必须能传播到另一tile，确认不是逐tile独立处理。
    assert not torch.equal(baseline[1], changed[1])
    loss = mid_guidance.mean() + global_guidance.mean()
    loss.backward()
    assert mid.grad is not None and torch.isfinite(mid.grad).all()
    assert deep.grad is not None and torch.isfinite(deep.grad).all()
    print(
        "same_scale_fusion OK: "
        f"mid={tuple(mid_regions.shape)}, global={tuple(global_regions.shape)}"
    )


if __name__ == "__main__":
    _test()
