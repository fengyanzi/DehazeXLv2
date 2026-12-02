"""同尺度 tile 特征与全局 region map 之间的可逆几何映射。

region 的大小使用特征像素定义，而不是固定每个 tile 的 region 数量。
因此改变 ``tile_size`` 时，每个 region 对应的原图范围保持不变。区域统计
通过全局坐标聚合，region 可以自然跨越 tile 边界，也不要求 tile 核心尺寸
能被 ``region_size`` 整除。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn.functional as F

__all__ = [
    "RegionLayout",
    "accumulate_region_summaries",
    "finalize_region_map",
    "make_region_layout",
    "sample_region_map",
]


@dataclass(frozen=True)
class RegionLayout:
    """region map 与 tile 特征之间的空间对应关系。"""

    batch_size: int
    grid_size: Tuple[int, int]
    tile_core_size: Tuple[int, int]
    global_size: Tuple[int, int]
    region_grid: Tuple[int, int]
    region_size: int

    @property
    def num_regions(self) -> int:
        return self.batch_size * self.region_grid[0] * self.region_grid[1]

    @property
    def padded_global_size(self) -> Tuple[int, int]:
        return (
            self.region_grid[0] * self.region_size,
            self.region_grid[1] * self.region_size,
        )


def make_region_layout(
    tile_features: torch.Tensor,
    batch_size: int,
    grid_size: Tuple[int, int],
    core_margin: int,
    region_size: int,
) -> RegionLayout:
    """根据 tile 特征尺寸建立固定空间粒度的 region 布局。"""

    if tile_features.ndim != 4:
        raise ValueError(f"Expected NCHW tile features, got {tuple(tile_features.shape)}")
    if region_size <= 0:
        raise ValueError("region_size must be positive")
    if core_margin < 0:
        raise ValueError("core_margin must be non-negative")
    grid_h, grid_w = grid_size
    expected = batch_size * grid_h * grid_w
    if not 0 < tile_features.shape[0] <= expected:
        raise ValueError(
            f"Expected between 1 and {expected} tile features, got "
            f"{tile_features.shape[0]}"
        )

    tile_h, tile_w = tile_features.shape[-2:]
    core_h = tile_h - 2 * core_margin
    core_w = tile_w - 2 * core_margin
    if core_h <= 0 or core_w <= 0:
        raise ValueError("core_margin removes the complete tile feature")
    global_h, global_w = grid_h * core_h, grid_w * core_w
    region_h = (global_h + region_size - 1) // region_size
    region_w = (global_w + region_size - 1) // region_size
    return RegionLayout(
        batch_size=batch_size,
        grid_size=(grid_h, grid_w),
        tile_core_size=(core_h, core_w),
        global_size=(global_h, global_w),
        region_grid=(region_h, region_w),
        region_size=region_size,
    )


def _crop_core(tile_features: torch.Tensor, core_margin: int) -> torch.Tensor:
    if core_margin == 0:
        return tile_features
    return tile_features[
        :,
        :,
        core_margin:-core_margin,
        core_margin:-core_margin,
    ]


def accumulate_region_summaries(
    projected_tiles: torch.Tensor,
    tile_indices: torch.Tensor,
    layout: RegionLayout,
    sums: torch.Tensor | None = None,
    counts: torch.Tensor | None = None,
    core_margin: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """把一批 tile 核心按全局坐标累加到同尺度 region。

    ``tile_indices`` 是按 batch、行、列展平后的全局 tile 编号。可以一次处理
    全部 tile，也可以分批累加。
    """

    if tile_indices.ndim != 1 or tile_indices.numel() != projected_tiles.shape[0]:
        raise ValueError("tile_indices must contain one flattened index per tile")
    core = _crop_core(projected_tiles, core_margin)
    if core.shape[-2:] != layout.tile_core_size:
        raise ValueError(
            f"Expected tile core {layout.tile_core_size}, got {tuple(core.shape[-2:])}"
        )

    device = core.device
    tile_indices = tile_indices.to(device=device, dtype=torch.long)
    grid_h, grid_w = layout.grid_size
    core_h, core_w = layout.tile_core_size
    region_h, region_w = layout.region_grid
    tiles_per_image = grid_h * grid_w

    image_index = torch.div(tile_indices, tiles_per_image, rounding_mode="floor")
    local_index = tile_indices.remainder(tiles_per_image)
    tile_row = torch.div(local_index, grid_w, rounding_mode="floor")
    tile_col = local_index.remainder(grid_w)

    # 常用配置下region与tile核心严格对齐。此时每个输出region只由一个
    # tile写入，使用无冲突index_copy，避免CUDA atomic add带来的微小
    # 非确定性，也显著减少流式统计的临时张量。
    if core_h % layout.region_size == 0 and core_w % layout.region_size == 0:
        tile_region_h = core_h // layout.region_size
        tile_region_w = core_w // layout.region_size
        pooled = F.avg_pool2d(
            core,
            kernel_size=layout.region_size,
            stride=layout.region_size,
        )
        local_y = torch.arange(tile_region_h, device=device, dtype=torch.long)
        local_x = torch.arange(tile_region_w, device=device, dtype=torch.long)
        region_y = tile_row[:, None, None] * tile_region_h + local_y[None, :, None]
        region_x = tile_col[:, None, None] * tile_region_w + local_x[None, None, :]
        flat_region = (
            image_index[:, None, None] * (region_h * region_w)
            + region_y * region_w
            + region_x
        ).expand(-1, tile_region_h, tile_region_w)
        flat_region = flat_region.reshape(-1)
        channels = core.shape[1]
        values = pooled.permute(0, 2, 3, 1).reshape(-1, channels)
        if sums is None:
            sums = values.new_zeros(layout.num_regions, channels)
        if counts is None:
            counts = values.new_zeros(layout.num_regions, 1)
        if sums.shape != (layout.num_regions, channels):
            raise ValueError("sums shape does not match the region layout")
        if counts.shape != (layout.num_regions, 1):
            raise ValueError("counts shape does not match the region layout")
        sums = sums.index_copy(0, flat_region, values)
        counts = counts.index_fill(0, flat_region, 1)
        return sums, counts

    local_y = torch.arange(core_h, device=device, dtype=torch.long)
    local_x = torch.arange(core_w, device=device, dtype=torch.long)
    global_y = tile_row[:, None, None] * core_h + local_y[None, :, None]
    global_x = tile_col[:, None, None] * core_w + local_x[None, None, :]
    region_y = torch.div(global_y, layout.region_size, rounding_mode="floor")
    region_x = torch.div(global_x, layout.region_size, rounding_mode="floor")
    flat_region = (
        image_index[:, None, None] * (region_h * region_w)
        + region_y * region_w
        + region_x
    ).expand(-1, core_h, core_w)
    flat_region = flat_region.reshape(-1)

    channels = core.shape[1]
    values = core.permute(0, 2, 3, 1).reshape(-1, channels)
    if sums is None:
        sums = values.new_zeros(layout.num_regions, channels)
    if counts is None:
        counts = values.new_zeros(layout.num_regions, 1)
    if sums.shape != (layout.num_regions, channels):
        raise ValueError("sums shape does not match the region layout")
    if counts.shape != (layout.num_regions, 1):
        raise ValueError("counts shape does not match the region layout")

    sums = sums.index_add(0, flat_region, values)
    counts = counts.index_add(
        0,
        flat_region,
        values.new_ones(values.shape[0], 1),
    )
    return sums, counts


def finalize_region_map(
    sums: torch.Tensor,
    counts: torch.Tensor,
    layout: RegionLayout,
) -> torch.Tensor:
    """把累加状态归一化并还原为 ``BCHW`` region map。"""

    region_h, region_w = layout.region_grid
    channels = sums.shape[-1]
    regions = sums / counts.clamp_min(1)
    return (
        regions.view(layout.batch_size, region_h, region_w, channels)
        .permute(0, 3, 1, 2)
        .contiguous()
    )


def sample_region_map(
    region_map: torch.Tensor,
    tile_indices: torch.Tensor,
    layout: RegionLayout,
    tile_feature_size: Tuple[int, int],
    core_margin: int,
) -> torch.Tensor:
    """从全局 region map 为指定 tile 采样包含 halo 的稠密引导。

    采样坐标位于统一的全局特征坐标系，内部 tile 的 halo 因而会读取相邻
    tile 的信息；整图外缘使用 border padding。
    """

    tile_h, tile_w = tile_feature_size
    core_h, core_w = layout.tile_core_size
    if (tile_h - 2 * core_margin, tile_w - 2 * core_margin) != (core_h, core_w):
        raise ValueError("tile_feature_size/core_margin does not match the layout")

    device = region_map.device
    coordinate_dtype = torch.float32
    tile_indices = tile_indices.to(device=device, dtype=torch.long)
    grid_h, grid_w = layout.grid_size
    tiles_per_image = grid_h * grid_w
    image_index = torch.div(tile_indices, tiles_per_image, rounding_mode="floor")
    local_index = tile_indices.remainder(tiles_per_image)
    tile_row = torch.div(local_index, grid_w, rounding_mode="floor")
    tile_col = local_index.remainder(grid_w)

    y = torch.arange(tile_h, device=device, dtype=coordinate_dtype)
    x = torch.arange(tile_w, device=device, dtype=coordinate_dtype)
    global_y = (
        tile_row.to(coordinate_dtype)[:, None, None] * core_h
        + y[None, :, None]
        - core_margin
    )
    global_x = (
        tile_col.to(coordinate_dtype)[:, None, None] * core_w
        + x[None, None, :]
        - core_margin
    )
    padded_h, padded_w = layout.padded_global_size
    normalized_y = 2.0 * (global_y + 0.5) / padded_h - 1.0
    normalized_x = 2.0 * (global_x + 0.5) / padded_w - 1.0
    grid = torch.stack(
        (
            normalized_x.expand(-1, tile_h, tile_w),
            normalized_y.expand(-1, tile_h, tile_w),
        ),
        dim=-1,
    )
    source = region_map.index_select(0, image_index)
    compute_source = (
        source.float()
        if source.dtype in (torch.float16, torch.bfloat16)
        else source
    )
    sampled = F.grid_sample(
        compute_source,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    return sampled.to(region_map.dtype)


def _test() -> None:
    """检查非整除 tile 的全局聚合、采样、反向和有限值。"""

    torch.manual_seed(0)
    x = torch.randn(6, 12, 9, 11, requires_grad=True)
    layout = make_region_layout(
        x,
        batch_size=1,
        grid_size=(2, 3),
        core_margin=1,
        region_size=4,
    )
    full_sums, full_counts = accumulate_region_summaries(
        x,
        torch.arange(x.shape[0]),
        layout,
        core_margin=1,
    )
    region_map = finalize_region_map(full_sums, full_counts, layout)
    assert region_map.shape == (1, 12, 4, 7)
    sums = counts = None
    for start in range(0, x.shape[0], 2):
        indices = torch.arange(start, min(start + 2, x.shape[0]))
        sums, counts = accumulate_region_summaries(
            x[start : start + 2],
            indices,
            layout,
            sums=sums,
            counts=counts,
            core_margin=1,
        )
    streamed_regions = finalize_region_map(sums, counts, layout)
    torch.testing.assert_close(streamed_regions, region_map, rtol=1e-6, atol=1e-6)
    sampled = sample_region_map(
        region_map,
        torch.arange(6),
        layout,
        tile_feature_size=(9, 11),
        core_margin=1,
    )
    assert sampled.shape == x.shape
    assert torch.isfinite(sampled).all()
    sampled.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    print(
        f"region_ops OK: {tuple(x.shape)} -> {tuple(region_map.shape)} "
        f"-> {tuple(sampled.shape)}"
    )


if __name__ == "__main__":
    _test()
