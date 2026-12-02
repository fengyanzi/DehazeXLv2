"""带 halo 的图像分块与余弦重叠融合。

大图推理先把图像 pad 对齐，再按批取出带重叠上下文的 tile。
默认用余弦权重把重叠区加回去；关闭融合时只保留每个 tile 的中心。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn.functional as F

__all__ = [
    "TileMeta",
    "create_blend_canvases",
    "create_output_canvas",
    "extract_tile_batch",
    "finalize_blended_output",
    "finalize_output_canvas",
    "prepare_tiled_image",
    "tile_blend_weight",
    "write_blended_tile_batch",
    "write_tile_batch",
]


@dataclass(frozen=True)
class TileMeta:
    """按行优先拼回原图所需的几何信息。

    ``original_size`` 是 pad 前的 ``(H, W)``，``padded_size`` 是对齐到
    ``tile_size`` 之后、加 halo 之前的尺寸。
    """

    batch_size: int
    original_size: Tuple[int, int]
    padded_size: Tuple[int, int]
    grid_size: Tuple[int, int]
    tile_size: int
    halo: int

    @property
    def num_tiles_per_image(self) -> int:
        return self.grid_size[0] * self.grid_size[1]


def _safe_pad(x: torch.Tensor, padding: Tuple[int, int, int, int], mode: str) -> torch.Tensor:
    """``reflect`` 在 pad 宽度不小于对应边长时会失败，此时退化为 ``replicate``。"""
    if mode == "reflect":
        left, right, top, bottom = padding
        if left >= x.shape[-1] or right >= x.shape[-1] or top >= x.shape[-2] or bottom >= x.shape[-2]:
            mode = "replicate"
    return F.pad(x, padding, mode=mode)


def prepare_tiled_image(
    x: torch.Tensor,
    tile_size: int,
    halo: int = 0,
    padding_mode: str = "reflect",
) -> tuple[torch.Tensor, TileMeta]:
    """只准备pad后的整图和几何信息，不一次性物化全部tile。

    流式推理随后可通过 :func:`extract_tile_batch` 按需取小批tile。
    """

    if x.ndim != 4:
        raise ValueError(f"Expected NCHW input, got shape {tuple(x.shape)}")
    if tile_size <= 0 or halo < 0:
        raise ValueError("tile_size must be positive and halo must be non-negative")

    batch, _, height, width = x.shape
    pad_h = (-height) % tile_size
    pad_w = (-width) % tile_size
    if pad_h or pad_w:
        x = _safe_pad(x, (0, pad_w, 0, pad_h), padding_mode)

    padded_h, padded_w = x.shape[-2:]
    grid_h, grid_w = padded_h // tile_size, padded_w // tile_size
    if halo:
        x = _safe_pad(x, (halo, halo, halo, halo), padding_mode)

    meta = TileMeta(
        batch_size=batch,
        original_size=(height, width),
        padded_size=(padded_h, padded_w),
        grid_size=(grid_h, grid_w),
        tile_size=tile_size,
        halo=halo,
    )
    return x, meta


def extract_tile_batch(
    padded_image: torch.Tensor,
    meta: TileMeta,
    tile_indices: torch.Tensor,
) -> torch.Tensor:
    """从pad后的整图按展平索引提取一批带halo的tile。"""

    if tile_indices.ndim != 1:
        raise ValueError("tile_indices must be one-dimensional")
    patch_size = meta.tile_size + 2 * meta.halo
    grid_h, grid_w = meta.grid_size
    tiles_per_image = grid_h * grid_w
    expected_shape = (
        meta.padded_size[0] + 2 * meta.halo,
        meta.padded_size[1] + 2 * meta.halo,
    )
    if padded_image.shape[0] != meta.batch_size or padded_image.shape[-2:] != expected_shape:
        raise ValueError("padded_image shape does not match TileMeta")

    tiles = []
    for flat_index in tile_indices.detach().cpu().tolist():
        if not 0 <= flat_index < meta.batch_size * tiles_per_image:
            raise IndexError(f"tile index {flat_index} is out of range")
        image_index = flat_index // tiles_per_image
        local_index = flat_index % tiles_per_image
        tile_row = local_index // grid_w
        tile_col = local_index % grid_w
        y = tile_row * meta.tile_size
        x = tile_col * meta.tile_size
        tiles.append(
            padded_image[
                image_index,
                :,
                y : y + patch_size,
                x : x + patch_size,
            ]
        )
    if not tiles:
        return padded_image.new_empty(
            0,
            padded_image.shape[1],
            patch_size,
            patch_size,
        )
    return torch.stack(tiles, dim=0)


def tile_blend_weight(
    tile_size: int,
    halo: int,
    *,
    dtype: torch.dtype,
    device: torch.device | str,
    power: float = 2.0,
) -> torch.Tensor:
    """Create a separable cosine window for halo overlap-add.

    Adjacent patches overlap by ``2*halo``. Their decreasing/increasing ramps
    are exact complements. ``power>1`` makes the transition more conservative:
    the prediction whose pixel lies in the valid core receives more weight.
    """

    if tile_size <= 0 or halo < 0:
        raise ValueError("tile_size must be positive and halo must be non-negative")
    if 2 * halo > tile_size:
        raise ValueError("Weighted blending requires 2*halo <= tile_size")
    if power <= 0:
        raise ValueError("blend power must be positive")
    patch_size = tile_size + 2 * halo
    weight_1d = torch.ones(patch_size, dtype=dtype, device=device)
    if halo:
        overlap = 2 * halo
        coordinate = (
            torch.arange(overlap, dtype=torch.float32, device=device) + 0.5
        ) / overlap
        ramp = 0.5 - 0.5 * torch.cos(torch.pi * coordinate)
        if power != 1.0:
            rising = ramp.pow(power)
            falling = (1.0 - ramp).pow(power)
            ramp = rising / (rising + falling).clamp_min(1e-12)
        ramp = ramp.to(dtype=dtype)
        weight_1d[:overlap] = ramp
        weight_1d[-overlap:] = ramp.flip(0)
    return (weight_1d[:, None] * weight_1d[None, :]).unsqueeze(0).unsqueeze(0)


def create_blend_canvases(
    meta: TileMeta,
    channels: int,
    *,
    dtype: torch.dtype,
    device: torch.device | str = "cpu",
    pin_memory: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create prediction-sum and weight-sum canvases including image halo."""

    canvas_size = (
        meta.padded_size[0] + 2 * meta.halo,
        meta.padded_size[1] + 2 * meta.halo,
    )
    options = {
        "dtype": dtype,
        "device": device,
        "pin_memory": pin_memory and torch.device(device).type == "cpu",
    }
    prediction_sum = torch.zeros(
        meta.batch_size,
        channels,
        *canvas_size,
        **options,
    )
    weight_sum = torch.zeros(
        meta.batch_size,
        1,
        *canvas_size,
        **options,
    )
    return prediction_sum, weight_sum


def write_blended_tile_batch(
    prediction_sum: torch.Tensor,
    weight_sum: torch.Tensor,
    tiles: torch.Tensor,
    tile_indices: torch.Tensor,
    meta: TileMeta,
    blend_weight: torch.Tensor,
) -> None:
    """Overlap-add a tile batch into full-image streaming accumulators."""

    if tiles.shape[0] != tile_indices.numel():
        raise ValueError("tiles and tile_indices have different batch lengths")
    patch_size = meta.tile_size + 2 * meta.halo
    if tiles.shape[-2:] != (patch_size, patch_size):
        raise ValueError("Tile output shape does not match tile_size + 2*halo")
    if blend_weight.shape != (1, 1, patch_size, patch_size):
        raise ValueError("blend_weight has an incompatible shape")
    if prediction_sum.shape[0] != meta.batch_size or weight_sum.shape[0] != meta.batch_size:
        raise ValueError("Blend canvas batch does not match TileMeta")

    tile_batch = tiles.to(
        device=prediction_sum.device,
        dtype=prediction_sum.dtype,
    )
    weight = blend_weight.to(
        device=prediction_sum.device,
        dtype=prediction_sum.dtype,
    )
    grid_h, grid_w = meta.grid_size
    tiles_per_image = grid_h * grid_w
    for source_index, flat_index in enumerate(tile_indices.detach().cpu().tolist()):
        image_index = flat_index // tiles_per_image
        local_index = flat_index % tiles_per_image
        tile_row = local_index // grid_w
        tile_col = local_index % grid_w
        y = tile_row * meta.tile_size
        x = tile_col * meta.tile_size
        prediction_sum[
            image_index,
            :,
            y : y + patch_size,
            x : x + patch_size,
        ].add_(tile_batch[source_index] * weight[0])
        weight_sum[
            image_index,
            :,
            y : y + patch_size,
            x : x + patch_size,
        ].add_(weight[0])


def finalize_blended_output(
    prediction_sum: torch.Tensor,
    weight_sum: torch.Tensor,
    meta: TileMeta,
) -> torch.Tensor:
    """Normalize overlap-add accumulators and crop halo/alignment padding."""

    image = prediction_sum / weight_sum.clamp_min(1e-8)
    height, width = meta.original_size
    halo = meta.halo
    return image[:, :, halo : halo + height, halo : halo + width]


def create_output_canvas(
    meta: TileMeta,
    channels: int,
    *,
    dtype: torch.dtype,
    device: torch.device | str = "cpu",
    pin_memory: bool = False,
) -> torch.Tensor:
    """为流式写回创建不含halo的pad尺寸输出画布。"""

    return torch.empty(
        meta.batch_size,
        channels,
        *meta.padded_size,
        dtype=dtype,
        device=device,
        pin_memory=pin_memory and torch.device(device).type == "cpu",
    )


def write_tile_batch(
    canvas: torch.Tensor,
    tiles: torch.Tensor,
    tile_indices: torch.Tensor,
    meta: TileMeta,
) -> None:
    """把一批tile的有效中心写入输出画布，不保留GPU端整图。"""

    if tiles.shape[0] != tile_indices.numel():
        raise ValueError("tiles and tile_indices have different batch lengths")
    halo = meta.halo
    core = tiles[
        :,
        :,
        halo : halo + meta.tile_size,
        halo : halo + meta.tile_size,
    ]
    if core.shape[-2:] != (meta.tile_size, meta.tile_size):
        raise ValueError("Tile output is smaller than the requested center region")
    grid_h, grid_w = meta.grid_size
    tiles_per_image = grid_h * grid_w
    for source_index, flat_index in enumerate(tile_indices.detach().cpu().tolist()):
        image_index = flat_index // tiles_per_image
        local_index = flat_index % tiles_per_image
        tile_row = local_index // grid_w
        tile_col = local_index % grid_w
        y = tile_row * meta.tile_size
        x = tile_col * meta.tile_size
        canvas[
            image_index,
            :,
            y : y + meta.tile_size,
            x : x + meta.tile_size,
        ].copy_(core[source_index].to(device=canvas.device, dtype=canvas.dtype))


def finalize_output_canvas(canvas: torch.Tensor, meta: TileMeta) -> torch.Tensor:
    """裁掉整图对齐pad，返回原始空间尺寸。"""

    height, width = meta.original_size
    return canvas[:, :, :height, :width]


def _test() -> None:
    """用非对齐分辨率验证分批取 tile 后，硬切和加权融合都能还原原图。"""
    torch.manual_seed(0)
    x = torch.randn(2, 3, 73, 101)
    padded, stream_meta = prepare_tiled_image(x, tile_size=32, halo=8)
    total = stream_meta.batch_size * stream_meta.num_tiles_per_image
    canvas = create_output_canvas(
        stream_meta,
        channels=x.shape[1],
        dtype=x.dtype,
        device=x.device,
    )
    for start in range(0, total, 3):
        indices = torch.arange(start, min(start + 3, total), device=x.device)
        tile_batch = extract_tile_batch(padded, stream_meta, indices)
        write_tile_batch(canvas, tile_batch, indices, stream_meta)
    streamed = finalize_output_canvas(canvas, stream_meta)
    torch.testing.assert_close(streamed, x)
    prediction_sum, weight_sum = create_blend_canvases(
        stream_meta,
        channels=x.shape[1],
        dtype=x.dtype,
        device=x.device,
    )
    blend_weight = tile_blend_weight(
        stream_meta.tile_size,
        stream_meta.halo,
        dtype=x.dtype,
        device=x.device,
        power=2.0,
    )
    for start in range(0, total, 3):
        indices = torch.arange(start, min(start + 3, total), device=x.device)
        tile_batch = extract_tile_batch(padded, stream_meta, indices)
        write_blended_tile_batch(
            prediction_sum,
            weight_sum,
            tile_batch,
            indices,
            stream_meta,
            blend_weight,
        )
    streamed_blended = finalize_blended_output(
        prediction_sum,
        weight_sum,
        stream_meta,
    )
    torch.testing.assert_close(streamed_blended, x, rtol=1e-5, atol=1e-6)
    print(f"tile_ops OK: {tuple(x.shape)} -> {tuple(streamed.shape)}")


if __name__ == "__main__":
    _test()
