"""Top-level DehazeXLv2 model."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Union

import torch
import torch.nn as nn

if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dehazexlv2.backbones import HybridEncoder, LightweightDecoder
from dehazexlv2.modules import (
    GlobalGuidedLocalMixer,
    SameScaleContextFusion,
    create_blend_canvases,
    create_output_canvas,
    extract_tile_batch,
    finalize_blended_output,
    finalize_output_canvas,
    prepare_tiled_image,
    tile_blend_weight,
    write_blended_tile_batch,
    write_tile_batch,
)
try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

__all__ = ["DehazeXLv2"]


def _load_config(config: Union[str, Path, Mapping[str, Any]]) -> Mapping[str, Any]:
    if isinstance(config, Mapping):
        return config
    if yaml is None:
        raise ImportError("PyYAML is required to load a YAML configuration")
    with open(config, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


class DehazeXLv2(nn.Module):
    """Balanced local-to-global model for ultra-high-resolution dehazing."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        dims: tuple[int, int, int, int] = (64, 96, 192, 384),
        depths: tuple[int, int, int, int] = (2, 2, 4, 2),
        num_heads: tuple[int, int, int, int] = (2, 3, 6, 8),
        window_size: int = 8,
        mlp_ratio: float = 3.0,
        drop_path_rate: float = 0.1,
        tile_size: int = 256,
        halo: int = 16,
        padding_mode: str = "reflect",
        interaction_cfg: Mapping[str, Any] | None = None,
        bottleneck_cfg: Mapping[str, Any] | None = None,
        decoder_cfg: Mapping[str, Any] | None = None,
    ):
        super().__init__()
        interaction_cfg = dict(interaction_cfg or {})
        bottleneck_cfg = dict(bottleneck_cfg or {})
        decoder_cfg = dict(decoder_cfg or {})
        self.tile_size = int(tile_size)
        self.halo = int(halo)
        self.padding_mode = padding_mode
        if in_channels != out_channels:
            raise ValueError("Residual prediction requires in_channels == out_channels")

        self.encoder = HybridEncoder(
            in_channels=in_channels,
            dims=dims,
            depths=depths,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            drop_path_rate=drop_path_rate,
        )
        if self.halo % self.encoder.output_stride:
            raise ValueError(
                f"halo={self.halo} must be divisible by encoder stride "
                f"{self.encoder.output_stride}"
            )
        patch_extent = self.tile_size + 2 * self.halo
        if patch_extent % self.encoder.output_stride:
            raise ValueError(
                f"tile_size + 2*halo ({patch_extent}) must be divisible by "
                f"{self.encoder.output_stride}"
            )

        self.context_fusion = SameScaleContextFusion(
            mid_dim=dims[-2],
            deep_dim=dims[-1],
            mid_cfg=interaction_cfg.get("mid", {}),
            global_cfg=interaction_cfg.get("global", {}),
        )
        self.mid_local_mixers = nn.ModuleList(
            [
                GlobalGuidedLocalMixer(
                    dim=dims[-2],
                    expansion=bottleneck_cfg.get("mid_expansion", 1.5),
                    kernel_sizes=bottleneck_cfg.get("kernel_sizes", (3, 5)),
                )
                for _ in range(bottleneck_cfg.get("mid_depth", 1))
            ]
        )
        self.local_mixers = nn.ModuleList(
            [
                GlobalGuidedLocalMixer(
                    dim=dims[-1],
                    expansion=bottleneck_cfg.get("expansion", 2.0),
                    kernel_sizes=bottleneck_cfg.get("kernel_sizes", (3, 5)),
                )
                for _ in range(bottleneck_cfg.get("depth", 2))
            ]
        )
        self.decoder = LightweightDecoder(
            dims=dims,
            depths=decoder_cfg.get("depths", (1, 1, 1)),
            out_channels=out_channels,
        )
        self._initialize_weights()
        final_conv = self.decoder.output[-1]
        nn.init.zeros_(final_conv.weight)
        nn.init.zeros_(final_conv.bias)

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    @classmethod
    def from_config(
        cls,
        config: Union[str, Path, Mapping[str, Any]],
    ) -> "DehazeXLv2":
        cfg = _load_config(config)
        model_cfg = cfg.get("model", {})
        tiling_cfg = model_cfg.get("tiling", {})
        return cls(
            in_channels=model_cfg.get("in_channels", 3),
            out_channels=model_cfg.get("out_channels", 3),
            dims=tuple(model_cfg.get("dims", (64, 96, 192, 384))),
            depths=tuple(model_cfg.get("depths", (2, 2, 4, 2))),
            num_heads=tuple(model_cfg.get("num_heads", (2, 3, 6, 8))),
            window_size=model_cfg.get("window_size", 8),
            mlp_ratio=model_cfg.get("mlp_ratio", 3.0),
            drop_path_rate=model_cfg.get("drop_path_rate", 0.1),
            tile_size=tiling_cfg.get("tile_size", 256),
            halo=tiling_cfg.get("halo", 16),
            padding_mode=tiling_cfg.get("padding_mode", "reflect"),
            interaction_cfg=model_cfg.get("interaction", {}),
            bottleneck_cfg=model_cfg.get("bottleneck", {}),
            decoder_cfg=model_cfg.get("decoder", {}),
        )

    @torch.inference_mode()
    def forward(
        self,
        x: torch.Tensor,
        tile_batch_size: int = 2,
        cache_device: torch.device | str = "cpu",
        output_device: torch.device | str | None = None,
        pin_memory: bool = False,
        blend_halo: bool = True,
        blend_power: float = 2.0,
    ):
        """两遍式超高分辨率推理，GPU上只保留一小批稠密tile特征。

        第一遍分批编码，将skip/deep缓存到CPU，同时只在GPU累加紧凑region
        统计；完成全局同尺度交互后，第二遍分批加载缓存并解码，输出tile立即
        写回CPU画布。
        """

        if self.training:
            raise RuntimeError("forward is inference-only; call model.eval() first")
        if x.ndim != 4:
            raise ValueError(f"Expected NCHW input, got {tuple(x.shape)}")
        if tile_batch_size <= 0:
            raise ValueError("tile_batch_size must be positive")

        model_device = next(self.parameters()).device
        cache_device = torch.device(cache_device)
        if cache_device.type == "cuda":
            cache_device = model_device
        output_device = x.device if output_device is None else torch.device(output_device)
        if cache_device.type == "cpu" and x.device.type != "cpu":
            raise ValueError("Streaming input must stay on CPU to avoid a GPU-sized full image")
        if cache_device.type not in ("cpu", "cuda"):
            raise ValueError("Streaming cache_device must be CPU or CUDA")
        padded, meta = prepare_tiled_image(
            x,
            tile_size=self.tile_size,
            halo=self.halo,
            padding_mode=self.padding_mode,
        )
        total_tiles = meta.batch_size * meta.num_tiles_per_image
        pin_memory = (
            bool(pin_memory)
            and cache_device.type == "cpu"
            and model_device.type == "cuda"
        )

        skip_caches: list[torch.Tensor] | None = None
        deep_cache: torch.Tensor | None = None
        mid_layout = None
        global_layout = None
        mid_sums = mid_counts = None
        global_sums = global_counts = None
        mid_margin = self.halo // self.encoder.stage_strides[-2]
        deep_margin = self.halo // self.encoder.output_stride
        mid_deterministic_cpu = False
        global_deterministic_cpu = False

        for start in range(0, total_tiles, tile_batch_size):
            end = min(start + tile_batch_size, total_tiles)
            indices_cpu = torch.arange(start, end)
            tile_batch = extract_tile_batch(padded, meta, indices_cpu).to(
                model_device,
                non_blocking=pin_memory,
            )
            skips, deep = self.encoder(tile_batch)

            if skip_caches is None:
                skip_caches = [
                    torch.empty(
                        (total_tiles, *feature.shape[1:]),
                        dtype=feature.dtype,
                        device=cache_device,
                        pin_memory=pin_memory,
                    )
                    for feature in skips
                ]
                deep_cache = torch.empty(
                    (total_tiles, *deep.shape[1:]),
                    dtype=deep.dtype,
                    device=cache_device,
                    pin_memory=pin_memory,
                )
                mid_layout = self.context_fusion.mid.make_layout(
                    skips[-1],
                    meta.batch_size,
                    meta.grid_size,
                    mid_margin,
                )
                global_layout = self.context_fusion.global_branch.make_layout(
                    deep,
                    meta.batch_size,
                    meta.grid_size,
                    deep_margin,
                )
                mid_deterministic_cpu = any(
                    size % self.context_fusion.mid.region_size
                    for size in mid_layout.tile_core_size
                )
                global_deterministic_cpu = any(
                    size % self.context_fusion.global_branch.region_size
                    for size in global_layout.tile_core_size
                )

            assert skip_caches is not None and deep_cache is not None
            assert mid_layout is not None and global_layout is not None
            for cache, feature in zip(skip_caches, skips):
                cache[start:end].copy_(feature.detach(), non_blocking=False)
            deep_cache[start:end].copy_(deep.detach(), non_blocking=False)

            indices_device = indices_cpu.to(model_device)
            mid_sums, mid_counts = self.context_fusion.mid.accumulate(
                skips[-1],
                indices_device,
                mid_layout,
                mid_margin,
                sums=mid_sums,
                counts=mid_counts,
                deterministic_cpu=mid_deterministic_cpu,
            )
            global_sums, global_counts = self.context_fusion.global_branch.accumulate(
                deep,
                indices_device,
                global_layout,
                deep_margin,
                sums=global_sums,
                counts=global_counts,
                deterministic_cpu=global_deterministic_cpu,
            )
            del tile_batch, skips, deep, feature, cache

        if skip_caches is None or deep_cache is None:
            raise RuntimeError("No tiles were produced")
        assert mid_layout is not None and global_layout is not None
        assert mid_sums is not None and mid_counts is not None
        assert global_sums is not None and global_counts is not None
        mid_regions = self.context_fusion.mid.finish(
            mid_sums,
            mid_counts,
            mid_layout,
            output_dtype=skip_caches[-1].dtype,
        )
        global_regions = self.context_fusion.global_branch.finish(
            global_sums,
            global_counts,
            global_layout,
            output_dtype=deep_cache.dtype,
        )
        del mid_sums, mid_counts, global_sums, global_counts
        if model_device.type == "cuda" and cache_device.type == "cpu":
            torch.cuda.empty_cache()

        canvas_device = model_device if cache_device.type == "cuda" else torch.device("cpu")
        if blend_halo:
            prediction_sum, weight_sum = create_blend_canvases(
                meta,
                channels=self.decoder.output[-1].out_channels,
                dtype=x.dtype,
                device=canvas_device,
                pin_memory=pin_memory,
            )
            blend_weight = tile_blend_weight(
                self.tile_size,
                self.halo,
                dtype=x.dtype,
                device=canvas_device,
                power=blend_power,
            )
            canvas = None
        else:
            canvas = create_output_canvas(
                meta,
                channels=self.decoder.output[-1].out_channels,
                dtype=x.dtype,
                device=canvas_device,
                pin_memory=pin_memory,
            )
            prediction_sum = weight_sum = blend_weight = None
        for start in range(0, total_tiles, tile_batch_size):
            end = min(start + tile_batch_size, total_tiles)
            indices_cpu = torch.arange(start, end)
            indices_device = indices_cpu.to(model_device)
            skips = [
                cache[start:end].to(model_device, non_blocking=pin_memory)
                for cache in skip_caches
            ]
            deep = deep_cache[start:end].to(model_device, non_blocking=pin_memory)

            mid_guidance = self.context_fusion.mid.guidance_for_tiles(
                mid_regions,
                indices_device,
                mid_layout,
                skips[-1].shape[-2:],
                mid_margin,
            )
            refined_mid = skips[-1]
            for mixer in self.mid_local_mixers:
                refined_mid, _ = mixer(refined_mid, mid_guidance)
            skips[-1] = refined_mid

            global_guidance = self.context_fusion.global_branch.guidance_for_tiles(
                global_regions,
                indices_device,
                global_layout,
                deep.shape[-2:],
                deep_margin,
            )
            for mixer in self.local_mixers:
                deep, _ = mixer(deep, global_guidance)

            output_tiles = self.decoder(
                deep,
                skips,
                output_size=(self.tile_size + 2 * self.halo,) * 2,
            )
            residual_tiles = extract_tile_batch(padded, meta, indices_cpu).to(
                model_device,
                non_blocking=pin_memory,
            )
            predicted_tiles = output_tiles + residual_tiles
            if blend_halo:
                assert prediction_sum is not None
                assert weight_sum is not None and blend_weight is not None
                write_blended_tile_batch(
                    prediction_sum,
                    weight_sum,
                    predicted_tiles,
                    indices_cpu,
                    meta,
                    blend_weight,
                )
            else:
                assert canvas is not None
                write_tile_batch(
                    canvas,
                    predicted_tiles,
                    indices_cpu,
                    meta,
                )
            del (
                skips,
                deep,
                mid_guidance,
                refined_mid,
                global_guidance,
                output_tiles,
                residual_tiles,
                predicted_tiles,
            )

        if blend_halo:
            assert prediction_sum is not None and weight_sum is not None
            output = finalize_blended_output(
                prediction_sum,
                weight_sum,
                meta,
            ).clone()
        else:
            assert canvas is not None
            output = finalize_output_canvas(canvas, meta).clone()
        return output.to(output_device)


def _test() -> None:
    torch.manual_seed(0)
    model = DehazeXLv2(
        dims=(16, 24, 32, 48),
        depths=(1, 1, 1, 1),
        num_heads=(2, 2, 4, 4),
        window_size=4,
        drop_path_rate=0.0,
        tile_size=64,
        halo=16,
        interaction_cfg={
            "mid": {
                "context_dim": 32,
                "region_size": 2,
                "window_size": 4,
                "depth": 2,
                "num_heads": 4,
            },
            "global": {
                "context_dim": 32,
                "region_size": 2,
                "depth": 1,
                "num_heads": 4,
            },
        },
        bottleneck_cfg={
            "mid_depth": 1,
            "depth": 1,
            "expansion": 1.5,
            "kernel_sizes": (3, 5),
        },
        decoder_cfg={"depths": (1, 1, 1)},
    ).eval()
    x = torch.randn(1, 3, 77, 109)
    output = model(x, tile_batch_size=2)
    assert output.shape == x.shape
    assert torch.isfinite(output).all()
    print(f"model OK: {tuple(x.shape)} -> {tuple(output.shape)}")


if __name__ == "__main__":
    _test()
