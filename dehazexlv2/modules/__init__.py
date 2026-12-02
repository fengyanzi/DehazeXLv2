"""DehazeXLv2 可复用模块。

- ``ConvNeXtBlock``：高分辨率局部卷积块
- ``WindowTransformerBlock``：低分辨率窗口注意力块
- ``SameScaleContextFusion``：分尺度独立的跨 tile 信息交互
- ``GlobalGuidedLocalMixer``：全局引导下的局部混合
- ``prepare_tiled_image`` / ``TileMeta``：带 halo 的分块与还原
"""

from dehazexlv2.modules.axial_global_attention import AxialGlobalInteraction
from dehazexlv2.modules.conv_block import ConvNeXtBlock
from dehazexlv2.modules.cross_tile_window import CrossTileWindowInteraction
from dehazexlv2.modules.local_mixer import GlobalGuidedLocalMixer
from dehazexlv2.modules.same_scale_fusion import SameScaleContextFusion
from dehazexlv2.modules.tile_ops import (
    TileMeta,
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
from dehazexlv2.modules.window_attention import WindowTransformerBlock

__all__ = [
    "AxialGlobalInteraction",
    "ConvNeXtBlock",
    "CrossTileWindowInteraction",
    "GlobalGuidedLocalMixer",
    "SameScaleContextFusion",
    "TileMeta",
    "WindowTransformerBlock",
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
