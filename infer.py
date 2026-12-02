"""Restore hazy images with the bundled DehazeXLv2 weights.

Examples:
    python infer.py
    python infer.py --input examples/01_haze.png --output outputs/01_haze.png
    python infer.py --download
    python infer.py --device cpu
    python infer.py --device 0,1
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dehazexlv2 import DehazeXL

ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dehaze images with DehazeXLv2")
    parser.add_argument("--input", type=Path, default=ROOT / "examples", help="One image or a directory")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs", help="Output image or directory")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download released weights if they are missing. huggingface.co is tried first, then hf-mirror.com",
    )
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "weights/dehazexlv2_RS_v0_0.pth")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/dehazexlv2_default.yaml")
    parser.add_argument(
        "--device",
        default=None,
        help="cpu, cuda:0, or 0,1. Default checks the machine: CPU, one GPU, or all GPUs",
    )
    parser.add_argument("--cpu", action="store_true", help="Force CPU, same as --device cpu")
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--tile_batch_size", type=int, default=None)
    parser.add_argument("--cache_device", type=str, default=None)
    parser.add_argument("--pin_memory", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--blend_halo", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--blend_power", type=float, default=None)
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Also write a side-by-side input | restored image",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.cpu and args.device is not None:
        raise SystemExit("Use either --cpu or --device")
    device = "cpu" if args.cpu else args.device
    try:
        model = DehazeXL(
            args.checkpoint,
            args.config,
            device=device,
            download=args.download,
            tile_batch_size=args.tile_batch_size,
            fp16=args.fp16,
            cache_device=args.cache_device,
            pin_memory=args.pin_memory,
            blend_halo=args.blend_halo,
            blend_power=args.blend_power,
        )
        model.predict(args.input, output=args.output, compare=args.compare)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
