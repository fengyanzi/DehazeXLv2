# DehazeXLv2

[English](README.md) | [简体中文](README_zh-CN.md)

A high-resolution remote-sensing dehazing model.

Only the inference code is public for now. Training, simulation, and fine-tuning code will be released after the paper is accepted.

## Try it

The online demo uses a model further tuned for remote-sensing scenes. Upload a hazy image and drag the slider to compare it with the restored result.

Demo inference can be slower than the speed reported in the paper, because of image transfer, Gradio processing, a low-end GPU, or CPU-only execution; running the source code is usually faster.

|  |  |
|---|---|
| Hugging Face Space | https://huggingface.co/spaces/fengyanzi/DehazeXLv2 |

## Run

If the weights are not present locally, the commands below download them and then run inference.

```python
from dehazexlv2 import DehazeXL

model = DehazeXL(download=True)
```

```bash
python infer.py --download
```

## Inference

With no device selected, the loader chooses automatically: CPU when no GPU is present, the single GPU when one card is present, and one image per GPU when several images are restored on several GPUs. A single image uses the first GPU.

```python
from dehazexlv2 import DehazeXL

model = DehazeXL(download=True)
model("examples/01_haze.png")
```

`model("examples")` restores every image in the directory and writes results to `outputs/`. `result.image` is the restored image, and `result.path` is the saved file.

```bash
python infer.py
python infer.py --input examples/01_haze.png --output outputs/01_haze.png
python infer.py --compare
python infer.py --device 0,1
```

## Layout

```text
├── infer.py
├── configs/dehazexlv2_default.yaml
├── examples/                    4 example images
├── dehazexlv2/                  model and inference API
└── space/                       Gradio app for the Hugging Face Space
```

The four images in `examples/` show fine haze, dense fog, cirrus, and mixed multi-layer weather.

| File | Type |
|---|---|
| `examples/01_haze.png` | fine haze |
| `examples/02_fog.png` | dense fog |
| `examples/03_cirrus.png` | cirrus |
| `examples/04_mixed.png` | mixed layers |

## License

Apache License 2.0.
