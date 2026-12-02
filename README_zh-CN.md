# DehazeXLv2

[English](README.md) | [简体中文](README_zh-CN.md)

高分辨率遥感图像去云雾模型。

目前只公开推理代码。训练、仿真和微调代码将在论文接收后公开。

## 在线体验

在线演示使用的是面向遥感场景进一步优化的模型。上传云雾图像后，可以拖动滑杆对比复原前后。

在线演示的推理速度可能会慢于论文中报告的速度，这是因为图片传输、Gradio 处理、低性能显卡或纯 CPU 运行；直接运行源码通常更快。

|  |  |
|---|---|
| Hugging Face Space | https://huggingface.co/spaces/fengyanzi/DehazeXLv2 |

## 运行

本地没有权重时，下面的命令会先下载权重，再进行推理。

```python
from dehazexlv2 import DehazeXL

model = DehazeXL(download=True)
```

```bash
python infer.py --download
```

## 推理

不指定设备时会自动选择：没有 GPU 就用 CPU；只有一张卡就用这一张；有多张卡时，多张图会分到各卡上并行处理，单张图则使用第一张卡。

```python
from dehazexlv2 import DehazeXL

model = DehazeXL(download=True)
model("examples/01_haze.png")
```

`model("examples")` 会处理整个目录，结果写到 `outputs/`。`result.image` 是复原图，`result.path` 是保存路径。

```bash
python infer.py
python infer.py --input examples/01_haze.png --output outputs/01_haze.png
python infer.py --compare
python infer.py --device 0,1
```

## 目录

```text
├── infer.py
├── configs/dehazexlv2_default.yaml
├── examples/                    4 张示例图像
├── dehazexlv2/                  模型与推理接口
└── space/                       Hugging Face Space 的 Gradio 页面
```

`examples/` 中的四张图分别对应细粒子霾、浓雾、卷云和多层混合天气。

| 文件 | 类型 |
|---|---|
| `examples/01_haze.png` | 细粒子气溶胶霾 |
| `examples/02_fog.png` | 粗液滴浓雾 |
| `examples/03_cirrus.png` | 高空卷云 |
| `examples/04_mixed.png` | 多层混合天气 |

## 许可

Apache License 2.0。
