---
title: DehazeXLv2
emoji: 🌫️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.31.0
python_version: '3.12'
app_file: app.py
pinned: false
license: apache-2.0
short_description: Remote-sensing dehazing, drag to compare before and after.
---

# DehazeXLv2

遥感图像去云雾。上传一张有云雾的影像，拖动滑杆对比复原前后。

Remote-sensing dehazing. Upload a hazy image and drag the slider to compare the result.

权重来自 [fengyanzi/Dehazexlv2](https://huggingface.co/fengyanzi/Dehazexlv2)。Space 启动时若本地没有权重，会先试 Hugging Face，连不上再改从 `https://hf-mirror.com` 下载。

Weights: [fengyanzi/Dehazexlv2](https://huggingface.co/fengyanzi/Dehazexlv2). If they are not on disk, the app tries huggingface.co and then the hf-mirror.
