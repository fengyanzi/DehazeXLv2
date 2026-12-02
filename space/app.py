"""DehazeXLv2 demo for a Gradio / ZeroGPU Space."""

from __future__ import annotations

import base64
import tempfile
import time
from io import BytesIO
from pathlib import Path

import gradio as gr
from PIL import Image

try:
    import spaces
except ImportError:  # local preview without the ZeroGPU SDK
    class _GPUFallback:
        def GPU(self, fn=None, *, duration=60):
            def decorator(func):
                return func

            if callable(fn):
                return decorator(fn)
            return decorator

    spaces = _GPUFallback()

from dehazexlv2 import DehazeXL
from dehazexlv2.predict import DEFAULT_CONFIG, DEFAULT_WEIGHTS, ensure_file

ROOT = Path(__file__).resolve().parent
EXAMPLES = [
    ROOT / "examples" / "02_fog.png",
    ROOT / "examples" / "03_cirrus.png",
]
_MODEL: DehazeXL | None = None
_BOOT_ERROR = ""


def prepare_files() -> None:
    global _BOOT_ERROR
    try:
        ensure_file(DEFAULT_WEIGHTS, download=True)
        ensure_file(DEFAULT_CONFIG, download=True)
    except Exception as exc:
        _BOOT_ERROR = str(exc)


prepare_files()


def _jpeg_uri(image: Image.Image) -> str:
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def comparison_markup(before: Image.Image, after: Image.Image) -> str:
    """Stack both images in one box. The top image is clipped, not rescaled."""

    return f"""
    <div class="cmp-wrap">
      <div class="cmp">
        <img class="cmp-base" alt="before" src="{_jpeg_uri(before)}">
        <div class="cmp-top">
          <img class="cmp-after" alt="after" src="{_jpeg_uri(after)}" style="width:100cqi;height:auto;max-width:none;object-fit:unset;">
        </div>
        <input class="cmp-range" type="range" min="0" max="100" value="50" aria-label="compare"
          oninput="var top=this.parentElement.querySelector('.cmp-top'); if(top) top.style.width=this.value+'%';">
      </div>
    </div>
    """


def get_model() -> DehazeXL:
    global _MODEL
    if _MODEL is None:
        _MODEL = DehazeXL(DEFAULT_WEIGHTS, DEFAULT_CONFIG, download=False)
    return _MODEL


@spaces.GPU(duration=120)
def restore(image: Image.Image | None):
    if _BOOT_ERROR:
        raise gr.Error(_BOOT_ERROR)
    if image is None:
        raise gr.Error("请先上传一张有云雾的图像。Upload a hazy image first.")
    source = image.convert("RGB")
    width, height = source.size
    started = time.perf_counter()
    global _MODEL
    try:
        model = get_model()
        restored = model(source, save=False)[0].image
    except RuntimeError:
        _MODEL = None
        restored = get_model()(source, save=False)[0].image
    if restored.size != source.size:
        restored = restored.resize(source.size, Image.Resampling.BILINEAR)
    elapsed = time.perf_counter() - started
    download_path = Path(tempfile.gettempdir()) / "dehazexlv2_restored.png"
    restored.save(download_path)
    status = f"{width}×{height} · {elapsed:.1f}s"
    return comparison_markup(source, restored), str(download_path), status


THEME = gr.themes.Soft(
    primary_hue="teal",
    secondary_hue="slate",
    neutral_hue="slate",
    font=gr.themes.GoogleFont("Source Sans 3"),
).set(
    body_background_fill="#f3f6f6",
    block_background_fill="#ffffff",
    block_border_width="1px",
    block_radius="16px",
    button_primary_background_fill="#0f766e",
    button_primary_background_fill_hover="#115e59",
    button_primary_text_color="#ffffff",
)

CSS = """
.gradio-container {
  max-width: 920px !important;
  margin-left: auto !important;
  margin-right: auto !important;
}
.hero { padding: 18px 4px 2px; text-align: center; }
.cmp-wrap {
  display: flex;
  justify-content: center;
  width: 100%;
}
.cmp {
  container-type: inline-size;
  position: relative;
  width: min(100%, 720px);
  margin: 8px auto 16px;
  overflow: hidden;
  line-height: 0;
  border-radius: 16px;
  background: #e4ecec;
  user-select: none;
}
.cmp-base {
  display: block;
  width: 100% !important;
  height: auto !important;
  max-width: 100% !important;
  object-fit: unset !important;
}
.cmp-top {
  position: absolute;
  top: 0;
  left: 0;
  height: 100%;
  width: 50%;
  overflow: hidden;
  border-right: 2px solid #ffffff;
}
.cmp img.cmp-after {
  position: absolute;
  top: 0;
  left: 0;
  width: 100cqi !important;
  height: auto !important;
  max-width: none !important;
  object-fit: unset !important;
  object-position: left top;
}
.cmp-range {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  margin: 0;
  opacity: 0;
  cursor: ew-resize;
}
.eyebrow {
  display: inline-block;
  margin: 0;
  padding: 4px 10px;
  border-radius: 999px;
  background: #e7f4f1;
  color: #0f766e;
  font-size: 12px;
  font-weight: 650;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}
.hero h1 {
  margin: 12px 0 8px;
  color: #14323c;
  font-size: 34px;
  line-height: 1.15;
  letter-spacing: -0.03em;
}
.hero p {
  margin: 0 auto;
  max-width: 640px;
  color: #52606d;
  font-size: 16px;
  line-height: 1.6;
}
#restore { min-height: 48px; }
"""

with gr.Blocks(title="DehazeXLv2") as demo:
    gr.HTML(
        """
        <header class="hero">
          <p class="eyebrow">DehazeXL · RS v0.0 · 36.2M</p>
          <h1>把云雾从遥感影像里揭开</h1>
          <p>上传有云雾的影像，拖动滑杆对比复原前后。Remote-sensing dehazing with a streamed tile model.</p>
        </header>
        """
    )
    with gr.Row():
        with gr.Column(scale=5):
            source = gr.Image(
                type="pil",
                label="有云雾的图像 / Hazy image",
                sources=["upload", "clipboard"],
                height=320,
            )
        with gr.Column(scale=3):
            run = gr.Button("去云雾  Restore", variant="primary", elem_id="restore")
            status = gr.Textbox(label="状态 / Status", interactive=False)
            download = gr.DownloadButton(label="下载复原图 / Download")
            gr.Markdown("滑杆左边是原图，右边是复原。两张图按同一尺寸叠在一起。")
    compared = gr.HTML()
    ready_examples = [str(path) for path in EXAMPLES if path.is_file()]
    if ready_examples:
        gr.Examples(
            examples=ready_examples,
            inputs=source,
            label="示例 / Examples",
            examples_per_page=2,
        )
    gr.Markdown(
        "按原图尺寸推理。权重来自 "
        "[fengyanzi/Dehazexlv2](https://huggingface.co/fengyanzi/Dehazexlv2)。"
        " Inference uses the original image size."
    )

    run.click(restore, inputs=source, outputs=[compared, download, status])

COMPARE_JS = """
() => {
  function alignCompare(root) {
    const base = root.querySelector(".cmp-base");
    const after = root.querySelector(".cmp-after");
    const top = root.querySelector(".cmp-top");
    const range = root.querySelector(".cmp-range");
    if (!base || !after || !top || !range) return;
    const sync = () => {
      after.style.width = base.clientWidth + "px";
      after.style.height = "auto";
      after.style.maxWidth = "none";
      after.style.objectFit = "unset";
      top.style.width = range.value + "%";
    };
    if (base.complete && base.naturalWidth) sync();
    else base.addEventListener("load", sync, { once: true });
    range.addEventListener("input", sync);
    if (window.ResizeObserver) new ResizeObserver(sync).observe(base);
  }
  function scanCompares() {
    document.querySelectorAll(".cmp").forEach((root) => {
      if (root.dataset.bound === "1") return;
      root.dataset.bound = "1";
      alignCompare(root);
    });
  }
  const start = () => {
    if (!document.body) return;
    new MutationObserver(scanCompares).observe(document.body, { childList: true, subtree: true });
    scanCompares();
  };
  if (document.body) start();
  else window.addEventListener("DOMContentLoaded", start);
}
"""

if __name__ == "__main__":
    demo.queue(max_size=8).launch(theme=THEME, css=CSS, js=COMPARE_JS)
