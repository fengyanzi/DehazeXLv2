"""High-level inference.

from dehazexlv2 import DehazeXL

model = DehazeXL()
model("examples/01_haze.png")
"""

from __future__ import annotations

import copy
import os
import ssl
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image

from dehazexlv2.model import DehazeXLv2, _load_config

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "weights" / "dehazexlv2_RS_v0_0.pth"
DEFAULT_CONFIG = ROOT / "configs" / "dehazexlv2_default.yaml"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
HF_REPO = "fengyanzi/Dehazexlv2"
HF_OFFICIAL = "https://huggingface.co"
HF_MIRROR = "https://hf-mirror.com"
MS_MODEL_ID = "fengyanzi/DehazeXLv2"
MS_MODEL_PAGE = "https://www.modelscope.cn/models/fengyanzi/DehazeXLv2"
RELEASED_FILES = {
    "dehazexlv2_RS_v0_0.pth": 100_000_000,
    "dehazexlv2_default.yaml": 100,
}
_DOWNLOAD_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
)


@dataclass
class Result:
    """One restored image."""

    image: Image.Image
    source: str
    elapsed: float
    path: Path | None = None

    def __repr__(self) -> str:
        width, height = self.image.size
        saved = f", path={self.path}" if self.path is not None else ""
        return f"Result({self.source}, {width}x{height}, {self.elapsed:.1f}s{saved})"


def select_devices(
    device: str | int | torch.device | Sequence | None = None,
    *,
    cuda_available: bool | None = None,
    cuda_count: int | None = None,
) -> list[torch.device]:
    """Pick inference devices.

    ``None`` checks the machine: no GPU uses CPU, one GPU uses that card,
    several GPUs are all candidates. A single image later keeps only the
    first card; several images are split across the candidates.
    """

    if cuda_available is None:
        cuda_available = torch.cuda.is_available()
    if cuda_count is None:
        cuda_count = torch.cuda.device_count() if cuda_available else 0
    if not cuda_available:
        cuda_count = 0

    if device is None:
        if cuda_count <= 0:
            return [torch.device("cpu")]
        return [torch.device(f"cuda:{index}") for index in range(cuda_count)]

    if isinstance(device, torch.device):
        requested = [device]
    elif isinstance(device, int):
        requested = [_cuda_index(device, cuda_count)]
    elif isinstance(device, (list, tuple)):
        requested = []
        for item in device:
            requested.extend(select_devices(item, cuda_available=cuda_available, cuda_count=cuda_count))
    else:
        text = str(device).strip().lower()
        if text in {"", "auto"}:
            return select_devices(None, cuda_available=cuda_available, cuda_count=cuda_count)
        if text == "cpu":
            requested = [torch.device("cpu")]
        elif text == "cuda":
            if cuda_count <= 0:
                raise RuntimeError("CUDA was requested, but no GPU is available")
            requested = [torch.device(f"cuda:{index}") for index in range(cuda_count)]
        elif "," in text:
            requested = [_cuda_index(int(part.strip()), cuda_count) for part in text.split(",") if part.strip()]
        elif text.isdigit():
            requested = [_cuda_index(int(text), cuda_count)]
        else:
            parsed = torch.device(text)
            if parsed.type == "cuda" and parsed.index is not None:
                _cuda_index(parsed.index, cuda_count)
            elif parsed.type == "cuda" and cuda_count <= 0:
                raise RuntimeError("CUDA was requested, but no GPU is available")
            requested = [parsed]

    if any(item.type == "cpu" for item in requested) and any(item.type != "cpu" for item in requested):
        raise ValueError("Choose either CPU or CUDA devices, not both")
    return requested


def active_devices(candidates: Sequence[torch.device], n_images: int) -> list[torch.device]:
    """Use every candidate when several images can run at once, otherwise the first."""

    if n_images <= 1 or len(candidates) <= 1:
        return [candidates[0]]
    return list(candidates)


def _proxy_configured() -> bool:
    names = ("https_proxy", "http_proxy", "all_proxy")
    return any(os.environ.get(name) or os.environ.get(name.upper()) for name in names)


def _is_network_problem(exc: BaseException) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in {403, 404, 408, 409, 425, 429, 500, 502, 503, 504}
    return isinstance(exc, (TimeoutError, urllib.error.URLError, ConnectionError, ssl.SSLError))


def _openers(use_proxy: bool):
    contexts = [ssl.create_default_context()]
    try:
        contexts.append(ssl._create_unverified_context())
    except Exception:
        pass
    for context in contexts:
        handlers: list[urllib.request.BaseHandler] = []
        if not use_proxy:
            handlers.append(urllib.request.ProxyHandler({}))
        handlers.append(urllib.request.HTTPSHandler(context=context))
        yield urllib.request.build_opener(*handlers)


def _download_routes() -> list[tuple[str, bool]]:
    """Official site first. A configured proxy is tried, then a direct connection."""

    proxy_modes = [True]
    if _proxy_configured():
        proxy_modes.append(False)
    return [(host, use_proxy) for host in (HF_OFFICIAL, HF_MIRROR) for use_proxy in proxy_modes]


def _route_label(host: str, use_proxy: bool) -> str:
    if not _proxy_configured():
        return host
    return f"{host} ({'proxy' if use_proxy else 'direct'})"


def _file_url(host: str, filename: str) -> str:
    return f"{host}/{HF_REPO}/resolve/main/{filename}"


def _modelscope_file_url(filename: str) -> str:
    return (
        "https://www.modelscope.cn/api/v1/models/"
        f"{MS_MODEL_ID}/repo?Revision=master&FilePath={filename}"
    )


def _try_modelscope_model(filename: str, destination: Path) -> bool:
    """Download a released file from ModelScope after Hugging Face cannot be reached."""

    print("huggingface.co 连不上，改从 ModelScope 下载", flush=True)
    print(MS_MODEL_PAGE, flush=True)
    print("huggingface.co is unreachable, downloading from ModelScope", flush=True)
    url = _modelscope_file_url(filename)
    proxy_modes = [True]
    if _proxy_configured():
        proxy_modes.append(False)
    last_error: BaseException | None = None
    for use_proxy in proxy_modes:
        for opener in _openers(use_proxy):
            try:
                _stream_download(url, destination, opener, RELEASED_FILES[filename])
                return True
            except Exception as exc:
                if not _is_network_problem(exc):
                    raise
                last_error = exc
    if last_error is not None:
        print(f"ModelScope 下载失败: {last_error}", flush=True)
    return False


def _probe_route(host: str, use_proxy: bool, timeout: float = 12) -> bool:
    request = urllib.request.Request(
        _file_url(host, "dehazexlv2_default.yaml"),
        headers={"User-Agent": _DOWNLOAD_UA},
    )
    for opener in _openers(use_proxy):
        try:
            with opener.open(request, timeout=timeout) as response:
                response.read(1024)
            return True
        except Exception:
            continue
    return False


def _stream_download(url: str, dest: Path, opener, minimum_size: int, timeout: float = 60) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".partial")
    request = urllib.request.Request(url, headers={"User-Agent": _DOWNLOAD_UA})
    try:
        with opener.open(request, timeout=timeout) as response, partial.open("wb") as handle:
            expected = int(response.headers.get("Content-Length") or 0)
            written = 0
            reported = 0
            while True:
                chunk = response.read(256 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
                written += len(chunk)
                if written - reported >= 16 * 1024 * 1024:
                    reported = written
                    print(f"  {written / 1024 / 1024:.0f} MB", flush=True)
        if written < minimum_size or (expected and written != expected):
            raise TimeoutError(f"incomplete download ({written} bytes, expected {expected or minimum_size})")
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    partial.replace(dest)


def _missing_file_message(path: Path, filename: str | None) -> str:
    released = filename or "dehazexlv2_RS_v0_0.pth"
    manual = (
        f"huggingface-cli download {HF_REPO} {released} --local-dir {path.parent}\n"
        "国内或 huggingface.co 不稳定时，先指定镜像再执行同一条命令：\n"
        "If huggingface.co is blocked or unstable, set the mirror and run the same command:\n"
        "  set HF_ENDPOINT=https://hf-mirror.com        # Windows\n"
        "  export HF_ENDPOINT=https://hf-mirror.com     # Linux / macOS\n"
        f"或从 ModelScope 下载：{MS_MODEL_PAGE}"
    )
    if filename is None:
        return (
            f"File not found: {path}\n"
            "这个文件名不在发布列表里，无法自动下载。发布权重可以用下面的方式获取。\n"
            "This filename is not one of the released files, so it cannot be downloaded automatically.\n"
            f"{manual}"
        )
    return (
        f"File not found: {path}\n"
        "文件不存在。可以手动下载，或在加载时打开自动下载。\n"
        "The file is missing. Download it yourself, or turn on automatic download.\n"
        f"{manual}\n"
        "自动下载：DehazeXL(download=True)，或 python infer.py --download\n"
        "Automatic download: DehazeXL(download=True), or python infer.py --download\n"
        "自动下载会先试 https://huggingface.co，连不上就改从 ModelScope 下载：\n"
        f"{MS_MODEL_PAGE}"
    )


def _repo_root(destination: Path) -> Path | None:
    current = destination.resolve()
    while True:
        if (current / ".git").exists():
            return current
        if current.parent == current:
            return None
        current = current.parent


def _try_git_lfs_pull(destination: Path) -> bool:
    """Materialize a Git LFS weight from the studio repository itself."""

    repo = _repo_root(destination)
    minimum = RELEASED_FILES.get(destination.name, 1)
    if repo is None:
        return False
    relative = destination.resolve().relative_to(repo).as_posix()
    print(f"git lfs pull {relative}", flush=True)
    try:
        completed = subprocess.run(
            ["git", "lfs", "pull", "--include", relative],
            cwd=repo,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
    except Exception as exc:
        print(f"git lfs pull did not run: {exc}", flush=True)
        return False
    tail = (completed.stderr or completed.stdout or "").strip().splitlines()
    if tail:
        print(tail[-1][:300], flush=True)
    return destination.is_file() and destination.stat().st_size >= minimum


def ensure_file(path: str | Path, download: bool = False) -> Path:
    """Return a local released file, downloading it only when requested."""

    destination = Path(path)
    minimum = RELEASED_FILES.get(destination.name, 1)
    if destination.is_file() and destination.stat().st_size >= minimum:
        return destination
    if download:
        try:
            if _try_git_lfs_pull(destination):
                return destination
        except Exception as exc:
            print(f"git lfs pull failed: {exc}", flush=True)
    filename = destination.name if destination.name in RELEASED_FILES else None
    if not download or filename is None:
        raise FileNotFoundError(_missing_file_message(destination, filename))
    routes = _download_routes()
    tried_modelscope = False
    official_routes = [route for route in routes if route[0] == HF_OFFICIAL]
    if not any(_probe_route(host, use_proxy) for host, use_proxy in official_routes):
        tried_modelscope = True
        if _try_modelscope_model(filename, destination):
            return destination
        print("ModelScope 也失败了，继续尝试 Hugging Face 镜像", flush=True)
        routes = [route for route in routes if route[0] != HF_OFFICIAL] + official_routes
    failures: list[str] = []
    for host, use_proxy in routes:
        label = _route_label(host, use_proxy)
        print(f"download {filename} from {label}", flush=True)
        route_error: BaseException | None = None
        for opener in _openers(use_proxy):
            try:
                _stream_download(
                    _file_url(host, filename),
                    destination,
                    opener,
                    RELEASED_FILES[filename],
                )
                return destination
            except Exception as exc:
                if not _is_network_problem(exc):
                    raise
                route_error = exc
        if route_error is not None:
            failures.append(f"{label}: {route_error}")
            print(f"{label} 下载失败，尝试下一种方式: {route_error}", flush=True)
            print(f"download from {label} failed, trying the next route", flush=True)
    if not tried_modelscope and _try_modelscope_model(filename, destination):
        return destination
    detail = "\n".join(failures)
    raise RuntimeError(
        f"Could not download {filename}.\n"
        "huggingface.co 和 ModelScope 都失败了。\n"
        "Both huggingface.co and ModelScope failed.\n"
        f"{_missing_file_message(destination, filename)}\n{detail}"
    )


def _cuda_index(index: int, cuda_count: int) -> torch.device:
    if cuda_count <= 0:
        raise RuntimeError(f"CUDA device {index} was requested, but no GPU is available")
    if index < 0 or index >= cuda_count:
        raise RuntimeError(f"CUDA device {index} is out of range; visible GPUs: {cuda_count}")
    return torch.device(f"cuda:{index}")


def _load_checkpoint(model: torch.nn.Module, path: Path) -> None:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        checkpoint = checkpoint["model"]
    if isinstance(checkpoint, dict):
        stripped = {}
        for key, value in checkpoint.items():
            stripped[key[7:] if key.startswith("module.") else key] = value
        checkpoint = stripped
    missing, unexpected = model.load_state_dict(checkpoint, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")


def _tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    array = tensor.detach().float().clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((array * 255.0 + 0.5).astype(np.uint8))


def _save_image(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def _save_compare(original: Image.Image, restored: Image.Image, path: Path) -> None:
    left = np.asarray(original.convert("RGB"))
    right = np.asarray(restored)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate([left, right], axis=1)).save(path)


def _image_to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.array(image.convert("RGB"), dtype=np.float32, copy=True) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)


def _array_to_tensor(array: np.ndarray) -> torch.Tensor:
    values = array
    if values.ndim == 2:
        values = np.repeat(values[..., None], 3, axis=2)
    if values.ndim != 3:
        raise ValueError(f"Expected HWC or CHW image, got shape {array.shape}")
    if values.shape[0] == 3 and values.shape[-1] != 3:
        values = np.moveaxis(values, 0, -1)
    if values.shape[-1] != 3:
        raise ValueError(f"Expected 3 channels, got shape {array.shape}")
    if np.issubdtype(values.dtype, np.integer):
        values = values.astype(np.float32) / 255.0
    else:
        values = values.astype(np.float32)
        peak = float(values.max()) if values.size else 0.0
        if peak > 1.0:
            values = values / 255.0
    return torch.from_numpy(np.ascontiguousarray(values)).permute(2, 0, 1).unsqueeze(0)


def _as_tensor(source: object) -> torch.Tensor:
    if isinstance(source, (str, Path)):
        with Image.open(source) as image:
            return _image_to_tensor(image)
    if isinstance(source, torch.Tensor):
        tensor = source.detach().float().cpu()
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
        if tensor.ndim != 4 or tensor.shape[1] not in (1, 3):
            raise ValueError(f"Expected CHW or NCHW image, got shape {tuple(source.shape)}")
        if tensor.shape[1] == 1:
            tensor = tensor.repeat(1, 3, 1, 1)
        if tensor.max() > 1:
            tensor = tensor / 255.0
        return tensor[:1]
    if isinstance(source, Image.Image):
        return _image_to_tensor(source)
    if isinstance(source, np.ndarray):
        return _array_to_tensor(source)
    raise TypeError(f"Unsupported image source: {type(source).__name__}")


class _Job:
    def __init__(self, index: int, source: object, label: str, destination: Path | None):
        self.index = index
        self.source = source
        self.label = label
        self.destination = destination


class DehazeXL:
    """Load the released weights once, then restore images by calling the object."""

    def __init__(
        self,
        weights: str | Path | None = None,
        config: str | Path | None = None,
        device: str | int | torch.device | Sequence | None = None,
        *,
        tile_batch_size: int | None = None,
        fp16: bool | None = None,
        cache_device: str | None = None,
        pin_memory: bool | None = None,
        blend_halo: bool | None = None,
        blend_power: float | None = None,
        download: bool = False,
    ):
        weight_path = Path(weights) if weights is not None else DEFAULT_WEIGHTS
        config_path = Path(config) if config is not None else DEFAULT_CONFIG
        if weight_path.suffix.lower() in {".yaml", ".yml"}:
            raise ValueError("The first argument is a .pth checkpoint. Pass the yaml with config=")
        weight_path = ensure_file(weight_path, download)
        config_path = ensure_file(config_path, download)

        loaded = _load_config(config_path)
        inference = loaded.get("inference", {})
        self.weights = weight_path
        self.config_path = config_path
        self.devices = select_devices(device)
        self.tile_batch_size = int(inference.get("tile_batch_size", 2) if tile_batch_size is None else tile_batch_size)
        self.fp16 = bool(inference.get("amp", True)) if fp16 is None else fp16
        self.cache_device = str(inference.get("cache_device", "cpu") if cache_device is None else cache_device)
        self.pin_memory = bool(inference.get("pin_memory", False)) if pin_memory is None else pin_memory
        self.blend_halo = bool(inference.get("blend_halo", True)) if blend_halo is None else blend_halo
        self.blend_power = float(inference.get("blend_power", 2.0) if blend_power is None else blend_power)
        if self.tile_batch_size <= 0:
            raise ValueError("tile_batch_size must be positive")

        network = DehazeXLv2.from_config(loaded).eval()
        _load_checkpoint(network, weight_path)
        self._network: torch.nn.Module | None = network
        self._replicas: dict[str, torch.nn.Module] = {}
        self._announced: str | None = None

    def __call__(self, source, save: bool | None = None, output: str | Path | None = None, **kwargs) -> list[Result]:
        return self.predict(source, save=save, output=output, **kwargs)

    def predict(
        self,
        source,
        save: bool | None = None,
        output: str | Path | None = None,
        compare: bool = False,
        verbose: bool = True,
    ) -> list[Result]:
        jobs = self._jobs(source, save=save, output=None if output is None else Path(output))
        devices = active_devices(self.devices, len(jobs))
        models = [self._replica(item) for item in devices]
        if verbose:
            self._announce(devices)
        total = len(jobs)
        show_device = len(devices) > 1
        if len(models) == 1:
            return [self._run(models[0], devices[0], job, compare, verbose, total, show_device) for job in jobs]
        return self._run_parallel(list(zip(models, devices)), jobs, compare, verbose, total)

    def _announce(self, devices: Sequence[torch.device]) -> None:
        if devices[0].type == "cpu":
            where = "device=cpu" if torch.cuda.is_available() else "device=cpu (no GPU)"
        elif len(devices) == 1:
            index = 0 if devices[0].index is None else devices[0].index
            where = f"device={devices[0]} ({torch.cuda.get_device_name(index)})"
            if len(self.devices) > 1:
                visible = ", ".join(str(item) for item in self.devices)
                where = f"{where}; one image uses {devices[0]} out of {visible}"
        else:
            names = ", ".join(str(item) for item in devices)
            where = f"devices={names} ({len(devices)} GPUs, one image per card)"
        fp16 = self.fp16 and devices[0].type == "cuda"
        message = (
            f"DehazeXL {self.weights.name} | {where} | "
            f"tile_batch_size={self.tile_batch_size} fp16={fp16}"
        )
        if message != self._announced:
            print(message)
            self._announced = message

    def _replica(self, device: torch.device) -> torch.nn.Module:
        key = str(device)
        cached = self._replicas.get(key)
        if cached is not None:
            return cached
        if not self._replicas:
            if self._network is None:
                raise RuntimeError("Model weights have already been released")
            model = self._network.to(device).eval()
            self._network = model
            self._replicas[key] = model
            return model
        donor = next(iter(self._replicas.values()))
        model = copy.deepcopy(donor).to(device).eval()
        self._replicas[key] = model
        return model

    def _run(
        self,
        model: torch.nn.Module,
        device: torch.device,
        job: _Job,
        compare: bool,
        verbose: bool,
        total: int,
        show_device: bool,
    ) -> Result:
        started = time.perf_counter()
        original = _as_tensor(job.source)
        fp16 = self.fp16 and device.type == "cuda"
        cache_device = self.cache_device if device.type == "cuda" else "cpu"
        pin_memory = self.pin_memory and device.type == "cuda"
        with torch.inference_mode():
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):
                output = model(
                    original,
                    tile_batch_size=self.tile_batch_size,
                    cache_device=cache_device,
                    output_device="cpu",
                    pin_memory=pin_memory,
                    blend_halo=self.blend_halo,
                    blend_power=self.blend_power,
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        image = _tensor_to_image(output)
        path = job.destination
        if path is not None:
            _save_image(image, path)
            if compare:
                compare_path = path.with_name(f"{path.stem}_compare.png")
                _save_compare(_tensor_to_image(original), image, compare_path)
        elapsed = time.perf_counter() - started
        if verbose:
            width, height = image.size
            target = path if path is not None else "memory"
            located = f" on {device}" if show_device else ""
            print(f"[{job.index + 1}/{total}] {job.label} {width}x{height} -> {target}{located} ({elapsed:.1f}s)")
        return Result(image=image, source=job.label, elapsed=elapsed, path=path)

    def _run_parallel(
        self,
        workers: list[tuple[torch.nn.Module, torch.device]],
        jobs: list[_Job],
        compare: bool,
        verbose: bool,
        total: int,
    ) -> list[Result]:
        buckets: list[list[_Job]] = [[] for _ in workers]
        for index, job in enumerate(jobs):
            buckets[index % len(workers)].append(job)
        results: list[Result | None] = [None] * len(jobs)
        errors: list[BaseException] = []
        lock = threading.Lock()

        def worker(model: torch.nn.Module, device: torch.device, assigned: list[_Job]) -> None:
            try:
                if device.type == "cuda":
                    torch.cuda.set_device(device)
                for job in assigned:
                    result = self._run(model, device, job, compare, verbose, total, show_device=True)
                    with lock:
                        results[job.index] = result
            except BaseException as exc:  # noqa: BLE001 - re-raised on the main thread
                with lock:
                    errors.append(exc)

        threads = [
            threading.Thread(target=worker, args=(model, device, assigned), daemon=True)
            for (model, device), assigned in zip(workers, buckets)
            if assigned
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            raise errors[0]
        if any(item is None for item in results):
            raise RuntimeError("Inference missed an image")
        return [item for item in results if item is not None]

    def _jobs(self, source, save: bool | None, output: Path | None) -> list[_Job]:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if path.is_dir():
                files = sorted(item for item in path.rglob("*") if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS)
                if not files:
                    raise FileNotFoundError(f"No images found in {path}")
                return self._file_jobs(files, root=path, save=True if save is None else save, output=output)
            if path.is_file():
                if path.suffix.lower() not in IMAGE_EXTENSIONS:
                    raise ValueError(f"Unsupported image type: {path}")
                return self._file_jobs([path], root=None, save=True if save is None else save, output=output)
            raise FileNotFoundError(f"Input not found: {path}")

        if isinstance(source, (list, tuple)):
            if not source:
                raise ValueError("Input list is empty")
            if all(isinstance(item, (str, Path)) for item in source):
                files = [Path(item) for item in source]
                missing = [item for item in files if not item.is_file()]
                if missing:
                    raise FileNotFoundError(f"Input not found: {missing[0]}")
                return self._file_jobs(files, root=None, save=True if save is None else save, output=output)
            items = list(source)
        elif isinstance(source, torch.Tensor) and source.ndim == 4 and source.shape[0] > 1:
            items = [source[index] for index in range(source.shape[0])]
        else:
            items = [source]

        write = False if save is None else save
        jobs = []
        for index, item in enumerate(items):
            destination = None
            if write:
                root = output if output is not None else Path("outputs")
                if len(items) == 1 and root.suffix:
                    destination = root
                else:
                    if root.suffix:
                        raise ValueError("output must be a directory when restoring more than one image")
                    destination = root / f"{index:03d}.png"
            label = f"image[{index}]"
            jobs.append(_Job(index, item, label, destination))
        return jobs

    def _file_jobs(self, files: list[Path], root: Path | None, save: bool, output: Path | None) -> list[_Job]:
        if not save:
            return [_Job(index, path, path.name, None) for index, path in enumerate(files)]
        destination_root = output if output is not None else Path("outputs")
        if root is not None and destination_root.suffix:
            raise ValueError("output must be a directory when input is a directory")
        jobs = []
        seen: dict[str, int] = {}
        for index, path in enumerate(files):
            if root is not None:
                relative = path.relative_to(root).with_suffix(".png")
                destination = destination_root / relative
            elif len(files) == 1 and destination_root.suffix:
                destination = destination_root
            else:
                folder = destination_root if not destination_root.suffix else destination_root.parent
                name = path.stem + ".png"
                seen[name] = seen.get(name, 0) + 1
                if seen[name] > 1:
                    name = f"{path.stem}_{seen[name]}.png"
                destination = folder / name
            jobs.append(_Job(index, path, path.name, destination))
        return jobs


def predict(source, weights: str | Path | None = None, device=None, output: str | Path | None = None, **kwargs) -> list[Result]:
    """Restore images without keeping the model. Prefer ``DehazeXL`` for more than one call."""

    model_keys = (
        "config",
        "download",
        "tile_batch_size",
        "fp16",
        "cache_device",
        "pin_memory",
        "blend_halo",
        "blend_power",
    )
    call_keys = ("save", "compare", "verbose")
    model_args = {key: kwargs.pop(key) for key in model_keys if key in kwargs}
    call_args = {key: kwargs.pop(key) for key in call_keys if key in kwargs}
    if kwargs:
        unknown = ", ".join(sorted(kwargs))
        raise TypeError(f"Unexpected argument: {unknown}")
    if output is not None:
        call_args["output"] = output
    return DehazeXL(weights, device=device, **model_args).predict(source, **call_args)
