"""Shared GPU runtime configuration, lossless CUDA helpers, and variant naming.

Centralises the NVIDIA GPU optimisations used across denoising (``src.denoising``) and
classification (``src.classification``) pipelines:

* TF32 matmul/cuDNN tensor cores and ``cudnn.benchmark`` (lossless speedup on Ampere/Ada/Blackwell),
* fused CUDA ``Adam`` / ``AdamW`` optimisers,
* safe ``torch.compile`` wrapping and unwrapping so saved ``state_dict`` keys stay clean,
* RAM-aware ``auto_num_workers`` so low-RAM hosts (e.g. WSL2) never thrash swap,
* unified ``variant_key`` incorporating :class:`src.audio.AudioPreprocessor` tags and a content
  digest of each denoiser checkpoint.
"""

from __future__ import annotations

import hashlib
import importlib.util
import logging
import os
import shutil
import warnings
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn

from src.audio import AudioNormalizer

log = logging.getLogger(__name__)


def configure_torch_gpu(
    device: torch.device | str | None = None,
    *,
    tf32: bool = True,
    cudnn_benchmark: bool = True,
) -> torch.device:
    """Enable lossless CUDA fast paths (TF32 tensor cores, cuDNN autotuning) and return device."""
    resolved = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    if resolved.type == "cuda" and torch.cuda.is_available():
        if tf32:
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = cudnn_benchmark
    return resolved


def available_host_ram_gb() -> float | None:
    """Best-effort host RAM (total GiB) on Linux, or ``None`` if unavailable."""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return int(parts[1]) / (1024 * 1024)
    return None


def auto_num_workers(preferred: int = 4, min_ram_gb_per_worker: float = 2.0) -> int:
    """Choose a DataLoader worker count that fits host RAM and CPU cores without swap thrashing."""
    if preferred <= 0:
        return 0
    cpus = os.cpu_count() or 1
    if cpus <= 2:
        return 0
    ram_gb = available_host_ram_gb()
    if ram_gb is not None:
        # Reserve at least 3 GiB for the main process, Python runtime and OS buffers.
        budget = max(0, int((ram_gb - 3.0) // min_ram_gb_per_worker))
        return min(preferred, max(0, cpus - 1), budget)
    return min(preferred, max(0, cpus - 1))


def free_vram_bytes(device: torch.device | str) -> int:
    """Currently free CUDA memory in bytes on ``device`` (0 on CPU)."""
    resolved = torch.device(device)
    if resolved.type != "cuda" or not torch.cuda.is_available():
        return 0
    free_bytes, _ = torch.cuda.mem_get_info(resolved)
    return int(free_bytes)


def make_adamw(
    params: Iterable[Any],
    *,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    device: torch.device | str | None = None,
) -> torch.optim.AdamW:
    """``AdamW`` using PyTorch's fused CUDA kernel whenever running on GPU."""
    use_fused = (
        torch.device(device).type == "cuda" if device is not None else torch.cuda.is_available()
    )
    if use_fused:
        try:
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=True)
        except (RuntimeError, TypeError):
            pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def make_adam(
    params: Iterable[Any],
    *,
    lr: float = 1e-3,
    device: torch.device | str | None = None,
) -> torch.optim.Adam:
    """``Adam`` using PyTorch's fused CUDA kernel whenever running on GPU."""
    use_fused = (
        torch.device(device).type == "cuda" if device is not None else torch.cuda.is_available()
    )
    if use_fused:
        try:
            return torch.optim.Adam(params, lr=lr, fused=True)
        except (RuntimeError, TypeError):
            pass
    return torch.optim.Adam(params, lr=lr)


def unwrap_compiled(model: nn.Module) -> nn.Module:
    """Return the underlying ``nn.Module`` when ``model`` was wrapped by ``torch.compile``."""
    return cast(nn.Module, getattr(model, "_orig_mod", model))


_CPP_WARNED = False


def _allow_eager_fallback_without_cpp_compiler() -> None:
    """On Windows without MSVC (``cl``), let graphs that need C++ codegen run in eager mode.

    Triton compiles the CUDA kernels, but any CPU op inside a graph (e.g. a ``.cpu()`` /
    ``.item()`` in BEATs fine-tuning) makes Inductor call the C++ compiler, which raises on
    the first forward pass. ``suppress_errors`` falls back to eager for just those graphs.
    """
    global _CPP_WARNED
    if os.name != "nt" or shutil.which(os.environ.get("CXX", "cl")) is not None:
        return
    import torch._dynamo

    torch._dynamo.config.suppress_errors = True  # noqa: SLF001
    # The expected fallbacks would otherwise print long "WON'T CONVERT" tracebacks.
    torch._logging.set_logs(dynamo=logging.ERROR, inductor=logging.ERROR)  # noqa: SLF001
    if not _CPP_WARNED:
        warnings.warn(
            "No C++ compiler (MSVC cl) found; graphs that need it will run in eager mode.",
            RuntimeWarning,
            stacklevel=3,
        )
        _CPP_WARNED = True


_TRITON_WARNED = False


def maybe_compile(
    model: nn.Module,
    *,
    enabled: bool = True,
    dynamic: bool = False,
    mode: str = "default",
) -> nn.Module:
    """Compile ``model`` on CUDA with TorchInductor, falling back gracefully on CPU/errors."""
    global _TRITON_WARNED
    if not enabled:
        return model
    try:
        param = next(model.parameters())
    except StopIteration:
        return model
    if param.device.type != "cuda":
        return model
    if importlib.util.find_spec("triton") is None:
        # torch.compile is lazy: without Triton (e.g. on Windows) it only fails on the first
        # forward pass, so check up front and stay in eager mode.
        if not _TRITON_WARNED:
            warnings.warn(
                "Triton is not installed; torch.compile disabled, continuing in eager mode.",
                RuntimeWarning,
                stacklevel=2,
            )
            _TRITON_WARNED = True
        return model
    _allow_eager_fallback_without_cpp_compiler()
    try:
        compiled = torch.compile(model, dynamic=dynamic, mode=mode)
        return cast(nn.Module, compiled)
    except Exception as exc:  # pragma: no cover - defensive fallback for missing Triton/compiler
        warnings.warn(
            f"torch.compile unavailable ({exc}); continuing in eager mode.",
            RuntimeWarning,
            stacklevel=2,
        )
        return model


def variant_key(
    run: str | None,
    models_dir: Path,
    preprocessor: AudioNormalizer | None = None,
) -> str:
    """Canonical cache / output folder name for an audio variant.

    * ``run=None`` without preprocessor -> ``"raw"`` (legacy compatibility),
    * ``run=None`` with preprocessor -> ``f"raw_{preprocessor.cache_tag}"``
      (e.g. :func:`src.audio.default_preprocessor` with ``_nolim``),
    * ``run="cmgan"`` -> ``f"cmgan_{digest}"`` where ``digest`` is the start of the SHA-256 of
      ``best.pt`` (+ ``f"_{preprocessor.cache_tag}"``, unless ``run`` already ends with that tag,
      see :func:`denoiser_run` — pass the denoiser's own preprocessor such as
      :func:`src.audio.denoising_preprocessor` so the tag is not doubled).

    The digest depends only on the file's content, so the same denoiser copied to another
    machine gives the same key.
    """
    base = "raw" if run is None else f"{run}_{file_digest(models_dir / run / 'best.pt')}"
    return _with_tag(base, run, preprocessor)


def legacy_variant_key(
    run: str, models_dir: Path, preprocessor: AudioNormalizer | None = None
) -> str:
    """The key :func:`variant_key` gave before digests: size and modification time of ``best.pt``.

    The modification time changes when a file is copied, so the same denoiser had different
    keys on different machines; see :func:`migrate_variant_folders`.
    """
    stat = (models_dir / run / "best.pt").stat()
    return _with_tag(f"{run}_{stat.st_size}_{stat.st_mtime_ns // 10**9}", run, preprocessor)


def _with_tag(base: str, run: str | None, preprocessor: AudioNormalizer | None) -> str:
    if preprocessor is None or (run is not None and run.endswith(f"_{preprocessor.cache_tag}")):
        # A denoiser run trained on preprocessed audio already carries the tag in its name.
        return base
    return f"{base}_{preprocessor.cache_tag}"


def file_digest(path: Path, length: int = 12) -> str:
    """First ``length`` hex characters of the SHA-256 of ``path`` (cached per size and mtime)."""
    stat = path.stat()
    return _sha256(str(path.resolve()), stat.st_size, stat.st_mtime_ns)[:length]


@lru_cache(maxsize=64)
def _sha256(path: str, size: int, mtime_ns: int) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def migrate_variant_folders(old_key: str, new_key: str, roots: Iterable[Path]) -> list[Path]:
    """Rename folders named ``old_key`` or ``old_key_*`` (up to two levels below each root).

    Used once per denoiser to move results and caches from the size/mtime key to the digest
    key. A folder is not renamed when the target already exists. Returns the new paths.
    """
    if old_key == new_key:
        return []
    renamed: list[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        for pattern in (f"*/{old_key}*", f"*/*/{old_key}*"):
            for path in sorted(root.glob(pattern)):
                rest = path.name[len(old_key) :]
                if not path.is_dir() or (rest and not rest.startswith("_")):
                    continue
                target = path.with_name(new_key + rest)
                if target.exists():
                    log.warning("Not renaming %s: %s already exists", path, target.name)
                    continue
                path.rename(target)
                renamed.append(target)
    return renamed


def denoiser_run(model: str, preprocessor: AudioNormalizer | None = None) -> str:
    """Name of the ``models/`` folder of denoiser ``model`` trained on ``preprocessor`` output.

    ``denoiser_run("wave-u-net", pre)`` -> ``f"wave_u_net_{pre.cache_tag}"``; without a
    preprocessor the plain model name (legacy runs trained on raw audio).
    """
    base = model.replace("-", "_")
    return f"{base}_{preprocessor.cache_tag}" if preprocessor is not None else base
