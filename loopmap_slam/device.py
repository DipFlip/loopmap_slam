"""Cross-platform accelerator detection and device runtime helpers (CUDA, ROCm, XPU, Apple MPS/MLX, CPU)."""

from __future__ import annotations

import importlib.util
import platform
import sys

import torch


def _is_xpu_available() -> bool:
    xpu = getattr(torch, "xpu", None)
    return bool(xpu is not None and xpu.is_available())


def _is_mps_available() -> bool:
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def _is_mlx_available() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64" and importlib.util.find_spec("mlx") is not None


def resolve_device(device: str = "auto") -> str:
    """Resolve ``"auto"`` to the best available backend (cuda -> xpu -> mps -> cpu) or normalize an explicit device."""
    dev = (device or "auto").strip().lower()
    if dev != "auto":
        return dev
    if torch.cuda.is_available():
        return "cuda"
    if _is_xpu_available():
        return "xpu"
    if _is_mps_available():
        return "mps"
    if _is_mlx_available():
        return "mlx"
    return "cpu"


def sync_device(device: str) -> None:
    """Wait for queued accelerator kernels on ``device`` to finish."""
    dev = device.strip().lower()
    if dev.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif dev.startswith("xpu") and _is_xpu_available():
        torch.xpu.synchronize()
    elif dev == "mps" and _is_mps_available():
        torch.mps.synchronize()


def empty_device_cache(device: str) -> None:
    """Release unused cached accelerator blocks on ``device``."""
    dev = device.strip().lower()
    if dev.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif dev.startswith("xpu") and _is_xpu_available():
        torch.xpu.empty_cache()
    elif dev == "mps" and _is_mps_available():
        torch.mps.empty_cache()
    elif dev == "mlx":
        try:
            import mlx.core as mx

            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
                mx.metal.clear_cache()
        except Exception:
            pass


def reset_peak_memory(device: str) -> None:
    """Reset peak memory counters on ``device`` when supported."""
    dev = device.strip().lower()
    if dev.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    elif dev.startswith("xpu") and _is_xpu_available():
        torch.xpu.reset_peak_memory_stats()
    elif dev == "mlx":
        try:
            import mlx.core as mx

            if hasattr(mx, "reset_peak_memory"):
                mx.reset_peak_memory()
            elif hasattr(mx, "metal") and hasattr(mx.metal, "reset_peak_memory"):
                mx.metal.reset_peak_memory()
        except Exception:
            pass


def peak_memory_gib(device: str) -> tuple[float, float]:
    """Return ``(peak_allocated_gib, peak_reserved_gib)`` for ``device``."""
    dev = device.strip().lower()
    gib = float(1024**3)
    if dev.startswith("cuda") and torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / gib, torch.cuda.max_memory_reserved() / gib
    if dev.startswith("xpu") and _is_xpu_available():
        return torch.xpu.max_memory_allocated() / gib, torch.xpu.max_memory_reserved() / gib
    if dev == "mps" and _is_mps_available():
        alloc = float(torch.mps.current_allocated_memory()) / gib
        driver = float(torch.mps.driver_allocated_memory()) / gib if hasattr(torch.mps, "driver_allocated_memory") else alloc
        return alloc, driver
    if dev == "mlx":
        try:
            import mlx.core as mx

            get_peak = getattr(mx, "get_peak_memory", None) or getattr(getattr(mx, "metal", None), "get_peak_memory", None)
            get_active = getattr(mx, "get_active_memory", None) or getattr(getattr(mx, "metal", None), "get_active_memory", None)
            pk = float(get_peak()) / gib if get_peak is not None else 0.0
            act = float(get_active()) / gib if get_active is not None else pk
            return pk, max(pk, act)
        except Exception:
            return 0.0, 0.0
    return 0.0, 0.0


def device_label(device: str) -> str:
    """Return a concise human-readable accelerator name."""
    dev = device.strip().lower()
    if dev.startswith("cuda") and torch.cuda.is_available():
        idx = int(dev.split(":")[1]) if ":" in dev else torch.cuda.current_device()
        return f"{torch.cuda.get_device_name(idx)} ({dev})"
    if dev.startswith("xpu") and _is_xpu_available():
        idx = int(dev.split(":")[1]) if ":" in dev else torch.xpu.current_device()
        return f"{torch.xpu.get_device_name(idx)} ({dev})"
    if dev == "mps":
        return f"Apple Silicon MPS ({platform.machine()})"
    if dev == "mlx":
        return f"Apple Silicon MLX ({platform.machine()})"
    return f"CPU ({platform.processor() or platform.machine()})"
