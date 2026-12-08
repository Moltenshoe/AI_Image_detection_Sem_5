"""Shared Resource Safety, Atomic I/O, and Preflight Checks for All Pipelines.

Provides:
- System RAM, process RSS, disk space, and CUDA VRAM monitoring (`psutil` + PyTorch)
- Conservative CPU thread configuration (default max 4 threads)
- Atomic file writes (`.tmp` + `os.replace`) for JSON, Parquet, and PyTorch checkpoints
- Dependency, dataset/manifest, disk-space, write-permission, and local pretrained weight preflight
- Standardized prediction schema validation for late-fusion compatibility
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import psutil
import torch

REPO_ROOT: str = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

PREDICTION_COLUMNS: Tuple[str, ...] = (
    "sample_idx",
    "image_id",
    "split",
    "label_a",
    "label_b",
    "generator_name",
    "raw_score",
)

# Known Torchvision MobileNetV3 weight filenames cached in torch hub
KNOWN_TORCHVISION_WEIGHT_FILES: Dict[str, str] = {
    "mobilenet_v3_large": "mobilenet_v3_large-5c1a4163.pth",
    "mobilenet_v3_small": "mobilenet_v3_small-047dcff4.pth",
}


class ResourceLimitError(RuntimeError):
    """Raised when RAM, VRAM, or disk safety thresholds are exceeded."""


@dataclass
class ResourceSafetyPolicy:
    """Configurable hardware safety thresholds for 16 GB RAM / 4 GB VRAM systems."""

    min_available_ram_gb: float = 4.0
    max_process_ram_gb: float = 8.0
    max_vram_fraction: float = 0.88
    min_free_disk_gb: float = 2.0
    max_cpu_threads: int = 4


def resolve_repo_path(path: str) -> str:
    """Resolve a path relative to REPO_ROOT if it is not already absolute."""
    if os.path.isabs(path):
        return os.path.normpath(path)
    return os.path.normpath(os.path.join(REPO_ROOT, path))


def configure_cpu_threads(max_threads: int = 4) -> int:
    """Enforce conservative CPU thread limits across BLAS/OpenMP/PyTorch."""
    n = max(1, int(max_threads))
    for env_var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[env_var] = str(n)
    torch.set_num_threads(n)
    return n


def atomic_write_json(data: Any, path: str) -> str:
    """Atomically serialize JSON to `path` via temp file + os.replace."""
    abs_path = os.path.abspath(path)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    tmp_path = f"{abs_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, abs_path)
    return abs_path


def atomic_torch_save(payload: Any, path: str) -> str:
    """Atomically save a PyTorch checkpoint to `path` via temp file + os.replace."""
    abs_path = os.path.abspath(path)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    tmp_path = f"{abs_path}.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, abs_path)
    return abs_path


def atomic_write_parquet(df: pd.DataFrame, path: str) -> str:
    """Atomically write a DataFrame to Parquet via PyArrow + os.replace."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    abs_path = os.path.abspath(path)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    tmp_path = f"{abs_path}.tmp"
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, tmp_path, compression="snappy")
    os.replace(tmp_path, abs_path)
    return abs_path


class MemoryGuard:
    """Monitors system RAM, process RSS, and CUDA VRAM against a safety policy."""

    def __init__(self, policy: Optional[ResourceSafetyPolicy] = None) -> None:
        self.policy = policy or ResourceSafetyPolicy()
        self._proc = psutil.Process(os.getpid())

    def snapshot(self, device: Optional[torch.device] = None) -> Dict[str, Any]:
        vm = psutil.virtual_memory()
        rss_mb = self._proc.memory_info().rss / (1024.0 ** 2)
        snap: Dict[str, Any] = {
            "sys_available_ram_mb": round(vm.available / (1024.0 ** 2), 2),
            "sys_total_ram_mb": round(vm.total / (1024.0 ** 2), 2),
            "sys_ram_percent_used": float(vm.percent),
            "process_rss_mb": round(rss_mb, 2),
        }
        if device is not None and device.type == "cuda" and torch.cuda.is_available():
            idx = device.index if device.index is not None else torch.cuda.current_device()
            total_vram = torch.cuda.get_device_properties(idx).total_memory / (1024.0 ** 2)
            free_b, tot_b = torch.cuda.mem_get_info(idx)
            snap.update(
                {
                    "cuda_device": torch.cuda.get_device_name(idx),
                    "cuda_total_vram_mb": round(total_vram, 2),
                    "cuda_free_vram_mb": round(free_b / (1024.0 ** 2), 2),
                    "cuda_used_vram_mb": round((tot_b - free_b) / (1024.0 ** 2), 2),
                    "cuda_allocated_mb": round(torch.cuda.memory_allocated(idx) / (1024.0 ** 2), 2),
                    "cuda_reserved_mb": round(torch.cuda.memory_reserved(idx) / (1024.0 ** 2), 2),
                    "cuda_max_allocated_mb": round(torch.cuda.max_memory_allocated(idx) / (1024.0 ** 2), 2),
                    "cuda_max_reserved_mb": round(torch.cuda.max_memory_reserved(idx) / (1024.0 ** 2), 2),
                }
            )
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=2,
                ).strip()
                if out:
                    first = out.splitlines()[0].split(",")
                    if len(first) >= 3:
                        snap["nvml_gpu_mem_used_mb"] = float(first[0].strip())
                        snap["nvml_gpu_mem_total_mb"] = float(first[1].strip())
                        snap["nvml_gpu_util_pct"] = float(first[2].strip())
            except Exception:
                pass
        try:
            swap = psutil.swap_memory()
            snap["sys_swap_used_mb"] = round(swap.used / (1024.0 ** 2), 2)
            snap["sys_swap_percent_used"] = float(swap.percent)
        except Exception:
            pass
        try:
            snap["system_cpu_percent"] = float(psutil.cpu_percent(interval=None))
            snap["process_cpu_percent"] = float(self._proc.cpu_percent(interval=None))
        except Exception:
            pass
        try:
            disk = shutil.disk_usage(REPO_ROOT)
            snap["disk_free_gb"] = round(disk.free / (1024.0 ** 3), 2)
            snap["disk_used_percent"] = round(100.0 * disk.used / disk.total, 2)
        except Exception:
            pass
        return snap

    def check_ram(self, stage: str = "runtime") -> Dict[str, Any]:
        snap = self.snapshot()
        avail_gb = snap["sys_available_ram_mb"] / 1024.0
        proc_gb = snap["process_rss_mb"] / 1024.0

        # Account for actual total RAM on smaller/constrained hosts
        effective_min_avail = min(
            self.policy.min_available_ram_gb,
            max(0.5, (snap["sys_total_ram_mb"] / 1024.0) * 0.25),
        )
        if self.policy.min_available_ram_gb > 0 and avail_gb < effective_min_avail:
            raise ResourceLimitError(
                f"System available RAM ({avail_gb:.2f} GB) fell below safety threshold "
                f"({effective_min_avail:.2f} GB) during '{stage}'."
            )
        if self.policy.max_process_ram_gb > 0 and proc_gb > self.policy.max_process_ram_gb:
            raise ResourceLimitError(
                f"Process RSS ({proc_gb:.2f} GB) exceeded safety ceiling "
                f"({self.policy.max_process_ram_gb:.2f} GB) during '{stage}'."
            )
        return snap

    def check_vram(self, device: Optional[torch.device], stage: str = "runtime") -> Optional[Dict[str, Any]]:
        if device is None or device.type != "cuda" or not torch.cuda.is_available():
            return None
        snap = self.snapshot(device=device)
        total_mb = snap.get("cuda_total_vram_mb", 0.0)
        alloc_mb = snap.get("cuda_allocated_mb", 0.0)
        if total_mb > 0 and (alloc_mb / total_mb) > self.policy.max_vram_fraction:
            raise ResourceLimitError(
                f"CUDA allocated VRAM ({alloc_mb:.1f} MB / {total_mb:.1f} MB) exceeded "
                f"{self.policy.max_vram_fraction * 100:.0f}% safety limit during '{stage}'."
            )
        return snap

    @staticmethod
    def release(device: Optional[torch.device] = None) -> None:
        gc.collect()
        if device is not None and device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()


def check_python_dependencies(packages: Iterable[str]) -> Dict[str, str]:
    """Verify all required Python packages are importable; raise ImportError listing all missing."""
    versions: Dict[str, str] = {}
    missing: List[str] = []
    for pkg in packages:
        try:
            mod = __import__(pkg)
            versions[pkg] = str(getattr(mod, "__version__", "installed"))
        except ImportError:
            missing.append(pkg)
    if missing:
        raise ImportError(
            f"Missing required Python dependencies: {', '.join(missing)}. "
            f"Install them into the active environment before starting training."
        )
    return versions


def check_disk_space(path: str, min_free_gb: float = 2.0) -> float:
    """Verify at least `min_free_gb` free disk space at `path` (or its existing parent)."""
    probe = os.path.abspath(path)
    while not os.path.exists(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    usage = shutil.disk_usage(probe)
    free_gb = usage.free / (1024.0 ** 3)
    if free_gb < float(min_free_gb):
        raise ResourceLimitError(
            f"Insufficient free disk space at '{probe}': {free_gb:.2f} GB available, "
            f"minimum required is {min_free_gb:.2f} GB."
        )
    return round(free_gb, 2)


def check_writable_dir(path: str) -> str:
    """Ensure `path` exists and is writable."""
    abs_dir = os.path.abspath(path)
    os.makedirs(abs_dir, exist_ok=True)
    probe_file = os.path.join(abs_dir, f".write_probe_{os.getpid()}.tmp")
    try:
        with open(probe_file, "w", encoding="utf-8") as f:
            f.write("ok")
    finally:
        if os.path.exists(probe_file):
            os.remove(probe_file)
    return abs_dir


def check_local_torchvision_weights(backbone_names: Sequence[str]) -> Dict[str, str]:
    """Verify required pretrained Torchvision weights exist in the local torch hub cache."""
    hub_dir = torch.hub.get_dir()
    ckpt_dir = os.path.join(hub_dir, "checkpoints")
    found: Dict[str, str] = {}
    missing: List[str] = []
    for name in backbone_names:
        fname = KNOWN_TORCHVISION_WEIGHT_FILES.get(name)
        if fname is None:
            raise ValueError(f"Unknown Torchvision backbone '{name}' in weight check.")
        full_path = os.path.join(ckpt_dir, fname)
        if not os.path.isfile(full_path):
            missing.append(f"{name} ({full_path})")
        else:
            found[name] = full_path
    if missing:
        raise FileNotFoundError(
            "Required pretrained Torchvision weights are not cached locally (refusing to "
            f"download unexpectedly during training): {', '.join(missing)}"
        )
    return found


def validate_prediction_dataframe(
    df: pd.DataFrame,
    expected_split: str,
    expected_count: Optional[int] = None,
) -> pd.DataFrame:
    """Validate standardized prediction DataFrame for late-fusion compatibility."""
    missing = [c for c in PREDICTION_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Prediction DataFrame missing required columns: {missing}")

    out = df[list(PREDICTION_COLUMNS)].copy()
    if expected_count is not None and len(out) != int(expected_count):
        raise ValueError(
            f"Prediction row count mismatch: expected {expected_count}, got {len(out)}."
        )
    if out["sample_idx"].duplicated().any():
        raise ValueError("Duplicate sample_idx values detected in predictions.")
    if out["image_id"].duplicated().any():
        raise ValueError("Duplicate image_id values detected in predictions.")

    splits = set(out["split"].astype(str).unique())
    if splits != {expected_split}:
        raise ValueError(
            f"Prediction split mismatch: expected {{{expected_split!r}}}, got {splits}."
        )

    labels = set(out["label_a"].astype(int).unique())
    if not labels.issubset({0, 1}):
        raise ValueError(f"Invalid label_a values in predictions: {labels}")

    scores = out["raw_score"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(scores)):
        raise ValueError("Non-finite (NaN/Inf) values detected in raw_score predictions.")

    return out
