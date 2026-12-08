"""Deprecated compatibility entry point for PiD-only cache preflight/building.

Use ``python -m src.rgb.pid_cache preflight`` or ``build``. The legacy generic
materializer no longer has any Lab/NQP feature-selection path.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

from .pid_cache import PiDCacheError, build_pid_cache_from_dataset, check_cache_storage, estimate_cache_bytes


def materialize_rgb_representations(*, branches: Sequence[str] = ("pid",), dataset: Any = None,
                                     output_path: Optional[str] = None, **kwargs: Any) -> Dict[str, Any]:
    if tuple(branches) != ("pid",):
        raise PiDCacheError("Only PiD caching is active; Lab and NQP caches are disabled.")
    if dataset is None or output_path is None:
        raise ValueError("Pass a full train/validation dataset and output_path; this entry point does not infer datasets.")
    return build_pid_cache_from_dataset(dataset, output_path)
