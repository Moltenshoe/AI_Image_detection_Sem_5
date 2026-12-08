"""Active Block 2 RGB input pipeline: independent RGB and RGB+PiD inputs.

Historical Lab/NQP modules remain importable by their explicit subpackages;
the active datasets and registry use PiD only.
"""

from .branch_b_nqp import (
    compute_branch_b_residual,
    compute_nqp_residual,
    compute_pid_residual,
    run_nqp_pilot,
)
from .dataset import RGBDataset
from .input_contract import CHANNEL_ORDERS, INPUT_CHANNELS, resolve_input_kind
from .pid_cache import PiDCacheError, PiDZarrCache, build_pid_cache_from_dataset, check_cache_storage
from .pipeline import RGBPipeline

__all__ = [
    "RGBPipeline",
    "RGBDataset",
    "compute_branch_b_residual",
    "compute_pid_residual",
    "INPUT_CHANNELS",
    "CHANNEL_ORDERS",
    "resolve_input_kind",
    "PiDCacheError",
    "PiDZarrCache",
    "build_pid_cache_from_dataset",
    "check_cache_storage",
]

