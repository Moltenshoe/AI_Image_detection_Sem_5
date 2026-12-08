"""Active RGB feature extraction API: the approved PiD representation only."""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Union

import numpy as np
import torch

from .branch_b_nqp import compute_pid_residual

SUPPORTED_BRANCHES = ("pid",)


class RGBPipeline:
    """Extract the exact PiD residual from a canonical RGB image."""

    def __init__(self, branches: Optional[Sequence[str]] = None) -> None:
        selected = ("pid",) if branches is None else tuple(branches)
        invalid = [name for name in selected if name != "pid"]
        if invalid:
            raise ValueError(f"Lab and other legacy RGB branches are not active: {invalid}")
        self.branches = selected

    def extract(self, image: Union[torch.Tensor, np.ndarray], sample_id: Optional[Union[str, int]] = None,
                s: float = 0.2) -> Dict[str, torch.Tensor]:
        feature = compute_pid_residual(image, s=s, sample_id=sample_id)
        return {"pid_map": feature}
