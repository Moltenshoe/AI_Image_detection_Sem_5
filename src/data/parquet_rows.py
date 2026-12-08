"""Per-row Parquet readers with a decoded row-group cache and a block-shuffled sampler.

Fixes read amplification where every per-image access re-read an entire Parquet
row group (~500 rows / ~85 MB) to extract a single image (measured 63.6 ms/img
vs ~0.55 ms/img amortized). All per-sample read paths must route through
`read_row_value`; shuffled training loaders should use `group_shuffled_sampler`
so consecutive indices share a row group and the cache actually hits.
"""

from __future__ import annotations

from typing import Any, Hashable, Iterator, List, Optional, Sequence

import torch
from torch.utils.data import Sampler

# (id(pf), rg_idx, column) -> (pf, arrow column). The pf ref is kept so id() cannot
# be reused by a different ParquetFile while the entry is cached.
# ponytail: 2-entry cache (not a real LRU); evicts all on overflow. ~170 MB/worker.
_CACHE: dict = {}
_MAX_CACHED_COLUMNS = 2


def read_row_value(pf: Any, rg_idx: int, column: str, row_in_rg: int) -> Any:
    """Return one row's value (bytes for binary columns, dict for struct columns)."""
    key = (id(pf), rg_idx, column)
    hit = _CACHE.get(key)
    if hit is None:
        if len(_CACHE) >= _MAX_CACHED_COLUMNS:
            _CACHE.clear()
        col = pf.read_row_group(rg_idx, columns=[column]).column(column)
        _CACHE[key] = (pf, col)
        hit = _CACHE[key]
    return hit[1][row_in_rg].as_py()


class GroupShuffledSampler(Sampler[int]):
    """Shuffles sample order within Parquet row-group blocks.

    Epoch order differs from a global shuffle, but the sample *set* per epoch is
    identical and batches stay label-mixed because row groups are label-mixed.
    Draws from the global torch RNG, so `set_seed()` and checkpoint RNG restore
    keep runs deterministic and resumable like DataLoader's default shuffle.
    """

    def __init__(self, keys: Sequence[Hashable]) -> None:
        if not len(keys):
            raise ValueError("GroupShuffledSampler requires at least one sample.")
        self.keys: List[Hashable] = list(keys)

    def __iter__(self) -> Iterator[int]:
        blocks: dict = {}
        for i, k in enumerate(self.keys):
            blocks.setdefault(k, []).append(i)
        block_list = list(blocks.values())
        for b in torch.randperm(len(block_list)).tolist():
            rows = block_list[b]
            for p in torch.randperm(len(rows)).tolist():
                yield rows[p]

    def __len__(self) -> int:
        return len(self.keys)


def group_keys_for_dataset(dataset: Any) -> List[Hashable]:
    """Per-sample (file_idx, rg_idx) keys from any project Parquet-backed dataset."""
    inner = dataset
    remap: Optional[List[int]] = None
    while True:
        if hasattr(inner, "indices") and hasattr(inner, "dataset"):  # torch.utils.data.Subset
            idxs = list(inner.indices)
            remap = idxs if remap is None else [remap[i] for i in idxs]
            inner = inner.dataset
            continue
        base = getattr(inner, "base_dataset", None)  # RGBSplitDataset
        if base is not None:
            inner = base
            continue
        break

    rows = None
    for attr in ("_index", "_entries", "_filtered_entries", "_rows"):
        rows = getattr(inner, attr, None)
        if rows:
            break
    if not rows:
        raise ValueError(f"Cannot derive Parquet row-group keys from {type(dataset).__name__}.")

    keys = [(r[0], r[1]) if isinstance(r, tuple) else (r.file_idx, r.rg_idx) for r in rows]
    if remap is not None:
        keys = [keys[i] for i in remap]
    return keys


def group_shuffled_sampler(dataset: Any) -> Optional[GroupShuffledSampler]:
    """Sampler for a Parquet-backed dataset, or None for datasets without row groups."""
    try:
        return GroupShuffledSampler(group_keys_for_dataset(dataset))
    except ValueError:
        return None