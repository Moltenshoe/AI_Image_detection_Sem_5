"""Optional atomic, disk-backed, losslessly compressed PiD cache.

Caches only float32 PiD residual maps for full deduplicated train or validation
splits; canonical RGB remains owned by Block 1. PiD is computed after the
split dataset's canonical-size resize to the requested resolution. A completed
cache is a single atomically published Zarr-v2 directory with per-map chunks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import zarr
from numcodecs import Blosc

from src.data.deduplicated_manifest import DATASET_VERSION, manifest_dir, validate_identity_records
from src.data.materializer import PREPROCESSING_VERSION
from src.rgb.branch_b_nqp.pid import DEFAULT_SCALE_S, compute_pid_residual

CACHE_FORMAT_VERSION = "pid-zarr-v1"
CACHE_DTYPE = "float32"
CACHE_LAYOUT = "NCHW"
RESERVE_BYTES = 5 * 1024**3
TEMP_OVERHEAD_FRACTION = 0.10
MIN_TEMP_OVERHEAD_BYTES = 64 * 1024**2


class PiDCacheError(RuntimeError):
    """Cache is missing, incompatible, incomplete, corrupt or unsafe to build."""


def active_manifest_checksum() -> str:
    """Checksum active train/validation manifests without reading test rows."""
    root = manifest_dir()
    if root is None:
        raise PiDCacheError("Set MINOR_DEDUP_MANIFEST_DIR before using the PiD cache.")
    report_path = root / "integrity_report.json"
    if not report_path.is_file():
        raise PiDCacheError(f"Missing deduplicated integrity report: {report_path}")
    report_bytes = report_path.read_bytes()
    report = json.loads(report_bytes)
    if report.get("manifest_version") != "deduplicated_split_v1":
        raise PiDCacheError("Unsupported deduplicated manifest version.")
    expected = report.get("manifest_checksums_sha256", {})
    digest = hashlib.sha256()
    digest.update(report_bytes)
    for split in ("train", "validation"):
        name = f"{split}_retained.parquet"
        path = root / name
        if not path.is_file():
            raise PiDCacheError(f"Missing active {split} manifest: {path}")
        file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected.get(name) != file_hash:
            raise PiDCacheError(f"Active {split} manifest checksum mismatch: {path}")
        digest.update(name.encode("utf-8"))
        digest.update(bytes.fromhex(file_hash))
    return digest.hexdigest()


def estimate_cache_bytes(sample_count: int, resolution: int, dtype: str = CACHE_DTYPE) -> int:
    """Conservative cache estimate including per-row hashes/metadata overhead."""
    if sample_count <= 0 or resolution not in (128, 192, 224, 256):
        raise ValueError("sample_count must be positive and resolution one of 128/192/224/256")
    raw = int(sample_count) * 3 * int(resolution) * int(resolution) * np.dtype(dtype).itemsize
    return int(math.ceil(raw * 1.01 + int(sample_count) * 256 + 1024**2))


def check_cache_storage(path: str | os.PathLike[str], estimated_final_bytes: int,
                        *, reserve_bytes: int = RESERVE_BYTES,
                        overhead_fraction: float = TEMP_OVERHEAD_FRACTION) -> Dict[str, int]:
    """Require estimate + temporary-build overhead + at least 5 GiB free."""
    if estimated_final_bytes < 0 or overhead_fraction < 0:
        raise ValueError("Cache estimate and temporary overhead must be non-negative")
    target = Path(path).expanduser().absolute()
    probe = target.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    overhead = max(MIN_TEMP_OVERHEAD_BYTES, int(math.ceil(estimated_final_bytes * overhead_fraction)))
    required = int(estimated_final_bytes) + overhead + int(reserve_bytes)
    result = {"available_bytes": int(usage.free), "estimated_final_bytes": int(estimated_final_bytes),
              "temporary_overhead_bytes": overhead, "reserve_bytes": int(reserve_bytes),
              "required_bytes": required}
    if usage.free < required:
        raise PiDCacheError(
            f"PiD cache storage preflight failed at {probe}: available={usage.free} bytes, "
            f"required={required} bytes (estimated final={estimated_final_bytes}, "
            f"temporary overhead={overhead}, protected reserve={reserve_bytes})."
        )
    return result


def _expected_metadata(split: str, resolution: int, checksum: str) -> Dict[str, Any]:
    if split not in ("train", "validation"):
        raise PiDCacheError("PiD cache is restricted to train and validation; test is forbidden.")
    return {
        "cache_format": CACHE_FORMAT_VERSION,
        "dataset_version": DATASET_VERSION,
        "split": split,
        "resolution": int(resolution),
        "pid_parameters": {"scale_s": float(DEFAULT_SCALE_S)},
        "preprocessing_version": PREPROCESSING_VERSION,
        "dataset_manifest_checksum": checksum,
        "dtype": CACHE_DTYPE,
        "layout": CACHE_LAYOUT,
        "image_shape": [3, int(resolution), int(resolution)],
        "feature": "PiD signed RGB reconstruction residual",
        "compression": "Blosc/Zstandard, lossless, bitshuffle",
    }


def _feature_digest(feature: np.ndarray) -> bytes:
    canonical = np.ascontiguousarray(feature, dtype=np.dtype("<f4"))
    return hashlib.sha256(canonical.tobytes(order="C")).digest()


def _check_remaining_space(build_path: Path, final_target: Path, index: int, count: int,
                           estimated_final_bytes: int, storage: Dict[str, int]) -> None:
    """Recheck the 5 GiB reserve plus remaining output and atomic-build overhead."""
    usage = shutil.disk_usage(final_target.parent)
    remaining_count = max(0, count - index - 1)
    remaining = int(math.ceil(estimated_final_bytes * remaining_count / count))
    overhead = max(MIN_TEMP_OVERHEAD_BYTES, int(math.ceil(remaining * TEMP_OVERHEAD_FRACTION)))
    # Current build bytes are reflected by disk_usage.free; estimate all unwritten bytes
    # conservatively from the same preflight budget and keep the protected reserve.
    required_after = remaining + overhead + storage["reserve_bytes"]
    if usage.free < required_after:
        raise PiDCacheError(
            f"PiD cache build stopped at row {index}: free={usage.free} bytes, "
            f"remaining cache estimate plus temporary overhead and protected reserve={required_after} bytes. "
            "Partial build is not published."
        )


def build_pid_cache_from_dataset(dataset: Any, output_path: str | os.PathLike[str], *,
                                 expected_manifest_checksum: Optional[str] = None) -> Dict[str, Any]:
    """Build one full split's PiD cache atomically, retaining bounded working RAM.

    The dataset must be a full deduplicated ``SplitImageDataset``. Interrupted
    ``.building-*`` siblings are deliberately left unpublished and rejected by
    readers. Existing completed outputs are never overwritten.
    """
    split = getattr(dataset, "split", None)
    if split not in ("train", "validation"):
        raise PiDCacheError("Only full train or validation datasets may populate a cache; test is forbidden.")
    resolution = int(getattr(dataset, "resolution", 0))
    if resolution not in (128, 192, 224, 256):
        raise PiDCacheError(f"Unsupported dataset resolution: {resolution}")
    if float(getattr(dataset, "train_fraction", 1.0)) != 1.0:
        raise PiDCacheError("Cache the full deduplicated split; apply training fractions afterward.")
    if manifest_dir() is None:
        raise PiDCacheError("Set MINOR_DEDUP_MANIFEST_DIR to the verified deduplicated manifests.")
    checksum = expected_manifest_checksum or active_manifest_checksum()
    metadata = _expected_metadata(split, resolution, checksum)
    target = Path(output_path).expanduser().absolute()
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite existing PiD cache: {target}")
    count = len(dataset)
    if count <= 0 or not all(hasattr(dataset, key) for key in ("sample_idxs", "image_ids", "labels")):
        raise PiDCacheError("Dataset is empty or does not expose stable sample_idxs, image_ids, and labels.")
    sample_ids = [int(v) for v in dataset.sample_idxs]
    image_ids = [str(v) for v in dataset.image_ids]
    labels = [int(v) for v in dataset.labels]
    if len(sample_ids) != count or len(image_ids) != count or len(labels) != count:
        raise PiDCacheError("Dataset identity metadata length mismatch.")
    if len(set(sample_ids)) != count or len(set(image_ids)) != count:
        raise PiDCacheError("Dataset contains duplicate sample/image IDs.")
    if sample_ids != sorted(sample_ids):
        raise PiDCacheError("Cache build dataset must be in stable ascending sample_idx order.")
    validate_identity_records(split, sample_ids, image_ids, labels)

    estimate = estimate_cache_bytes(count, resolution)
    storage = check_cache_storage(target, estimate)
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.parent / ".pid-cache-build.lock"
    try:
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise PiDCacheError(f"Another PiD cache build is active under {target.parent}") from exc
    build_path = target.parent / f".{target.name}.building-{uuid.uuid4().hex}"
    started = time.perf_counter()
    lock_open = True
    try:
        os.write(lock_fd, f"pid={os.getpid()}\n".encode())
        os.close(lock_fd)
        lock_open = False
        group = zarr.open_group(str(build_path), mode="w", zarr_format=2)
        group.attrs.update({**metadata, "status": "building", "sample_count": count})
        write_batch = min(count, 8)  # <= 6 MiB float32 staging at 256px.
        data = group.create_array(
            "pid", shape=(count, 3, resolution, resolution), chunks=(1, 3, resolution, resolution),
            dtype="<f4", compressor=Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE),
        )
        group.create_array("sample_idx", shape=(count,), chunks=(min(count, 2048),), dtype="<i8")
        group.create_array("image_id", shape=(count,), chunks=(min(count, 2048),), dtype="<U64")
        group.create_array("label_a", shape=(count,), chunks=(min(count, 2048),), dtype="u1")
        complete = group.create_array("complete", shape=(count,), chunks=(min(count, 2048),), dtype="bool")
        hashes = group.create_array("sha256", shape=(count, 32), chunks=(min(count, 256), 32), dtype="u1")
        for start in range(0, count, write_batch):
            stop = min(count, start + write_batch)
            staged_features = []
            staged_hashes = []
            for pos in range(start, stop):
                item = dataset[pos]
                if not isinstance(item, (tuple, list)) or len(item) < 3:
                    raise PiDCacheError(f"Dataset item {pos} must return (rgb, label, metadata).")
                rgb, label, meta = item[0], int(item[1]), item[2]
                if int(meta.get("sample_idx", -1)) != sample_ids[pos] or str(meta.get("image_id", "")) != image_ids[pos]:
                    raise PiDCacheError(f"Dataset identity changed during build at row {pos}.")
                if label != labels[pos] or int(meta.get("label_a", label)) != label:
                    raise PiDCacheError(f"Dataset label changed during build at row {pos}.")
                if tuple(rgb.shape) != (3, resolution, resolution):
                    raise PiDCacheError(f"Expected resized RGB [3,{resolution},{resolution}], got {tuple(rgb.shape)}")
                feature = compute_pid_residual(rgb, s=DEFAULT_SCALE_S, sample_id=image_ids[pos]).detach().cpu().numpy()
                if feature.shape != (3, resolution, resolution) or feature.dtype != np.float32 or not np.isfinite(feature).all():
                    raise PiDCacheError(f"Invalid PiD feature at row {pos}.")
                staged_features.append(feature)
                staged_hashes.append(np.frombuffer(_feature_digest(feature), dtype=np.uint8))
            data[start:stop] = np.stack(staged_features, axis=0)
            group["sample_idx"][start:stop] = sample_ids[start:stop]
            group["image_id"][start:stop] = image_ids[start:stop]
            group["label_a"][start:stop] = labels[start:stop]
            hashes[start:stop] = np.stack(staged_hashes, axis=0)
            # Publish completion markers only after map and identity chunks are written.
            complete[start:stop] = True
            if start == 0 or stop % 128 == 0 or stop == count:
                _check_remaining_space(build_path, target, stop - 1, count, estimate, storage)
        if not bool(np.asarray(complete[:], dtype=bool).all()):
            raise PiDCacheError("Incomplete PiD cache shards detected before finalization.")
        group.attrs.update({**metadata, "status": "complete", "sample_count": count,
                            "storage_preflight": storage, "build_seconds": time.perf_counter() - started})
        os.replace(build_path, target)
    except Exception:
        # Partial store remains hidden and cannot be opened as a completed cache.
        raise
    finally:
        if lock_open:
            os.close(lock_fd)
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass
    elapsed = time.perf_counter() - started
    return {"path": str(target), "split": split, "resolution": resolution,
            "sample_count": count, "build_seconds": elapsed, "storage_preflight": storage,
            "actual_bytes": sum(p.stat().st_size for p in target.rglob("*") if p.is_file())}


class PiDZarrCache:
    """Read-only cache with split, metadata, manifest, identity and data integrity checks."""

    def __init__(self, path: str | os.PathLike[str], *, expected_split: str,
                 expected_resolution: int, expected_manifest_checksum: Optional[str] = None) -> None:
        if expected_split not in ("train", "validation"):
            raise PiDCacheError("PiD cache reads are forbidden for test split.")
        checksum = expected_manifest_checksum or active_manifest_checksum()
        expected = _expected_metadata(expected_split, expected_resolution, checksum)
        self.group = zarr.open_group(str(path), mode="r")
        attrs = dict(self.group.attrs)
        if attrs.get("status") != "complete":
            raise PiDCacheError("PiD cache is incomplete or lacks an atomic completion marker.")
        for key, value in expected.items():
            if attrs.get(key) != value:
                raise PiDCacheError(f"Incompatible PiD cache metadata for {key}: expected {value!r}, got {attrs.get(key)!r}")
        required = {"pid", "sample_idx", "image_id", "label_a", "complete", "sha256"}
        if not required.issubset(set(self.group.array_keys())):
            raise PiDCacheError("PiD cache is missing required arrays/shards.")
        self.data = self.group["pid"]
        self.sample_idxs = self.group["sample_idx"]
        self.image_ids = self.group["image_id"]
        self.labels = self.group["label_a"]
        self.complete = self.group["complete"]
        self.hashes = self.group["sha256"]
        count = int(attrs.get("sample_count", -1))
        resolution = int(expected_resolution)
        if self.data.shape != (count, 3, resolution, resolution) or self.data.dtype != np.dtype("<f4"):
            raise PiDCacheError("PiD cache feature array has incompatible shape or dtype.")
        if any(int(self.group[name].shape[0]) != count for name in required - {"pid"}):
            raise PiDCacheError("PiD cache metadata arrays have inconsistent lengths.")
        if not bool(np.asarray(self.complete[:], dtype=bool).all()):
            raise PiDCacheError("PiD cache contains incomplete shards.")
        self.count = count
        self._validate_identity_manifest(expected_split)

    def _validate_identity_manifest(self, split: str) -> None:
        ids = np.asarray(self.sample_idxs[:], dtype=np.int64)
        names = np.asarray(self.image_ids[:]).astype(str).tolist()
        labels = np.asarray(self.labels[:], dtype=np.int64).tolist()
        if len(set(ids.tolist())) != self.count or np.any(ids[1:] <= ids[:-1]):
            raise PiDCacheError("PiD cache sample IDs are duplicate or not strictly sorted.")
        if len(set(names)) != self.count:
            raise PiDCacheError("PiD cache image IDs contain duplicates.")
        validate_identity_records(split, ids.tolist(), names, labels)

    def _position(self, sample_idx: int) -> int:
        lo, hi = 0, self.count
        while lo < hi:
            mid = (lo + hi) // 2
            if int(self.sample_idxs[mid]) < int(sample_idx):
                lo = mid + 1
            else:
                hi = mid
        if lo >= self.count or int(self.sample_idxs[lo]) != int(sample_idx):
            raise KeyError(f"sample_idx={sample_idx} is not present in PiD cache")
        return lo

    def get(self, sample_idx: int, image_id: str, label_a: int) -> torch.Tensor:
        pos = self._position(sample_idx)
        if str(self.image_ids[pos]) != str(image_id) or int(self.labels[pos]) != int(label_a):
            raise PiDCacheError(f"PiD cache ID/label mapping mismatch for sample_idx={sample_idx}")
        if not bool(self.complete[pos]):
            raise PiDCacheError(f"PiD cache shard is incomplete at position {pos}")
        feature = np.asarray(self.data[pos], dtype=np.float32)
        expected_hash = bytes(np.asarray(self.hashes[pos], dtype=np.uint8).tolist())
        if _feature_digest(feature) != expected_hash:
            raise PiDCacheError(f"PiD cache feature checksum mismatch at position {pos}")
        return torch.from_numpy(np.ascontiguousarray(feature))

    def __len__(self) -> int:
        return self.count


def configured_pid_cache(resolution: int, split: str) -> Optional[PiDZarrCache]:
    """Open the configured cache; absent cache falls back to exact on-the-fly PiD."""
    root = os.environ.get("MINOR_PID_CACHE_DIR")
    if not root:
        return None
    if split not in ("train", "validation"):
        raise PiDCacheError("Test split cache lookup is forbidden.")
    path = Path(root).expanduser() / f"pid_{split}_r{int(resolution)}.zarr"
    if not path.exists():
        return None
    return PiDZarrCache(path, expected_split=split, expected_resolution=resolution)


def _preflight(args: argparse.Namespace) -> Dict[str, Any]:
    if args.split not in ("train", "validation"):
        raise PiDCacheError("Preflight is limited to train/validation; test is forbidden.")
    return {"split": args.split, "resolution": args.resolution,
            "dataset_manifest_checksum": active_manifest_checksum(),
            "storage": check_cache_storage(args.output, estimate_cache_bytes(args.sample_count, args.resolution))}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build/preflight/measure an optional PiD Zarr cache.")
    sub = parser.add_subparsers(dest="command", required=True)
    pre = sub.add_parser("preflight", help="Measure storage need without reading images or building a cache.")
    build = sub.add_parser("build", help="Build a full train or validation cache after storage preflight.")
    for command in (pre, build):
        command.add_argument("--split", choices=("train", "validation"), required=True)
        command.add_argument("--resolution", type=int, choices=(128, 192, 224, 256), required=True)
        command.add_argument("--output", required=True)
    pre.add_argument("--sample-count", type=int, required=True)
    bench = sub.add_parser("benchmark", help="Measure verified cache bytes and bounded sample read throughput.")
    bench.add_argument("--cache", required=True)
    bench.add_argument("--split", choices=("train", "validation"), required=True)
    bench.add_argument("--resolution", type=int, choices=(128, 192, 224, 256), required=True)
    bench.add_argument("--max-samples", type=int, default=256)
    args = parser.parse_args()
    if args.command == "preflight":
        result = _preflight(args)
    elif args.command == "benchmark":
        result = benchmark_cache(args.cache, split=args.split, resolution=args.resolution,
                                 max_samples=args.max_samples)
    else:
        from src.data.split_dataset import SplitImageDataset
        # Determine deduplicated count without touching test; init itself validates manifest membership.
        dataset = SplitImageDataset(split=args.split, resolution=args.resolution, train_fraction=1.0, return_metadata=True)
        estimate = estimate_cache_bytes(len(dataset), args.resolution)
        storage = check_cache_storage(args.output, estimate)
        result = build_pid_cache_from_dataset(dataset, args.output)
        result["storage_preflight"] = storage
    print(json.dumps(result, indent=2))


def benchmark_cache(path: str | os.PathLike[str], *, split: str, resolution: int,
                    max_samples: int = 256) -> Dict[str, Any]:
    """Measure actual cache bytes and bounded, integrity-checked read throughput."""
    if max_samples <= 0:
        raise ValueError("max_samples must be positive")
    cache = PiDZarrCache(path, expected_split=split, expected_resolution=resolution)
    n = min(len(cache), int(max_samples))
    started = time.perf_counter()
    for i in range(n):
        cache.get(int(cache.sample_idxs[i]), str(cache.image_ids[i]), int(cache.labels[i]))
    elapsed = time.perf_counter() - started
    size = sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())
    return {"samples_read": n, "cache_sample_count": len(cache), "read_seconds": elapsed,
            "images_per_second": n / max(elapsed, 1e-9), "actual_bytes": size}


if __name__ == "__main__":
    main()
