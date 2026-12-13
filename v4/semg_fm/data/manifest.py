"""Canonical manifest paths and HDF5 record validation."""

from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "path",
    "dataset_id",
    "task_id",
    "subject_id",
    "session_id",
    "side",
    "pair_id",
    "official_split",
    "sample_count",
    "duration_s",
    "sample_rate_hz",
    "source_file",
    "source_sha256",
}


def load_manifest(manifest_path, root):
    """Load a canonical manifest, validate its schema, and resolve record paths."""
    manifest_path = Path(manifest_path)
    root = Path(root)
    frame = pd.read_csv(manifest_path, keep_default_na=False)
    missing = sorted(REQUIRED_COLUMNS.difference(frame.columns))
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")

    root_resolved = root.resolve()
    resolved_paths = []
    for value in frame["path"]:
        resolved = (root / value).resolve()
        try:
            resolved.relative_to(root_resolved)
        except ValueError as exc:
            raise ValueError(f"record path outside root: {value}") from exc
        resolved_paths.append(resolved)
    frame["resolved_path"] = resolved_paths
    absent = [str(path) for path in frame["resolved_path"] if not path.is_file()]
    if absent:
        preview = ", ".join(absent[:3])
        raise FileNotFoundError(f"missing record paths: {preview}")
    return frame


REQUIRED_ROOT_ATTRIBUTES = (
    "dataset_id", "task_id", "subject_id", "session_id", "side", "pair_id",
    "official_split", "sample_rate_hz",
)
MANIFEST_ATTRIBUTE_FIELDS = REQUIRED_ROOT_ATTRIBUTES[:-1]


def h5_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        return str(value.item())
    return str(value)


def canonical_signal_datasets(h5: h5py.File, record: dict[str, Any], path: Path):
    missing_attrs = [name for name in REQUIRED_ROOT_ATTRIBUTES if name not in h5.attrs]
    if missing_attrs:
        raise ValueError(f"{path} lacks required root attributes: {', '.join(missing_attrs)}")
    for name in MANIFEST_ATTRIBUTE_FIELDS:
        if h5_text(h5.attrs[name]) != record[name]:
            raise ValueError(f"{path} root attribute {name} does not match manifest")
    try:
        sample_rate_hz = float(h5.attrs["sample_rate_hz"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path} sample_rate_hz must be numeric") from exc
    if not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
        raise ValueError(f"{path} has invalid sample_rate_hz")
    if not np.isclose(sample_rate_hz, record["sample_rate_hz"]):
        raise ValueError(f"{path} root attribute sample_rate_hz does not match manifest")
    emg_dataset = h5.get("signal/emg")
    time_dataset = h5.get("signal/time_s")
    if not isinstance(emg_dataset, h5py.Dataset) or not isinstance(time_dataset, h5py.Dataset):
        raise ValueError(f"{path} requires signal/emg and signal/time_s datasets")
    if emg_dataset.dtype != np.dtype(np.float32):
        raise ValueError(f"{path} signal/emg must have dtype float32")
    if time_dataset.dtype != np.dtype(np.float64):
        raise ValueError(f"{path} signal/time_s must have dtype float64")
    if emg_dataset.ndim != 2 or emg_dataset.shape[1] != 16:
        raise ValueError(f"{path} signal/emg must have shape [T, 16]")
    if time_dataset.ndim != 1 or time_dataset.shape[0] != emg_dataset.shape[0]:
        raise ValueError(f"{path} signal/time_s must have shape [T] aligned with signal/emg")
    return emg_dataset, time_dataset, sample_rate_hz
