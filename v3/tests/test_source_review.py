"""Regression coverage for the source identity used by official time partitions."""
import hashlib
import json

import pandas as pd
import pytest

from semg_fm.pose_transfer.data import prepare
from semg_fm.pose_transfer.official_splits import reconcile


def test_prepare_checks_the_source_file_used_to_match_official_splits(canonical_meta_root, tmp_path):
    frame = pd.read_csv(canonical_meta_root / "manifest.csv", dtype=str, keep_default_na=False)
    frame = frame[frame.task_id == "handwriting"].copy()
    frame["source_sha256"] = hashlib.sha256(b"record").hexdigest()
    # Metadata can be valid for the H5 and still name a different official recording.
    frame["source_file"] = "wrong.hdf5"
    manifest, release, report = (tmp_path / name for name in ("original.csv", "release.csv", "report.json"))
    frame.to_csv(manifest, index=False)
    reference = tmp_path / "handwriting_corpus.csv"
    reference.write_text("dataset,split,start,end\nwrong.hdf5,train,0,inf\n")
    reconcile(manifest, {"handwriting": reference}, release, report)

    import h5py
    with h5py.File(canonical_meta_root / frame.iloc[0].path, "r+") as h5:
        h5["meta/source_json"][()] = json.dumps({"source_time_origin_s": 0.0})

    with pytest.raises(ValueError, match="source_file"):
        prepare(canonical_meta_root, release, tmp_path / "prepared.json")


def test_wrist_partition_start_matches_official_pandas_sample_index(tmp_path):
    import numpy as np
    from semg_fm.pose_transfer.official_splits import read_reference
    from semg_fm.pose_transfer.release_ranges import restrict_segments

    reference = tmp_path / "wrist_corpus.csv"
    reference.write_text(
        "start,end,split,dataset_number,user_number,dataset\n"
        "1712073519.6072137,1712073532.1888688,train,0,95,wrist_user_095_dataset_000.hdf5\n"
    )
    # Upstream DataSplit.from_csv uses the default pandas float parser, then
    # EmgRecording.searchsorted uses those values against the original clock.
    start, end = pd.read_csv(reference).loc[0, ["start", "end"]]
    time = np.array([start - 0.0005, start, start + 0.0005, end], dtype=np.float64)
    expected = np.searchsorted(time, [start, end]).tolist()
    _, intervals = read_reference("wrist_angle", reference)["wrist_user_095_dataset_000"]
    actual = restrict_segments(time - time[0], [[0, len(time)]], json.dumps(intervals), time[0])
    assert actual == [expected] == [[1, 3]]
