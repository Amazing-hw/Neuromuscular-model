import hashlib
import json

import h5py
import pandas as pd
import pytest

from semg_fm.pose_transfer.data import prepare
from semg_fm.pose_transfer.official_splits import portable_record_path, read_reference, reconcile


def test_official_intervals_control_windows_and_normalization(canonical_meta_root, tmp_path):
    canonical = pd.read_csv(canonical_meta_root / "manifest.csv", keep_default_na=False)
    frame = canonical[canonical.task_id == "wrist_angle"].copy()
    frame["source_sha256"] = "a" * 64
    manifest = tmp_path / "original.csv"
    frame.to_csv(manifest, index=False)
    path = canonical_meta_root / frame.iloc[0].path
    with h5py.File(path, "r+") as h5:
        h5["meta/source_json"][()] = json.dumps({"source_time_origin_s": 100.})
        h5["signal/emg"][:] = 1000.
        h5["signal/emg"][100:200] = 3.
        h5["signal/emg"][300:400] = 3.
        h5["meta/quality/channel_rms"][:] = 800.
    digest = hashlib.sha256(path.read_bytes()).digest()
    ref = tmp_path / "wrist_corpus.csv"
    ref.write_text("dataset,split,start,end\nwrist_angle_right.h5,train,100.05,100.10\n"
                   "wrist_angle_right.h5,train,100.15,100.20\n")
    overlay = tmp_path / "official.csv"
    reconcile(manifest, {"wrist_angle": ref}, overlay, tmp_path/"report.json")
    result = prepare(canonical_meta_root, overlay, tmp_path / "artifact.json")
    assert result["records"][0]["segments"] == [[100, 200], [300, 400]]
    assert result["quality"]["wrist_angle/train"]["eligible_samples"] == 200
    assert result["scales"]["canonical/wrist_angle"] == pytest.approx(3.)
    assert result["split_policy"] == "official_release"
    assert hashlib.sha256(path.read_bytes()).digest() == digest


def test_typing_generic_excludes_non_generic_and_detects_missing_sessions(tmp_path):
    ref = tmp_path / "generic.yaml"
    ref.write_text("dataset:\n  train: [{session: common}]\n  val: []\n  test: [{session: missing}]\n")
    rows = [dict(path=f"{name}_{side}.h5", source_file=f"raw/{name}.hdf5", side=side,
                 official_split="train", source_sha256=hashlib.sha256(name.encode()).hexdigest(),
                 task_id="typing", dataset_id="q", subject_id="p", session_id=name, sample_rate_hz=2000)
            for name in ("common", "personalized") for side in ("left", "right")]
    manifest, overlay, report = [tmp_path/f for f in ("original.csv", "overlay.csv", "report.json")]
    pd.DataFrame(rows).to_csv(manifest, index=False)
    with pytest.raises(ValueError, match="missing official"):
        reconcile(manifest, {"typing":ref}, overlay, report)
    assert not overlay.exists()
    assert json.loads(report.read_text())["tasks"]["typing"]["missing_sources"] == ["missing"]
    reconcile(manifest, {"typing":ref}, overlay, report, allow_subset=True)
    assert pd.read_csv(overlay).release_split.tolist() == ["train", "train", "excluded_release", "excluded_release"]
    with pytest.raises(ValueError, match="separate"):
        reconcile(manifest, {"typing":ref}, manifest, report)


def test_gesture_pools_only_test_partitions(tmp_path):
    ref = tmp_path / "gesture.csv"
    ref.write_text("dataset,split,start,end\na,train,10,20\na,train,30,40\nb,test,50,60\nb,test,70,80\n")
    parsed = read_reference("discrete_gesture", ref)
    assert parsed["a"][1] == [(10, 20), (30, 40)]
    assert parsed["b"][1] == [(50, 80)]


def test_windows_and_linux_paths_relocate_with_same_layout():
    assert portable_record_path("pose\\r.h5") == "pose/r.h5"
    assert portable_record_path("D:/canonical/pose/r.h5", "D:/canonical") == "pose/r.h5"
    assert portable_record_path("/data/source/pose/r.h5", "/data/source") == "pose/r.h5"
    for path, root in [("D:/other/r.h5", "D:/canonical"), ("../r.h5", None), ("D:/r.h5", None)]:
        with pytest.raises(ValueError):
            portable_record_path(path, root)


def test_zero_window_source_fails_after_official_partitions(canonical_meta_root, tmp_path):
    from semg_fm.pose_transfer.data import TransferDataModule
    manifest = canonical_meta_root / "manifest.csv"
    frame = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    frame["source_sha256"] = [hashlib.sha256(name.encode()).hexdigest() for name in frame.path]
    frame.to_csv(manifest, index=False)
    artifact = tmp_path / "prepared.json"
    result = prepare(canonical_meta_root, manifest, artifact)
    for row in result["records"]:
        if row["task_id"] == "wrist_angle":
            row["segments"] = [[0, 10]]
    artifact.write_text(json.dumps(result))
    cfg = dict(manifest=str(manifest), prepared=str(artifact), root=str(canonical_meta_root),
               window_ms=100, stride_ms=50, batch_size=1, batches_per_epoch=1, source_alpha=.5)
    with pytest.raises(ValueError, match="canonical/wrist_angle"):
        TransferDataModule(cfg, "pretrain", "all", seed=0).setup()


def test_pose_ik_fallback_matches_official_rule_in_stats_and_dataloader(canonical_meta_root, tmp_path):
    import numpy as np
    from semg_fm.pose_transfer.data import TransferWindows
    manifest = canonical_meta_root / "manifest.csv"
    frame = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    frame["source_sha256"] = [hashlib.sha256(name.encode()).hexdigest() for name in frame.path]
    frame.to_csv(manifest, index=False)
    pose = canonical_meta_root / frame.loc[frame.task_id == "pose", "path"].iloc[0]
    with h5py.File(pose, "r+") as h5:
        angles = h5["labels/joint_angles"]; angles[:] = 1
        angles[0] = 1e-12; angles[1] = np.nan; angles[2] = 0
        # Explicit mask keeps near-zero/zero poses when provided, finite still required.
        h5["labels/no_ik_failure"][:] = True
    for explicit, expected in [(True, [True, False, True]), (False, [False, False, False])]:
        if not explicit:
            with h5py.File(pose, "r+") as h5:
                del h5["labels/no_ik_failure"]
        result = prepare(canonical_meta_root, manifest, tmp_path / "artifact.json")
        stats = result["quality"]["pose/train"]
        assert stats["pose_valid_frames"] == 597 + sum(expected)
        row = next(r for r in result["records"] if r["task_id"] == "pose")
        ds = TransferWindows(canonical_meta_root, [row], result["scales"], 100, 100, True)
        assert ds[0]["target_mask"][:3].tolist() == expected
