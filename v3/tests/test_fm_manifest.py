import h5py
import pandas as pd
import pytest

from semg_fm.data.manifest import canonical_signal_datasets, load_manifest


def test_manifest_resolves_records_and_preserves_task_ids(canonical_meta_root):
    frame = load_manifest(canonical_meta_root / "manifest.csv", canonical_meta_root)
    assert set(frame.task_id) == {"pose", "typing", "discrete_gesture", "handwriting", "wrist_angle"}
    assert frame.resolved_path.map(lambda p: p.exists()).all()


def test_manifest_rejects_missing_required_columns(tmp_path):
    path = tmp_path / "manifest.csv"
    pd.DataFrame({"path": ["x.h5"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        load_manifest(path, tmp_path)


def test_manifest_rejects_a_missing_sample_rate_column(canonical_meta_root, tmp_path):
    """The rate must come from the manifest; a gapped clock cannot supply it."""
    frame = pd.read_csv(canonical_meta_root / "manifest.csv", keep_default_na=False)
    path = tmp_path / "manifest.csv"
    frame.drop(columns=["sample_rate_hz"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="sample_rate_hz"):
        load_manifest(path, canonical_meta_root)


def test_manifest_rejects_directory_record_path(tmp_path):
    path = tmp_path / "manifest.csv"
    columns = {
        "path": ["record.h5"],
        "dataset_id": ["canonical"], "task_id": ["pose"], "subject_id": ["s"],
        "session_id": ["session"], "side": ["right"], "pair_id": [""],
        "official_split": ["train"], "sample_count": [1], "duration_s": [0.0],
        "sample_rate_hz": [2000.0], "source_file": ["record.h5"], "source_sha256": ["0" * 64],
    }
    (tmp_path / "record.h5").mkdir()
    pd.DataFrame(columns).to_csv(path, index=False)
    with pytest.raises(FileNotFoundError, match="missing record paths"):
        load_manifest(path, tmp_path)


@pytest.mark.parametrize("absolute", [False, True])
def test_manifest_rejects_paths_outside_root(tmp_path, absolute):
    record_path = tmp_path.parent / "outside.h5" if absolute else "../outside.h5"
    path = tmp_path / "manifest.csv"
    columns = {
        "path": [record_path],
        "dataset_id": ["canonical"], "task_id": ["pose"], "subject_id": ["s"],
        "session_id": ["session"], "side": ["right"], "pair_id": [""],
        "official_split": ["train"], "sample_count": [1], "duration_s": [0.0],
        "sample_rate_hz": [2000.0], "source_file": ["outside.h5"], "source_sha256": ["0" * 64],
    }
    pd.DataFrame(columns).to_csv(path, index=False)
    with pytest.raises(ValueError, match="outside root"):
        load_manifest(path, tmp_path)


def test_canonical_fixture_has_root_schema_attributes(canonical_meta_root):
    with h5py.File(canonical_meta_root / "pose" / "pose_right.h5", "r") as h5:
        assert h5.attrs["schema_version"]
        assert h5.attrs["source_file"]
        assert h5.attrs["preprocessing_json"]
        assert h5["labels/source_json"].asstr()[()]
        assert h5["meta/source_json"].asstr()[()]
        assert h5["meta/quality/sample_count"][()] == 600
        assert h5["meta/quality/duration_s"][()] == pytest.approx(0.2995)
        assert h5["meta/quality/nan_count"][()] == 0
        assert h5["meta/quality/channel_rms"].shape == (16,)


@pytest.fixture
def pose_record(canonical_meta_root):
    frame = load_manifest(canonical_meta_root / "manifest.csv", canonical_meta_root)
    return frame.loc[frame.task_id == "pose"].iloc[0].to_dict()


@pytest.mark.parametrize(("name", "dtype", "expected"), [
    ("emg", "float64", "float32"),
    ("time_s", "float32", "float64"),
])
def test_record_rejects_noncanonical_signal_dtypes(pose_record, name, dtype, expected):
    path = pose_record["resolved_path"]
    with h5py.File(path, "r+") as h5:
        signal = h5["signal"]
        values = signal[name][:].astype(dtype)
        del signal[name]
        signal.create_dataset(name, data=values)
        with pytest.raises(ValueError, match=expected):
            canonical_signal_datasets(h5, pose_record, path)


def test_record_rejects_missing_or_mismatched_root_attribute(pose_record):
    path = pose_record["resolved_path"]
    with h5py.File(path, "r+") as h5:
        del h5.attrs["dataset_id"]
        with pytest.raises(ValueError, match="lacks required root attributes: dataset_id"):
            canonical_signal_datasets(h5, pose_record, path)
        h5.attrs["dataset_id"] = "another-dataset"
        with pytest.raises(ValueError, match="dataset_id does not match manifest"):
            canonical_signal_datasets(h5, pose_record, path)
