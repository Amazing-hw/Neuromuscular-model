"""GNI packet time is an acquisition clock; release boundaries use the original values."""
import json

import h5py
import numpy as np
import pandas as pd
import pytest

from semg_fm.pose_transfer.data import prepare, TransferWindows


def make_record(root, task="wrist_angle", sample_clock=True):
    frame = pd.read_csv(root / "manifest.csv", dtype=str, keep_default_na=False)
    frame = frame[frame.task_id == task].iloc[:1].copy()
    frame["source_sha256"] = "a" * 64
    # The interval begins/ends inside an interval between packet timestamps.
    frame["release_split"] = "train"
    frame["release_intervals"] = "[[100.0001, 100.2201]]"
    frame["release_reference_sha256"] = "b" * 64
    manifest = root / "release.csv"
    frame.to_csv(manifest, index=False)
    path = root / frame.iloc[0].path
    with h5py.File(path, "r+") as h5:
        nominal = np.arange(600) / 2000
        raw = np.repeat(nominal[::8], 8)
        raw[400:] += .01
        h5["signal/time_s"][:] = raw
        if sample_clock:
            h5["signal/sample_time_s"] = nominal
        h5["meta/source_json"][()] = json.dumps({"source_time_origin_s": 100.})
        signal = h5["signal/emg"]
        signal[:] = 1000.
        signal[8:424] = 3.
    return path, manifest


def test_packet_clock_clipping_and_windows(canonical_meta_root, tmp_path):
    _, manifest = make_record(canonical_meta_root)
    data = prepare(canonical_meta_root, manifest, tmp_path / "prepared.json")
    record, = data["records"]
    assert record["segments"] == [[8, 400], [400, 424]]
    assert record["window_clock"] == "sample_time_s"
    assert data["quality"]["wrist_angle/train"]["gaps"] == 1
    assert data["scales"]["canonical/wrist_angle"] == pytest.approx(3.)
    ds = TransferWindows(canonical_meta_root, [record], data["scales"], 12, 4, False)
    spans = [(ds[i]["metadata"]["start_sample"], ds[i]["metadata"]["end_sample"]) for i in range(len(ds))]
    assert (400, 424) in spans
    assert all(a >= 400 or b <= 400 for a, b in spans)


def test_clock_reset_starts_another_segment(canonical_meta_root, tmp_path):
    path, manifest = make_record(canonical_meta_root)
    with h5py.File(path, "r+") as h5:
        raw = h5["signal/time_s"][:]
        raw[400:] -= raw[400]
        h5["signal/time_s"][:] = raw
    data = prepare(canonical_meta_root, manifest, tmp_path / "prepared.json")
    assert data["records"][0]["segments"] == [[8, 400], [408, 600]]


@pytest.mark.parametrize("kind", ["length", "zero", "rate", "shift", "nan", "dtype"])
def test_bad_sample_clock_fails_closed(canonical_meta_root, tmp_path, kind):
    path, manifest = make_record(canonical_meta_root, sample_clock=False)
    clock = np.arange(600) / 2000
    clocks = {"length": clock[:-1], "zero": clock * 0, "rate": clock * 2,
              "shift": clock + .001, "nan": clock.copy(), "dtype": np.arange(600)}
    clocks["nan"][250] = np.nan
    with h5py.File(path, "r+") as h5:
        h5["signal/sample_time_s"] = clocks[kind]
    with pytest.raises(ValueError, match="sample_time_s"):
        prepare(canonical_meta_root, manifest, tmp_path / "prepared.json")


def test_missing_sample_clock_requires_explicit_policy(canonical_meta_root, tmp_path):
    path, manifest = make_record(canonical_meta_root, sample_clock=False)
    with pytest.raises(ValueError, match="derive_nominal"):
        prepare(canonical_meta_root, manifest, tmp_path / "prepared.json")
    data = prepare(canonical_meta_root, manifest, tmp_path / "prepared.json", gni_clock="derive_nominal")
    assert data["records"][0]["segments"] == [[8, 400], [400, 424]]
    assert data["records"][0]["window_clock"] == "derived_sample_index"
    with h5py.File(path) as h5:
        assert "signal/sample_time_s" not in h5


@pytest.mark.parametrize("task", ["pose", "typing"])
def test_other_sources_keep_raw_clock(canonical_meta_root, tmp_path, task):
    _, manifest = make_record(canonical_meta_root, task)
    data = prepare(canonical_meta_root, manifest, tmp_path / "prepared.json")
    assert all(b - a == 1 for a, b in data["records"][0]["segments"])


def test_stalled_raw_packet_clock_rejected(canonical_meta_root, tmp_path):
    path, manifest = make_record(canonical_meta_root)
    with h5py.File(path, "r+") as h5:
        h5["signal/time_s"][200:] = .1
    with pytest.raises(ValueError, match="packet"):
        prepare(canonical_meta_root, manifest, tmp_path / "prepared.json")

def test_increasing_gni_clock_with_nominal_dataset_keeps_raw_gap(canonical_meta_root, tmp_path):
    path, manifest = make_record(canonical_meta_root)
    with h5py.File(path, "r+") as h5:
        time = np.arange(600) / 2000
        time[200:] += .05
        h5["signal/time_s"][:] = time
    data = prepare(canonical_meta_root, manifest, tmp_path / "prepared.json")
    assert data["records"][0]["segments"] == [[1, 200], [200, 341]]
    assert data["records"][0]["window_clock"] == "time_s"


def test_raw_policy_splits_legacy_duplicate(canonical_meta_root, tmp_path):
    path, manifest = make_record(canonical_meta_root, sample_clock=False)
    with h5py.File(path, "r+") as h5:
        time = np.arange(600) / 2000
        time[200] = time[199]
        h5["signal/time_s"][:] = time
    data = prepare(canonical_meta_root, manifest, tmp_path / "prepared.json", gni_clock="raw")
    assert data["records"][0]["segments"] == [[1, 200], [200, 201], [201, 441]]
    assert data["records"][0]["window_clock"] == "time_s"

@pytest.mark.parametrize('change', ['jitter', 'missing_packet', 'reset', 'gap', 'wrong_rate'])
def test_release_wrist_packet_arrival_jitter(tmp_path, change):
    from semg_fm.pose_transfer.data import _window_segments

    # Paired 8/16-row packets sampled nominally at 2 kHz. The arrival
    # clock has variable transmission latency while the sample order is fixed.
    widths = np.resize([8, 8, 16, 8], 3072)
    starts = np.r_[0, np.cumsum(widths)[:-1]]
    arrivals = starts + np.resize([0., 3., -2., 1.], len(starts))
    boundary = 1410
    if change == 'missing_packet':
        arrivals[boundary:] += 8
    if change == 'reset':
        arrivals[boundary:] -= starts[boundary]
    if change == 'gap':
        arrivals[boundary:] += 400
    if change == 'wrong_rate':
        arrivals *= 2
    raw = np.repeat(arrivals / 2000, widths)
    with h5py.File(tmp_path/'wrist.h5', 'w') as h5:
        if change == 'wrong_rate':
            with pytest.raises(ValueError, match='packet|rate'):
                _window_segments(h5, 'wrist_angle', raw, 2000., 1.5, 'derive_nominal')
            return
        segments, clock = _window_segments(h5, 'wrist_angle', raw, 2000., 1.5, 'derive_nominal')
    assert clock == 'derived_wrist_packet_index'
    assert max(b - a for a, b in segments) >= 2000
    if change == 'jitter':
        assert segments == [[0, len(raw)]]
    else:
        assert all(b <= starts[boundary] or a >= starts[boundary] for a, b in segments)

def test_auto_requests_explicit_release_wrist_clock_before_fragmentation(tmp_path):
    from semg_fm.pose_transfer.data import _window_segments

    starts = np.arange(2048) * 8
    jitter = np.resize([0., 0., 3., -2., 1.], len(starts))
    raw = np.repeat((starts + jitter) / 2000, 8)
    with h5py.File(tmp_path/'packet.h5', 'w') as h5:
        h5['signal/sample_time_s'] = np.arange(len(raw)) / 2000
        with pytest.raises(ValueError, match='derive_nominal'):
            _window_segments(h5, 'wrist_angle', raw, 2000., 1.5, 'auto')
