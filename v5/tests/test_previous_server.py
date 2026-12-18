"""Verify the frozen-server entry point without creating jobs or a Trainer."""
import json
from pathlib import Path

import pytest
import yaml

from run_pipeline import load_config, main
from semg_fm.pose_transfer.pipeline_inputs import prepare_inputs
from test_pipeline_e2e import _study_data


def test_frozen_v3_check_reads_windows_without_writing_jobs(tmp_path, emg2pose_h5, qwerty_h5, gni_h5_by_task):
    data = _study_data(tmp_path, {"pose": emg2pose_h5, "typing": qwerty_h5, **gni_h5_by_task}, samples=620)
    root, manifest, index = prepare_inputs({"data": data, "output": str(tmp_path / "preparation")})
    frozen = json.loads(index.read_bytes())
    frozen["version"] = 3
    frozen.pop("gni_clock")
    frozen["scales"] = {k: [v] * 16 for k, v in frozen["scales"].items()}
    index.write_text(json.dumps(frozen))
    files = [manifest, index, *root.rglob("*.h5")]
    before = [(p.stat().st_size, p.stat().st_mtime_ns) for p in files]
    out = tmp_path / "never-create"
    cfg = {"output": str(out), "data": {"root": str(root), "manifest": str(manifest), "prepared": str(index)},
           "study": {"seeds": [0], "external_fractions": [.5, 1], "ssl_epochs": 1},
           "training": {"optimizer": {"warmup_steps": 0}, "model": {"patch_samples": 40},
                        "data": {"window_ms": 300, "stride_ms": 300, "eval_window_ms": 300}}}
    filename = tmp_path / "study.yaml"
    filename.write_text(yaml.safe_dump(cfg))
    report = main(["--config", str(filename), "--check-data"])
    assert report["index_version"] == 3 and report["records"] == 14
    assert report["ssl"]["B"]["windows"] == 2
    assert report["ssl"]["C/0.5"]["windows"] == 5
    assert report["ssl"]["C/1"]["windows"] == 10
    assert report["ssl"]["D"]["windows"] == 12
    assert len(report["ssl"]["D"]["sampled_sources"]) == 5
    examples = report["ssl"]["D"]["spectral_target_examples"]
    assert set(examples) == set(report["ssl"]["D"]["sampled_sources"])
    for example in examples.values():
        assert example == {"wide100": [3, 16, 9], "band100": [3, 16, 4]}
    assert report["pose"]["test"]["windows"] == 1
    assert report["pose"]["test"]["subjects"] == report["pose"]["test"]["sessions"] == 1
    assert not out.exists()
    assert before == [(p.stat().st_size, p.stat().st_mtime_ns) for p in files]
    # Tiny preflights must point to the editable setting, without changing it.
    cfg["training"]["optimizer"]["warmup_steps"] = 1000
    filename.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match=r"SSL updates.*training.optimizer.warmup_steps=1000"):
        main(["--config", str(filename), "--check-data"])
    assert not out.exists()


def test_existing_server_configuration_requires_exported_work(monkeypatch, tmp_path):
    template = Path(__file__).resolve().parents[1] / "configs/previous_server.yaml"
    monkeypatch.delenv("EMG_WORK", raising=False)
    with pytest.raises(ValueError, match="EMG_WORK"):
        load_config(template)
    monkeypatch.setenv("EMG_WORK", str(tmp_path))
    cfg = load_config(template)
    assert Path(cfg["data"]["prepared"]) == tmp_path / "pose_transfer_release.v3.json"
    assert Path(cfg["data"]["manifest"]) == tmp_path / "splits.release.v3.csv"
    assert cfg["data"]["gni_clock"] == "auto" and cfg["training"]["trainer"]["devices"] == 4
