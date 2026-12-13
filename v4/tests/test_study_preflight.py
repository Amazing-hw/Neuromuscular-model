"""Reject incompatible spectral candidates before any baseline workers run."""
from pathlib import Path

import pytest

from run_pipeline import load_config
from semg_fm.pose_transfer.pipeline_runner import StudyRunner


@pytest.mark.parametrize("plan", [True, False])
@pytest.mark.parametrize(("patch", "duration", "message"), [
    (20, 1000, "40-sample"),
    (40, 200, "three complete"),
])
def test_optimize_checks_long_targets_before_jobs_or_files(tmp_path, patch, duration, message, plan):
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/pipeline.yaml")
    cfg["training"]["model"] = {"patch_samples": patch}
    cfg["training"]["data"]["window_ms"] = duration
    paths = (tmp_path, tmp_path / "missing.csv", tmp_path / "missing.json")
    with pytest.raises(ValueError, match=message):
        StudyRunner(cfg, paths, plan=plan)


def test_baseline_only_accepts_its_own_patch_geometry(tmp_path):
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/pipeline.yaml")
    cfg["study"]["optimize"] = False
    cfg["training"]["model"] = {"patch_samples": 20}
    cfg["training"]["data"]["window_ms"] = 200
    runner = StudyRunner(cfg, (tmp_path, tmp_path / "split.csv", tmp_path / "index.json"), plan=True)
    assert runner.base["C"].model.patch_samples == 20


@pytest.mark.parametrize("optimize", [True, False])
@pytest.mark.parametrize("field", ["window_ms", "eval_window_ms", "pose_window_ms"])
def test_invalid_patch_alignment_names_the_window_before_training(tmp_path, field, optimize):
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/pipeline.yaml")
    cfg["study"]["optimize"] = optimize
    cfg["training"]["data"][field] = 310  # 620 samples leave half a 40-sample patch.
    with pytest.raises(ValueError, match=field):
        StudyRunner(cfg, (tmp_path, tmp_path / "missing.csv", tmp_path / "missing.json"), plan=True)
