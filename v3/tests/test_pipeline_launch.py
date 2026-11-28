"""Scheduler allocation and the worker's local DDP launcher are independent."""
from unittest.mock import patch

import pytest

from run_pipeline import main
from semg_fm.pose_transfer.pipeline_runner import StudyRunner


@pytest.mark.parametrize("env", [
    {"WORLD_SIZE": "2", "LOCAL_RANK": "0", "RANK": "0"},
    {"WORLD_SIZE": "2", "LOCAL_RANK": "1", "RANK": "1"},
    {"SLURM_STEP_ID": "0", "SLURM_STEP_NUM_TASKS": "2", "SLURM_PROCID": "0"},
])
def test_external_multi_rank_cannot_launch_study(tmp_path, monkeypatch, env):
    config = tmp_path / "study.yaml"
    config.write_text("output: output\ndata: {root: data, manifest: missing.csv}\n")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match="one coordinator"):
        main(["--config", str(config)])
    assert not (tmp_path / "output").exists()


def test_single_slurm_task_can_dispatch_multiple_local_devices(monkeypatch, tmp_path):
    for key, value in {"SLURM_NTASKS": "3", "SLURM_STEP_ID": "batch", "SLURM_JOB_NAME": "emg",
                       "CUDA_VISIBLE_DEVICES": "3,7", "LOCAL_RANK": "0", "WORLD_SIZE": "1"}.items():
        monkeypatch.setenv(key, value)
    # A single-task wrapper may have set rank and rendezvous variables; rank 0
    # must still start the other local ranks on the assigned devices.
    with patch("semg_fm.pose_transfer.pipeline_runner.subprocess.run") as launch:
        StudyRunner._dispatch(None, {"trainer": {"accelerator": "gpu", "devices": 2}}, tmp_path)
    command = launch.call_args.args[0]
    env = launch.call_args.kwargs["env"]
    assert "--pipeline-worker" in command
    assert env["CUDA_VISIBLE_DEVICES"] == "3,7" and env["SLURM_NTASKS"] == "3"
    assert "LOCAL_RANK" not in env and "WORLD_SIZE" not in env


def test_pipeline_single_cpu_worker_owns_launch_without_changing_direct_entry(tmp_path):
    with patch("pose_transfer.execute") as run:
        StudyRunner._dispatch(None, {"trainer": {"accelerator": "cpu", "devices": 1}}, tmp_path)
    assert run.call_args.kwargs == {"pipeline_worker": True}
