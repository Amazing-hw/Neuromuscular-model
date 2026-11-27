"""The coverage protocol pairs labels and test recordings while allowing more SSL updates."""
import copy
import json

import pytest
import torch

from test_pose_transfer import tiny_config, transfer_root
from test_transfer_comparison import run
from compare_pose_transfer import check_runs


def test_two_complete_passes_reach_pose_and_test(transfer_root, tmp_path):
    from pose_transfer import execute

    cfg = tiny_config(transfer_root, tmp_path / "ssl")
    cfg.action = "prepare"
    execute(cfg)
    cfg.data.ssl_sampling = "full_pass"
    cfg.ssl_epochs = 2
    cfg.trainer.accumulate_grad_batches = 2
    cfg.data.batch_size = 4
    cfg.action = "pretrain"
    execute(cfg)
    cfg.action = "finetune"
    cfg.init_encoder = str(tmp_path / "ssl/checkpoints/last.ckpt")
    cfg.output_dir = str(tmp_path / "pose")
    execute(cfg)
    cfg.action = "evaluate"
    summary = json.loads((tmp_path / "pose/fit_summary.json").read_text())
    cfg.checkpoint = str(tmp_path / "pose/checkpoints" / summary["best_val_checkpoint"])
    from omegaconf import OmegaConf
    OmegaConf.update(cfg, "study_best_sha256", summary["best_val_checkpoint_sha256"], force_add=True)
    OmegaConf.update(cfg, "study_selection_sha256", "ab" * 32, force_add=True)
    cfg.init_encoder = None
    cfg.output_dir = str(tmp_path / "test")
    execute(cfg)
    row = json.loads((tmp_path / "test/evaluation.json").read_text())
    assert row["checkpoint_selection"] == "best_val_mae_deg" and row["selection_sha256"] == "ab" * 32
    pre = row["training_contract"]["pretrain_contract"]
    assert pre["verified_epochs"] == pre["ssl_epochs"] == 2
    assert pre["actual_steps"] == 2 * pre["updates_per_epoch"]
    assert sum(pre["source_window_counts"].values()) == pre["train_window_count"]
    assert len(row["data_coverage"]["test"]["window_index_sha256"]) == 64
    assert sum(v["valid_angle_count"] for k, v in row["groups"].items() if k.startswith("side:")) == row["valid_angle_count"]
    check_runs([row])


def test_frozen_per_channel_index_preserves_scale_and_float32(transfer_root, tmp_path):
    import numpy as np
    from semg_fm.pose_transfer.data import TransferDataModule, prepare
    path = tmp_path / "index.json"
    manifest = transfer_root / "manifest.csv"
    index = prepare(transfer_root, manifest, path)
    scale = np.arange(1, 17, dtype=np.float32)
    index["scales"] = {k: scale.tolist() for k in index["scales"]}
    path.write_text(json.dumps(index))
    c = dict(root=transfer_root, prepared=path, manifest=manifest, ssl_sampling="full_pass",
             window_ms=100, stride_ms=100, batch_size=2)
    dm = TransferDataModule(c, "pretrain", "pose", seed=2)
    dm.setup()
    sample = dm.datasets["train"][0]
    import h5py
    with h5py.File(transfer_root / sample["metadata"]["path"], "r") as f:
        raw = f["signal/emg"][:200]
    torch.testing.assert_close(sample["emg"], torch.from_numpy(raw / scale))
    assert sample["emg"].dtype == torch.float32


def test_validation_selected_supervised_ceiling_is_explicit():
    a, d = run("A"), run("D")
    a["training_contract"]["steps"] = a["completed_fit_steps"] = 40
    with pytest.raises(ValueError, match="steps"):
        check_runs([a, d])
    check_runs([a, d], supervised_budget="validation_selected")
    a["checkpoint_selection"], a["checkpoint_step"] = "final_step", 40
    with pytest.raises(ValueError, match="best_val"):
        check_runs([a, d], supervised_budget="validation_selected")


def test_rank_with_only_padding_has_zero_loss_and_gradient():
    from semg_fm.pose_transfer.module import full_pass_loss
    prediction = torch.zeros((2, 2, 16, 3), requires_grad=True)
    target = torch.ones_like(prediction)
    mask = torch.ones_like(prediction[..., 0], dtype=torch.bool)
    loss = full_pass_loss(prediction, target, mask, torch.zeros(2))
    loss.backward()
    assert loss.item() == 0 and prediction.grad.abs().sum() == 0
    weights = torch.tensor([0., 1.])
    result = full_pass_loss(prediction, target, mask, weights)
    torch.testing.assert_close(result, torch.nn.functional.smooth_l1_loss(prediction[1], target[1]))


def test_full_pass_comparison_checks_pose_exposure_and_completion():
    b, d = run("B"), run("D")
    for row, counts in [(b, {"emg2pose/pose": 8}),
                        (d, {"emg2pose/pose": 8, "emg2qwerty/typing": 12,
                             "gni/discrete_gesture": 4, "gni/handwriting": 4, "gni/wrist_angle": 4})]:
        pre = row["training_contract"]["pretrain_contract"]
        n = sum(counts.values())
        pre.update(ssl_sampling="full_pass", source_window_counts=counts, train_window_count=n,
                   ssl_epochs=2, verified_epochs=2, updates_per_epoch=n//4,
                   steps=n//2, actual_steps=n//2)
    check_runs([b, d])
    invalid = copy.deepcopy(d)
    pre = invalid["training_contract"]["pretrain_contract"]
    pre["source_window_counts"]["emg2pose/pose"] -= 1
    pre["source_window_counts"]["emg2qwerty/typing"] += 1
    with pytest.raises(ValueError, match="source|exposure"):
        check_runs([b, invalid])
    d["training_contract"]["pretrain_contract"]["verified_epochs"] = 1
    with pytest.raises(ValueError, match="epoch"):
        check_runs([b, d])
