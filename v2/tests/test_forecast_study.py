"""Signal-only prediction and the data-scaling study entrance."""
import json

import pytest
import torch

from test_pose_transfer import transfer_root


def test_future_activity_target_uses_disjoint_windows_and_no_gradients():
    from semg_fm.pose_transfer.module import envelope_change_target
    amplitude = torch.tensor([0., 1., 3., 6., 10., 15.]).reshape(1, 6, 1).requires_grad_()
    target = envelope_change_target(amplitude, horizon=2)
    torch.testing.assert_close(target.flatten(), torch.tensor([4., 6., 8.]))
    assert not target.requires_grad
    with pytest.raises(ValueError, match="horizon"):
        envelope_change_target(amplitude, 4)


def test_forecast_only_creates_a_pretraining_head():
    from semg_fm.pose_transfer.module import TransferModule
    conf = dict(channel_dim=2, d_model=8, depth=1, heads=2, patch_samples=4, dropout=0.)
    common = dict(max_steps=2, warmup_steps=0)
    ssl = TransferModule(conf, mode="ssl", forecast_weight=.25, forecast_horizon=2, **common)
    plain = TransferModule(conf, mode="ssl", **common)
    assert set(ssl.state_dict()) - set(plain.state_dict()) == {"forecast.weight", "forecast.bias"}
    pose = TransferModule(conf, mode="pose", forecast_weight=.25, **common)
    assert not any(k.startswith("forecast.") for k in pose.state_dict())
    ssl.log = lambda *args, **kwargs: None
    loss = ssl.training_step(dict(emg=torch.randn(2, 32, 16), weight=torch.ones(2)), 0)
    loss.backward()
    assert torch.isfinite(loss) and ssl.forecast.weight.grad.norm() > 0
    assert ssl.encoder.patch.weight.grad.norm() > 0


def test_forecast_pretrain_to_anchored_pose_and_checkpoint_identity(transfer_root, tmp_path):
    from omegaconf import OmegaConf
    from pose_transfer import execute
    from test_pose_transfer import tiny_config
    cfg = tiny_config(transfer_root, tmp_path / "ssl")
    cfg.action = "prepare"
    execute(cfg)
    cfg.action = "pretrain"
    cfg.data.ssl_sampling = "full_pass"
    cfg.ssl_epochs = 1
    cfg.data.external_fraction = .3
    OmegaConf.update(cfg, "objective.forecast_weight", .25, force_add=True)
    OmegaConf.update(cfg, "objective.forecast_horizon", 2, force_add=True)
    execute(cfg)
    cfg.action = "finetune"
    cfg.pose_readout = "anchored_delta"
    cfg.init_encoder = str(tmp_path / "ssl/checkpoints/last.ckpt")
    cfg.output_dir = str(tmp_path / "pose")
    cfg.data.external_fraction = .1
    with pytest.raises(ValueError, match="fraction"):
        execute(cfg)
    cfg.data.external_fraction = .3
    module = execute(cfg)
    pre = module.hparams.run_contract["pretrain_contract"]
    assert pre["ssl_subset"]["external_fraction"] == .3 and pre["objective"]["forecast_weight"] == .25
    cfg.action = "evaluate"
    cfg.init_encoder = None
    cfg.checkpoint = str(tmp_path / "pose/checkpoints/last.ckpt")
    cfg.output_dir = str(tmp_path / "test")
    cfg.pose_readout = "direct"
    with pytest.raises(ValueError, match="readout"):
        execute(cfg)
    cfg.pose_readout = "anchored_delta"
    execute(cfg)
    result = json.loads((tmp_path / "test/evaluation.json").read_text())
    assert result["training_contract"]["pose_readout"] == "anchored_delta"
    assert result["valid_angle_count"] > 0
