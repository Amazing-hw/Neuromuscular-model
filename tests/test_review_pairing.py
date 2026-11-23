"""Regression coverage for study checkpoint selection and resumed run provenance."""
import hashlib
import json

from omegaconf import OmegaConf
import pytest

import run_pose_study
from pose_transfer import execute
from test_pose_transfer import tiny_config, transfer_root


def test_launcher_binds_evaluation_to_best_digest(tmp_path, monkeypatch):
    run = tmp_path / 'B' / 'seed-0' / 'pose-1'
    run.mkdir(parents=True)
    digest = hashlib.sha256(b'validation winner').hexdigest()
    (run / 'fit_summary.json').write_text(json.dumps(dict(
        global_step=10, planned_steps=10, best_val_checkpoint='epoch=1-step=8.ckpt',
        best_val_checkpoint_sha256=digest)))
    prepared = tmp_path / 'prepared.json'
    prepared.write_text('{"version":3,"split_policy":"official_release","exclude_train_counterparts":true}')
    commands = []
    monkeypatch.setattr(run_pose_study.subprocess, 'run', lambda cmd, **kw: commands.append(cmd))
    run_pose_study.main(['--stage', 'evaluate', '--arms', 'B', '--seeds', '0', '--devices', '1',
                         '--prepared', str(prepared), '--manifest', str(tmp_path/'manifest.csv'),
                         '--data-root', str(tmp_path), '--output', str(tmp_path)])
    assert any(digest in arg for arg in commands[0])


@pytest.mark.parametrize(('version', 'exclude'), [(3, False), (2, True)])
def test_launcher_rejects_legacy_or_inclusive_artifact(tmp_path, monkeypatch, version, exclude):
    prepared = tmp_path / 'prepared.json'
    prepared.write_text(json.dumps(dict(version=version, split_policy='official_release',
                                        exclude_train_counterparts=exclude)))
    monkeypatch.setattr(run_pose_study.subprocess, 'run', lambda *a, **kw: pytest.fail('launched'))
    with pytest.raises(SystemExit):
        run_pose_study.main(['--stage', 'pretrain', '--arms', 'B', '--seeds', '0', '--devices', '1',
                             '--prepared', str(prepared), '--manifest', str(tmp_path/'manifest.csv'),
                             '--data-root', str(tmp_path), '--output', str(tmp_path)])


def test_evaluation_cannot_use_resume_to_reuse_output(tmp_path):
    cfg = tiny_config(tmp_path, tmp_path / 'used')
    cfg.action = 'evaluate'
    cfg.checkpoint = 'weights.ckpt'
    cfg.resume_from = 'some-other.ckpt'
    with pytest.raises(ValueError, match='resume_from'):
        execute(cfg)


def test_resume_preserves_weights_and_validation_contract(transfer_root, tmp_path):
    cfg = tiny_config(transfer_root, tmp_path / 'ssl')
    OmegaConf.update(cfg, 'trainer.limit_val_batches', 1.0, force_add=True)
    cfg.action = 'prepare'
    execute(cfg)
    cfg.action = 'pretrain'
    execute(cfg)
    cfg.action = 'finetune'
    pose = tmp_path / 'pose'
    cfg.output_dir = str(pose)
    ssl = tmp_path / 'ssl/checkpoints/last.ckpt'
    cfg.init_encoder = str(ssl)
    execute(cfg)
    cfg.init_encoder = None
    cfg.resume_from = str(pose / 'checkpoints/last.ckpt')
    cfg.trainer.limit_val_batches = 1
    with pytest.raises(ValueError, match='limit_val_batches'):
        execute(cfg)
    cfg.trainer.limit_val_batches = 1.0
    resumed = execute(cfg)
    protocol = json.loads((pose / 'protocol.json').read_text())
    digest = hashlib.sha256(ssl.read_bytes()).hexdigest()
    assert protocol['init_encoder_sha256'] == resumed.hparams.run_contract['init_encoder_sha256'] == digest
    assert protocol['init_encoder'] == str(ssl)
    assert protocol['pretrain_contract']['actual_steps'] == 2
    summary = json.loads((pose / 'fit_summary.json').read_text())
    cfg.action = 'evaluate'
    cfg.resume_from = None
    cfg.output_dir = str(tmp_path / 'evaluation')
    cfg.checkpoint = str(pose / 'checkpoints' / summary['best_val_checkpoint'])
    OmegaConf.update(cfg, 'study_best_sha256', 'wrong digest', force_add=True)
    with pytest.raises(ValueError, match='validation checkpoint'):
        execute(cfg)
    cfg.study_best_sha256 = summary['best_val_checkpoint_sha256']
    cfg.seed += 1
    with pytest.raises(ValueError, match='seed'):
        execute(cfg)
    cfg.seed -= 1
    execute(cfg)
    evaluation = json.loads((tmp_path / 'evaluation/evaluation.json').read_text())
    assert evaluation['checkpoint_sha256'] == cfg.study_best_sha256


def test_new_recurrent_precision_cannot_pair_with_legacy():
    from compare_pose_transfer import check_runs
    from test_transfer_comparison import run
    baseline, method = run('B'), run('D')
    baseline['training_contract']['recurrent_precision'] = 'legacy_autocast'
    check_runs([baseline, method])
    baseline['training_contract']['recurrent_precision'] = 'parameter_dtype'
    with pytest.raises(ValueError, match='protocol|precision'):
        check_runs([baseline, method])
