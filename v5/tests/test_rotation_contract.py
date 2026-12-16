"""Keep training-only channel roll paired across all stages and arms."""
from copy import deepcopy
import json

import pytest
from omegaconf import OmegaConf

from compare_pose_transfer import check_runs
from pose_transfer import _check_ssl_recipe, execute
from test_pose_transfer import tiny_config, transfer_root
from test_transfer_comparison import run


def test_pairing_preserves_both_roll_probabilities_and_legacy_zero():
    rows = [run(arm) for arm in 'ABCD']
    pose = rows[0]['training_contract']
    ssl = rows[-1]['training_contract']['pretrain_contract']
    pose['roll_probability'] = ssl['roll_probability'] = 0.
    check_runs(rows)
    for stage in (pose, ssl):
        stage['roll_probability'] = .5
        with pytest.raises(ValueError, match='roll'):
            check_runs(rows)
        stage['roll_probability'] = 0.


def test_ssl_checkpoint_with_no_roll_field_requires_disabled_roll():
    cfg = {'objective': {}, 'data': {}}
    _check_ssl_recipe({}, cfg)
    with pytest.raises(ValueError, match='roll'):
        _check_ssl_recipe({}, dict(cfg, ssl_roll_probability=.5))


@pytest.mark.parametrize('field,value', [('ssl_roll_probability', True), ('pose_roll_probability', 1.5)])
def test_invalid_probability_rejected_before_data_loading(tmp_path, field, value):
    cfg = tiny_config(tmp_path, tmp_path / 'out')
    cfg[field] = value
    with pytest.raises(ValueError, match='roll'):
        execute(cfg)


def _reject_mismatch(cfg, *, pose=False):
    for field in ['ssl_roll_probability'] + (['pose_roll_probability'] if pose else []):
        request = deepcopy(cfg)
        request[field] = 0.
        with pytest.raises(ValueError, match='roll'):
            execute(request)


def test_distinct_stage_rolls_survive_transfer_resume_and_evaluation(transfer_root, tmp_path):
    cfg = tiny_config(transfer_root, tmp_path / 'ssl')
    cfg.ssl_roll_probability, cfg.pose_roll_probability = .25, .75
    cfg.action = 'prepare'
    execute(cfg)
    cfg.action = 'pretrain'
    ssl = execute(cfg)
    assert ssl.hparams.roll_probability == ssl.hparams.run_contract['roll_probability'] == .25
    cfg.resume_from = str(tmp_path / 'ssl/checkpoints/last.ckpt')
    _reject_mismatch(cfg)

    cfg.action = 'finetune'
    pose = tmp_path / 'pose'
    cfg.output_dir = str(pose)
    cfg.init_encoder, cfg.resume_from = cfg.resume_from, None
    _reject_mismatch(cfg)
    model = execute(cfg)
    assert model.hparams.roll_probability == model.hparams.run_contract['roll_probability'] == .75
    assert model.hparams.run_contract['pretrain_contract']['roll_probability'] == .25
    cfg.resume_from, cfg.init_encoder = str(pose / 'checkpoints/last.ckpt'), None
    _reject_mismatch(cfg, pose=True)

    cfg.action = 'evaluate'
    cfg.checkpoint, cfg.resume_from = cfg.resume_from, None
    cfg.output_dir = str(tmp_path / 'eval')
    standalone = deepcopy(cfg)
    standalone.ssl_roll_probability = standalone.pose_roll_probability = 0.
    execute(standalone)
    for file in ('protocol.json', 'evaluation.json'):
        report = json.loads((tmp_path / 'eval' / file).read_bytes())
        contract = report.get('training_contract', report)
        assert contract['roll_probability'] == .75
        assert contract['pretrain_contract']['roll_probability'] == .25

    summary = json.loads((pose / 'fit_summary.json').read_bytes())
    cfg.checkpoint = str(pose / 'checkpoints' / summary['best_val_checkpoint'])
    cfg.output_dir = str(tmp_path / 'study')
    OmegaConf.update(cfg, 'study_best_sha256', summary['best_val_checkpoint_sha256'], force_add=True)
    _reject_mismatch(cfg, pose=True)
    execute(cfg)
