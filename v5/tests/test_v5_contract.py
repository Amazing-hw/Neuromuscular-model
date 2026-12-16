"""Prevent changing v5 objectives when reusing a trained checkpoint."""
from copy import deepcopy
import json

import pytest
from omegaconf import OmegaConf

from pose_transfer import _check_ssl_recipe, execute
from test_pose_transfer import tiny_config, transfer_root


def test_legacy_ssl_accepts_disabled_motion_but_not_an_enabled_head():
    legacy = {'objective': {}}
    active = {'objective': {'motion_weight': .25, 'motion_horizons': [1, 5]}}
    _check_ssl_recipe(legacy, {'data': {}, 'objective': {'motion_weight': 0.}})
    for saved, requested in ((legacy, active), (active, legacy)):
        with pytest.raises(ValueError, match='motion'):
            _check_ssl_recipe(saved, {'data': {}, **requested})


def _check_mismatches(cfg, *, supervised):
    # Change just one field per request. All alternatives are valid for the tiny window.
    changes = [('objective.motion_weight', .125, 'motion'),
               ('objective.motion_horizons', [1, 3], 'motion')]
    if supervised:
        changes += [('pose_loss.delta_weight', 0., 'pose loss'),
                    ('pose_loss.delta_horizons', [1, 3], 'pose loss')]
    for key, value, message in changes:
        request = deepcopy(cfg)
        OmegaConf.update(request, key, value)
        with pytest.raises(ValueError, match=message):
            execute(request)


def test_v5_checkpoint_objectives_stay_bound_through_resume_transfer_and_evaluation(transfer_root, tmp_path):
    # Share one pair of two-step CPU checkpoints across all rejection paths.
    cfg = tiny_config(transfer_root, tmp_path / 'ssl')
    OmegaConf.update(cfg, 'objective.motion_weight', .25, force_add=True)
    OmegaConf.update(cfg, 'objective.motion_horizons', [1, 5], force_add=True)
    cfg.pose_loss.delta_weight = .5
    cfg.action = 'prepare'
    execute(cfg)
    cfg.action = 'pretrain'
    execute(cfg)
    cfg.resume_from = str(tmp_path / 'ssl/checkpoints/last.ckpt')
    _check_mismatches(cfg, supervised=False)

    pose = tmp_path / 'pose'
    cfg.action = 'finetune'
    cfg.output_dir = str(pose)
    cfg.init_encoder, cfg.resume_from = cfg.resume_from, None
    _check_mismatches(cfg, supervised=False)
    trained = execute(cfg)
    contract = trained.hparams.run_contract
    assert contract['pose_loss'] == {'delta_weight': .5, 'delta_horizons': [1, 5]}
    objective = contract['pretrain_contract']['objective']
    assert objective['motion_weight'] == .25 and objective['motion_horizons'] == [1, 5]
    cfg.init_encoder = None
    cfg.resume_from = str(pose / 'checkpoints/last.ckpt')
    _check_mismatches(cfg, supervised=True)

    cfg.action = 'evaluate'
    cfg.output_dir = str(tmp_path / 'evaluation')
    cfg.checkpoint, cfg.resume_from = cfg.resume_from, None
    _check_mismatches(cfg, supervised=True)
    summary = json.loads((pose / 'fit_summary.json').read_text(encoding='utf8'))
    cfg.checkpoint = str(pose / 'checkpoints' / summary['best_val_checkpoint'])
    OmegaConf.update(cfg, 'study_best_sha256', summary['best_val_checkpoint_sha256'], force_add=True)
    _check_mismatches(cfg, supervised=True)
    execute(cfg)
    report = json.loads((tmp_path / 'evaluation/evaluation.json').read_text(encoding='utf8'))
    assert report['training_contract']['pose_loss'] == contract['pose_loss']
    assert report['training_contract']['pretrain_contract']['objective'] == objective
