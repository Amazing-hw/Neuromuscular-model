import json

import pytest
import torch
from omegaconf import OmegaConf

from pose_transfer import _check_ssl_recipe, _checkpoint_selection, execute
from run_pose_study import main
from test_pose_transfer import tiny_config, transfer_root


def test_spectral_identity_and_historical_default():
    cfg = {'data': {}, 'objective': {'spectral_target': 'patch'}}
    _check_ssl_recipe({'objective': {}}, cfg)
    cfg['objective']['spectral_target'] = 'band100'
    with pytest.raises(ValueError, match='spectral'):
        _check_ssl_recipe({'objective': {'spectral_target': 'wide100'}}, cfg)


def test_c_disallows_pose_exposure_in_worker_and_saved_recipe(tmp_path):
    cfg = tiny_config(tmp_path, tmp_path / 'ssl')
    cfg.action = 'pretrain'
    cfg.experiment.name = 'C'
    cfg.experiment.sources = 'all'
    with pytest.raises(ValueError, match='external'):
        execute(cfg)
    expected = {'data': {}, 'objective': {}, 'experiment': {'name': 'C', 'sources': 'external'}}
    for mismatch in ({'name': 'C', 'sources': 'pose'}, {'name': 'D', 'sources': 'external'}):
        with pytest.raises(ValueError, match='source pool|experiment'):
            _check_ssl_recipe({'experiment': mismatch}, expected)
    _check_ssl_recipe({'experiment': {'name': 'C'}}, expected)


def test_macro_validation_checkpoint_identity(tmp_path):
    path = tmp_path / 'checkpoints' / 'best.ckpt'
    monitor = 'val/subject_macro_mae_deg'
    saved = {'global_step': 10, 'hyper_parameters': {'max_steps': 20, 'run_contract': {'validation_monitor': monitor}}}
    summary = {'global_step': 20, 'planned_steps': 20, 'best_val_checkpoint': path.name,
               'best_val_checkpoint_sha256': 'hash', 'validation_monitor': monitor}
    sidecar = tmp_path / 'fit_summary.json'
    sidecar.write_text(json.dumps(summary))
    assert _checkpoint_selection(path, saved, 'hash') == ('best_val_subject_macro_mae_deg', 20)
    summary['validation_monitor'] = 'val/mae_deg'
    sidecar.write_text(json.dumps(summary))
    assert _checkpoint_selection(path, saved, 'hash') == ('unknown', None)


@pytest.mark.parametrize('target', ['wide100', 'band100'])
def test_launcher_spectral_plan(target, capsys):
    main(['--arms', 'C', '--devices', '1', '--seeds', '1', '--data-root', '.', '--manifest', 'split.csv',
          '--prepared', 'prepare.json', '--output', 'runs', '--ssl-objective', target,
          '--validation-monitor', 'val/subject_macro_mae_deg'])
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 3
    assert all(f'ssl-{target}' in line and f'objective.spectral_target={target}' in line for line in lines)
    assert all('validation_monitor=val/subject_macro_mae_deg' in line for line in lines[1:])


def test_macro_best_weights_keep_both_metrics_and_evaluation_identity(transfer_root, tmp_path):
    cfg = tiny_config(transfer_root, tmp_path / 'pose')
    cfg.action = 'prepare'
    execute(cfg)
    cfg.action = 'finetune'
    cfg.experiment.name = 'A'
    cfg.experiment.requires_pretrain = False
    cfg.validation_monitor = 'val/subject_macro_mae_deg'
    execute(cfg)
    summary = json.loads((tmp_path / 'pose/fit_summary.json').read_text())
    best = tmp_path / 'pose/checkpoints' / summary['best_val_checkpoint']
    checkpoint = torch.load(best, map_location='cpu', weights_only=False)
    scores = checkpoint['validation_scores']
    assert summary['validation_monitor'] == cfg.validation_monitor
    assert summary['best_val_mae_deg'] == scores['val/mae_deg']
    assert summary['best_val_subject_macro_mae_deg'] == scores['val/subject_macro_mae_deg']

    cfg.action = 'evaluate'
    cfg.output_dir = str(tmp_path / 'evaluate')
    cfg.checkpoint = str(best)
    OmegaConf.update(cfg, 'study_best_sha256', summary['best_val_checkpoint_sha256'], force_add=True)
    execute(cfg)
    assert json.loads((tmp_path / 'evaluate/evaluation.json').read_text())['checkpoint_selection'] == (
        'best_val_subject_macro_mae_deg')
