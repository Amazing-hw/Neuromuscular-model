"""Same-arm and same-seed comparisons for the encoder ablation matrix."""
import json
from pathlib import Path

import pytest
import yaml

from run_pipeline import main
from test_pipeline_e2e import _study_data

CONFIG = Path(__file__).resolve().parents[1] / 'configs' / 'architectures.yaml'


def test_server_augmentation_matrix_and_plan(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('EMG_WORK', str(tmp_path))
    main(['--config', str(CONFIG), '--plan', '--devices', '2'])
    text = capsys.readouterr().out
    assert text.count('[plan] pretrain ') == 15
    assert text.count('[plan] finetune ') == text.count('[plan] evaluate ') == 20
    assert 'global_batch=256' in text
    for name in ('base', 'fusion', 'ring', 'multi', 'all'):
        assert f'[architecture] {name} encoder_parameters=' in text
    assert not list(tmp_path.iterdir())
    main(['--config', str(CONFIG), '--architectures', 'base', 'all', '--plan', '--validation-only'])
    text = capsys.readouterr().out
    assert text.count('[plan] finetune ') == 8 and '[plan] evaluate ' not in text
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('names', [[], 'all', ['all'], ['base', 'fusion', 'fusion'],
                                   ['base', '../invalid'], ['base', 1], ['base', 'unknown']])
def test_invalid_grid_fails_early(tmp_path, monkeypatch, names):
    monkeypatch.setenv('EMG_WORK', str(tmp_path))
    cfg = yaml.safe_load(CONFIG.read_text(encoding='utf8'))
    cfg['study']['architectures'] = names
    f = tmp_path/'bad.yaml'
    f.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match='architectur'):
        main(['--config', str(f), '--plan'])


@pytest.mark.parametrize('model', [{'ring_mixing': True}, {'multiscale': True},
                                  {'spectral_fusion': False}, {'patch_samples': 20}])
def test_incompatible_model_settings_fail_early(tmp_path, monkeypatch, model):
    monkeypatch.setenv('EMG_WORK', str(tmp_path))
    cfg = yaml.safe_load(CONFIG.read_text(encoding='utf8'))
    cfg['training']['model'] = model
    f = tmp_path/'bad.yaml'
    f.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError):
        main(['--config', str(f), '--plan'])


def test_matrix_freezes_all_before_any_evaluation(tmp_path, emg2pose_h5, qwerty_h5, gni_h5_by_task, monkeypatch):
    from semg_fm.pose_transfer.pipeline_runner import StudyRunner
    cfg = yaml.safe_load(CONFIG.read_text(encoding='utf8'))
    cfg['data'] = _study_data(tmp_path, {'pose': emg2pose_h5, 'typing': qwerty_h5, **gni_h5_by_task}, samples=620)
    root = tmp_path/'exp'
    cfg['output'] = str(root)
    cfg['study'].update(architectures=['base', 'all'], seeds=[1], label_fractions=[1.], pose_steps=2, ssl_epochs=1)
    cfg['training'] = dict(
        trainer=dict(accelerator='cpu', devices=1, precision='32-true', logger=False,
                     num_sanity_val_steps=0, accumulate_grad_batches=1),
        data=dict(window_ms=300, stride_ms=300, eval_window_ms=300, batch_size=2,
                  num_workers=0, batches_per_epoch=1),
        model=dict(channel_dim=4, d_model=16, depth=1, heads=2, dropout=0.),
        optimizer=dict(warmup_steps=0), hidden_dim=8)
    f = tmp_path/'matrix.yaml'
    f.write_text(yaml.safe_dump(cfg))
    argv = ['--config', str(f)]
    calls = []
    dispatch = StudyRunner._dispatch

    def record(self, config, directory):
        if config['action'] == 'evaluate':
            for name in ('base', 'all'):
                assert (root/name/'reports/frozen_recipe.json').is_file()
            assert (root/'reports/architecture_validation.md').is_file()
        calls.append(config['action'])
        return dispatch(self, config, directory)

    monkeypatch.setattr(StudyRunner, '_dispatch', record)
    main(argv + ['--validation-only'])
    assert calls.count('pretrain') == 6 and calls.count('finetune') == 8 and 'evaluate' not in calls
    assert (root/'reports/architecture_validation.md').is_file()
    assert not (root/'reports/architecture_test.md').exists()
    preflight = main(argv + ['--check-data'])
    assert set(preflight['architectures']) == {'base','all'}
    assert all(r['tokens'] == [1, 15, 16] for r in preflight['architectures'].values())
    main(argv)
    assert calls.count('evaluate') == 8 and len(calls) == 22
    recipes = [json.loads((root/v/'reports/frozen_recipe.json').read_bytes()) for v in ('base','all')]
    assert len({r['architecture_pairing_sha256'] for r in recipes}) == 1
    a, b = [r['architecture'] for r in recipes]
    assert a['options'] == {}
    assert b['options'] == dict(spectral_fusion=True, multiscale=True, ring_attention=True)
    assert b['pose_parameters'] > a['pose_parameters']
    assert len(list(root.rglob('evaluation.json'))) == 8
    assert 'all' in (root/'reports/architecture_test.md').read_text(encoding='utf8')
    main(argv)
    assert len(calls) == 22
    # A new list must not replace a frozen cross-model report in-place.
    with pytest.raises(ValueError, match='architecture|frozen'):
        main(argv + ['--architectures', 'base', '--validation-only'])
    assert len(calls) == 22
