"""Server presets give independent output roots and a fair strong baseline."""
import json
from pathlib import Path
import pytest
import yaml

from run_pipeline import main

SERVER = Path(__file__).resolve().parents[1]/'configs/previous_server.yaml'


@pytest.mark.parametrize('name,expected', [('baseline', 'steps=20000 lr=0.0003'), ('baseline-long', 'steps=40000 lr=0.0001')])
def test_scratch_presets_are_isolated(tmp_path, monkeypatch, capsys, name, expected):
    monkeypatch.setenv('EMG_WORK', str(tmp_path))
    main(['--config', str(SERVER), '--plan', '--preset', name, '--validation-only'])
    log = capsys.readouterr().out
    assert '[plan] pretrain' not in log and '[plan] evaluate' not in log
    assert expected in log and log.count('[plan] finetune') == 6
    assert name in log and 'pose_roll_probability=0.0' in log


def test_v4_import_is_explicit_and_does_not_plan_retraining(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('EMG_WORK', str(tmp_path))
    argv = ['--config', str(SERVER), '--preset', 'v4-delta', '--plan']
    with pytest.raises(ValueError, match='reuse-ssl'):
        main(argv)
    main(argv + ['--reuse-ssl', str(tmp_path/'orig')])
    log = capsys.readouterr().out
    assert '[plan] pretrain' not in log and log.count('[plan] import-ssl') == 9
    assert log.count('[plan] finetune') == 54
    assert 'ssl_roll_probability=0.0 pose_roll_probability=0.5' in log


def test_scale_uses_three_real_doses_and_no_fixed_step_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('EMG_WORK', str(tmp_path))
    main(['--config', str(SERVER), '--plan', '--preset', 'scale'])
    log = capsys.readouterr().out
    assert 'scale-C-full-pass' in log and 'external-0.1' in log and 'external-0.3' in log
    assert 'scale-C-fixed-steps' not in log and log.count('[plan] pretrain') == 15


def test_alternative_metric_keeps_separate_validation_weights(tmp_path, emg2pose_h5, qwerty_h5, gni_h5_by_task):
    from test_pipeline_e2e import _study_data
    cfg = yaml.safe_load(SERVER.read_text(encoding='utf8'))
    cfg['data'] = _study_data(tmp_path, {'pose': emg2pose_h5, 'typing': qwerty_h5, **gni_h5_by_task}, samples=620)
    root = tmp_path/'dual'
    cfg['output'] = str(root)
    cfg['study'].update(motion_study='supervised', spectral_control=False, seeds=[0],
                        label_fractions=[1.], pose_steps=2, save_element_best=True)
    cfg['training'] = dict(
        trainer=dict(accelerator='cpu', devices=1, precision='32-true', logger=False,
                     num_sanity_val_steps=0, accumulate_grad_batches=1),
        data=dict(window_ms=300, stride_ms=300, eval_window_ms=300, batch_size=1,
                  num_workers=0, batches_per_epoch=1),
        model=dict(channel_dim=4, d_model=16, depth=1, heads=2, dropout=0.),
        optimizer=dict(warmup_steps=0), hidden_dim=8)
    f = tmp_path/'dual.yaml'
    f.write_text(yaml.safe_dump(cfg))
    main(['--config', str(f), '--validation-only'])
    fit = next(root.rglob('fit_summary.json'))
    record = json.loads(fit.read_bytes())
    assert record['validation_monitor'] == 'val/subject_macro_mae_deg'
    assert (fit.parent/'checkpoints'/record['best_val_checkpoint']).is_file()
    other = record['element_best']
    assert (fit.parent/'checkpoints'/other['checkpoint']).is_file()
    assert other['val_mae_deg'] <= record['best_val_mae_deg'] + 1.e-5
    assert other['val_subject_macro_mae_deg'] >= record['best_val_subject_macro_mae_deg'] - 1.e-5
    assert not list(root.rglob('evaluation.json'))
