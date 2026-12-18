"""Cover the waveform server recipe, data budgets, test gate and old SSL reuse."""
from pathlib import Path
import json

import pytest
import yaml

from run_pipeline import load_config, main
from test_pipeline_e2e import _study_data

SERVER = Path(__file__).resolve().parents[1] / "configs/previous_server.yaml"


def test_server_uses_waveform_plus_spectral_control(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv('EMG_WORK', str(tmp_path))
    cfg = load_config(SERVER)
    assert cfg['study']['frontends'] == ['waveform']
    assert cfg['study']['spectral_control']
    assert cfg['training']['data']['label_seed'] == 0
    main(['--config', str(SERVER), '--plan', '--validation-only', '--devices', '2'])
    plan = capsys.readouterr().out
    assert 'global_batch=256' in plan and 'steps=4000' in plan
    assert plan.count('[plan] pretrain') == 18
    assert plan.count('[plan] finetune') == 90
    assert '[plan] evaluate' not in plan
    assert not list(tmp_path.iterdir())


def test_labels_only_and_frozen_options(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('EMG_WORK', str(tmp_path))
    cfg = yaml.safe_load(SERVER.read_text(encoding='utf8'))
    cfg['study'].update(motion_study='supervised', label_fractions=[.1], seeds=[3])
    cfg['study']['low_label_schedule']['encoder_lr_scale'] = 0.
    f = tmp_path / 'probe.yaml'
    f.write_text(yaml.safe_dump(cfg))
    main(['--config', str(f), '--plan', '--devices', '3'])
    plan = capsys.readouterr().out
    assert 'global_batch=252' in plan
    assert '[plan] pretrain' not in plan and plan.count('[plan] finetune') == 2
    assert 'encoder_lr_scale=0' in plan
    for bad in ({'warmup_steps': 4000}, {'validation_interval': 0}, {'steps': 1.5},
                {'encoder_lr_scale': -1}, {'label_seed': 5}):
        cfg['study']['low_label_schedule'] = {'steps': 4000, **bad}
        f.write_text(yaml.safe_dump(cfg))
        with pytest.raises(ValueError):
            main(['--config', str(f), '--plan'])


def test_low_label_schedule_and_validation_gate_end_to_end(tmp_path, emg2pose_h5, qwerty_h5, gni_h5_by_task):
    data = _study_data(tmp_path, {'pose': emg2pose_h5, 'typing': qwerty_h5, **gni_h5_by_task}, samples=620)
    cfg = yaml.safe_load(SERVER.read_text(encoding='utf8'))
    cfg.update(output=str(tmp_path/'from'), data=data)
    s = cfg['study']
    s.update(seeds=[0], label_fractions=[.1], motion_study='delta', ssl_epochs=1,
             ssl_roll_probability=0., pose_roll_probability=0.,
             low_label_schedule=dict(steps=2, warmup_steps=0, validation_interval=1, encoder_lr_scale=.33))
    cfg['training'] = {
        'trainer': {'accelerator': 'cpu', 'devices': 1, 'precision': '32-true', 'logger': False,
                    'num_sanity_val_steps': 0, 'log_every_n_steps': 1, 'accumulate_grad_batches': 2},
        'data': {'window_ms': 300, 'stride_ms': 300, 'eval_window_ms': 300, 'label_seed': 5,
                 'label_policy': 'per_user', 'batch_size': 2, 'num_workers': 0, 'batches_per_epoch': 4},
        'model': {'channel_dim': 4, 'd_model': 16, 'depth': 1, 'heads': 2, 'dropout': 0.},
        'optimizer': {'warmup_steps': 0}, 'hidden_dim': 8}
    f = tmp_path / 'tiny.yaml'
    f.write_text(yaml.safe_dump(cfg))
    argv = ['--config', str(f)]
    out = tmp_path/'from'
    main(argv+['--validation-only'])
    assert not list(out.rglob('evaluation.json'))
    assert (out/'reports/validation.md').is_file()
    assert len(list(out.rglob('ssl/fit_summary.json'))) == 3
    main(argv)
    assert len(list(out.rglob('evaluation.json'))) == 9
    assert (out/'reports/performance.md').is_file()
    assert len(list(out.rglob('validation_curve.jsonl'))) == 9
    for p in out.rglob('evaluation.json'):
        contract = json.loads(p.read_bytes())['training_contract']
        assert contract['optimizer']['encoder_lr_scale'] == .33
        assert contract['steps'] == 2 and contract['batches_per_epoch'] == 2
        assert contract['label_policy'] == 'per_user' and contract['label_seed'] == 5
    source = next(out.rglob('ssl/protocol.json'))
    assert json.loads(source.read_bytes())['optimizer'].get('encoder_lr_scale', 1) == 1
    # Reusing a different downstream treatment must not recompute or write into SSL.
    from semg_fm.pose_transfer.pipeline_inputs import prepare_inputs
    root, manifest, index = prepare_inputs(load_config(f), plan=True)
    cfg.update(output=str(tmp_path/'to'), data=dict(root=str(root), manifest=str(manifest), prepared=str(index)))
    s['low_label_schedule']['encoder_lr_scale'] = 0.
    s['pose_roll_probability'] = .5
    f.write_text(yaml.safe_dump(cfg))
    report = main(argv+['--reuse-ssl', str(out), '--check-data'])
    assert len(report['verified_imports']) == 3
    assert not (tmp_path/'to').exists()
    main(argv+['--reuse-ssl', str(out), '--validation-only'])
    assert not list((tmp_path/'to').rglob('ssl/fit_summary.json'))
    assert len(list((tmp_path/'to').rglob('fit_summary.json'))) == 9
    cfg['output'] = str(tmp_path/'bad')
    cfg['study']['ssl_roll_probability'] = .5
    f.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match='roll'):
        main(argv+['--reuse-ssl', str(out), '--validation-only'])
