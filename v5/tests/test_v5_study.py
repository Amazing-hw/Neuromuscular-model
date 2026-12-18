"""V5 factorial design, data/weights pairing and executable pipeline regression."""
import json
from pathlib import Path

import pytest
import yaml

from run_pipeline import main
from test_pipeline_e2e import _cli, _study_data

SERVER = Path(__file__).resolve().parents[1] / 'configs/previous_server.yaml'


@pytest.mark.parametrize('mode, counts', [('factorial', (18, 84, 84)), ('joint', (9, 24, 24))])
def test_v5_server_schedule(tmp_path, monkeypatch, capsys, mode, counts):
    monkeypatch.setenv('EMG_WORK', str(tmp_path))
    cfg = yaml.safe_load(SERVER.read_text(encoding='utf8'))
    assert cfg['study']['motion_study'] == 'factorial'
    cfg['study']['motion_study'] = mode
    cfg['study']['spectral_control'] = False  # isolated matrix, without the extra scratch control
    path = tmp_path / 'v5.yaml'
    path.write_text(yaml.safe_dump(cfg))
    main(['--config', str(path), '--plan'])
    lines = capsys.readouterr().out.splitlines()
    assert any('ssl_roll_probability=0.5' in line and 'pose_roll_probability=0.5' in line for line in lines)
    for stage, count in zip(('pretrain', 'finetune', 'evaluate'), counts):
        jobs = [line for line in lines if f'[plan] {stage} ' in line]
        assert len(set(jobs)) == len(jobs) == count
        assert all('results-emg2pose-v5-waveform-r2' in j and 'waveform' in j for j in jobs)
    assert any('motion100' in j for j in lines)
    assert any('motion-effects-labels-1' in j for j in lines) == (mode == 'factorial')
    assert not (tmp_path / 'results-emg2pose-v5-waveform-r2').exists()


@pytest.mark.parametrize('overrides', [
    {'motion_study': 'maybe'}, {'motion_weight': float('inf')}, {'delta_weight': False},
    {'motion_weight': 0}, {'delta_weight': -1}, {'horizons': [1, 1]}, {'horizons': [1, 26]},
    {'frontends': ['spectral', 'waveform']}, {'input_target': 'patch'}, {'external_fractions': [.1, 1]},
    {'fixed_compute': True}, {'ssl_roll_probability': float('nan')}, {'pose_roll_probability': True},
    {'ssl_roll_probability': 1.01}, {'pose_roll_probability': -0.01},
])
def test_v5_reject_confounding_config(tmp_path, monkeypatch, overrides):
    monkeypatch.setenv('EMG_WORK', str(tmp_path))
    cfg = yaml.safe_load(SERVER.read_text(encoding='utf8'))
    cfg['study'].update(overrides)
    path = tmp_path / 'v5.yaml'
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError):
        main(['--config', str(path), '--plan'])


def test_v5_real_pipeline_on_five_source_fixture(tmp_path, emg2pose_h5, qwerty_h5, gni_h5_by_task):
    from semg_fm.pose_transfer.motion_comparison import motion_report
    data = _study_data(tmp_path, {'pose': emg2pose_h5, 'typing': qwerty_h5, **gni_h5_by_task}, samples=620)
    cfg = yaml.safe_load(SERVER.read_text(encoding='utf8'))
    out = tmp_path / 'v5'
    cfg.update(output=str(out), data=data)
    cfg['study'].update(seeds=[3], label_fractions=[1.], ssl_epochs=1, pose_steps=2,
                        frontends=['spectral'], spectral_control=False,
                        ssl_roll_probability=.25, pose_roll_probability=.75)
    cfg['training'] = {
        'trainer': {'accelerator': 'cpu', 'devices': 1, 'precision': '32-true', 'logger': False,
                    'num_sanity_val_steps': 0, 'log_every_n_steps': 1},
        'data': {'window_ms': 300, 'stride_ms': 300, 'eval_window_ms': 300,
                 'batch_size': 2, 'num_workers': 0, 'batches_per_epoch': 2},
        'model': {'channel_dim': 4, 'd_model': 16, 'depth': 1, 'heads': 2, 'dropout': 0.},
        'optimizer': {'warmup_steps': 0}, 'hidden_dim': 8}
    file = tmp_path / 'settings.yaml'
    file.write_text(yaml.safe_dump(cfg), encoding='utf8')
    _cli(tmp_path, file)
    checks = main(['--config', str(file), '--check-data'])
    assert len(checks['motion_target_checks']) == 5
    assert checks['train_roll_probability'] == {'ssl': .25, 'pose': .75}
    assert set(checks['pose']['train']['sample_delta_angle_count']) == {'1', '5'}
    assert 'sample_delta_angle_count' not in checks['pose']['test']
    reports = out / 'reports'
    frozen = json.loads((reports / 'frozen_recipe.json').read_bytes())
    assert len(frozen['tests']) == len(frozen['validation_fits']) == 14
    assert len(frozen['validation_choices']) == 4
    for choice in frozen['validation_choices']:
        fits = [r for r in frozen['validation_fits'] if r['arm'] == choice['arm']]
        assert choice['mean_val_macro_deg'] == min(r['val_subject_macro_mae_deg'] for r in fits)
        assert len(choice['checkpoints']) == 1
        assert (out / choice['checkpoints'][0]['path']).is_file()
    assert '验证集' in (reports / 'index.md').read_text(encoding='utf8')
    assert len(list(out.rglob('ssl/fit_summary.json'))) == 6
    results = list(out.rglob('evaluation.json'))
    rows = [json.loads(p.read_bytes()) for p in results]
    assert len(rows) == 14
    assert {r['training_contract']['roll_probability'] for r in rows} == {.75}
    assert {r['training_contract']['pretrain_contract']['roll_probability']
            for r in rows if r['experiment'] != 'A'} == {.25}
    assert all(set(r['delta_mae_deg']) == {'1', '5'} for r in rows)
    assert len({r['data_coverage']['test']['window_index_sha256'] for r in rows}) == 1
    assert len({r['training_contract']['init_encoder_sha256'] for r in rows if r['experiment'] != 'A'}) == 6
    assert {r['training_contract']['pose_loss']['delta_weight'] for r in rows} == {0., .5}
    text = (reports / 'motion-effects-labels-1.md').read_text(encoding='utf8')
    assert 'B-D' in text and 'A-C' in text and '100 ms' in text and '交互' in text
    assert '预训练 0.25、监督训练 0.75' in text
    assert motion_report(list(reversed(results))) == text
    with pytest.raises(ValueError):
        motion_report(results[:-1])
    with pytest.raises(ValueError):
        motion_report(results + [results[0]])
    before = {p: p.stat().st_mtime_ns for p in out.rglob('*.ckpt')}
    _cli(tmp_path, file)
    assert before and {p: p.stat().st_mtime_ns for p in out.rglob('*.ckpt')} == before
    i = next(i for i, r in enumerate(rows) if r['experiment'] == 'D')
    for field, changed in [('init_encoder_sha256', 'f' * 64), ('train_records_sha256', 'f' * 64)]:
        modified = json.loads(results[i].read_bytes())
        modified['training_contract'][field] = changed
        path = tmp_path / 'bad.json'
        path.write_text(json.dumps(modified))
        with pytest.raises(ValueError):
            motion_report(results[:i] + [path] + results[i+1:])


def test_interrupted_v5_pose_fit_restarts_same_seed_with_original_init(tmp_path, monkeypatch):
    import torch
    from test_pipeline_recovery import runner_at
    runner = runner_at(tmp_path)
    runner.study['motion_study'] = 'factorial'
    ssl_dir = runner._base_dir('D', 'motion100', 'direct') / 'D/seed-7/ssl/checkpoints'
    ssl_dir.mkdir(parents=True)
    init = ssl_dir / 'last.ckpt'
    init.write_bytes(b'pretrained')
    attempts = []

    def interrupt(config, path):
        attempts.append((config['seed'], config['resume_from'], config['init_encoder']))
        (path / 'run_metadata.json').write_text('{}')
        (path / 'checkpoints').mkdir(exist_ok=True)
        torch.save(dict(state_dict={}, hyper_parameters={}, global_step=3), path / 'checkpoints/last.ckpt')
        raise RuntimeError('power loss')

    monkeypatch.setattr(runner, '_dispatch', interrupt)
    for _ in range(2):
        with pytest.raises(RuntimeError, match='power loss'):
            runner.fit('finetune', 'D', 7, delta=True, objective='motion100')
    assert attempts == [(7, None, str(init))] * 2
    assert len(list((runner.output / 'interrupted').rglob('last.ckpt'))) == 1
