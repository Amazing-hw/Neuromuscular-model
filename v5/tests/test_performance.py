"""Cross-frontend performance summaries for arbitrary paired v5 conditions."""
import hashlib
import json

import pytest

from test_transfer_comparison import run


def score(frontend, arm, seed=1, *, gain=0., f=0, g=0, fraction=.1):
    row = run(arm, seed=seed, effects=(gain, gain + 1))
    key = f'{frontend}/{arm}/{seed}/{f}'
    row['checkpoint_sha256'] = hashlib.sha256(f'{key}/{g}/{fraction}'.encode()).hexdigest()
    row['data_coverage']['test']['window_index_sha256'] = '2' * 64
    row['checkpoint_selection'] = 'best_val_subject_macro_mae_deg'
    row['subject_macro_mae_deg'] = 9.5 - gain
    row['by_generalization'] = {'user': dict(subject_macro_mae_deg=9.5 - gain)}
    row['diagnostics'] = dict(window_joint_abs_bias_deg=3., debiased_mae_deg=4., early_mae_deg=5.,
                              late_mae_deg=None, static_mae_deg=6., fast_mae_deg=7.)
    row['delta_mae_deg'] = {'1': .8, '5': 1.7}
    c = row['training_contract']
    c.update(label_fraction=fraction, label_policy='per_user', label_seed=0, pose_readout='direct',
             validation_monitor='val/subject_macro_mae_deg',
             pose_loss=dict(delta_weight=g * .5, delta_horizons=[1, 5]))
    c['model'].update(input_frontend=frontend, patch_samples=40)
    if arm != 'A':
        c['init_encoder_sha256'] = hashlib.sha256(key.encode()).hexdigest()
        c['objective'].update(spectral_target='wide100')
        if f:
            c['objective'].update(motion_weight=.25, motion_horizons=[1, 5])
        pre = c['pretrain_contract']
        pre.update(model=c['model'].copy(), objective=c['objective'].copy(), ssl_sampling='full_pass',
                   steps=6, actual_steps=6, ssl_epochs=2, verified_epochs=2, updates_per_epoch=3,
                   train_window_count=12, source_window_counts={'data/typing': 12}, external_tasks=['typing'])
    return row


def report(tmp_path, rows):
    from semg_fm.pose_transfer.performance import performance_report
    paths = []
    for i, row in enumerate(rows):
        path = tmp_path / f'{i}.json'
        path.write_text(json.dumps(row), encoding='utf8')
        paths.append(path)
    return performance_report(paths)


def test_joint_and_extra_control_are_distinct_and_seed_paired(tmp_path):
    rows = []
    for seed, gain in [(3, -.25), (1, 1.25)]:
        rows += [score('spectral', 'A', seed), score('waveform', 'A', seed, g=1),
                 score('waveform', 'C', seed, gain=gain, f=1, g=1)]
    text = report(tmp_path, rows)
    assert text == report(tmp_path, rows[::-1])
    assert '整套方案' in text and 'typing' in text and 'per_user' in text
    assert '|spectral|A|F0G0|9.0909|9.5000|NA|9.5000|NA|' in text
    assert '|waveform|A|F0G1|' in text
    assert '|waveform|C|F1G1|8.5909|9.0000|NA|9.0000|NA|' in text
    assert '|C|F1G1|1.2500 / 1.2500|-0.2500 / -0.2500|0.5000 / 0.5000|' in text
    assert '|3.0000|4.0000|5.0000|NA|6.0000|7.0000|0.8000|1.7000|' in text
    assert '20 ms' in text and '100 ms' in text


def test_scratch_only_and_multiple_schedules_without_diagnostics(tmp_path):
    rows = [score(name, 'A', fraction=f) for name in ('waveform', 'spectral') for f in (.1, 1.)]
    for row in rows:
        row.pop('diagnostics')
        row.pop('by_generalization')
        row.pop('delta_mae_deg')
        if row['training_contract']['label_fraction'] == .1:
            row['training_contract']['steps'] = row['completed_fit_steps'] = 9
    text = report(tmp_path, rows)
    assert '10%' in text and '100%' in text
    assert text.count('|waveform|A|F0G0|9.0909|9.5000|NA|9.5000|NA|') == 2
    assert '|NA|NA|NA|NA|NA|NA|NA|NA|' in text
    assert '|A|F0G0|0.0000 / 0.0000|' in text
    assert 'spectral' not in report(tmp_path, [rows[0]])


def test_show_real_budget_and_keep_full_labels_identical_across_seeds(tmp_path):
    rows = [score('waveform', 'A', seed=i) for i in (0, 1)]
    for row in rows:
        c = row['training_contract']
        c.update(label_seed=None, label_budget=dict(label_seed=c['seed'], label_policy='per_user',
                 label_fraction=.1, selected_records_sha256=c['train_records_sha256'],
                 selected_windows=48, selected_subjects=2, eligible_subjects=2,
                 selected_covered_samples=480000, eligible_covered_samples=4000000, actual_fraction=.12))
    text = report(tmp_path, rows)
    assert text.count('|2 / 2|48|4.00|12.00%|') == 2
    assert '同步双腕' in text and '随训练种子' in text
    for row in rows:
        row['training_contract'].pop('label_budget')
        row['training_contract']['label_fraction'] = 1.
    rows[-1]['training_contract']['train_records_sha256'] = '1' * 64
    with pytest.raises(ValueError, match='training labels'):
        report(tmp_path, rows)


def test_no_pooling_incompatible_diagnostic_counts_or_conditions(tmp_path):
    rows = [score(name, 'A') for name in ('waveform', 'spectral')]
    for i, row in enumerate(rows):
        row['diagnostics']['counts'] = dict(fast_mae_deg=500 + i)
    with pytest.raises(ValueError, match='diagnostic'):
        report(tmp_path, rows)


@pytest.mark.parametrize('mutate', [
    lambda rows: rows.clear(),
    lambda rows: rows.pop(),
    lambda rows: rows.append(rows[0]),
    lambda rows: rows[0].update(full_test_loader=False),
    lambda rows: rows[0]['data_coverage']['test'].update(window_index_sha256='a' * 64),
    lambda rows: rows[0]['data_coverage']['test'].pop('window_index_sha256'),
    lambda rows: rows[0]['training_contract'].update(train_records_sha256='c' * 64),
    lambda rows: rows[0]['training_contract'].update(label_policy='sessions'),
    lambda rows: rows[0]['training_contract'].update(label_seed=11),
    lambda rows: rows[0]['training_contract'].update(seed=7),
    lambda rows: rows[0]['training_contract'].update(train_window_count=21),
    lambda rows: rows[0]['training_contract']['optimizer'].update(learning_rate=.09),
    lambda rows: rows[0].update(checkpoint_sha256=rows[1]['checkpoint_sha256']),
    lambda rows: rows[1]['diagnostics'].update(fast_mae_deg=float('nan')),
    lambda rows: rows[1]['training_contract']['pretrain_contract'].update(external_tasks=['wrist_angle']),
])
def test_reject_mismatched_evaluations(tmp_path, mutate):
    rows = [score(name, arm, seed) for seed in (1, 2)
            for name, arm in [('spectral', 'A'), ('waveform', 'C')]]
    mutate(rows)
    with pytest.raises(ValueError):
        report(tmp_path, rows)
