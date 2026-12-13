"""Paired input effects and changes in transfer benefit on identical users."""
from hashlib import sha256
import json

import pytest

from test_transfer_comparison import run


def matrix(frontends=('waveform', 'spectral'), seeds=(0, 1)):
    rows = []
    for name in frontends:
        for seed in seeds:
            # The users have 100 and 1,000 valid angles. D's improvement moves
            # between them across seeds, so pooling seed-user cells is wrong.
            effects = ((0, 0), (1, 1), (2, 2), (2, 2)) if name == 'waveform' else (
                (1, 1), (2, 2), (5, 3), (5, 2) if seed == 0 else (3, 4))
            for arm, gain in zip('ABCD', effects):
                row = run(arm, seed=seed, effects=gain)
                key = f'{name}/{seed}/{arm}'
                row['checkpoint_sha256'] = sha256(key.encode()).hexdigest()
                row['data_coverage']['test']['window_index_sha256'] = '1' * 64
                c = row['training_contract']
                c['model']['input_frontend'] = name
                if arm != 'A':
                    c['pretrain_contract']['model']['input_frontend'] = name
                    c['init_encoder'] = key + '/ssl.ckpt'
                    c['init_encoder_sha256'] = sha256(c['init_encoder'].encode()).hexdigest()
                rows.append(row)
    return rows


def report(tmp_path, rows):
    from semg_fm.pose_transfer.input_comparison import input_report
    paths = []
    for i, row in enumerate(rows):
        path = tmp_path / f'{i}.json'
        path.write_text(json.dumps(row), encoding='utf8')
        paths.append(path)
    return input_report(paths)


def test_differences_pair_seeds_and_average_within_user_before_bootstrap(tmp_path):
    rows = matrix()
    text = report(tmp_path, rows)
    assert report(tmp_path, rows[::-1]) == text
    assert '|spectral|B-D|0.2727 / 1.5000|1.9091 / 1.5000|' in text
    assert '|spectral|D|0.2727 / 1.5000|1.9091 / 1.5000|' in text
    assert ('|spectral|Δ(B-D)|-0.7273 / 0.5000|0.9091 / 0.5000|'
            '0.0909 [-0.7273, 0.9091]|0.5000 [0.0000, 1.0000]|') in text
    assert '|spectral|Δ(A-C)|0.1818 / 1.0000|0.1818 / 1.0000|' in text
    for arm in 'ABCD':
        assert f'|spectral|{arm}|' in text
    assert '95% CI' in text
    assert '|输入|A|B|C|D|' in text
    assert f"|waveform|{rows[0]['mae_deg']:.4f} / " in text


def test_two_spectral_variants_can_compare_without_waveform(tmp_path):
    text = report(tmp_path, matrix(('triband', 'spectral')))
    assert '|triband|Δ(B-D)|' in text
    assert '相对 spectral' in text


@pytest.mark.parametrize('name', ['waveform', 'spectral', 'triband', 'mpf_local', 'logspec', 'mpf_log'])
def test_single_input_reports_all_arms_and_one_seed_interval_is_na(tmp_path, name):
    text = report(tmp_path, matrix((name,), (7,)))
    for comparison in ('A-B', 'A-C', 'B-D', 'A-D', 'B-C'):
        assert f'|{name}|{comparison}|' in text
    assert '种子 7' in text and ' NA|' in text
    assert 'Δ(B-D)' not in text


def test_full_pass_preserves_exposure_controls_and_reports_actual_compute(tmp_path):
    rows = matrix(('waveform', 'triband'), (0,))
    tasks = ('pose', 'typing', 'wrist_angle', 'discrete_gesture', 'handwriting')
    for row in rows:
        arm = row['experiment']
        if arm == 'A':
            continue
        names = {'B': tasks[:1], 'C': tasks[1:], 'D': tasks}[arm]
        updates = 3 * len(names)
        pre = row['training_contract']['pretrain_contract']
        pre.update(ssl_sampling='full_pass', source_window_counts=dict.fromkeys(names, 12),
                   train_window_count=4 * updates, updates_per_epoch=updates, ssl_epochs=2,
                   verified_epochs=2, steps=2 * updates, actual_steps=2 * updates)
    text = report(tmp_path, rows)
    assert 'B 组 6 次、C 组 24 次、D 组 30 次' in text
    assert '投影层参数量' in text
    rows[-1]['training_contract']['pretrain_contract']['source_window_counts']['pose'] = 10
    with pytest.raises(ValueError, match='count|coverage'):
        report(tmp_path, rows)


@pytest.mark.parametrize('change', [
    lambda rows: rows.pop(),
    lambda rows: rows.append(rows[0]),
    lambda rows: rows.clear(),
    lambda rows: rows[0]['training_contract'].update(label_fraction=.1),
    lambda rows: rows[0]['training_contract'].update(protocol_version=1),
    lambda rows: rows[0]['training_contract']['model'].pop('input_frontend'),
    lambda rows: rows[0]['training_contract']['model'].update(input_frontend='unknown'),
    lambda rows: rows[0]['training_contract']['model'].update(input_frontend=['spectral']),
    lambda rows: rows[0]['training_contract'].update(init_encoder_sha256='e'*64),
    lambda rows: rows[1]['training_contract'].pop('init_encoder_sha256'),
    lambda rows: rows[-1]['training_contract']['pretrain_contract']['model'].update(input_frontend='waveform'),
    lambda rows: rows[-1]['training_contract']['pretrain_contract'].update(train_records_sha256='e'*64),
    lambda rows: rows[-1]['training_contract']['pretrain_contract'].update(source_window_counts={'other': 1}),
    lambda rows: rows[-1]['training_contract'].update(init_encoder_sha256=rows[3]['training_contract']['init_encoder_sha256']),
    lambda rows: rows[-1].update(checkpoint_sha256=rows[3]['checkpoint_sha256']),
])
def test_rejects_incomplete_or_inconsistent_matrix(tmp_path, change):
    rows = matrix(seeds=(0,))
    change(rows)
    with pytest.raises(ValueError):
        report(tmp_path, rows)


@pytest.mark.parametrize('change', [
    lambda r: r['training_contract'].update(train_records_sha256='f'*64),
    lambda r: r['training_contract']['trainer'].update(deterministic=False),
    lambda r: r['data_coverage']['test'].update(window_index_sha256='9'*64),
    lambda r: r.update(evaluation_precision='bf16-mixed'),
    lambda r: r.update(protocol='changed'),
])
def test_even_internally_matched_inputs_must_share_controls(tmp_path, change):
    rows = matrix(seeds=(0,))
    for row in rows[4:]:
        change(row)
    with pytest.raises(ValueError, match='controls'):
        report(tmp_path, rows)


def test_no_intersection_only_pairing_and_no_missing_test_fingerprint(tmp_path):
    rows = matrix(('spectral',), (1,)) + matrix(('triband',), (2,))
    with pytest.raises(ValueError, match='seed'):
        report(tmp_path, rows)
    for row in rows[:4]:
        row['data_coverage']['test'].pop('window_index_sha256')
    with pytest.raises(ValueError, match='window'):
        report(tmp_path, rows[:4])
