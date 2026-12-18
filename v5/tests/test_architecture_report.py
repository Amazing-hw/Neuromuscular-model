"""Pair the exact frozen validation/test grid across encoder architectures."""
import hashlib
import json

import pytest

from semg_fm.pose_transfer.architecture_report import architecture_report
from semg_fm.pose_transfer.study_workflow import PoseRun
from test_performance import score


def _write(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(row), encoding='utf8')


def _grid(root, *, mode='joint', seeds=(1,), fractions=(.1,)):
    outputs = {}
    cells = {'factorial': [(0, 0), (0, 1), (1, 0), (1, 1)], 'joint': [(1, 1)],
             'delta': [(0, 0), (0, 1)], 'supervised': [(0, 0)]}
    for name, options in [('base', {}), ('ring', dict(ring_attention=True))]:
        out = outputs[name] = root/name
        study = dict(frontends=['waveform'], seeds=seeds, label_fractions=fractions, horizons=[1, 5],
                     motion_weight=.25, delta_weight=.5, motion_study=mode)
        fits, tests = [], []
        for seed in seeds:
            for fraction in fractions:
                for f, g in cells[mode]:
                    arms = 'BCD' if mode == 'factorial' and f else 'ABCD'
                    for arm in ('A' if mode == 'supervised' else arms):
                        obj = 'reconstruction' if arm == 'A' else ('motion100' if f else 'wide100')
                        recipe = PoseRun(arm, fraction, input_frontend='waveform', objective=obj, delta=bool(g))
                        job = dict(**recipe.arguments(), seed=seed)
                        digest = hashlib.sha256(f'{name}/{job}'.encode()).hexdigest()
                        gain = dict(A=0, B=1, C=2, D=1)[arm]
                        if name == 'ring':
                            gain += dict(A=1, B=0, C=seed + 1, D=-1)[arm]
                        fits.append(dict(**job, sha256=digest, checkpoint='best.ckpt',
                                         val_mae_deg=10.-gain, val_subject_macro_mae_deg=12.-2*gain))
                        tests.append(dict(**job, selection_sha=None))
                        row = score('waveform', arm, seed, fraction=fraction, gain=gain, f=f, g=g)
                        row['checkpoint_sha256'] = digest
                        contract = row['training_contract']
                        contract['model'].update(options)
                        if arm != 'A':
                            pre = contract['pretrain_contract']
                            contract['init_encoder_sha256'] = hashlib.sha256(f'{name}/{arm}/{seed}/{f}'.encode()).hexdigest()
                            counts = {'pose': 12} if arm == 'B' else {'typing': 12}
                            if arm == 'D':
                                counts.update(pose=12)
                            steps = 6 * len(counts)
                            pre.update(model=contract['model'].copy(), source_window_counts=counts,
                                       steps=steps, actual_steps=steps, updates_per_epoch=steps // 2,
                                       train_window_count=sum(counts.values()))
                        _write(out/'jobs'/str(len(fits))/'evaluation.json', row)
        recipe = dict(version=2, study=study, architecture_pairing_sha256='1'*64,
                      architecture=dict(name=name, options=options, encoder_parameters=90, pose_parameters=120),
                      validation_fits=fits[::-1], tests=tests)
        _write(out/'reports/frozen_recipe.json', recipe)
    return outputs


def test_validation_uses_only_frozen_scores_and_pairs_seeds(tmp_path):
    outputs = _grid(tmp_path, seeds=(3, 1), fractions=(.1, 1.))
    for path in tmp_path.rglob('evaluation.json'):
        path.write_text('do not read test results')
    text = architecture_report(outputs, validation_only=True)
    assert text == architecture_report(dict(reversed(outputs.items())), validation_only=True)
    assert '验证集' in text and 'waveform' in text and '10%' in text and '100%' in text
    assert '|ring|90|120|' in text and 'ring_attention' in text
    assert text.count('|F1G1|C|ring|5.0000|2.0000|3.0000|6.0000|') == 2
    assert '|F1G1|A−C|ring|4.0000|8.0000|2.0000|4.0000|' in text
    assert '|F1G1|B−D|ring|-1.0000|-2.0000|-1.0000|-2.0000|' in text
    assert '1.0000 / 2.0000|3.0000 / 6.0000|' in text


def test_full_factorial_pairs_test_scores_reusing_scratch_by_g(tmp_path):
    outputs = _grid(tmp_path, mode='factorial', seeds=(1, 3), fractions=(.1, 1.))
    text = architecture_report(outputs, validation_only=False)
    assert '测试集' in text and '10%' in text and '100%' in text
    for condition in ['F0G0', 'F0G1', 'F1G0', 'F1G1']:
        assert text.count(f'|{condition}|C|ring|4.0909|4.5000|3.0000|3.0000|') == 2
        assert f'|{condition}|A−C|ring|4.0000|4.0000|2.0000|2.0000|' in text
        assert f'|{condition}|B−D|ring|-1.0000|-1.0000|-1.0000|-1.0000|' in text
    assert text.count('|A|ring|') == 4


@pytest.mark.parametrize('validation_only', [True, False])
def test_delta_and_scratch_screen_do_not_claim_unrun_transfers(tmp_path, validation_only):
    outputs = _grid(tmp_path/'delta', mode='delta')
    text = architecture_report(outputs, validation_only=validation_only)
    assert '|F0G0|A−C|ring|' in text and '|F0G1|B−D|ring|' in text
    assert '|F1' not in text
    outputs = _grid(tmp_path/'scratch', mode='supervised')
    text = architecture_report(outputs, validation_only=validation_only)
    assert '|F0G0|A|ring|' in text and '纯监督' in text
    assert '外部预训练收益' not in text and 'A−C' not in text and 'B−D' not in text


def test_base_alone_is_valid_but_base_is_required(tmp_path):
    outputs = _grid(tmp_path)
    text = architecture_report({'base': outputs['base']}, validation_only=False)
    assert '|F1G1|A−C|base|2.0000|2.0000|0.0000|0.0000|' in text
    with pytest.raises(ValueError, match='base'):
        architecture_report({'ring': outputs['ring']}, validation_only=True)


@pytest.mark.parametrize('mutate', [
    lambda r: r.update(architecture_pairing_sha256='a' * 64),
    lambda r: r.pop('architecture_pairing_sha256'),
    lambda r: r['architecture'].update(name='base'),
    lambda r: r['architecture'].update(options={'ring_attention': 1}),
    lambda r: r['architecture'].update(options={'dropout': True}),
    lambda r: r['architecture'].update(pose_parameters=-1),
    lambda r: r['study'].update(motion_weight=.125),
    lambda r: r['validation_fits'].pop(),
    lambda r: r['validation_fits'].append(r['validation_fits'][0]),
    lambda r: r['validation_fits'][0].update(sha256=r['validation_fits'][1]['sha256']),
    lambda r: r['validation_fits'][0].update(val_mae_deg=float('nan')),
    lambda r: r['validation_fits'][0].update(seed=2),
    lambda r: r['validation_fits'][0].update(labels=1.),
    lambda r: r['validation_fits'][0].update(input_frontend='spectral'),
    lambda r: r['validation_fits'][0].update(objective='wide100'),
    lambda r: r['validation_fits'][0].update(delta=None),
    lambda r: r['validation_fits'][0].update(fixed=0),
    lambda r: r['validation_fits'][0].update(other_schedule=True),
    lambda r: r['validation_fits'][0].update(lr=.02),
])
def test_validation_rejects_mismatched_recipes(tmp_path, mutate):
    outputs = _grid(tmp_path)
    path = outputs['ring']/'reports/frozen_recipe.json'
    recipe = json.loads(path.read_bytes())
    mutate(recipe)
    _write(path, recipe)
    with pytest.raises(ValueError):
        architecture_report(outputs, validation_only=True)


@pytest.mark.parametrize('issue', ['plan', 'extra', 'missing', 'duplicate', 'weight', 'window', 'labels',
                                   'optimizer', 'pretraining', 'flag', 'model', 'clock', 'condition'])
def test_test_report_requires_matching_frozen_evaluations(tmp_path, issue):
    outputs = _grid(tmp_path)
    path = outputs['ring']/'reports/frozen_recipe.json'
    recipe = json.loads(path.read_bytes())
    if issue == 'plan':
        recipe['tests'].pop()
        _write(path, recipe)
    if issue == 'extra':
        recipe['tests'][0]['other_schedule'] = True
        _write(path, recipe)
    # Change all four groups for the ring variant so within-variant checks
    # alone cannot detect a different label set, protocol or test population.
    for path in (outputs['ring']/'jobs').rglob('evaluation.json'):
        row = json.loads(path.read_bytes())
        c = row['training_contract']
        if issue == 'missing':
            path.unlink()
            break
        if issue == 'duplicate':
            _write(outputs['ring']/'jobs/extra/evaluation.json', row)
            break
        if issue == 'weight':
            row['checkpoint_sha256'] = '3' * 64
            _write(path, row)
            break
        if issue == 'window':
            row['data_coverage']['test']['window_index_sha256'] = 'b' * 64
        if issue == 'labels':
            c.update(train_records_sha256='c' * 64)
        if issue == 'optimizer':
            c['optimizer']['learning_rate'] = .005
        if issue == 'condition':
            c['pose_loss']['delta_weight'] = 0.
        if issue == 'pretraining' and 'pretrain_contract' in c:
            c['pretrain_contract']['train_records_sha256'] = 'd' * 64
        for stage in [c, c.get('pretrain_contract', c)]:
            if issue == 'flag':
                stage['model']['ring_attention'] = 1
            if issue == 'clock':
                stage['model']['patch_samples'] = 20
            if issue == 'model':
                stage['model']['d_model'] = 64
        _write(path, row)
    with pytest.raises(ValueError):
        architecture_report(outputs, validation_only=False)
