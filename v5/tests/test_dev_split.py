"""Only synthetic canonical H5 files enter the development split tests."""
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import yaml

from semg_fm.pose_transfer.data import TransferDataModule, prepare


@pytest.fixture
def frozen(canonical_meta_root, canonical_manifest_frame, tmp_path):
    root = canonical_meta_root
    rows = canonical_manifest_frame.to_dict('records')
    base = rows.pop(0)
    for subject, sessions in [('u1', ['visit1', 'visit2', 'visit3']), ('u2', ['visit1'])]:
        for session in sessions:
            for stage in ('open', 'close'):
                for side in ('left', 'right'):
                    name = f'{subject}-{session}-{stage}'
                    rows.append(dict(base, path=f'{name}-{side}.h5', subject_id=subject,
                                     session_id=name, side=side, session=session, stage=stage))
    for split, side in [('val', 'right'), ('test', 'right'), ('train', 'left')]:
        # The left train wrist of the official test recording must remain excluded.
        rows.append(dict(base, path=f'official-{split}.h5', subject_id='u1', side=side,
                         session_id='val' if split == 'val' else 'test', official_split=split,
                         session='official', stage='close'))

    for i, row in enumerate(rows):
        row.update(source_file=Path(row['path']).name, release_intervals='[]',
                   release_split=row['official_split'], release_reference_sha256='f'*64,
                   source_sha256=hashlib.sha256(row['path'].encode()).hexdigest())
        if row['task_id'] == 'pose':
            with h5py.File(root/row['path'], 'w') as h:
                h.attrs.update({key: row[key] for key in ('dataset_id', 'task_id', 'subject_id', 'side',
                               'session_id', 'pair_id', 'official_split', 'source_file', 'sample_rate_hz')})
                h['meta/source_json'] = json.dumps(dict(attributes=dict(
                    session=row.pop('session'), stage=row.pop('stage'), split=row['official_split'])))
                h['labels/joint_angles'] = np.ones((600, 20), dtype='f4')
                h['signal/time_s'] = np.arange(600) / 2000.
                # Make a leaked wrist and incorrect channel averaging observable.
                h['signal/emg'] = np.tile(np.arange(1, 17, dtype='f4') + i, (600, 1))
                h['meta/quality/channel_rms'] = h['signal/emg'][0]
    manifest = tmp_path/'official.csv'
    pd.DataFrame(rows).to_csv(manifest, index=False)
    index = tmp_path/'official.json'
    prepare(root, manifest, index)
    for row in rows:
        if row['path'].startswith('official-'):
            # Metadata checks may stat the file. Opening it as H5 would fail.
            (root/row['path']).write_bytes(b'off limits')
    cfg = tmp_path/'study.yaml'
    cfg.write_text(yaml.safe_dump(dict(output='study', data=dict(root=root.name, manifest=manifest.name,
                   prepared=index.name), training=dict(data=dict(eval_window_ms=100)))))
    return root, manifest, index, cfg, tmp_path/'dev.json'


@pytest.mark.parametrize('unit', ['session', 'stage'])
def test_train_only_index_works_with_ssl_and_pose(frozen, unit):
    from make_dev_split import main
    from semg_fm.pose_transfer.dev_split import check_dev_index
    root, manifest, index, cfg, dest = frozen
    original = [p.read_bytes() for p in (manifest, index)]
    args = ['--config', str(cfg), '--output', str(dest), '--unit', unit]
    main(args)
    first = dest.read_bytes()
    main(args)
    assert dest.read_bytes() == first
    assert [p.read_bytes() for p in (manifest, index)] == original
    check_dev_index(root, manifest, dest, 'auto', official_prepared=index, training_data={'eval_window_ms': 100})
    dev = json.loads(first)
    assert dev['split_policy'] == f'train_{unit}_holdout'
    assert {r['selected_split'] for r in dev['records']} == {'train', 'val'}
    assert all(not r['path'].startswith('official-') for r in dev['records'])
    pose = [r for r in dev['records'] if r['task_id'] == 'pose']
    train = [r for r in pose if r['selected_split'] == 'train']
    val = [r for r in pose if r['selected_split'] == 'val']
    assert len(pose) == 16
    assert len(val) == (4 if unit == 'session' else 8)
    assert {r['subject_id'] for r in val} <= {r['subject_id'] for r in train}
    group = (lambda r: (r['subject_id'], r['budget_session'])) if unit == 'session' else (lambda r: r['stage'])
    assert not {group(r) for r in train} & {group(r) for r in val}
    assert not {r['session_id'] for r in train} & {r['session_id'] for r in val}
    arrays = []
    for record in train:
        with h5py.File(root/record['path'], 'r') as h:
            arrays.append(h['signal/emg'][:])
    expected = np.sqrt(np.mean(np.square(np.concatenate(arrays), dtype='f8')))
    assert dev['scales']['canonical/pose'] == pytest.approx(expected)
    assert dev['scales']['canonical/typing'] == json.loads(index.read_text())['scales']['canonical/typing']
    options = dict(root=root, manifest=manifest, prepared=dest, window_ms=100, stride_ms=100,
                   eval_window_ms=100, batch_size=2, batches_per_epoch=1, source_alpha=.5)
    for action, sources in [('pretrain', 'all'), ('pretrain', 'pose'), ('finetune', 'pose')]:
        dm = TransferDataModule(options, action, sources, seed=0)
        dm.setup()
        samples = dm.datasets['train']
        assert {r['path'] for r in samples.records if r['task_id'] == 'pose'} == {r['path'] for r in train}
        assert samples[0]['emg'].isfinite().all()
        if action == 'finetune':
            assert {r['path'] for r in dm.datasets['val'].records} == {r['path'] for r in val}


def test_frozen_v3_channel_rms_counts_only_eligible_samples(frozen):
    from make_dev_split import main
    root, _, index, cfg, dest = frozen
    parent = json.loads(index.read_text())
    parent['version'] = 3
    parent.pop('gni_clock')
    parent['scales']['canonical/pose'] = [500.] * 16
    for row in parent['records']:
        if row['subject_id'] == 'u2':
            row['segments'] = [[0, 250]]
            with h5py.File(root/row['path'], 'r+') as h:
                h['signal/emg'][250:] = 999.
                h['meta/quality/channel_rms'][:] = 777.
    index.write_text(json.dumps(parent))
    main(['--config', str(cfg), '--output', str(dest)])
    artifact = json.loads(dest.read_text())
    parts = []
    for r in artifact['records']:
        if r['selected_split'] == 'train' and r['task_id'] == 'pose':
            with h5py.File(root/r['path'], 'r') as h:
                parts.extend(h['signal/emg'][a:b] for a, b in r['segments'])
    expected = np.sqrt(np.mean(np.square(np.concatenate(parts), dtype='f8'), axis=0))
    np.testing.assert_allclose(artifact['scales']['canonical/pose'], expected)


def test_recheck_rejects_tampering_and_overwrites(frozen):
    from make_dev_split import main
    from semg_fm.pose_transfer.dev_split import check_dev_index
    root, manifest, index, cfg, dest = frozen
    args = ['--config', str(cfg), '--output', str(dest)]
    main(args)
    original = json.loads(dest.read_text())
    for field, value in [('scales', {'canonical/pose': 7.}), ('records', original['records'][1:]),
                         ('split_policy', 'official_release')]:
        dest.write_text(json.dumps(dict(original, **{field: value})))
        with pytest.raises(ValueError):
            check_dev_index(root, manifest, dest, 'auto', official_prepared=index,
                            training_data={'eval_window_ms': 100})
    for path in (manifest, index, cfg, dest):
        before = path.read_bytes()
        with pytest.raises(ValueError):
            main(['--config', str(cfg), '--output', str(path)])
        assert path.read_bytes() == before


def test_require_a_known_user_with_full_windows(frozen):
    from make_dev_split import main
    _, _, index, cfg, dest = frozen
    parent = json.loads(index.read_text())
    for r in parent['records']:
        if r['task_id'] == 'pose' and r['budget_session'] != 'visit1':
            r['segments'] = [[0, 199]]
    index.write_text(json.dumps(parent))
    with pytest.raises(ValueError, match='known|eligible'):
        main(['--config', str(cfg), '--output', str(dest)])
    assert not dest.exists()


def test_check_data_uses_only_development_records(frozen):
    from make_dev_split import main
    from run_pipeline import main as pipeline
    _, _, _, cfg, dest = frozen
    options = yaml.safe_load(cfg.read_text())
    options.update(study=dict(external_fractions=[1.], optimize=False, tune_steps_lrs=[]),
                   training=dict(data=dict(eval_window_ms=100, window_ms=100, stride_ms=100,
                                           label_policy='per_user', batch_size=2),
                                 trainer=dict(devices=1, accumulate_grad_batches=1),
                                 optimizer=dict(warmup_steps=0)))
    cfg.write_text(yaml.safe_dump(options))
    main(['--config', str(cfg), '--output', str(dest)])
    args = ['--config', str(cfg), '--dev-index', str(dest)]
    with pytest.raises(ValueError, match='validation-only'):
        pipeline(args)
    report = pipeline(args + ['--check-data'])
    assert report['split_policy'] == 'train_session_holdout'
    assert report['development']['validation_users'] == 1
    assert set(report['pose']) == {'train', 'val'}
    assert all(b['validation_users_without_labels'] == 0 for b in report['label_budgets'].values())
    assert report['ssl']['B']['windows'] == report['pose']['train']['windows']
    assert not (cfg.parent/'study').exists()


def test_stage_holdout_excludes_other_stage_on_simultaneous_wrist(frozen):
    from make_dev_split import main
    root, _, index, cfg, dest = frozen
    parent = json.loads(index.read_text())
    for r in parent['records']:
        if r['session_id'].startswith('u2-') and r['side'] == 'right':
            r['stage'] = 'open' if r['stage'] == 'close' else 'close'
            with h5py.File(root/r['path'], 'r+') as h:
                attrs = json.loads(h['meta/source_json'][()])
                attrs['attributes']['stage'] = r['stage']
                h['meta/source_json'][()] = json.dumps(attrs)
    index.write_text(json.dumps(parent))
    main(['--config', str(cfg), '--output', str(dest), '--unit', 'stage'])
    dev = json.loads(dest.read_text())
    assert dev['development']['excluded_pose_records'] == 4
    assert all(r['subject_id'] != 'u2' for r in dev['records'])


def test_holdout_rejects_unknown_stages_and_changed_session(frozen):
    from make_dev_split import main
    _, _, index, cfg, dest = frozen
    parent = json.loads(index.read_text())
    row = next(r for r in parent['records'] if r['subject_id'] == 'u2')
    row['budget_session'] = 'invented'
    index.write_text(json.dumps(parent))
    args = ['--config', str(cfg), '--output', str(dest)]
    with pytest.raises(ValueError, match='session'):
        main(args)
    row['stage'] = 'unknown'
    index.write_text(json.dumps(parent))
    with pytest.raises(ValueError, match='stage'):
        main(args + ['--unit', 'stage'])
    assert not dest.exists()


def test_dev_index_rejects_type_coercion_and_malformed_inputs(frozen):
    from make_dev_split import main
    from semg_fm.pose_transfer.dev_split import check_dev_index
    root, manifest, index, cfg, dest = frozen
    main(['--config', str(cfg), '--output', str(dest)])
    dev = json.loads(dest.read_text())
    dev['records'][0]['segments'][0][0] = False
    for value in (dev, None):
        dest.write_text(json.dumps(value))
        with pytest.raises(ValueError):
            check_dev_index(root, manifest, dest, 'auto', official_prepared=index,
                            training_data={'eval_window_ms': 100})


def test_fraction_ranking_is_exact_stable_and_seeded():
    from semg_fm.pose_transfer.dev_split import _holdout
    rows = [dict(dataset_id='pose', subject_id='user', session_id=str(i), path=str(i),
                 budget_session=str(i), pair_id='', segments=[[0, 300]], source_sha256=str(i))
            for i in range(100)]
    _, val, _ = _holdout(rows, 'session', .07, 0, 300, 300)
    assert len(val) == 7
    assert _holdout(rows[::-1], 'session', .07, 0, 300, 300)[1] == val
    assert _holdout(rows, 'session', .07, 1, 300, 300)[1] != val


def test_invalid_window_does_not_publish_dev_file(frozen):
    from make_dev_split import main
    _, _, _, cfg, dest = frozen
    options = yaml.safe_load(cfg.read_text())
    options['training']['data']['eval_window_ms'] = 0
    cfg.write_text(yaml.safe_dump(options))
    with pytest.raises(ValueError, match='window'):
        main(['--config', str(cfg), '--output', str(dest)])
    assert not dest.exists()
