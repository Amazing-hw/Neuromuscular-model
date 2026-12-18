"""End-to-end data entrypoints including the five unmodified raw converters."""
import json
from pathlib import Path
import shutil

import h5py
import pytest

from semg_fm.pose_transfer.pipeline_inputs import CONVERTERS, prepare_inputs


@pytest.fixture
def raw_config(tmp_path, emg2pose_h5, qwerty_h5, gni_h5_by_task):
    raw = {task: tmp_path / 'raw' / task for task in CONVERTERS}
    for directory in raw.values():
        directory.mkdir(parents=True)
    for i, split in enumerate(('train', 'val', 'test')):
        path = raw['pose'] / f'pose_{split}.h5'
        shutil.copyfile(emg2pose_h5, path)
        with h5py.File(path, 'r+') as h5:
            group = h5['emg2pose']
            group.attrs.update(subject_id=f'user_{i}', session_id=f'visit_{i}', split=split)
            signal = group['timeseries'][:]
            signal['emg'] = 1
            group['timeseries'][:] = signal
    shutil.copyfile(qwerty_h5, raw['typing'] / qwerty_h5.name)
    for task, path in gni_h5_by_task.items():
        shutil.copyfile(path, raw[task] / path.name)

    refs = tmp_path / 'reference'
    refs.mkdir()
    pose = refs / 'metadata.csv'
    pose.write_text('filename,split\npose_train.h5,train\npose_val.h5,val\npose_test.h5,test\n')
    typing = refs / 'generic.yaml'
    typing.write_text('dataset:\n  train: [{session: typing_1}]\n  val: []\n  test: []\n')
    for path in gni_h5_by_task.values():
        (refs / f'{path.stem}_corpus.csv').write_text(f'dataset,split,start,end\n{path.name},train,-inf,inf\n')
    return dict(output=tmp_path/'run', data=dict(root=tmp_path/'canonical', raw=raw,
                references=dict(pose_metadata=pose, typing_config=typing, gni_dir=refs)))


def test_three_real_inputs_reuse_release_and_index(raw_config, tmp_path):
    cfg = raw_config
    root, manifest, prepared = prepare_inputs(cfg, plan=True)
    assert not root.exists() and not prepared.exists()
    assert prepare_inputs(cfg) == (root, manifest, prepared)
    record = json.loads(prepared.read_text())
    assert len(record['records']) == 8
    assert all(len(Path(r['path']).parts) == 4 for r in record['records'])
    assert {r['task_id'] for r in record['records']} == set(CONVERTERS)
    assert len({r['pair_id'] for r in record['records'] if r['task_id'] == 'typing'}) == 1
    original = [p.read_bytes() for p in (manifest, prepared)]
    assert prepare_inputs(cfg) == (root, manifest, prepared)
    canonical = dict(cfg, data=dict(cfg['data'], raw=None))
    assert prepare_inputs(canonical) == (root, manifest, prepared)
    fast = dict(output=tmp_path/'next', data=dict(root=root, manifest=manifest, prepared=prepared))
    assert prepare_inputs(fast) == (root, manifest, prepared)
    assert not fast['output'].exists()
    assert [p.read_bytes() for p in (manifest, prepared)] == original
    fast['data'].pop('prepared')
    _, _, regenerated = prepare_inputs(fast)
    assert prepared.read_bytes() == regenerated.read_bytes()


def test_raw_source_change_stops_before_replacing_previous_outputs(raw_config):
    _, manifest, prepared = prepare_inputs(raw_config)
    protected = [p.read_bytes() for p in (manifest, prepared)]
    source = next(raw_config['data']['raw']['pose'].glob('*.h5'))
    with h5py.File(source, 'r+') as h5:
        h5.attrs['changed'] = 1
    with pytest.raises(ValueError, match='Raw source content'):
        prepare_inputs(raw_config)
    assert [p.read_bytes() for p in (manifest, prepared)] == protected


def test_restart_unpublished_aggregate_uses_completed_sources(raw_config, monkeypatch):
    import semg_h5.convert_gni_handwriting as handwriting
    import semg_h5.convert_emg2pose as pose
    convert = handwriting.convert_file

    def interruption(*args, **kwargs):
        raise RuntimeError('artificial interruption')
    monkeypatch.setattr(handwriting, 'convert_file', interruption)
    with pytest.raises(RuntimeError, match='artificial'):
        prepare_inputs(raw_config)
    assert not (raw_config['data']['root'] / 'manifest.csv').exists()
    monkeypatch.setattr(handwriting, 'convert_file', convert)
    monkeypatch.setattr(pose, 'convert_file', lambda *a, **kw: pytest.fail('completed pose converted again'))
    assert prepare_inputs(raw_config)[2].is_file()


def test_stale_or_ambiguous_inputs_are_rejected(raw_config, tmp_path):
    root, manifest, prepared = prepare_inputs(raw_config)
    data = dict(root=root, manifest=manifest, prepared=prepared)
    with pytest.raises(ValueError, match='manifest or references'):
        prepare_inputs(dict(output=tmp_path, data=dict(data, references=raw_config['data']['references'])), plan=True)
    with pytest.raises(ValueError, match=r'GNI clock.*auto.*data.gni_clock.*raw'):
        prepare_inputs(dict(output=tmp_path, data=dict(data, gni_clock='raw')))
    artifact = json.loads(prepared.read_text())
    artifact['records'][0]['selected_split'] = 'bad'
    corrupt = tmp_path/'bad.json'
    corrupt.write_text(json.dumps(artifact))
    with pytest.raises(ValueError, match='identities or splits'):
        prepare_inputs(dict(output=tmp_path, data=dict(data, prepared=corrupt)))
    manifest.write_bytes(manifest.read_bytes() + b'\n')
    with pytest.raises(ValueError, match='official release manifest'):
        prepare_inputs(dict(output=tmp_path, data=data))


def test_plan_does_not_open_files_or_create_outputs(tmp_path):
    root = tmp_path/'canonical'
    work = tmp_path/'study'
    manifest = tmp_path/'existing.csv'
    result = prepare_inputs(dict(data=dict(root=root, manifest=manifest), output=work), plan=True)
    assert result == (root, manifest, work/'inputs'/'prepared.json')
    assert not work.exists() and not root.exists()


def test_changed_official_reference_keeps_existing_release_untouched(raw_config):
    _, manifest, _ = prepare_inputs(raw_config)
    frozen = manifest.read_bytes()
    typing = raw_config['data']['references']['typing_config']
    typing.write_text(typing.read_text() + '# revision\n')
    with pytest.raises(ValueError, match='Existing output differs'):
        prepare_inputs(raw_config)
    assert manifest.read_bytes() == frozen


def test_frozen_index_rechecks_relocated_h5_headers(raw_config):
    root, manifest, prepared = prepare_inputs(raw_config)
    chosen = json.loads(prepared.read_text())['records'][0]['path']
    with h5py.File(root / chosen, 'r+') as record:
        record.attrs['source_file'] = 'wrong.h5'
    with pytest.raises(ValueError, match='Canonical H5 identity'):
        prepare_inputs(dict(output=raw_config['output'], data=dict(root=root, manifest=manifest, prepared=prepared)))

@pytest.mark.parametrize('bad', [[[0, 0]], [[-1, 1]], [[0, 2**40]], [[0, 2], [1, 3]],
                                 [[2, 3], [0, 1]], [[False, 1]], [[0, 1.5]], [3], None])
def test_frozen_index_checks_segment_geometry(raw_config, bad):
    root, manifest, prepared = prepare_inputs(raw_config)
    index = json.loads(prepared.read_text())
    index['records'][0]['segments'] = bad
    prepared.write_text(json.dumps(index))
    with pytest.raises(ValueError, match='segments'):
        prepare_inputs(dict(output=raw_config['output'], data=dict(root=root, manifest=manifest, prepared=prepared)))


def test_v3_accepts_adjacent_and_empty_segments(raw_config):
    root, manifest, prepared = prepare_inputs(raw_config)
    index = json.loads(prepared.read_text())
    index['version'] = 3
    index.pop('gni_clock', None)
    index['records'][0]['segments'] = [[0, 1], [1, 2]]
    index['records'][1]['segments'] = []
    prepared.write_text(json.dumps(index))
    assert prepare_inputs(dict(output=raw_config['output'], data=dict(root=root, manifest=manifest,
                                                                      prepared=prepared)))[2] == prepared


@pytest.mark.parametrize('field', ['subject_id', 'session_id', 'pair_id', 'side', 'dataset_id', 'source_file'])
def test_frozen_records_bind_manifest_identity(raw_config, field):
    root, manifest, prepared = prepare_inputs(raw_config)
    index = json.loads(prepared.read_text())
    index['records'][0][field] = 'wrong'
    prepared.write_text(json.dumps(index))
    with pytest.raises(ValueError, match='identities or splits'):
        prepare_inputs(dict(output=raw_config['output'], data=dict(root=root, manifest=manifest, prepared=prepared)))


@pytest.mark.parametrize('malformation', ['rows', 'width', 'missing', 'ik'])
def test_frozen_index_checks_pose_label_headers(raw_config, malformation):
    root, manifest, prepared = prepare_inputs(raw_config)
    pose = next(r for r in json.loads(prepared.read_text())['records'] if r['task_id'] == 'pose')
    n, d = pose['sample_count'], pose['output_dim']
    with h5py.File(root / pose['path'], 'r+') as h5:
        name = 'labels/no_ik_failure' if malformation == 'ik' else 'labels/joint_angles'
        if name in h5:
            del h5[name]
        if malformation != 'missing':
            shape = {'rows': (n - 1, d), 'width': (n, d + 1), 'ik': (n, 1)}[malformation]
            h5.create_dataset(name, shape=shape)
    with pytest.raises(ValueError, match='joint_angles|no_ik_failure'):
        prepare_inputs(dict(output=raw_config['output'], data=dict(root=root, manifest=manifest, prepared=prepared)))

