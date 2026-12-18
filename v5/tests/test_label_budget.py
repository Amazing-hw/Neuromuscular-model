"""Train-only supervision budgets and external source selection on frozen indices."""
import hashlib
import json

import pytest

from semg_fm.pose_transfer.data import TransferDataModule
from semg_fm.pose_transfer.protocol import TASKS, select_sessions, source_key
from semg_fm.reproducibility import manifest_digest


def record(user, take, side='left', split='train', task='pose'):
    path = f'{task}/{split}/{user}-{take}-{side}.h5'
    return dict(dataset_id=f'data_{task}', task_id=task, subject_id=user, side=side,
                budget_session=f'visit-{take // 4}', session_id=f'take-{take}',
                selected_split=split, path=path, source_sha256=hashlib.sha256(path.encode()).hexdigest(),
                segments=[[0, 529], [550, 730], [800, 1200]], sample_count=1200)


@pytest.fixture
def rows():
    paired = [record(user, take, side) for user in ('a', 'b', 'c') for take in range(8)
              for side in ('left', 'right')]
    return paired + [dict(record('short', 0), segments=[[0, 90]]),
                     record('held', 0, split='val'), record('held', 1, split='test')]


def build(tmp_path, rows, fraction=.25, seed=42, action='finetune', sources='pose', **options):
    manifest = tmp_path / 'split.csv'
    manifest.write_text('placeholder')
    prepared = tmp_path / 'prepared.json'
    prepared.write_text(json.dumps(dict(records=rows, scales={source_key(r): 1. for r in rows},
                                        manifest_sha256=manifest_digest(manifest))))
    cfg = dict(manifest=manifest, prepared=prepared, root=tmp_path, ssl_sampling='full_pass',
               window_ms=100, stride_ms=50, eval_window_ms=100, batch_size=2,
               batches_per_epoch=5, source_alpha=0., num_workers=0, **options)
    dm = TransferDataModule(cfg, action, sources, seed, label_fraction=fraction)
    dm.setup()
    return dm


def paths(dm):
    return {r['path'] for r in dm.datasets['train'].records}


def test_per_user_nested_bilateral_recordings_and_unique_coverage(tmp_path, rows):
    runs = [build(tmp_path, rows, f, label_policy='per_user', label_seed=7)
            for f in (.01, .25, .5, 1.)]
    assert paths(runs[0]) < paths(runs[1]) < paths(runs[2]) < paths(runs[3])
    for dm, n in zip(runs, (1, 2, 4, 8)):
        assert dm.datasets['val'].records == [rows[-2]]
        for user in ('a', 'b', 'c'):
            selected = [r for r in dm.datasets['train'].records if r['subject_id'] == user]
            left, right = [{r['session_id'] for r in selected if r['side'] == s}
                           for s in ('left', 'right')]
            assert left == right and len(left) == n
        report = dm.summary['label_budget']
        assert report['label_policy'] == 'per_user' and report['label_seed'] == 7
        assert report['eligible_subjects'] == report['selected_subjects'] == 3
        assert report['eligible_recordings'] == 24 and report['selected_recordings'] == 3 * n
        assert report['eligible_sessions'] == 6
        assert report['eligible_records'] == 48 and report['selected_records'] == n * 6
        # Per wrist, 4 + 3 windows of 200 points with stride 100 cover 500 + 400.
        assert report['eligible_windows'] == 48 * 7
        assert report['selected_windows'] == len(dm.datasets['train']) == n * 6 * 7
        assert report['eligible_covered_samples'] == 48 * 900
        assert report['selected_covered_samples'] == dm.summary['train']['covered_samples'] == n * 6 * 900
        assert report['actual_fraction'] == n / 8
    assert runs[0].summary['label_budget']['label_fraction'] == .01
    assert [r['path'] for r in runs[-1].datasets['train'].records] == [r['path'] for r in rows[:-2]]


def test_per_user_nearest_duration_prefix_depends_on_coverage_not_record_count(tmp_path):
    rows = [record('a', take) for take in range(5)] + [record('val', 0, split='val')]
    # Identify the stable first block, then let it represent 60% of eligible samples.
    first = paths(build(tmp_path, rows, .01, label_policy='per_user'))
    for row in rows:
        count = 1200 if row['path'] in first else 200
        row.update(segments=[[0, count]])
    dm = build(tmp_path, rows, .62, label_policy='per_user')
    assert paths(dm) == first
    assert dm.summary['label_budget']['actual_fraction'] == .6


@pytest.mark.parametrize('policy', ['sessions', 'per_user'])
def test_label_seed_is_independent_of_training_seed_order_and_heldout_data(tmp_path, rows, policy):
    a = build(tmp_path, rows, seed=1, label_policy=policy, label_seed=0)
    changed = list(reversed(rows[:-2])) + [record('other', 4, split='val')]
    b = build(tmp_path, changed, seed=29, label_policy=policy, label_seed=0)
    c = build(tmp_path, rows, seed=1, label_policy=policy, label_seed=37)
    assert paths(a) == paths(b) != paths(c)
    assert a.summary['label_budget'] == b.summary['label_budget']
    ids = sorted((r['path'], r['source_sha256']) for r in a.datasets['train'].records)
    expected = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    assert a.summary['label_budget']['selected_records_sha256'] == expected
    assert c.summary['label_budget']['selected_records_sha256'] != expected


def test_legacy_sessions_use_acquisition_id_and_training_seed(tmp_path, rows):
    rows = [r for r in rows if r['subject_id'] != 'short']
    legacy = [dict(r, session_id=r['budget_session']) for r in rows if r['selected_split'] == 'train']
    expected = select_sessions(legacy, .25, 42)
    dm = build(tmp_path, rows)
    assert paths(dm) == {r['path'] for r in expected}
    assert paths(dm) == paths(build(tmp_path, rows, label_policy='sessions', label_seed=None))
    report = dm.summary['label_budget']
    assert report['label_seed'] == 42 and report['label_policy'] == 'sessions'
    assert report['selected_sessions'] == 2 and report['actual_fraction'] == pytest.approx(2 / 6)


@pytest.mark.parametrize('options', [dict(label_policy='random'), dict(label_seed=-1),
                                     dict(label_seed=True), dict(label_seed=1.5), dict(fraction=True),
                                     dict(label_policy='per_user', fraction=0.)])
def test_invalid_supervision_budget_rejected(tmp_path, rows, options):
    with pytest.raises(ValueError, match='label_policy|label_seed|label_fraction'):
        build(tmp_path, rows, **options)


def test_external_tasks_filter_only_ssl_external_sources(tmp_path):
    rows = [record('a', 0, task=t) for t in TASKS]
    for pool, expected in [('external', {'typing'}), ('all', {'typing', 'pose'}), ('pose', {'pose'})]:
        dm = build(tmp_path, rows, action='pretrain', sources=pool, external_tasks=['typing'])
        assert {r['task_id'] for r in dm.datasets['train'].records} == expected
        assert set(dm.summary['ssl_subset']['sources']) == {f'data_{t}/{t}' for t in expected}
        assert 'label_budget' not in dm.summary
    missing_unused = [r for r in rows if r['task_id'] == 'typing']
    assert len(paths(build(tmp_path, missing_unused, action='pretrain', sources='external',
                           external_tasks=['typing']))) == 1
    with pytest.raises(ValueError, match='missing tasks'):
        build(tmp_path, missing_unused, action='pretrain', sources='external', external_tasks=None)


@pytest.mark.parametrize('tasks', [[], ['typing', 'typing'], ['pose'], ['bad'], 'typing', [None]])
def test_invalid_external_tasks_rejected(tmp_path, tasks):
    rows = [record('a', 0, task=t) for t in TASKS]
    with pytest.raises(ValueError, match='external_tasks'):
        build(tmp_path, rows, action='pretrain', sources='external', external_tasks=tasks)
