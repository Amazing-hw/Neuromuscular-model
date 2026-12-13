"""Does a nominal SSL dose really select nested, whole source-specific sessions?"""
import json
import math

import pytest

from semg_fm.pose_transfer.data import TransferDataModule
from semg_fm.pose_transfer.protocol import TASKS, source_key
from semg_fm.reproducibility import manifest_digest


@pytest.fixture
def records():
    rows = []
    for task in TASKS:
        for i in range(8):
            # Identical session names across subjects; two per-session records
            # model bilateral wrists or separate takes of one acquisition.
            for part in range(2):
                rows.append(dict(dataset_id=f'data_{task}', task_id=task, subject_id=f'u{i//4}',
                                 budget_session=f'session-{i%4}', session_id=f'take-{part}',
                                 selected_split='train', path=f'{task}-{i}-{part}.h5',
                                 segments=[[0, 500], [1000, 1400]], sample_count=1400))
        rows.append(dict(rows[-1], selected_split='train', subject_id='short',
                         path=f'{task}-short.h5', segments=[[0, 20]], sample_count=20))
        rows.append(dict(rows[-2], selected_split='val', subject_id='heldout', path=f'{task}-heldout.h5'))
    return rows


def build(tmp_path, rows, fraction=None, subset_seed=13, seed=42, sources='all',
          sampler='full_pass', action='pretrain'):
    manifest = tmp_path / 'split.csv'
    manifest.write_text('placeholder')
    prepared = tmp_path / 'prepared.json'
    prepared.write_text(json.dumps(dict(records=rows, scales={source_key(r): 1. for r in rows},
                                        manifest_sha256=manifest_digest(manifest))))
    cfg = dict(manifest=manifest, prepared=prepared, root=tmp_path, ssl_sampling=sampler,
               window_ms=100, stride_ms=50, eval_window_ms=100, batch_size=2, batches_per_epoch=5,
               source_alpha=0., num_workers=0, subset_seed=subset_seed)
    if fraction is not None:
        cfg['external_fraction'] = fraction
    dm = TransferDataModule(cfg, action, sources, seed=seed)
    dm.setup()
    return dm


def paths(dm, task):
    return {r['path'] for r in dm.datasets['train'].records if r['task_id'] == task}


def test_doses_are_nested_and_whole_sessions_with_stable_priorities(tmp_path, records):
    runs = [build(tmp_path, records, f) for f in (.125, .375, 1.)]
    pose_paths = {r['path'] for r in records if r['selected_split'] == 'train' and r['task_id'] == 'pose'}
    for dm in runs:
        assert paths(dm, 'pose') == pose_paths
    for task in TASKS[1:]:
        small, mid, full = [paths(dm, task) for dm in runs]
        assert small < mid < full
        source = f'data_{task}/{task}'
        reports = [dm.summary['ssl_subset']['sources'][source] for dm in runs]
        assert len({r['ranked_sessions_sha256'] for r in reports}) == 1
        assert len({r['selected_sessions_sha256'] for r in reports}) == 3
        for dm, report, groups in zip(runs, reports, (1,3,8)):
            # 200-sample windows, stride 100: 4 + 3 windows covering 500 + 400 samples per record.
            assert report['eligible_sessions'] == 8 and report['eligible_windows'] == 16 * 7
            assert report['selected_sessions'] == groups
            assert report['selected_windows'] == groups * 2 * 7 == dm.summary['source_window_counts'][source]
            assert report['covered_samples'] == groups * 2 * 900
            assert report['eligible_covered_samples'] == 16 * 900
            assert report['eligible_subjects'] == 2 and 1 <= report['selected_subjects'] <= min(groups, 2)
            assert not any('heldout' in p for p in paths(dm, task))
            for i in range(8):
                assert ((f'{task}-{i}-0.h5' in paths(dm, task)) == (f'{task}-{i}-1.h5' in paths(dm, task)))


def test_c_d_and_different_model_seeds_share_external_pool(tmp_path, records):
    d = build(tmp_path, records, .25)
    c = build(tmp_path, list(reversed(records)), .25, seed=1, sources='external', sampler='fixed_steps')
    diff = build(tmp_path, records, .25, subset_seed=29)
    for task in TASKS[1:]:
        source = f'data_{task}/{task}'
        assert paths(d, task) == paths(c, task)
        assert d.summary['ssl_subset']['sources'][source] == c.summary['ssl_subset']['sources'][source]
    assert any(paths(d, task) != paths(diff, task) for task in TASKS[1:])
    assert not paths(c, 'pose')
    assert c.summary['ssl_subset']['normalization'] == 'prepared_train_pool'


def test_full_pool_and_finetune_preserve_record_order(tmp_path, records):
    default = build(tmp_path, records)
    full = build(tmp_path, records, 1., subset_seed=3)
    expected = [r for r in records if r['selected_split'] == 'train']
    assert default.datasets['train'].records == full.datasets['train'].records == expected
    assert default.datasets['train'].entries == full.datasets['train'].entries
    assert default.datasets['train'].offsets.tolist() == full.datasets['train'].offsets.tolist()
    pose = build(tmp_path, records, .125, sources='pose')
    assert pose.datasets['train'].records == [r for r in expected if r['task_id'] == 'pose']
    for f in (.125, 1.):
        ft = build(tmp_path, records, f, action='finetune')
        assert 'ssl_subset' not in ft.summary
        assert [r['path'] for r in ft.datasets['train'].records] == [r['path'] for r in expected if r['task_id'] == 'pose']


@pytest.mark.parametrize('fraction,seed', [(0, 0), (1.1, 0), (math.nan, 0), (True, 1), (.3, -1), (.3, 0.5)])
def test_invalid_ssl_dose_rejected(tmp_path, records, fraction, seed):
    with pytest.raises(ValueError, match='external_fraction|subset_seed'):
        build(tmp_path, records, fraction, subset_seed=seed)

def test_integer_session_fraction_avoids_binary_roundoff(tmp_path, records):
    expanded = []
    for task in TASKS:
        first = next(r for r in records if r['task_id'] == task)
        for i in range(100):
            expanded.append(dict(first, subject_id='u', budget_session=str(i), path=f'{task}-{i}.h5'))
    dm = build(tmp_path, expanded, fraction=.07)
    assert dm.summary['ssl_subset']['sources']['data_typing/typing']['selected_sessions'] == 7
