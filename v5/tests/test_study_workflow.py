"""Keep test evaluation behind validation selection and the run-wide freeze."""
import hashlib
import json

import pytest

from semg_fm.pose_transfer import study_workflow as flow


class FakeRunner:
    def __init__(self, root, plan=False):
        self.output, self.plan = root, plan
        self.calls, self.reports = [], {}

    def fit(self, stage, arm, seed, *, labels=1., external=1., objective='reconstruction',
            readout='direct', fixed=False, steps=None, lr=None, selection_sha=None):
        key = (stage, arm, seed, labels, external, objective, readout, fixed, steps, lr, selection_sha)
        assert key not in self.calls
        self.calls.append(key)
        name = hashlib.sha256(repr(key).encode()).hexdigest()
        path = self.output / name
        if self.plan:
            return path
        path.mkdir(exist_ok=True, parents=True)
        if stage == 'finetune':
            (path/'fit_summary.json').write_text(json.dumps(dict(global_step=2, planned_steps=2,
                best_val_checkpoint='best.ckpt', best_val_checkpoint_sha256=name, best_val_mae_deg=12.,
                best_val_subject_macro_mae_deg=13., validation_monitor='val/subject_macro_mae_deg')))
        if stage == 'evaluate':
            assert (self.output/'reports/frozen_recipe.json').exists()
        return path

    def report(self, name, kind, inputs):
        assert name not in self.reports
        self.reports[name] = kind, list(inputs)
        path = self.output / 'reports' / (name + '.md')
        if not self.plan:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('report\n')
        return path

    def select(self, arm, labels, objective, readout, candidates, seeds):
        assert not any(c[0] == 'evaluate' for c in self.calls)
        return candidates[-1][0], candidates[-1][1], 'ab'*32


def config():
    return dict(study=dict(seeds=[0, 1], label_fractions=[1, .1], external_fractions=[.3, 1],
                           ssl_epochs=2, fixed_ssl_steps=20, fixed_compute=True, optimize=True,
                           tune_steps_lrs=[[3, .0001], [7, .0002]]))


def test_jobs_and_freeze(tmp_path, monkeypatch):
    winner = dict(objective='band100', readout='direct', mean_val_subject_macro_mae_deg=12.)
    monkeypatch.setattr(flow, 'rank_methods_with_winner', lambda paths, *, spectrum: ('report', winner))
    runner = FakeRunner(tmp_path)
    index = flow.run_study(config(), runner)
    assert index.is_file() and index.parent == runner.output/'reports'
    assert json.loads((index.parent/'frozen_recipe.json').read_text())['method']['objective'] == 'band100'
    assert sum(c[0] == 'pretrain' and c[1] == 'A' for c in runner.calls) == 0
    at = next(i for i, c in enumerate(runner.calls) if c[0] == 'evaluate')
    assert all(c[0] == 'evaluate' for c in runner.calls[at:])
    final = [c for c in runner.calls if c[0] == 'evaluate' and c[-1]]
    assert {c[1] for c in final} == set('ABCD')
    assert {c[3] for c in final} == {1, .1}
    assert all(c[6] == 'direct' and c[-3:-1] == (7, .0002) for c in final)
    assert all(c[5] == ('reconstruction' if c[1] == 'A' else 'band100') for c in final)
    assert all(c[1] == 'C' and c[3] == c[4] == 1. for c in runner.calls if c[5] == 'wide100')
    assert 'optimized-scale-C-full-pass' in runner.reports
    assert runner.reports['frozen-target-matched-labels-1'][0] == 'matched'
    assert {kind for kind, _ in runner.reports.values()} == {
        'matched', 'validation-selected', 'scale-curve', 'rank-spectrum',
        'patch-vs-wide100', 'wide100-vs-band100', 'patch-vs-band100'}
    frozen = index.parent/'frozen_recipe.json'
    frozen.write_text('{}')
    changed = FakeRunner(tmp_path)
    with pytest.raises(ValueError, match='frozen'):
        flow.run_study(config(), changed)
    assert not changed.calls


def test_plan_creates_nothing(tmp_path):
    path = tmp_path/'no outputs yet'
    runner = FakeRunner(path, plan=True)
    flow.run_study(config(), runner)
    assert not path.exists()
    assert runner.calls and any(c[0] == 'pretrain' for c in runner.calls)


def test_basic_study_needs_no_method_selection_or_scales(tmp_path):
    cfg = config()
    cfg['study'].update(optimize=False, fixed_compute=False, tune_steps_lrs=[], external_fractions=[1.])
    runner = FakeRunner(tmp_path)
    flow.run_study(cfg, runner)
    assert all(k == 'matched' for k, _ in runner.reports.values())
    assert sum(c[0] == 'pretrain' for c in runner.calls) == 6
