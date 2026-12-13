"""End-to-end emg2pose study. Finish validation and freeze before any test."""
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import tempfile

from .validation_methods import rank_methods_with_winner


@dataclass(frozen=True)
class PoseRun:
    arm: str
    labels: float = 1.
    external: float = 1.
    fixed: bool = False
    objective: str = 'reconstruction'
    readout: str = 'direct'
    steps: int | None = None
    lr: float | None = None
    input_frontend: str | None = None

    def arguments(self):
        # Older single-input studies delegate the input choice to the model.
        values = asdict(self)
        if self.input_frontend is None:
            del values['input_frontend']
        return values


def _freeze(path, record):
    """Publish once; a retry may reuse exactly the same decision."""
    content = (json.dumps(record, sort_keys=True, ensure_ascii=False, indent=2) + '\n').encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        stream.write(content)
    try:
        try:
            os.link(temp, path)
        except FileExistsError:
            if content != path.read_bytes():
                raise ValueError(f'frozen inputs or validation selection changed: {path}; use a new output') from None
    finally:
        temp.unlink(missing_ok=True)


def _best(fit):
    summary = json.loads((fit/'fit_summary.json').read_bytes())
    digest = summary.get('best_val_checkpoint_sha256')
    scores = [summary.get(k) for k in ('best_val_mae_deg', 'best_val_subject_macro_mae_deg')]
    if (not summary.get('best_val_checkpoint') or not re.fullmatch('[0-9a-f]{64}', str(digest))
            or summary.get('validation_monitor') != 'val/subject_macro_mae_deg'
            or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in scores)
            or summary.get('global_step') != summary.get('planned_steps') or not summary.get('global_step')):
        raise ValueError(f'cannot freeze incomplete validation fit: {fit}')
    return dict(checkpoint=summary['best_val_checkpoint'], sha256=digest,
                val_mae_deg=summary['best_val_mae_deg'],
                val_subject_macro_mae_deg=summary['best_val_subject_macro_mae_deg'])


def run_study(cfg, runner):
    """Schedule unique fits, freeze validation choices and evaluate planned pairs."""
    study = cfg['study']
    seeds = sorted(study['seeds'])
    labels = sorted(study['label_fractions'], reverse=True)
    external = sorted(study['external_fractions'])
    if (1. not in labels or 1. not in external or not seeds or len(set(seeds)) != len(seeds)
            or any(type(s) is not int or s < 0 for s in seeds)):
        raise ValueError('include full label and external pools and unique nonnegative training seeds')
    for fractions in (labels, external):
        if any(not 0 < f <= 1 for f in fractions) or len(set(fractions)) != len(fractions):
            raise ValueError('fractions must be distinct and in (0, 1]')
    candidates = [tuple(x) for x in study['tune_steps_lrs']]
    report_dir = runner.output/'reports'
    freeze_path = report_dir/'frozen_recipe.json'
    if not runner.plan and freeze_path.is_file():
        previous = json.loads(freeze_path.read_bytes())
        if previous.get('version') != 2 or previous.get('study') != study:
            raise ValueError(f'frozen study settings differ at {freeze_path}; use a new output')
    reports = {}
    requests = {}
    selections = {}
    fit_paths = {}

    @lru_cache(maxsize=None)
    def ssl(arm, seed, fraction, objective, fixed, frontend):
        kwargs = {} if frontend is None else {'input_frontend': frontend}
        return runner.fit('pretrain', arm, seed, external=fraction, objective=objective, fixed=fixed, **kwargs)

    def train(recipe, seed):
        key = recipe, seed
        if key not in fit_paths:
            if recipe.arm != 'A':
                ssl(recipe.arm, seed, recipe.external, recipe.objective, recipe.fixed, recipe.input_frontend)
            fit_paths[key] = runner.fit('finetune', seed=seed, **recipe.arguments())
        return fit_paths[key]

    def paired(name, kind, recipes):
        # Resolve all training prerequisites now. The public test is dispatched
        # only after the validation choices and all best-checkpoint digests exist.
        runs = [(recipe, seed, selections.get(recipe)) for recipe in recipes for seed in seeds]
        for recipe, seed, _ in runs:
            train(recipe, seed)
        requests[name] = kind, runs

    def report(name, kind, paths):
        reports[name] = runner.report(name, kind, paths)

    frontends = study.get('frontends', [])
    target = study.get('input_target', 'patch')
    objective = 'reconstruction' if target == 'patch' else target
    for fraction in labels:
        matrix = []
        for frontend in frontends or [None]:
            prefix = f'{frontend}-' if frontend else ''
            recipes = [PoseRun(arm, fraction, input_frontend=frontend,
                               objective='reconstruction' if arm == 'A' else objective) for arm in 'ABCD']
            paired(f'{prefix}paired-labels-{fraction:g}', 'matched', recipes)
            matrix.extend(recipes)
        if frontends:
            paired(f'input-effects-labels-{fraction:g}', 'input-effects', matrix)
    if len(external) > 1:
        for frontend in frontends or [None]:
            prefix = f'{frontend}-' if frontend else ''
            for fixed in ([False, True] if study['fixed_compute'] else [False]):
                name = 'scale-C-fixed-steps' if fixed else 'scale-C-full-pass'
                paired(prefix + name, 'scale-curve', [PoseRun('C', external=f, fixed=fixed,
                       objective=objective, input_frontend=frontend) for f in external])

    primary = PoseRun('C')
    method = dict(objective=objective, spectral_target=target, readout='direct')
    if study['optimize']:
        # Only C can select the transfer objective: no pose EMG enters its SSL pool.
        variants = [replace(primary, objective=o) for o in ('reconstruction', 'wide100', 'band100')]
        paths = [train(recipe, seed)/'fit_summary.json' for recipe in variants for seed in seeds]
        report('validation-spectrum', 'rank-spectrum', paths)
        if not runner.plan:
            _, method = rank_methods_with_winner(paths, spectrum=True)
        for factor, left, right in [('patch-vs-wide100', 0, 1), ('wide100-vs-band100', 1, 2),
                                    ('patch-vs-band100', 0, 2)]:
            paired(f'ablation-C-{factor}', factor, [variants[left], variants[right]])
        if len(external) > 1 and method['objective'] != 'reconstruction':
            for fixed in ([False, True] if study['fixed_compute'] else [False]):
                name = 'optimized-scale-C-fixed-steps' if fixed else 'optimized-scale-C-full-pass'
                paired(name, 'scale-curve', [PoseRun('C', external=f, fixed=fixed,
                                                     objective=method['objective']) for f in external])

    optimized_labels = labels if candidates or study['optimize'] else []
    for fraction in optimized_labels:
        if runner.plan:
            print(f'Conditional after full validation for labels={fraction:g}: use the frozen method in A/B/C/D; '
                  f'supervised candidates={candidates or "base recipe"}; then report paired test errors.')
            continue
        common = [PoseRun(arm, fraction, objective=method['objective'] if arm != 'A' else 'reconstruction',
                          readout=method['readout']) for arm in 'ABCD']
        if candidates and method['objective'] != 'reconstruction':
            paired(f'frozen-target-matched-labels-{fraction:g}', 'matched', common)
        final = []
        for recipe in common:
            arm = recipe.arm
            if candidates:
                for steps, lr in candidates:
                    candidate = replace(recipe, steps=steps, lr=lr)
                    for seed in seeds:
                        train(candidate, seed)
                steps, lr, digest = runner.select(arm, fraction, recipe.objective, recipe.readout, candidates, seeds)
                recipe = replace(recipe, steps=steps, lr=lr)
                selections[recipe] = digest
            final.append(recipe)
        paired(f'optimized-labels-{fraction:g}', 'validation-selected' if candidates else 'matched', final)

    all_eval = list(dict.fromkeys(job for _, jobs in requests.values() for job in jobs))
    if not runner.plan:
        frozen = dict(version=2, method=method, study=study, supervisory_candidates=candidates,
                      validation_fits=[dict(**recipe.arguments(), seed=seed, **_best(fit))
                                       for (recipe, seed), fit in fit_paths.items()],
                      tests=[dict(**recipe.arguments(), seed=seed, selection_sha=selection)
                             for recipe, seed, selection in all_eval],
                      reports={name: kind for name, (kind, _) in requests.items()})
        _freeze(freeze_path, frozen)
    else:
        print('Freeze all validation decisions and checkpoint identities before the first test.')

    evaluated = {}
    for recipe, seed, selection in all_eval:
        test_dir = runner.fit('evaluate', seed=seed, **recipe.arguments(), selection_sha=selection)
        evaluated[recipe, seed, selection] = test_dir/'evaluation.json'
    for name, (kind, jobs) in requests.items():
        report(name, kind, [evaluated[job] for job in jobs])

    index = report_dir/'index.md'
    if not runner.plan:
        question = ('先看 input-effects 报告中的 B−D 和 A−C，再检查外部迁移收益随输入表征的变化。'
                    if frontends else '主比较为 C 对 A 和 D 对 A。')
        lines = ['# emg2pose 预训练研究结果', '', question,
                 '各标签预算的结果对应同一批 emg2pose 测试窗。',
                 '正的配对收益表示与对照相比角度误差降低。', '',
                 '[测试前冻结的配置与验证最佳权重](frozen_recipe.json)', '']
        lines += [f'- [{name}]({path.relative_to(report_dir).as_posix()})' for name, path in reports.items()]
        index.write_text('\n'.join(lines) + '\n', encoding='utf8')
    return index
