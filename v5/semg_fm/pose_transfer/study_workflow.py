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
    delta: bool = False

    def arguments(self):
        # Older single-input studies delegate the input choice to the model.
        values = asdict(self)
        if self.input_frontend is None:
            del values['input_frontend']
        if not self.delta:
            del values['delta']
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
                element_best=summary.get('element_best'),
                val_mae_deg=summary['best_val_mae_deg'],
                val_subject_macro_mae_deg=summary['best_val_subject_macro_mae_deg'])


def _validation_choices(fit_paths, seeds, output):
    """Lock one recipe per arm and label budget before reading test results."""
    candidates = {}
    for (recipe, seed), directory in fit_paths.items():
        score = _best(directory)
        path = (directory/'checkpoints'/score['checkpoint']).relative_to(output)
        record = dict(seed=seed, path=path.as_posix(), sha256=score['sha256'],
                      val_macro_deg=score['val_subject_macro_mae_deg'])
        candidates.setdefault(recipe, {})[seed] = record
    groups = {}
    for recipe, fits in candidates.items():
        if set(fits) != set(seeds):
            raise ValueError('validation choices require every planned seed')
        f, g = int(recipe.objective == 'motion100'), int(recipe.delta)
        mean = math.fsum(row['val_macro_deg'] for row in fits.values()) / len(seeds)
        choice = dict(arm=recipe.arm, labels=recipe.labels, frontend=recipe.input_frontend, condition=f'F{f}G{g}',
                      mean_val_macro_deg=mean, checkpoints=[fits[s] for s in seeds])
        # Exact ties prefer fewer auxiliary losses, then the predeclared F/G order.
        groups.setdefault((recipe.labels, recipe.arm, recipe.input_frontend), []).append(((mean, f+g, f, g), choice))
    return [min(group, key=lambda p: p[0])[1] for group in groups.values()]


def _validation_report(frozen, directory):
    """Export validation evidence without consulting test results."""
    lines = ['# 监督验证结果', '', '每行对应一个种子的验证最佳权重。数值为度，按用户等权 MAE 选权重。', '',
             '|标注|输入|组|自监督|增量监督|种子|元素 MAE|用户 MAE|最佳权重|',
             '|---|---|---|---|---|---|---|---|---|']
    for r in frozen['validation_fits']:
        lines.append(f"|{r['labels']:g}|{r.get('input_frontend') or 'waveform'}|{r['arm']}|"
                     f"{r['objective'] if r['arm'] != 'A' else '无'}|{int(r.get('delta', False))}|{r['seed']}|"
                     f"{r['val_mae_deg']:.4f}|{r['val_subject_macro_mae_deg']:.4f}|{r['checkpoint']}|")
    alternatives = [r for r in frozen['validation_fits'] if r.get('element_best')]
    if alternatives:
        lines += ['', '## 以元素加权 MAE 选权重的复核结果', '',
                  '仅用于验证集诊断。正式测试仍使用上表用户等权选出的权重。', '',
                  '|输入|组|标注|种子|元素 MAE|用户 MAE|复核权重|', '|---|---|---|---|---|---|---|']
        for r in alternatives:
            alt = r['element_best']
            lines.append(f"|{r.get('input_frontend') or 'waveform'}|{r['arm']}|{r['labels']:g}|{r['seed']}|"
                         f"{alt['val_mae_deg']:.4f}|{alt['val_subject_macro_mae_deg']:.4f}|{alt['checkpoint']}|")
    path = directory/'validation.md'
    path.write_text('\n'.join(lines)+'\n', encoding='utf8')
    return path


def run_study(cfg, runner, *, validation_only=False):
    """Schedule unique fits, freeze validation choices and evaluate planned pairs."""
    study = cfg['study']
    ssl_roll = float(study.get('ssl_roll_probability', 0.))
    pose_roll = float(study.get('pose_roll_probability', 0.))
    print(f'[augmentation] ssl_roll_probability={ssl_roll} pose_roll_probability={pose_roll} '
          '(train only, +/-1 channel)')
    if hasattr(runner, 'schedules'):
        print(f'[batch] global_batch={runner.global_batch}')
        for fraction, schedule in runner.schedules.items():
            opt = schedule['optimizer']
            print(f"[pose] labels={fraction:g} steps={schedule['steps']} lr={opt['learning_rate']:g} "
                  f"encoder_lr_scale={opt['encoder_lr_scale']:g} warmup={opt['warmup_steps']} "
                  f"microbatches_per_epoch={schedule['batches']}")
    seeds = sorted(study['seeds'])
    labels = sorted(study['label_fractions'], reverse=True)
    external = sorted(study['external_fractions'])
    if (not labels or (1. not in labels and study.get('motion_study', 'none') == 'none')
            or 1. not in external or not seeds or len(set(seeds)) != len(seeds)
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
            if recipe.arm != 'A' and not (getattr(runner, 'reuse_root', None) and not runner.plan):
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
    motion = study.get('motion_study', 'none')
    if motion != 'none' and getattr(runner, 'reuse_root', None) and not runner.plan:
        runner.verify_imports()
    for fraction in labels:
        matrix = []
        if motion != 'none':
            if study.get('spectral_control'):
                paired(f'spectral-control-{fraction:g}', 'control',
                       [PoseRun('A', fraction, input_frontend='spectral')])
            if motion == 'supervised':
                paired(f'scratch-{fraction:g}', 'control',
                       [PoseRun('A', fraction, input_frontend=frontends[0])])
                continue
            # A has no SSL. Reuse A per supervised loss, and share each SSL
            # checkpoint across both downstream losses and all label budgets.
            cells = [('wide100', False), ('wide100', True), ('motion100', False), ('motion100', True)]
            active = {'factorial': cells, 'joint': cells[-1:], 'delta': cells[:2]}[motion]
            for recipe, delta in active:
                recipes = [PoseRun(arm, fraction, input_frontend=frontends[0], delta=delta,
                                   objective='reconstruction' if arm == 'A' else recipe) for arm in 'ABCD']
                name = recipe + ('-joint' if delta else '-angle')
                paired(f'{name}-paired-labels-{fraction:g}', 'matched', recipes)
                matrix.extend(recipes)
            if motion == 'factorial':
                paired(f'motion-effects-labels-{fraction:g}', 'motion-effects', list(dict.fromkeys(matrix)))
            continue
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
    if motion != 'none':
        method.update(motion_study=motion, objective={'supervised': 'none', 'delta': 'wide100'}.get(motion, 'motion100'),
                      delta_weight=study['delta_weight'],
                      motion_weight=study['motion_weight'], horizons=sorted(study['horizons']))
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
                      reports={name: kind for name, (kind, _) in requests.items() if kind != 'control'})
        if motion != 'none':
            frozen['reports']['performance'] = 'performance'
            frozen['validation_choices'] = _validation_choices(fit_paths, seeds, runner.output)
        report_dir.mkdir(parents=True, exist_ok=True)
        if hasattr(runner, 'schedules'):
            frozen['supervision'] = {str(k): v for k, v in runner.schedules.items()}
            frozen['global_batch'] = runner.global_batch
            frozen['label_sampling'] = {k: cfg['training']['data'].get(k)
                                        for k in ('label_policy', 'label_seed', 'external_tasks')}
            frozen['dev_index'] = cfg.get('dev_index')
        if hasattr(runner, 'architecture'):
            from .architectures import pairing_digest
            frozen['architecture'] = runner.architecture
            frozen['architecture_pairing_sha256'] = pairing_digest(runner, fit_paths)
        _freeze(freeze_path, frozen)
        _validation_report(frozen, report_dir)
    else:
        print('Freeze all validation decisions and checkpoint identities before the first test.')

    if validation_only:
        print(f'[validation-only] no test jobs. {report_dir / "validation.md"}')
        return report_dir / 'validation.md'

    evaluated = {}
    for recipe, seed, selection in all_eval:
        test_dir = runner.fit('evaluate', seed=seed, **recipe.arguments(), selection_sha=selection)
        evaluated[recipe, seed, selection] = test_dir/'evaluation.json'
    for name, (kind, jobs) in requests.items():
        if kind != 'control':
            report(name, kind, [evaluated[job] for job in jobs])
    if motion != 'none':
        report('performance', 'performance', list(evaluated.values()))

    index = report_dir/'index.md'
    if not runner.plan:
        question = ('先看 input-effects 报告中的 B−D 和 A−C，再检查外部迁移收益随输入表征的变化。'
                    if frontends else '主比较为 C 对 A 和 D 对 A。')
        if motion != 'none':
            question = ('先读 motion-effects，分别检查角增量监督、肌电预测和二者的交互，再看 B-D 和 A-C。'
                        if motion == 'factorial' else '当前只运行联合方案，B-D 与 A-C 衡量外部数据贡献。')
        if motion in ('delta', 'supervised'):
            question = ('固定原始重建预训练，比较单独增加增量损失的变化。' if motion == 'delta'
                        else '本次只复核纯监督基线，不执行预训练。')
        tasks = cfg.get('training', {}).get('data', {}).get('external_tasks')
        lines = ['# emg2pose 预训练研究结果', '', question,
                 '[验证明细](validation.md)', '',
                 ('外部任务消融，仅使用 ' + '、'.join(tasks) + '。' if tasks else ''),
                 f'左右一格的总移位概率为预训练 {ssl_roll:g}、监督训练 {pose_roll:g}。验证和测试均使用原始通道顺序。',
                 '各标签预算的结果对应同一批 emg2pose 测试窗。',
                 '正的配对收益表示与对照相比角度误差降低。', '',
                 '[测试前冻结的配置与验证最佳权重](frozen_recipe.json)', '']
        if motion != 'none':
            lines += ['## 各组按验证集用户等权 MAE 选出的方案', '',
                      'F1 启用包络变化预测，G1 启用角增量监督。按种子平均选择，A 始终没有预训练。'
                      '不同组若选出不同方案，不能直接把组间差归因于数据来源。', '',
                      '|标签比例|输入|组|方案|验证 MAE（度）|各种子的最佳权重|', '|---:|---|---|---|---:|---|']
            for row in frozen['validation_choices']:
                files = ' · '.join(f"[种子 {p['seed']}](../{p['path']})" for p in row['checkpoints'])
                lines.append(f"|{row['labels']:g}|{row['frontend']}|{row['arm']}|{row['condition']}|{row['mean_val_macro_deg']:.4f}|{files}|")
            lines += ['', '## 固定条件下的测试对照', '']
        lines += [f'- [{name}]({path.relative_to(report_dir).as_posix()})' for name, path in reports.items()]
        index.write_text('\n'.join(lines) + '\n', encoding='utf8')
    return index
