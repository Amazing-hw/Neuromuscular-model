"""Summarize v5 pose evaluations across supervised budgets and input frontends."""
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean

from compare_pose_transfer import check_runs, evaluation_signature
from .diagnostics import (DIAGNOSTIC_NAMES, EARLY_SECONDS, FAST_MIN_DEG_S,
                          SAMPLE_RATE_HZ, STATIC_MAX_DEG_S)
from .method_comparison import _digest
from .pose_loss import normalize_pose_loss
from .protocol import TASKS
from .spectral_input import FRONTENDS


def _same(seen, key, value, field):
    if seen.setdefault(key, value) != value:
        raise ValueError(f'performance comparison requires matching {field} at {key}')


def _collect(paths):
    """Apply the ordinary A/B/C/D checks within cells and pair cells explicitly."""
    runs = defaultdict(lambda: defaultdict(dict))
    cells = defaultdict(list)
    controls, labels, encoders, common = {}, {}, {}, {}
    checkpoints = set()
    for path in paths:
        row = json.loads(Path(path).read_bytes())
        c = row['training_contract']
        arm, fraction, seed = row['experiment'], c['label_fraction'], c['seed']
        frontend = c['model'].get('input_frontend')
        if (c.get('protocol_version') != 2 or arm not in tuple('ABCD') or frontend not in FRONTENDS
                or type(seed) is not int or seed < 0 or c.get('pose_readout') != 'direct'
                or type(fraction) not in (int, float) or not 0 < fraction <= 1
                or row.get('checkpoint_selection') != 'best_val_subject_macro_mae_deg'):
            raise ValueError('expected v5 validation-selected A/B/C/D evaluations with valid seed and budget')
        evaluation = evaluation_signature(row, strict=True)
        _digest(evaluation['full_coverage'].get('window_index_sha256'), 'test window_index_sha256')
        _same(common, 'test', (evaluation, row['evaluation_precision']), 'test windows, coverage and precision')
        diagnostics = row.get('diagnostics') or {}
        for name in ('counts', 'window_counts', 'early_seconds', 'speed_interval_seconds',
                     'static_max_deg_s', 'fast_min_deg_s'):
            if name in diagnostics:
                _same(common, name, diagnostics[name], 'diagnostic coverage and thresholds')
        if 'delta_angle_count' in row:
            _same(common, 'delta', row['delta_angle_count'], 'diagnostic delta coverage')
        for field in ('artifact_sha256', 'train_records_sha256'):
            _digest(c.get(field), field)
        checkpoint = row.get('checkpoint_sha256')
        _digest(checkpoint, 'checkpoint_sha256')
        if checkpoint in checkpoints:
            raise ValueError('duplicate supervised checkpoint')
        checkpoints.add(checkpoint)

        # Label seeds can follow the model seed or be fixed across all models.
        label_seed = c.get('label_seed')
        if (c.get('label_policy') not in ('sessions', 'per_user')
                or label_seed is not None and (type(label_seed) is not int or label_seed < 0)):
            raise ValueError('invalid label_policy or label_seed')
        effective = seed if label_seed is None else label_seed
        budget = c.get('label_budget')
        if budget and (budget.get('selected_records_sha256') != c['train_records_sha256']
                       or budget.get('selected_windows') != c['train_window_count']
                       or budget.get('label_fraction') != fraction or budget.get('label_seed') != effective
                       or budget.get('label_policy') != c['label_policy']
                       or not 0 < budget['selected_covered_samples'] <= budget['eligible_covered_samples']
                       or not math.isclose(budget['actual_fraction'],
                                           budget['selected_covered_samples'] / budget['eligible_covered_samples'])):
            raise ValueError('label budget does not match training records')
        if fraction == 1:
            _same(common, 'full', (c['train_records_sha256'], c['train_window_count']), 'full training labels')
        _same(labels, (fraction, effective), (c['train_records_sha256'], c['train_window_count'], budget),
              'training labels and windows')

        pose = normalize_pose_loss(c['pose_loss'])
        pre = c.get('pretrain_contract') or {}
        objective = pre.get('objective', {})
        weight = objective.get('motion_weight', 0.)
        if type(weight) not in (float, int) or not math.isfinite(weight) or weight < 0:
            raise ValueError('invalid motion weight')
        f, g = int(weight > 0), int(pose['delta_weight'] > 0)
        if arm == 'A':
            if pre or c.get('init_encoder') or c.get('init_encoder_sha256'):
                raise ValueError('scratch A cannot use an encoder checkpoint')
        else:
            if (objective != c['objective'] or objective.get('spectral_target') != 'wide100'
                    or f and objective.get('motion_horizons') != pose['delta_horizons']):
                raise ValueError('inconsistent v5 pretraining objective')
            _digest(c.get('init_encoder_sha256'), 'init_encoder_sha256')
            _same(encoders, (frontend, arm, f, seed), c['init_encoder_sha256'], 'SSL checkpoint')
            if arm in ('C', 'D'):
                _same(common, 'external', tuple(sorted(pre.get('external_tasks') or TASKS[1:])), 'external tasks')
        if f:
            _same(common, 'F', weight, 'motion weight')
        if g:
            _same(common, 'G', pose['delta_weight'], 'delta weight')

        # Hold the complete downstream recipe fixed apart from the input,
        # initialization, G loss and the separately checked seed/label cohort.
        varying = {'experiment', 'objective', 'init_encoder', 'init_encoder_sha256', 'pretrain_contract',
                   'seed', 'train_records_sha256', 'train_window_count', 'label_budget', 'pose_loss'}
        fixed = {k: v for k, v in c.items() if k not in varying}
        fixed['model'] = {k: v for k, v in c['model'].items() if k != 'input_frontend'}
        fixed['horizons'] = pose['delta_horizons']
        _same(controls, fraction, json.dumps(fixed, sort_keys=True), 'supervised settings')
        cells[fraction, frontend, f, g].append(row)
        runs[fraction][frontend, arm, f, g][seed] = row
    if not runs:
        raise ValueError('supply at least one evaluation')
    for rows in cells.values():
        check_runs(rows)
    for groups in runs.values():
        if len({frozenset(group) for group in groups.values()}) != 1:
            raise ValueError('all conditions at a label budget must have identical paired seeds')
    return runs, common.get('external')


def _metrics(row, horizons):
    def macro(prefix):
        values = [m['mae_deg'] for k, m in row['groups'].items() if k.startswith(prefix)]
        return mean(values) if values else None

    scores = [row['mae_deg'], macro('subject_id:')]
    scores.extend(macro(f'generalization_subject:{kind}:') for kind in ('stage', 'user', 'user_stage'))
    scores.extend((row.get('diagnostics') or {}).get(key) for key in DIAGNOSTIC_NAMES)
    scores.extend((row.get('delta_mae_deg') or {}).get(str(h)) for h in horizons)
    if any(v is not None and (type(v) not in (int, float) or not math.isfinite(v) or v < 0) for v in scores):
        raise ValueError('invalid evaluation metric')
    return scores


def _pair(a, b):
    return f'{a:.4f} / {b:.4f}'


def _budget_report(fraction, groups):
    seeds = sorted(next(iter(groups.values())))
    sample = next(iter(groups.values()))
    first = sample[seeds[0]]['training_contract']
    horizons = first['pose_loss']['delta_horizons']
    interval = first['model']['patch_samples'] * 1000 / SAMPLE_RATE_HZ
    times = ''.join(f'{h * interval:g} ms 增量|' for h in horizons)
    seed_text = '随训练种子变化' if first.get('label_seed') is None else f"固定为 {first['label_seed']}"
    lines = [f'## 标注比例 {100 * fraction:g}%', '',
             f"抽样策略 {first['label_policy']}，标注种子{seed_text}，监督训练 {first['steps']:,} 步。"
             f"训练种子为 {'、'.join(map(str, seeds))}。", '']
    if all(sample[s]['training_contract'].get('label_budget') for s in seeds):
        lines += ['监督时长按完整训练窗覆盖的样本并集计算，同步双腕分开计时，包含逆运动学失败的帧。', '',
                  '|训练种子|入选 / 可用用户|监督窗数|覆盖分钟数|实际时长比例|', '|---:|---:|---:|---:|---:|']
        for seed in seeds:
            b = sample[seed]['training_contract']['label_budget']
            minutes = b['selected_covered_samples'] / SAMPLE_RATE_HZ / 60
            lines.append(f"|{seed}|{b['selected_subjects']} / {b['eligible_subjects']}|{b['selected_windows']:,}|"
                         f"{minutes:.2f}|{b['actual_fraction']:.2%}|")
        lines.append('')
    scores = {}
    absolute, diagnostics = [], []
    for key, members in sorted(groups.items()):
        frontend, arm, f, g = key
        values = [_metrics(members[s], horizons) for s in seeds]
        scores[key] = values
        cells = ['NA' if None in col else f'{mean(col):.4f}' for col in zip(*values)]
        prefix = f'|{frontend}|{arm}|F{f}G{g}|'
        absolute.append(prefix + '|'.join(cells[:5]) + '|')
        diagnostics.append(prefix + '|'.join(cells[5:]) + '|')

    lines += ['### 绝对角 MAE（度）', '',
              '|输入|组|条件|元素加权|用户等权|stage|user|user_stage|',
              '|---|---|---|' + '---:|' * 5, *absolute, '']
    baseline = scores.get(('spectral', 'A', 0, 0))
    if baseline and any(k[0] == 'waveform' for k in scores):
        lines += ['### 相对频谱 A（G0）的逐种子降幅（度）', '',
                  '频谱纯监督 A 的 MAE 减去对应波形方案的 MAE，正值表示波形误差更低。'
                  '每格为元素加权 / 用户等权。这是整套方案比较，不能将差值单独归因于预训练。', '',
                  '|波形组|条件|' + ''.join(f'种子 {s}|' for s in seeds) + '平均降幅|',
                  '|---|---|' + '---:|' * (len(seeds) + 1)]
        for (frontend, arm, f, g), values in scores.items():
            if frontend == 'waveform':
                gains = [(a[0] - b[0], a[1] - b[1]) for a, b in zip(baseline, values)]
                cells = [_pair(*pair) for pair in gains] + [_pair(*map(mean, zip(*gains)))]
                lines.append(f'|{arm}|F{f}G{g}|' + '|'.join(cells) + '|')
        lines.append('')
    lines += ['### 偏差与运动诊断（度）', '',
              f'|输入|组|条件|窗内绝对偏差|去偏 MAE|前 {EARLY_SECONDS:g} 秒|其余时间|静止|快速|{times}',
              '|---|---|---|' + '---:|' * (len(DIAGNOSTIC_NAMES) + len(horizons)), *diagnostics, '']
    return lines


def performance_report(paths):
    """Return the paired test summary as Chinese Markdown."""
    runs, external = _collect(paths)
    lines = ['# 姿态估计测试结果', '',
             'A 为从零监督训练，B 仅用姿态肌电预训练，C 仅用外部肌电，D 同时用两者。'
             'F1 启用肌电包络变化预测，G1 启用角增量监督。A 没有预训练，记作 F0。']
    if external:
        lines.append('本次外部任务为 ' + '、'.join(external) + '。')
    lines += ['', '绝对角与诊断表按训练种子取平均，数值越低越好。任何种子缺少该项时显示 NA。'
              '泛化列采用用户等权 MAE，分组依据完整官方训练集。stage 为训练用户做新动作，user 为新用户做已见动作，'
              'user_stage 为新用户做新动作。低标注时，部分 stage 用户可能未入选监督训练。', '']
    for fraction in sorted(runs, reverse=True):
        lines.extend(_budget_report(fraction, runs[fraction]))
    lines += ['窗内绝对偏差按窗口、关节等权统计残差均值的绝对值。去偏 MAE 扣除了每窗每关节的平均残差，仅用于诊断。'
              f'静止和快速按相邻解码时刻的真值平均绝对角速度分组，分别为 ≤{STATIC_MAX_DEG_S:g}°/秒和 '
              f'≥{FAST_MIN_DEG_S:g}°/秒。', '']
    return '\n'.join(lines)
