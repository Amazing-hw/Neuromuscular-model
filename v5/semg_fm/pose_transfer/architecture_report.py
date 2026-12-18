"""Paired v5 encoder ablations on frozen validation fits or registered tests."""
from copy import deepcopy
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean

from compare_pose_transfer import evaluation_signature, positive_count
from .architectures import VARIANTS
from .method_comparison import _digest
from .performance import _collect, _same
from .study_workflow import PoseRun


def _plan(study):
    seeds, labels = study['seeds'], study['label_fractions']
    mode = study['motion_study']
    conditions = {'joint': [(1, 1)], 'factorial': list(product((0, 1), repeat=2)),
                  'delta': [(0, 0), (0, 1)], 'supervised': [(0, 0)]}
    if (not seeds or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds)
            or not labels or any(type(x) not in (int, float) or not 0 < x <= 1 for x in labels)
            or len(set(labels)) != len(labels) or study['frontends'] != ['waveform']
            or study.get('spectral_control') or mode not in conditions):
        raise ValueError('expected a paired v5 waveform study with unique seeds and label fractions')
    arms = 'A' if mode == 'supervised' else 'ABCD'
    plan = {}
    for fraction, (f, g), arm, seed in product(sorted(labels, reverse=True), conditions[mode], arms, sorted(seeds)):
        # A has no SSL loss. Its single fit per G is shared by both F conditions.
        objective = 'reconstruction' if arm == 'A' else ('motion100' if f else 'wide100')
        run = PoseRun(arm, fraction, input_frontend='waveform', objective=objective, delta=bool(g))
        plan[fraction, 0 if arm == 'A' else f, g, arm, seed] = dict(**run.arguments(), seed=seed)
    return plan


def _index(rows, plan, field):
    # Compare the complete serialized training arguments, including JSON types.
    expected = {json.dumps(job, sort_keys=True): key for key, job in plan.items()}
    metadata = {'checkpoint', 'sha256', 'element_best', 'val_mae_deg', 'val_subject_macro_mae_deg'}
    if field == 'test':
        metadata = {'selection_sha'}
    indexed = {}
    for r in rows:
        job = {k: v for k, v in r.items() if k not in metadata}
        key = expected.get(json.dumps(job, sort_keys=True))
        if key is None or key in indexed or r.get('selection_sha') is not None:
            raise ValueError(f'unexpected or duplicate {field} recipe {job}')
        indexed[key] = r
    if indexed.keys() != plan.keys():
        raise ValueError(f'incomplete {field} matrix')
    return indexed


def _check_options(options, expected):
    if options != expected or any(v is not True for v in options.values()):
        raise ValueError(f'architecture options differ from the registered variant {expected}')


def _controls(row, options):
    """Retain every paired setting except the encoder flags and learned weights."""
    contract = deepcopy(row['training_contract'])
    contract.pop('init_encoder', None)
    contract.pop('init_encoder_sha256', None)
    pre = contract.get('pretrain_contract')
    if pre:
        _digest(pre.get('train_records_sha256'), 'SSL train_records_sha256')
        if pre.get('ssl_sampling') != 'full_pass':
            raise ValueError('architecture studies require full-pass SSL')
    for stage in (contract, pre):
        if stage is not None:
            model = stage['model']
            flags = {k: model.pop(k) for k in VARIANTS['all'] if k in model}
            _check_options(flags, options)
            if model.get('patch_samples') != 40 or model.get('ring_mixing'):
                raise ValueError('expected 40-sample patches without ring_mixing')
    return json.dumps([contract, evaluation_signature(row, strict=True), row['evaluation_precision'],
                       row.get('delta_angle_count')], sort_keys=True)


def _test_scores(output, frozen, fits, controls):
    # Reuse the per-study coverage, label-budget and A/B/C/D contract checks.
    runs, _ = _collect((output/'jobs').rglob('evaluation.json'))
    study = frozen['study']
    scores = {}
    for fraction, groups in runs.items():
        for (frontend, arm, f, g), members in groups.items():
            for seed, row in members.items():
                key = fraction, f, g, arm, seed
                if (frontend != 'waveform' or key not in fits or key in scores
                        or row['checkpoint_sha256'] != fits[key]['sha256'] or row.get('selection_sha256')):
                    raise ValueError(f'evaluation does not match the frozen checkpoint at {key}')
                c = row['training_contract']
                if (c['pose_loss']['delta_weight'] != g * study['delta_weight']
                        or c['pose_loss']['delta_horizons'] != sorted(study['horizons'])
                        or arm != 'A' and c['objective'].get('motion_weight', 0.) != f * study['motion_weight']):
                    raise ValueError(f'evaluation F/G losses differ from the frozen study at {key}')
                _same(controls, key, _controls(row, frozen['architecture']['options']), 'architecture controls')
                users = [v['mae_deg'] for k, v in row['groups'].items() if k.startswith('subject_id:')]
                scores[key] = row['mae_deg'], mean(users)
    if scores.keys() != fits.keys():
        raise ValueError('incomplete registered architecture tests')
    return scores


def _difference(left, right):
    return [(a - c, b - d) for (a, b), (c, d) in zip(left, right, strict=True)]


def _row(caption, values, gains):
    averages = [mean(column) for series in (values, gains) for column in zip(*series)]
    return (caption + ''.join(f'{v:.4f}|' for v in averages)
            + ''.join(f'{a:.4f} / {b:.4f}|' for a, b in gains))


def _tables(scores, plan, seeds, fraction):
    header = ''.join(f'种子 {s}|' for s in seeds)
    separator = '|---|---|---|' + '---:|' * (4 + len(seeds))
    transfer = ['### 外部预训练收益及相对 base 的收益变化（度）', '',
                '|条件|对比|结构|元素收益|用户收益|元素收益变化|用户收益变化|' + header, separator]
    errors = ['### 绝对角 MAE 及相对 base 的降幅（度）', '',
              '|条件|组|结构|元素加权 MAE|用户等权 MAE|元素降幅|用户降幅|' + header, separator]
    cells = dict.fromkeys((f, g, arm) for label, f, g, arm, _ in plan if label == fraction)
    values = {(f, g, arm, name): [rows[fraction, f, g, arm, seed] for seed in seeds]
              for f, g, arm in cells for name, rows in scores.items()}
    for (f, g, arm, name), pair in values.items():
        baseline = values[f, g, arm, 'base']
        errors.append(_row(f'|F{f}G{g}|{arm}|{name}|', pair, _difference(baseline, pair)))
        if arm in ('C', 'D'):
            ref, ref_f = ('A', 0) if arm == 'C' else ('B', f)
            gain = _difference(values[ref_f, g, ref, name], pair)
            base_gain = _difference(values[ref_f, g, ref, 'base'], baseline)
            transfer.append(_row(f'|F{f}G{g}|{ref}−{arm}|{name}|', gain, _difference(gain, base_gain)))
    lines = [f'## waveform · 标注比例 {100 * fraction:g}%', '']
    if any(arm == 'C' for _, _, arm in cells):
        lines += [*transfer, '']
    return [*lines, *errors, '']


def architecture_report(outputs: dict[str, Path], *, validation_only: bool) -> str:
    """Compare all frozen cells without inspecting any test file during validation."""
    if 'base' not in outputs or outputs.keys() - VARIANTS.keys():
        raise ValueError('architecture reports require base and known variants')
    scores, shared, controls = {}, {}, {}
    checkpoints = set()
    parameters = ['|结构|编码器参数量|姿态模型参数量|启用模块|', '|---|---:|---:|---|']
    for name in VARIANTS:
        if name not in outputs:
            continue
        output = outputs[name]
        frozen = json.loads((output/'reports/frozen_recipe.json').read_bytes())
        arch = frozen['architecture']
        if frozen.get('version') != 2 or arch['name'] != name:
            raise ValueError(f'expected a v5 frozen recipe for architecture {name}')
        _check_options(arch['options'], VARIANTS[name])
        encoder = positive_count(arch.get('encoder_parameters'), 'encoder_parameters')
        pose = positive_count(arch.get('pose_parameters'), 'pose_parameters')
        parameters.append(f"|{name}|{encoder:,}|{pose:,}|"
                          f"{'、'.join(sorted(arch['options'])) or '无'}|")
        _digest(frozen.get('architecture_pairing_sha256'), 'architecture_pairing_sha256')
        for field in ('architecture_pairing_sha256', 'study', 'method', 'label_sampling', 'supervision', 'global_batch'):
            _same(shared, field, frozen.get(field), field)
        study = frozen['study']
        plan = _plan(study)
        fits = _index(frozen['validation_fits'], plan, 'validation')
        values = {}
        for key, fit in fits.items():
            _digest(fit.get('sha256'), 'frozen checkpoint sha256')
            if fit['sha256'] in checkpoints:
                raise ValueError(f'duplicate frozen checkpoint at {name} {key}')
            checkpoints.add(fit['sha256'])
            values[key] = fit['val_mae_deg'], fit['val_subject_macro_mae_deg']
            if any(type(v) not in (float, int) or not math.isfinite(v) or v < 0 for v in values[key]):
                raise ValueError(f'invalid validation MAE at {key}')
        if not validation_only:
            _index(frozen['tests'], plan, 'test')
            values = _test_scores(output, frozen, fits, controls)
        scores[name] = values

    lines = [f"# 编码器结构消融（{'验证集' if validation_only else '测试集'}）", '',
             '使用验证集用户等权 MAE 最低的权重。绝对角 MAE 越小越好，结构降幅为 base 的 MAE 减去当前结构的 MAE。', '']
    if study['motion_study'] == 'supervised':
        lines += ['纯监督筛选仅运行 A 组（F0G0），种子列给出各结构的 MAE 降幅。', '']
    else:
        lines += ['A 从零训练，B 用姿态肌电预训练，C 用外部肌电，D 同时用两者。'
                  'F1 启用包络变化预测，G1 启用角增量监督。A 没有预训练，按 G 复用 F0 的结果。', '',
                  'A−C 和 B−D 为同结构下的 MAE 降幅。正值表示外部预训练降低误差，B−D 也包含额外训练步数的影响。'
                  '收益变化为当前结构收益减去 base 收益，正值表示外部预训练的收益增加。'
                  '种子列分别给出收益变化或结构降幅。', '']
    lines += ['各项按相同种子配对后取平均，种子列的顺序为元素加权 / 用户等权。', '', *parameters, '']
    for fraction in sorted(study['label_fractions'], reverse=True):
        lines.extend(_tables(scores, plan, sorted(study['seeds']), fraction))
    return '\n'.join(lines)
