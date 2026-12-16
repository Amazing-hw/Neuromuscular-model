"""Compare frontend effects and changes in paired A/B/C/D transfer gains."""
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from compare_pose_transfer import check_runs, evaluation_signature, subject_interval
from .method_comparison import _digest
from .spectral_input import FRONTENDS


def _controls(row, checkpoints):
    """Keep the full data and training identity apart from the input intervention."""
    c = deepcopy(row['training_contract'])
    evaluation = evaluation_signature(row, strict=True)
    _digest(evaluation['full_coverage'].get('window_index_sha256'), 'test window_index_sha256')
    _digest(c.get('artifact_sha256'), 'artifact_sha256')
    _digest(c.get('train_records_sha256'), 'train_records_sha256')
    del c['model']['input_frontend']
    weights = {'checkpoint_sha256': row.get('checkpoint_sha256')}
    pre = c.get('pretrain_contract')
    if pre is None:
        if c.get('init_encoder') is not None or c.get('init_encoder_sha256') is not None:
            raise ValueError('scratch arm A cannot reference pretrained weights')
    else:
        _digest(pre.get('train_records_sha256'), 'SSL train_records_sha256')
        del pre['model']['input_frontend']
        c.pop('init_encoder', None)
        weights['init_encoder_sha256'] = c.pop('init_encoder_sha256', None)
    for field, digest in weights.items():
        _digest(digest, field)
        if digest in checkpoints:
            raise ValueError(f'distinct runs reference the same checkpoint: {field}')
        checkpoints.add(digest)
    # Preserve distinctions such as Lightning batch caps of 1 versus 1.0.
    return json.dumps(dict(training=c, evaluation=evaluation, precision=row['evaluation_precision'],
                           selection=row['checkpoint_selection']), sort_keys=True)


def _paired_runs(paths):
    grouped = defaultdict(list)
    labels, seeds = set(), set()
    for path in paths:
        row = json.loads(Path(path).read_text(encoding='utf8'))
        c = row['training_contract']
        frontend = c['model'].get('input_frontend')
        if not isinstance(frontend, str) or frontend not in FRONTENDS or c.get('protocol_version') != 2:
            raise ValueError('input comparison requires a registered input_frontend and protocol version 2')
        if type(c['seed']) is not int or c['seed'] < 0:
            raise ValueError('invalid training seed')
        if type(c['label_fraction']) not in (int, float) or not 0 < c['label_fraction'] <= 1:
            raise ValueError('invalid label fraction')
        labels.add(c['label_fraction'])
        seeds.add(c['seed'])
        grouped[frontend].append(row)
    if len(labels) != 1:
        raise ValueError('supply A/B/C/D evaluation files for exactly one label fraction')
    label = labels.pop()
    expected = {(label, arm, seed) for arm in 'ABCD' for seed in seeds}
    controls, checkpoints, paired = {}, set(), {}
    for name in FRONTENDS:
        if name not in grouped:
            continue
        runs, _ = check_runs(grouped[name])
        if runs.keys() != expected:
            raise ValueError(f'{name} must have all A/B/C/D arms with identical paired seeds')
        for key, row in runs.items():
            signature = _controls(row, checkpoints)
            if controls.setdefault(key, signature) != signature:
                raise ValueError(f'input controls differ across frontends at {key}')
        paired[name] = runs
    return paired, label, sorted(seeds)


def _gain_row(name, contrast, gain):
    # Each row is one paired seed. Column 0 is the element-weighted test MAE
    # contrast, the rest are contrasts in the same order of test subjects.
    micro = gain[:, 0]
    per_user = gain[:, 1:].mean(axis=0)
    entries = [f'{a:.4f} / {b:.4f}' for a, b in zip(micro, gain[:, 1:].mean(axis=1))]
    for values in (micro, per_user):
        entries.append(f'{values.mean():.4f} {subject_interval(values)}')
    return '|' + '|'.join([name, contrast, *entries]) + '|'


def input_report(paths):
    """Return a Chinese Markdown report for one label budget and aligned inputs."""
    paired, label, seeds = _paired_runs(paths)
    first = next(iter(paired.values()))
    subjects = sorted(k for k in first[label, 'A', seeds[0]]['groups'] if k.startswith('subject_id:'))
    errors = {}
    for name, runs in paired.items():
        for arm in 'ABCD':
            rows = [runs[label, arm, seed] for seed in seeds]
            errors[name, arm] = np.array([[r['mae_deg'], *(r['groups'][s]['mae_deg'] for s in subjects)]
                                          for r in rows], dtype=np.float64)

    lines = ['# 输入表征与预训练收益的配对比较', '',
             f'姿态标签比例 {label:g}，共 {len(seeds)} 个配对训练种子、{len(subjects)} 位测试用户。',
             'A 从随机初始化开始监督训练，B 仅用姿态训练集预训练，C 仅用外部四源预训练，D 用全部五源预训练。', '',
             '## 测试 MAE（度）', '', '各列依次为跨种子的平均元素加权 MAE / 用户等权 MAE，数值越小越好。', '',
             '|输入|A|B|C|D|', '|---|---:|---:|---:|---:|']
    for name in paired:
        cells = []
        for arm in 'ABCD':
            scores = errors[name, arm]
            cells.append(f'{scores[:, 0].mean():.4f} / {scores[:, 1:].mean():.4f}')
        lines.append('|' + '|'.join([name, *cells]) + '|')
    lines.extend(['', '收益按 MAE 相减，单位为度。每个种子列依次列出有效角度元素加权收益 / 用户等权收益。',
             '末两列给出均值和 95% CI。元素加权区间按配对种子重采样，用户等权区间先对每位用户跨种子求平均，'
             '再按配对用户重采样。两者均使用 2,000 次百分位重采样，只有一个重采样单位时显示 NA。',
             '用户区间以本次种子和测试片段为条件。', '',
             '## 各输入下的预训练收益', '',
             'B-D 衡量在姿态预训练基础上加入外部四源的收益，A-C 衡量单用外部四源的收益。正值表示减号右侧组的误差更低。'])
    pre = {arm: first[label, arm, seeds[0]]['training_contract']['pretrain_contract'] for arm in 'BCD'}
    updates = '、'.join(f"{arm} 组 {c['actual_steps']:,} 次" for arm, c in pre.items())
    lines.append(f'每个种子的预训练实际更新次数为 {updates}。')
    if pre['D'].get('ssl_sampling') == 'full_pass':
        lines.append('完整遍历模式下，B-D 包含增加训练数据及相应计算量的共同影响。')
    else:
        lines.append('固定更新次数下，D 相对 B 改变了预训练数据的来源组成。')
    if len({FRONTENDS[name] for name in paired}) > 1:
        widths = '、'.join(f'{name} {FRONTENDS[name]} 维' for name in paired)
        lines.append(f'每个电极的输入宽度为 {widths}。比较不同宽度时，输入投影层参数量也随之改变。')

    def header(column):
        titles = ['输入', column, *(f'种子 {s}' for s in seeds), '元素加权均值与种子区间', '用户等权均值与用户区间']
        lines.extend(['', '|' + '|'.join(titles) + '|', '|---|---|' + '---:|' * (len(seeds) + 2)])

    header('MAE 差')
    for name in paired:
        for left, right in ('AB', 'AC', 'BD', 'AD', 'BC'):
            lines.append(_gain_row(name, f'{left}-{right}', errors[name, left] - errors[name, right]))

    if len(paired) > 1:
        # Registry order is fixed before training, independent of scores and file order.
        reference = next(iter(paired))
        lines.extend(['', f'## 相对 {reference} 输入的收益', '',
                      f'在同一组内用 {reference} 的 MAE 减去对应输入的 MAE。正值表示更换输入后误差降低。'])
        header('组别')
        alternatives = [name for name in paired if name != reference]
        for name in alternatives:
            for arm in 'ABCD':
                lines.append(_gain_row(name, arm, errors[reference, arm] - errors[name, arm]))
        lines.extend(['', '## 外部数据收益的变化', '',
                      f'每个种子和用户先计算当前输入的预训练收益，再减去 {reference} 的同一项收益。'
                      '正值表示当前输入扩大了外部数据收益。'])
        header('收益之差')
        for name in alternatives:
            for left, right in ('BD', 'AC'):
                gain = errors[name, left] - errors[name, right]
                baseline = errors[reference, left] - errors[reference, right]
                lines.append(_gain_row(name, f'Δ({left}-{right})', gain - baseline))
    return '\n'.join(lines) + '\n'
