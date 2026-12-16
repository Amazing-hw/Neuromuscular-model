"""Paired 2 x 2 ablation of envelope prediction (F) and delta supervision (G)."""
from copy import deepcopy
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

from compare_pose_transfer import check_runs, evaluation_signature
from .input_comparison import _gain_row
from .method_comparison import _digest
from .pose_loss import normalize_pose_loss

CELLS = tuple(product((0, 1), repeat=2))


def _collect(paths):
    runs, controls, weights = {}, {}, {}
    supervised, encoders = set(), {}
    labels, seeds, horizons = set(), set(), set()
    strengths = {'F': set(), 'G': set()}
    for path in paths:
        row = json.loads(Path(path).read_bytes())
        c = deepcopy(row['training_contract'])
        arm, seed = row['experiment'], c['seed']
        if (c.get('protocol_version') != 2 or arm not in tuple('ABCD') or type(seed) is not int or seed < 0
                or row.get('checkpoint_selection') != 'best_val_subject_macro_mae_deg'
                or c.get('pose_readout') != 'direct' or c['model']['patch_samples'] != 40):
            raise ValueError('expected v5 direct regression using the validated checkpoint')
        labels.add(c['label_fraction'])
        seeds.add(seed)
        pose = normalize_pose_loss(c.pop('pose_loss'))
        hs = tuple(pose['delta_horizons'])
        horizons.add(hs)
        g = int(pose['delta_weight'] > 0)
        if g:
            strengths['G'].add(pose['delta_weight'])
        for field in ('artifact_sha256', 'train_records_sha256'):
            _digest(c.get(field), field)
        checkpoint = row.get('checkpoint_sha256')
        _digest(checkpoint, 'checkpoint_sha256')
        if checkpoint in supervised:
            raise ValueError('duplicate supervised checkpoint')
        supervised.add(checkpoint)
        pre = c.get('pretrain_contract')
        f = 0
        if arm == 'A':
            if pre or c.get('init_encoder') or c.get('init_encoder_sha256'):
                raise ValueError('A must be a scratch control')
        else:
            if not pre or pre.get('ssl_sampling') != 'full_pass' or c['objective'] != pre['objective']:
                raise ValueError('downstream and pretraining objectives or coverage differ')
            _digest(pre.get('train_records_sha256'), 'SSL train_records_sha256')
            obj = pre['objective']
            weight = obj.pop('motion_weight', 0.)
            if (obj.get('spectral_target') != 'wide100' or obj.get('forecast_weight', 0.)
                    or type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0):
                raise ValueError('expected wide100 with optional motion loss')
            f = int(weight > 0)
            if f:
                if tuple(obj.pop('motion_horizons', [])) != hs:
                    raise ValueError('the two objectives must use the same horizons')
                strengths['F'].add(weight)
            c['objective'] = obj
            c.pop('init_encoder', None)
            digest = c.pop('init_encoder_sha256', None)
            _digest(digest, 'init_encoder_sha256')
            identity = f, arm, seed
            if (weights.setdefault(identity, digest) != digest
                    or encoders.setdefault(digest, identity) != identity):
                raise ValueError('each SSL checkpoint must be shared only across its two pose losses')
        evaluation = evaluation_signature(row, strict=True)
        _digest(evaluation['full_coverage'].get('window_index_sha256'), 'window_index_sha256')
        counts = row['delta_angle_count']
        if set(counts) != set(map(str, hs)) or set(row['delta_mae_deg']) != set(counts):
            raise ValueError('missing delta metrics')
        for h, n in counts.items():
            mae = row['delta_mae_deg'][h]
            if (type(n) is not int or n < 0 or (n == 0 and mae is not None)
                    or (n > 0 and (type(mae) not in (int, float) or not math.isfinite(mae) or mae < 0))):
                raise ValueError('invalid delta metrics')
        # All conditions must match except F, G and the associated checkpoint IDs.
        signature = json.dumps([c, evaluation, counts, row['evaluation_precision']], sort_keys=True)
        if controls.setdefault((arm, seed), signature) != signature:
            raise ValueError('controls differ across v5 conditions')
        runs[f, g, arm, seed] = row
    if len(labels) != 1 or len(horizons) != 1 or any(len(group) != 1 for group in strengths.values()):
        raise ValueError('expected one label budget, one horizon set and fixed F/G weights')
    seeds = sorted(seeds)
    if len(runs) != 14 * len(seeds):
        raise ValueError('incomplete v5 factorial study')
    for f, g in CELLS:
        # A does not have an SSL objective. Its actual evaluation is reused.
        for s in seeds:
            runs[f, g, 'A', s] = runs[0, g, 'A', s]
        check_runs([runs[f, g, a, s] for a in 'ABCD' for s in seeds])
    return runs, seeds, labels.pop(), horizons.pop(), strengths['F'].pop(), strengths['G'].pop()


def motion_report(paths):
    runs, seeds, label, horizons, fw, gw = _collect(paths)
    first = runs[0, 0, 'A', seeds[0]]
    pose_roll = first['training_contract'].get('roll_probability', 0.)
    ssl_roll = runs[0, 0, 'B', seeds[0]]['training_contract']['pretrain_contract'].get('roll_probability', 0.)
    users = sorted(k for k in first['groups'] if k.startswith('subject_id:'))
    lines = ['# 包络预测与角增量监督的配对结果', '',
             f'标签比例 {label:g}，输入 {first["training_contract"]["model"]["input_frontend"]}，'
             f'{len(seeds)} 个配对种子，{len(users)} 位有有效标签的测试用户。',
             f'左右一格的总移位概率为预训练 {ssl_roll:g}、监督训练 {pose_roll:g}。验证和测试均使用原始通道顺序。',
             f'F1 启用包络变化预测（权重 {fw:g}），G1 启用角增量监督（权重 {gw:g}）。'
             '0 表示关闭该项。A 没有预训练，两个 F 条件复用同一个 A。', '',
             '## 绝对角与角增量 MAE（度，跨种子平均，越小越好）', '',
             '|条件|组|绝对角元素加权|绝对角用户等权|' + ''.join(f'{20*h} ms 增量|' for h in horizons),
             '|---|---|' + '---:|' * (2 + len(horizons))]
    errors = {}
    for f, g in CELLS:
        for arm in 'ABCD':
            rows = [runs[f, g, arm, s] for s in seeds]
            e = np.array([[r['mae_deg'], *(r['groups'][k]['mae_deg'] for k in users)] for r in rows])
            errors[f, g, arm] = e
            metrics = [f'{e[:, 0].mean():.4f}', f'{e[:, 1:].mean():.4f}']
            for h in horizons:
                values = [r['delta_mae_deg'][str(h)] for r in rows]
                metrics.append('NA' if None in values else f'{np.mean(values):.4f}')
            lines.append(f'|F{f}G{g}|{arm}|' + '|'.join(metrics) + '|')

    lines += ['', '## 配对收益（度）', '',
              '正数表示后一方案降低绝对角 MAE。每个种子列为元素加权 / 用户等权收益。'
              '95% 区间分别按配对种子、按先跨种子平均的配对用户重采样 2,000 次。只有一个单位时显示 NA。'
              '用户区间以本次种子和测试片段为条件。', '',
              '每组完整遍历入选训练窗。B-D 同时包含外部数据和额外更新的影响。'
              '交互项计算开启 F 后 G 的收益减去关闭 F 时 G 的收益。', '',
              '|对比|方向|' + ''.join(f'种子 {s}|' for s in seeds) + '元素加权与种子区间|用户等权与用户区间|',
              '|---|---|' + '---:|' * (len(seeds)+2)]
    for f, g in CELLS:
        for left, right in ('AC', 'BD', 'AD', 'AB', 'BC'):
            lines.append(_gain_row(f'F{f}G{g}', f'{left}-{right}', errors[f, g, left] - errors[f, g, right]))
    for arm in 'ABCD':
        base, delta, motion, joint = (errors[f, g, arm] for f, g in CELLS)
        lines.append(_gain_row(arm, '仅增加 G', base - delta))
        if arm != 'A':
            for name, gain in [('仅增加 F', base-motion), ('已有 G 再加 F', delta-joint),
                               ('已有 F 再加 G', motion-joint), ('同时增加 F 和 G', base-joint),
                               ('F 与 G 的交互', (motion-joint)-(base-delta))]:
                lines.append(_gain_row(arm, name, gain))
    for g in (0, 1):
        for left, right in ('AC', 'BD'):
            gain = [(errors[f, g, left] - errors[f, g, right]) for f in (0, 1)]
            lines.append(_gain_row(f'G{g} 加入 F', f'Δ({left}-{right})', gain[1] - gain[0]))
    return '\n'.join(lines) + '\n'
