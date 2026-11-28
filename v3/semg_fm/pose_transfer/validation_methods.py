"""Rank matched pose recipes using only completed fine-tuning validation fits."""
import hashlib
import json
import math
import re
import statistics
from pathlib import Path

from compare_pose_transfer import validate_pretraining
from .validation_selection import _validation_fit


def _forecast(contract):
    objective = contract['objective']
    weight = objective.pop('forecast_weight', 0.)
    horizon = objective.pop('forecast_horizon', 5)
    if type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0:
        raise ValueError('invalid SSL forecast weight')
    if type(horizon) is not int or horizon < 1:
        raise ValueError('invalid SSL forecast horizon')
    return float(weight), horizon if weight else 0


def _signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


SPECTRAL_TARGETS = ('patch', 'wide100', 'band100')


def rank_methods_with_winner(paths, *, spectrum=False):
    """Return a validation-only Markdown ranking. All supplied seeds must pair."""
    fits, seed_controls, initializations = {}, {}, {}
    shared = set()
    score_name = 'best_val_subject_macro_mae_deg' if spectrum else 'best_val_mae_deg'
    for item in paths:
        path = Path(item)
        if path.name != 'fit_summary.json':
            raise ValueError('supply fine-tuning fit_summary.json files')
        c = json.loads((path.parent / 'protocol.json').read_text(encoding='utf8'))
        arm, seed, fraction = c['experiment']['name'], c['seed'], c['label_fraction']
        if arm not in {'A', 'B', 'C', 'D', 'E'} or type(seed) is not int or seed < 0:
            raise ValueError('invalid pose experiment or seed')
        fit = _validation_fit(path.parent, arm, seed, fraction, c['steps'], c['optimizer']['learning_rate'])
        score = fit.get(score_name)
        if type(score) not in (int, float) or not math.isfinite(score) or score < 0:
            raise ValueError(f'candidate needs a finite {score_name}: {path}')
        if not c.get('train_records_sha256') or c.get('train_window_count', 0) < 1 or not c.get('artifact_sha256'):
            raise ValueError('pose data identity missing from method selection')
        validate_pretraining({'training_contract': c, 'experiment': arm}, strict=True)
        readout = c.pop('pose_readout', 'direct')
        if readout not in ('direct', 'anchored_delta'):
            raise ValueError('unsupported pose readout')
        pre = c.get('pretrain_contract')
        weight, horizon = _forecast(c)
        target = c['objective'].get('spectral_target', 'patch')
        if not spectrum and target != 'patch':
            raise ValueError('use spectrum selection for 100 ms spectral targets')
        if spectrum:
            if (arm != 'C' or fraction != 1. or readout != 'direct' or weight or target not in SPECTRAL_TARGETS
                    or c.get('validation_monitor') != 'val/subject_macro_mae_deg'
                    or pre.get('ssl_sampling') != 'full_pass' or pre.get('ssl_subset', {}).get('external_fraction') != 1.):
                raise ValueError('spectrum selection requires full-pass C with full external pool and pose labels, direct readout and no forecast')
            if pre['objective'].get('spectral_target', 'patch') != target:
                raise ValueError('pose and pretraining spectral targets differ')
            # The short/long FFT support and the prediction head are determined by this field.
            pre['objective'].pop('spectral_target', None)
            c['objective'].pop('spectral_target', None)
        init_sha = c.pop('init_encoder_sha256', None)
        c.pop('init_encoder', None)
        if pre:
            if _forecast(pre) != (weight, horizon):
                raise ValueError('fine-tuning and pretraining forecast settings disagree')
            if not isinstance(init_sha, str) or not re.fullmatch(r'[0-9a-f]{64}', init_sha):
                raise ValueError('pretrained method requires a verified SSL checkpoint digest')
            # A change in pose readout must reuse exactly the same SSL weights.
            key = seed, target, weight, horizon
            if initializations.setdefault(key, init_sha) != init_sha:
                raise ValueError('different SSL initializations across readouts at the same seed/objective')
        elif weight or init_sha:
            raise ValueError('scratch method has no SSL objective or initialization')
        method = weight, horizon, readout, target
        if seed in fits.setdefault(method, {}):
            raise ValueError('duplicate method and seed')
        fits[method][seed] = fit

        # At a given seed, compare even the selected sessions and exact data digest.
        controls = _signature(c)
        if seed_controls.setdefault(seed, controls) != controls:
            raise ValueError('training or validation controls differ across methods at a paired seed')
        # Seed-dependent supervised subsampling may alter train coverage in low-label
        # runs. Architecture, optimizer, SSL pool, validation set and windows must
        # still agree across ALL seeds.
        for field in ('seed', 'train_records_sha256', 'train_window_count'):
            c.pop(field)
        c['coverage'] = c['coverage']['val']
        if pre:
            pre.pop('seed')
        shared.add(_signature(c))
    if len(fits) < 2:
        raise ValueError('at least two distinct candidate methods are required')
    if len(shared) != 1:
        raise ValueError('method ranking requires a single arm, label budget, optimizer and training design')
    if len({frozenset(s) for s in fits.values()}) != 1:
        raise ValueError('all methods need the same complete set of seeds')
    if spectrum:
        if {m[3] for m in fits} != set(SPECTRAL_TARGETS):
            raise ValueError('spectrum selection requires patch, wide100 and band100')
        for seed in next(iter(fits.values())):
            if len({initializations[seed, t, 0., 0] for t in SPECTRAL_TARGETS}) != len(SPECTRAL_TARGETS):
                raise ValueError('distinct spectral targets require distinct pretrained checkpoints')

    def description(method):
        weight, horizon, readout, target = method
        if spectrum:
            return target + ' / ' + readout
        source = 'reconstruction' if weight == 0 else f'forecast(w={weight:g}, h={horizon})'
        return (source if arm in {'B', 'C', 'D'} else 'scratch') + ' / ' + readout

    means = {m: statistics.mean(f[score_name] for f in seeds.values()) for m, seeds in fits.items()}
    # Ties favor reconstruction and the direct readout. Other tied forecasts
    # are ordered by increasing weight and horizon for deterministic selection.
    if spectrum:
        ranked = sorted(fits, key=lambda m: (means[m], SPECTRAL_TARGETS.index(m[3])))
        rule = '使用完整验证集的用户等权 MAE，在种子之间等权平均。并列时按 patch、wide100、band100 的顺序选择。'
    else:
        ranked = sorted(fits, key=lambda m: (means[m], bool(m[0]), m[2] != 'direct', m[0], m[1]))
        rule = '使用完整验证集 MAE 的种子均值。并列时优先选择重建目标和直接读出。'
    winner = ranked[0]
    seeds = sorted(fits[winner])
    lines = ['# 姿态算法的验证集选型', '',
             f'实验组 {arm}，监督标签比例 {fraction:g}，配对种子 {seeds}。',
             f'建议冻结 **{description(winner)}**，平均最佳验证 MAE 为 {means[winner]:.4f}°。',
             rule, '',
             '|排名|SSL / 姿态读出|平均验证 MAE（度）|逐 seed 验证 MAE（度）|',
             '|---:|---|---:|---|']
    for index, m in enumerate(ranked, 1):
        scores = ', '.join(f"{fits[m][s][score_name]:.4f}" for s in seeds)
        lines.append(f'|{index}|{description(m)}|{means[m]:.4f}|{scores}|')
    lines += ['', '## 入选配置的验证最佳权重', '', '|seed|checkpoint 文件|SHA-256|', '|---:|---|---|']
    for seed in seeds:
        f = fits[winner][seed]
        lines.append(f"|{seed}|{f['checkpoint']}|{f['checkpoint_sha256']}|")
    record = dict(objective='forecast' if winner[0] else 'reconstruction',
                  forecast_weight=winner[0], forecast_horizon=winner[1], readout=winner[2],
                  mean_val_mae_deg=means[winner], seeds=seeds,
                  checkpoint_sha256={str(s): fits[winner][s]['checkpoint_sha256'] for s in seeds})
    if spectrum:
        record.pop('mean_val_mae_deg')
        record.update(objective='reconstruction' if winner[3] == 'patch' else winner[3],
                      selection_arm='C', selection_metric=score_name, spectral_target=winner[3],
                      mean_val_subject_macro_mae_deg=means[winner])
    return '\n'.join(lines) + '\n', record


def rank_methods(paths):
    report, _ = rank_methods_with_winner(paths)
    return report
