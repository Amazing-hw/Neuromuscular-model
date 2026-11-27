"""Evidence used to select the supervised budget on complete validation fits."""
import hashlib
import json
import math
from pathlib import Path
import re
import statistics


def _pose_suffix(fraction, steps, lr):
    suffix = f'{fraction:g}'
    if steps is not None:
        suffix += f'-s{steps}'
    if lr is not None:
        suffix += f'-lr{lr!r}'
    return suffix


def _validation_fit(pose, arm, seed, fraction, steps, rate):
    contract = json.loads((pose / 'protocol.json').read_text(encoding='utf8'))
    summary_bytes = (pose / 'fit_summary.json').read_bytes()
    summary = json.loads(summary_bytes)
    score = summary['best_val_mae_deg']
    name = summary['best_val_checkpoint']
    digest = summary['best_val_checkpoint_sha256']
    cap = contract['trainer'].get('limit_val_batches')
    full_val = cap is None or (type(cap) is float and cap == 1.)
    if (contract.get('protocol_version') != 2 or not full_val or
            contract['trainer'].get('fast_dev_run') or contract['trainer'].get('overfit_batches') or
            contract.get('coverage', {}).get('val', {}).get('windows', 0) <= 0):
        raise ValueError(f'candidate requires full validation coverage: {pose}')
    if (contract['experiment']['name'], contract['seed'], contract['label_fraction'],
            contract['steps'], contract['optimizer']['learning_rate']) != (arm, seed, fraction, steps, rate):
        raise ValueError(f'candidate identity differs from requested arm, seed, budget or LR: {pose}')
    if not (summary['global_step'] == summary['planned_steps'] == steps and
            type(score) in (float, int) and math.isfinite(score) and score >= 0 and
            isinstance(name, str) and name and Path(name).name == name and
            isinstance(digest, str) and re.fullmatch(r'[0-9a-f]{64}', digest)):
        raise ValueError(f'incomplete fit or invalid validation winner: {pose}')
    # All other settings, including validation records and SSL initialization,
    # must match at a given seed.
    del contract['steps'], contract['optimizer']['learning_rate']
    contract['experiment'].pop('finetune_steps', None)
    controls = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    return dict(seed=seed, best_val_mae_deg=score, checkpoint=name, checkpoint_sha256=digest,
                fit_summary_sha256=hashlib.sha256(summary_bytes).hexdigest(), controls_sha256=controls)


def _rank_candidates(study, arm, fraction, seeds, candidates):
    scores, controls = [], {}
    for steps, rate in sorted(candidates):
        fits = []
        for seed in sorted(seeds):
            pose = study / arm / f'seed-{seed}' / f'pose-{_pose_suffix(fraction, steps, rate)}'
            fit = _validation_fit(pose, arm, seed, fraction, steps, rate)
            if controls.setdefault(seed, fit['controls_sha256']) != fit['controls_sha256']:
                raise ValueError(f'candidate training or validation controls differ at seed {seed}: {pose}')
            fits.append(fit)
        scores.append(dict(steps=steps, learning_rate=rate, fits=fits,
                           mean_val_mae_deg=statistics.mean(f['best_val_mae_deg'] for f in fits)))
    winner = min(scores, key=lambda c: (c['mean_val_mae_deg'], c['steps'], c['learning_rate']))
    return dict(version=1, arm=arm, label_fraction=fraction, seeds=sorted(seeds), candidates=scores,
                selected={k: winner[k] for k in ('steps', 'learning_rate')})
