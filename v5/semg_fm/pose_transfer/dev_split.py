"""Known-user validation on a subset of official training records only."""
from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path

import h5py
import numpy as np

from semg_fm.data.manifest import canonical_signal_datasets, h5_text
from .official_splits import record_key
from .pipeline_inputs import _check_index, _check_pose_headers, _sha
from .protocol import recording_key, source_key


def _subject(r):
    return r['dataset_id'], r['subject_id']


def _session(r):
    return (*_subject(r), r['budget_session'])


def _eligible(record, samples):
    return any(b - a >= samples for a, b in record['segments'])


def _holdout(pose, unit, fraction, seed, train_samples, val_samples):
    """Draw sessions per user, or draw stage names once across all users."""
    key = _session if unit == 'session' else lambda r: r['stage']
    groups = defaultdict(set)
    for r in pose:
        if unit == 'stage' and str(r['stage']).strip().lower() in ('', 'unknown', 'none'):
            raise ValueError('Stage holdout requires a stage name for every pose training record')
        if _eligible(r, max(train_samples, val_samples)):
            groups[_subject(r) if unit == 'session' else None].add(key(r))

    def rank(group):
        return hashlib.sha256(json.dumps([seed, group]).encode()).digest()

    held = set()
    proportion = Decimal(str(fraction))
    for candidates in groups.values():
        n = min(len(candidates) - 1, math.ceil(proportion * len(candidates)))
        held.update(sorted(candidates, key=rank)[:n])
    val = [r for r in pose if key(r) in held]
    # A simultaneous opposite wrist can have a different stage. Remove it
    # from training as well, without assigning the other stage to validation.
    captures = {recording_key(r) for r in val}
    pairs = {r['pair_id'] for r in val if r['pair_id']}
    hashes = {r['source_sha256'].lower() for r in val}
    train = [r for r in pose if recording_key(r) not in captures
             and r['pair_id'] not in pairs and r['source_sha256'].lower() not in hashes]
    known = {_subject(r) for r in train if _eligible(r, train_samples)}
    val = [r for r in val if _subject(r) in known]
    users = {_subject(r) for r in val if _eligible(r, val_samples)}
    if not users:
        raise ValueError('No eligible known users for this training-only holdout')
    return {r['path'] for r in train}, {r['path'] for r in val}, dict(
        validation_users=len(users), held_groups=len(held), held_stages=sorted(held) if unit == 'stage' else [],
        excluded_pose_records=len(pose) - len(train) - len(val))


def _power(h5, signal, record):
    """Per-channel sums of squares for the retained train intervals."""
    count = sum(b - a for a, b in record['segments'])
    if count == len(signal):
        rms = np.asarray(h5['meta/quality/channel_rms'], dtype=np.float64)
        if rms.shape != (16,) or not np.isfinite(rms).all() or (rms < 0).any():
            raise ValueError(f'{h5.filename}: invalid cached channel RMS')
        return np.square(rms) * count, count
    power = np.zeros(16, dtype=np.float64)
    for a, b in record['segments']:
        for i in range(a, b, 65536):
            power += np.square(signal[i:min(b, i + 65536)], dtype=np.float64).sum(axis=0)
    return power, count


def _training_scales(root, pool, train, frozen):
    """Verify all original train identities, fitting RMS only on retained train pose.

    The four external train pools and their release intervals did not change.
    Their frozen train-only scales can therefore be reused unchanged.
    """
    power, counts = {}, Counter()
    scales = {source_key(r): frozen[source_key(r)] for r in pool}
    for r in pool:
        path = root / r['path']
        with h5py.File(path, 'r') as h5:
            signal, _, _ = canonical_signal_datasets(h5, r, path)
            if (len(signal) != r['sample_count'] or
                    record_key(h5_text(h5.attrs.get('source_file', ''))) != record_key(r['source_file'])):
                raise ValueError(f'Canonical H5 identity differs from the frozen index: {path}')
            if r['task_id'] != 'pose':
                continue
            _check_pose_headers(h5, r)
            attrs = json.loads(h5['meta/source_json'][()]).get('attributes', {})
            session = str(attrs.get('session') or attrs.get('session_name') or r['session_id'])
            if (session != r['budget_session'] or str(attrs.get('stage', 'unknown')) != r['stage']
                    or attrs.get('split', 'train') != 'train'):
                raise ValueError(f'Pose session, stage or split differs from canonical metadata: {path}')
            if r['path'] in train:
                key = source_key(r)
                square, count = _power(h5, signal, r)
                power[key] = power.get(key, 0.) + square
                counts[key] += count
    for key in {source_key(r) for r in pool if r['task_id'] == 'pose'}:
        if not counts[key]:
            raise ValueError(f'{key}: no eligible training samples for normalization')
        mean = power[key] / counts[key]
        scales[key] = np.sqrt(mean if np.ndim(frozen[key]) else mean.mean()).tolist()
    for key, value in scales.items():
        scale = np.asarray(value, dtype=np.float32)
        if scale.shape not in ((), (16,)) or not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError(f'{key}: invalid training scale')
    return scales


def build_dev_index(root, manifest, official_prepared, clock, *, unit, fraction, seed, training_data=None):
    if (unit not in ('session', 'stage') or type(seed) is not int or seed < 0
            or type(fraction) not in (int, float) or not 0 < fraction < 1):
        raise ValueError('Use session or stage, a nonnegative integer seed and a fraction in (0, 1)')
    root, manifest, parent = map(Path, (root, manifest, official_prepared))
    # Validate identities and exclusions without opening any official val/test H5.
    _check_index(root, manifest, parent, clock, verify_h5=False)
    frozen = json.loads(parent.read_text(encoding='utf8'))
    pool = [r for r in frozen['records'] if r['selected_split'] == 'train']
    pose = [r for r in pool if r['task_id'] == 'pose']
    data = training_data or {}
    eval_ms = data.get('eval_window_ms', 5000)
    train_ms = data.get('pose_window_ms', eval_ms)
    if any(type(ms) not in (int, float) or not 0 < ms < math.inf or (ms * 2) % 1 for ms in (train_ms, eval_ms)):
        raise ValueError('Pose and evaluation windows must contain positive whole numbers of samples')
    train, val, stats = _holdout(pose, unit, fraction, seed, int(train_ms*2), int(eval_ms*2))
    records = []
    val_hashes = {r['source_sha256'].lower() for r in pose if r['path'] in val}
    for r in pool:
        if r['path'] in val:
            records.append(dict(r, selected_split='val'))
        elif r['task_id'] != 'pose' or r['path'] in train:
            if r['source_sha256'].lower() in val_hashes:
                raise ValueError('Development validation source overlaps external training records')
            records.append(r)
    scales = _training_scales(root, pool, train, frozen['scales'])
    return dict(version=frozen['version'], gni_clock=clock, split_policy=f'train_{unit}_holdout',
                manifest_sha256=frozen['manifest_sha256'], exclude_train_counterparts=True,
                development=dict(unit=unit, seed=seed, fraction=fraction, official_prepared_sha256=_sha(parent),
                                 pose_window_ms=train_ms, eval_window_ms=eval_ms, **stats),
                split_counts=dict(Counter(r['task_id']+'/'+r['selected_split'] for r in records)),
                scales=scales, records=records)


def check_dev_index(root, manifest, prepared, clock, *, official_prepared, training_data=None):
    """Reproduce the split and its scales from trusted inputs, never paths in the dev JSON."""
    index = json.loads(Path(prepared).read_text(encoding='utf8'))
    recipe = index.get('development') if isinstance(index, dict) else None
    if not isinstance(recipe, dict):
        raise ValueError('Missing development split recipe')
    expected = build_dev_index(root, manifest, official_prepared, clock, unit=recipe.get('unit'),
                               fraction=recipe.get('fraction'), seed=recipe.get('seed'), training_data=training_data)
    # Python container equality treats False/True as 0/1, even in segment bounds.
    if json.dumps(index, sort_keys=True, allow_nan=False) != json.dumps(expected, sort_keys=True, allow_nan=False):
        raise ValueError('Development index differs from the official training pool, holdout or normalization')
