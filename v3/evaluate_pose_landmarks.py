"""Compute emg2pose FK distances from one completed pose_transfer prediction export."""
import __future__
import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


def load_metric(official_root=None):
    """Use the official implementation and supplied default skeleton."""
    if official_root is not None:
        root = Path(official_root).resolve(strict=True)
        if not (root / 'emg2pose' / 'metrics.py').is_file():
            raise ValueError('--official-root must contain emg2pose/metrics.py')
        sys.path.insert(0, str(root))
    try:
        package = importlib.import_module('emg2pose')
    except ModuleNotFoundError as exc:
        raise RuntimeError('Install emg2pose or pass --official-root /path/to/emg2pose') from exc
    package_dir = Path(package.__file__).resolve().parent
    if official_root is not None and package_dir != root / 'emg2pose':
        raise ValueError('Imported emg2pose location differs from --official-root')
    deferred = False
    try:
        metrics = importlib.import_module('emg2pose.metrics')
    except TypeError as exc:
        # Older upstream kinematics.py evaluates typing.NamedTuple | Any at
        # import time. Defer annotations for that module only on affected Python.
        if "unsupported operand type(s) for |" not in str(exc) or "_AnyMeta" not in str(exc):
            raise
        spec = importlib.util.find_spec('emg2pose.kinematics')
        module = importlib.util.module_from_spec(spec)
        filename = Path(spec.origin)
        code = compile(filename.read_bytes(), str(filename), 'exec',
                       flags=__future__.annotations.compiler_flag, dont_inherit=True)
        sys.modules[spec.name] = module
        try:
            exec(code, module.__dict__)
            metrics = importlib.import_module('emg2pose.metrics')
        except BaseException:
            sys.modules.pop(spec.name, None)
            raise
        deferred = True
    metric = metrics.LandmarkDistances(downsampling=40)
    files = ['metrics.py', 'constants.py', 'kinematics.py', 'UmeTrack/dataset/generic_hand_model.json',
             'UmeTrack/lib/common/hand.py', 'UmeTrack/lib/common/hand_skinning.py',
             'UmeTrack/lib/common/pytorch3d_transforms_so3.py']
    provenance = dict(official_files_sha256={f: hashlib.sha256((package_dir / f).read_bytes()).hexdigest() for f in files},
                      deferred_kinematics_annotations=deferred,
                      landmark_count=sum(lm.name not in metrics.NO_MOVEMENT_LANDMARKS for lm in metrics.LANDMARKS),
                      fingertip_count=sum('fingertip' in lm.groups for lm in metrics.LANDMARKS))
    return metric, provenance


def unpack_shard(path, checkpoint_sha256):
    with np.load(path, allow_pickle=False) as shard:
        # Paired arms have identical test windows. Counts alone cannot identify the model.
        source_hash = shard['checkpoint_sha256'].item() if 'checkpoint_sha256' in shard else None
        if source_hash != checkpoint_sha256:
            raise ValueError(f'{path}: prediction shard checkpoint differs from evaluation.json')
        pred = shard['prediction_rad']
        target = shard['target_rad']
        valid = shard['valid']
        metadata = json.loads(shard['metadata'].item())
    if pred.ndim != 3 or pred.shape[-1] != 20 or target.shape != pred.shape:
        raise ValueError(f'{path}: expected prediction_rad and target_rad [B,T,20]')
    if valid.dtype != np.bool_ or valid.shape != pred.shape[:2]:
        raise ValueError(f'{path}: expected boolean valid mask [B,T]')
    if not isinstance(metadata, list) or len(metadata) != len(pred):
        raise ValueError(f'{path}: metadata length mismatch')
    return zip(pred, target, valid, metadata)


def summarize_stats(sums):
    frames, landmark_sum, fingertip_sum = sums
    return dict(valid_fk_frames=int(frames), landmark_mm=landmark_sum / frames if frames else None,
                fingertip_mm=fingertip_sum / frames if frames else None)


@torch.inference_mode()
def evaluate(run_dir, official_root=None, device='cpu'):
    run_dir = Path(run_dir)
    run = json.loads((run_dir / 'evaluation.json').read_text(encoding='utf-8'))
    if run.get('full_test_loader') is not True:
        raise ValueError('Expected full_test_loader=true in evaluation.json')
    shards = sorted((run_dir / 'predictions').glob('rank-*/batch-*.npz'))
    if not shards:
        raise ValueError('No exported predictions found. Evaluate with export_predictions=true.')
    metric, provenance = load_metric(official_root)
    device = torch.device(device)
    stats = defaultdict(lambda: np.zeros(3, dtype=np.float64))
    windows = set()
    raw_frames = valid_frames = 0
    checkpoint_sha256 = run.get('checkpoint_sha256')
    for path in shards:
        for pred, target, mask, meta in unpack_shard(path, checkpoint_sha256):
            key = (str(meta['path']), int(meta['start_sample']), int(meta['end_sample']))
            if key in windows or key[1] < 0 or key[2] - key[1] != len(mask):
                raise ValueError(f'Duplicate window or invalid sample bounds in {path}: {key}')
            windows.add(key)
            raw_frames += len(mask)
            valid_frames += int(mask.sum())
            sampled = int(mask[::metric.downsampling].sum())
            stats_key = (str(meta['generalization']), str(meta['subject_id']))
            group = stats[stats_key]
            if not sampled:
                continue
            if not (np.isfinite(pred[mask]).all() and np.isfinite(target[mask]).all()):
                raise ValueError(f'Nonfinite valid angles in {path}')
            # Official interface [batch, joints, time]; the shipped model already
            # measures distances in millimetres. Sample phase resets per window.
            x = torch.as_tensor(np.where(mask[:, None], pred, 0).T[None], device=device, dtype=torch.float32)
            y = torch.as_tensor(np.where(mask[:, None], target, 0).T[None], device=device, dtype=torch.float32)
            result = metric(x, y, torch.as_tensor(mask[None], device=device), 'test')
            lm = float(result['test_landmark_distance'])
            tip = float(result['test_fingertip_distance'])
            if not (math.isfinite(lm) and math.isfinite(tip)):
                raise ValueError(f'Nonfinite official landmark metric for {key}')
            group += (sampled, lm * sampled, tip * sampled)
    expected = run['data_coverage']['test']['windows']
    if len(windows) != expected or valid_frames * 20 != run['valid_angle_count']:
        raise ValueError('Export coverage differs from evaluation.json (windows or valid angle count)')
    totals = np.sum(list(stats.values()), axis=0)
    if not stats or totals[0] == 0:
        raise ValueError('No valid FK frames on the official sampling grid')
    # Pool sums by subject within the official generalization subgroups. Macro
    # metrics weight each subject equally even when recordings differ in length.
    grouped = {}
    for (setting, subject), sums in sorted(stats.items()):
        grouped.setdefault(setting, {})[subject] = summarize_stats(sums)
    results = {}
    for setting, subjects in grouped.items():
        observed = [s for s in subjects.values() if s['valid_fk_frames'] > 0]
        results[setting] = dict(subjects=subjects, macro_subject_count=len(observed))
        for key in ('landmark_mm', 'fingertip_mm'):
            results[setting]['subject_macro_' + key] = float(np.mean([s[key] for s in observed])) if observed else None
    return dict(**summarize_stats(totals), by_generalization=results, **provenance,
                protocol='emg2pose.LandmarkDistances on pose_transfer exported regression windows',
                checkpoint_sha256=checkpoint_sha256, stride_samples=metric.downsampling, export_windows=len(windows), export_frames=raw_frames,
                valid_export_frames=valid_frames, total_landmark_distances=int(totals[0])*provenance['landmark_count'],
                total_fingertip_distances=int(totals[0])*provenance['fingertip_count'],
                evaluation_sha256=hashlib.sha256((run_dir / 'evaluation.json').read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path, help='Completed evaluation directory containing evaluation.json and predictions/')
    parser.add_argument('--official-root', type=Path, help='Path to Meta facebookresearch/emg2pose repository root')
    parser.add_argument('--device', default='cpu', help='Torch device for FK computation, e.g. cpu or cuda:0')
    args = parser.parse_args()
    result = evaluate(args.run_dir, args.official_root, args.device)
    output = args.run_dir / 'landmark_evaluation.json'
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f'Wrote {output}: landmark={result["landmark_mm"]:.4f} mm, fingertip={result["fingertip_mm"]:.4f} mm')


if __name__ == '__main__':
    main()
