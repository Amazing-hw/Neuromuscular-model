"""Supervised fine-tuning controls and held-out pose error summaries."""
import math

import torch

SAMPLE_RATE_HZ = 2000  # enforced by audit_frame
EARLY_SECONDS = .5
STATIC_MAX_DEG_S = 5.
FAST_MIN_DEG_S = 50.
DIAGNOSTIC_NAMES = ('window_joint_abs_bias_deg', 'debiased_mae_deg', 'early_mae_deg',
                    'late_mae_deg', 'static_mae_deg', 'fast_mae_deg')


def normalize_encoder_lr_scale(value):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError('encoder_lr_scale must be a number in [0, 1]')
    return float(value)


@torch.no_grad()
def pose_diagnostic_sums(prediction, target, valid, patch_samples):
    """Per metric, return [absolute error sum (rad), element count, window count].

    The angular metric's mask already excludes unavailable prefixes, failed IK
    and sampler padding. Only a temporary FP32 residual is modified in place.
    """
    joints = target.shape[-1]
    error = prediction.float() - target.float()
    error.masked_fill_(~valid[..., None], 0.)
    frame_abs = error.abs().sum(-1)
    frames = valid.sum(1)
    windows = (frames > 0).sum()
    # One offset per valid window and joint. Its absolute mean gives each
    # such pair equal weight. Debiased MAE keeps the original angular weights.
    bias = error.sum(1, dtype=torch.float64) / frames.clamp_min(1)[:, None]
    error.sub_(bias.float()[:, None]).masked_fill_(~valid[..., None], 0.)
    rows = [torch.stack((bias.abs().sum(), windows * joints, windows)),
            torch.stack((error.abs_().sum(dtype=torch.float64), frames.sum() * joints, windows))]

    def add_frames(absolute, keep):
        rows.append(torch.stack((absolute.masked_fill(~keep, 0.).sum(dtype=torch.float64),
                                 keep.sum() * joints, keep.any(1).sum())))

    cut = round(EARLY_SECONDS * SAMPLE_RATE_HZ)
    add_frames(frame_abs[:, :cut], valid[:, :cut])
    add_frames(frame_abs[:, cut:], valid[:, cut:])

    # Use the real interval between available decoder updates. Require valid
    # ground truth at both ends and every intervening sample, within a window.
    ends = slice(patch_samples - 1, None, patch_samples)
    failures = (~valid).cumsum(1)[:, ends]
    complete = valid[:, ends][:, :-1] & (failures[:, :-1] == failures[:, 1:])
    speed = target[:, ends].float().diff(dim=1).abs_().mean(-1)
    speed *= math.degrees(SAMPLE_RATE_HZ / patch_samples)
    current = frame_abs[:, ends][:, 1:]
    add_frames(current, complete & (speed <= STATIC_MAX_DEG_S))
    add_frames(current, complete & (speed >= FAST_MIN_DEG_S))
    return torch.stack(rows)


def diagnostic_metrics(sums, patch_samples):
    """Convert globally reduced sums to degrees. Empty strata have no score."""
    result = dict(counts={}, window_counts={}, early_seconds=EARLY_SECONDS,
                  speed_interval_seconds=patch_samples / SAMPLE_RATE_HZ,
                  static_max_deg_s=STATIC_MAX_DEG_S, fast_min_deg_s=FAST_MIN_DEG_S)
    for name, (total, count, windows) in zip(DIAGNOSTIC_NAMES, sums.tolist()):
        result[name] = math.degrees(total / count) if count else None
        result['counts'][name] = int(count)
        result['window_counts'][name] = int(windows)
    return result


def generalization_metrics(groups):
    """Compute subject-macro MAE only after combining each subject's ranks."""
    result = {}
    for key, metrics in groups.items():
        if key.startswith('generalization:'):
            label = key.split(':', 1)[1]
            prefix = f'generalization_subject:{label}:'
            errors = [m['mae_deg'] for k, m in groups.items() if k.startswith(prefix)]
            result[label] = dict(metrics, subject_macro_mae_deg=sum(errors) / len(errors))
    return result
