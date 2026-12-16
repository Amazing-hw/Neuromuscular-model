"""Supervised displacement targets on the causal pose decoder's output clock."""
import math
from collections.abc import Mapping, Sequence

import torch


def normalize_pose_loss(cfg=None):
    """Use the original absolute-only objective for existing configurations."""
    if cfg is None:
        cfg = {}
    if not isinstance(cfg, Mapping) or set(cfg) - {'delta_weight', 'delta_horizons'}:
        raise ValueError('pose_loss accepts only delta_weight and delta_horizons')
    weight = cfg.get('delta_weight', 0.)
    if type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0:
        raise ValueError('pose_loss.delta_weight must be finite and nonnegative')
    horizons = cfg.get('delta_horizons', [1, 5])
    if (not isinstance(horizons, Sequence) or isinstance(horizons, (str, bytes)) or not horizons
            or any(type(h) is not int or h < 1 for h in horizons)
            or len(set(horizons)) != len(horizons)):
        raise ValueError('pose_loss.delta_horizons must be distinct positive integer patch counts')
    return dict(delta_weight=float(weight), delta_horizons=list(horizons))


def pose_delta_sums(prediction, target, valid, patch_samples, horizons):
    """Local [absolute displacement error in radians, joint count] per horizon.

    The sample mask includes label validity, causal availability and DDP padding.
    A displacement needs an unbroken interval, including both patch ends.
    """
    if prediction.shape != target.shape or target.ndim != 3 or valid.shape != target.shape[:2]:
        raise ValueError('angle predictions, targets or masks have incompatible shapes')
    ends = slice(patch_samples - 1, None, patch_samples)
    error = prediction[:, ends].double() - target[:, ends].double()
    failures = (~valid).cumsum(1)[:, ends]
    rows = []
    for h in horizons:
        # Equal prefix counts exclude failures in (start, end]. Check start separately.
        keep = valid[:, ends][:, :-h] & (failures[:, h:] == failures[:, :-h])
        # The difference of angle errors equals predicted minus true displacement.
        delta = torch.where(keep[..., None], error[:, h:] - error[:, :-h], 0.)
        rows.append(torch.stack((delta.abs().sum(), keep.sum().double() * target.shape[-1])))
    return torch.stack(rows)
