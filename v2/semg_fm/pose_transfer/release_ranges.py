"""Intersect official raw-clock intervals with canonical contiguous sample ranges."""
import json
import numpy as np


def restrict_segments(time, segments, encoded, origin):
    intervals = json.loads(encoded)
    if not intervals:
        return segments
    # searchsorted on EACH continuous segment also works if the raw clock reset.
    if origin is None or not np.isfinite(float(origin)):
        raise ValueError("Canonical GNI source_time_origin_s is required for official intervals")
    intervals = [(float(a) if a is not None else -np.inf, float(b) if b is not None else np.inf)
                 for a, b in intervals]
    if any(not a < b for a, b in intervals) or any(left[1] > right[0] for left, right in zip(intervals, intervals[1:])):
        raise ValueError("Invalid or overlapping official intervals")
    result = []
    for first, stop in segments:
        clock = time[first:stop] + float(origin)
        for a, b in intervals:
            if a > clock[-1] or b <= clock[0]:
                continue
            start, end = np.searchsorted(clock, [a, b], side="left")
            if start < end:
                result.append([int(first + start), int(first + end)])
    return result


def signal_power(signal, segments):
    square, count = 0., 0
    for first, stop in segments:
        for i in range(first, stop, 65536):
            block = np.asarray(signal[i:min(stop, i + 65536)], dtype=np.float64)
            if not np.isfinite(block).all():
                raise ValueError(f"Invalid train signal in official interval: {signal.name}")
            square += float(np.square(block).sum())
            count += block.size
    return square, count


def pose_valid_mask(angles, explicit_mask=None):
    """Official all-zero IK failure sentinel for releases without an explicit mask."""
    if explicit_mask is None:
        valid = ~np.isclose(angles, 0).all(axis=-1)
    else:
        valid = np.asarray(explicit_mask, dtype=bool)
        if valid.shape != (len(angles),):
            raise ValueError("no_ik_failure mask must be one value per frame")
    return np.isfinite(angles).all(-1) & valid


def pose_quality(h5, segments):
    labels, ik_mask = h5["labels/joint_angles"], h5.get("labels/no_ik_failure")
    if ik_mask is not None and ik_mask.shape != (len(labels),):
        raise ValueError("no_ik_failure mask must be aligned with pose timestamps")
    count = 0
    for first, stop in segments:
        for i in range(first, stop, 65536):
            end = min(stop, i + 65536)
            valid = pose_valid_mask(labels[i:end], ik_mask[i:end] if ik_mask is not None else None)
            count += int(valid.sum())
    return count, ik_mask is not None
