"""Strict one-factor comparisons for the SSL objective and downstream readout."""
import json
import re
from copy import deepcopy
from pathlib import Path
from statistics import mean

from compare_pose_transfer import check_runs, evaluation_signature, subject_lines

SPECTRAL_PAIRS = {'patch-vs-wide100': ('patch', 'wide100'),
                  'wide100-vs-band100': ('wide100', 'band100'),
                  'patch-vs-band100': ('patch', 'band100')}

def _digest(value, field):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"method comparison requires a valid {field}")


def _variant_and_controls(row, factor):
    c = deepcopy(row["training_contract"])
    if c.get("protocol_version") != 2:
        raise ValueError("method comparison requires protocol version 2")
    evaluation = evaluation_signature(row, strict=True)
    _digest(evaluation["full_coverage"].get("window_index_sha256"), "test window_index_sha256")
    _digest(row.get("checkpoint_sha256"), "evaluated checkpoint_sha256")

    # Multiple copies of an SSL checkpoint can have different filesystem paths.
    c.pop("init_encoder", None)
    ssl = c.get("pretrain_contract")
    if ssl is not None:
        _digest(c.get("init_encoder_sha256"), "SSL init_encoder_sha256")
    elif c.get("init_encoder_sha256") is not None:
        raise ValueError("scratch controls cannot reference SSL weights")

    c.setdefault("pose_readout", "direct")
    for stage in (c, ssl):
        if stage is not None:
            objective = stage["objective"]
            objective.setdefault("forecast_weight", 0.)
            objective.setdefault("forecast_horizon", 5)
    if factor == "pose-readout":
        variant = c.pop("pose_readout")
        if variant not in ("direct", "anchored_delta"):
            raise ValueError(f"unsupported pose readout: {variant}")
    elif factor in SPECTRAL_PAIRS:
        if (row['experiment'] != 'C' or c.get('label_fraction') != 1. or c['pose_readout'] != 'direct'
                or ssl is None or ssl.get('ssl_sampling') != 'full_pass'
                or ssl.get('ssl_subset', {}).get('external_fraction') != 1.):
            raise ValueError('spectral ablation requires full-pass full-source C with all labels and direct readout')
        variant = ssl['objective'].get('spectral_target', 'patch')
        if (variant not in SPECTRAL_PAIRS[factor] or row['checkpoint_selection'] != 'best_val_subject_macro_mae_deg'):
            raise ValueError('spectral ablation requires the registered targets and macro validation selection')
        for stage in (ssl, c):
            obj = stage['objective']
            if obj.pop('spectral_target', 'patch') != variant or obj['forecast_weight'] != 0:
                raise ValueError('spectral target differs across stages or forecast is enabled')
        c.pop('init_encoder_sha256')
    else:
        if ssl is None:
            raise ValueError("forecast ablation requires a pretrained arm")
        weight = ssl["objective"]["forecast_weight"]
        if type(weight) not in (float, int) or weight not in (0., .25):
            raise ValueError("forecast ablation compares weights 0 and 0.25")
        for stage in (ssl, c):
            objective = stage["objective"]
            horizon = objective.pop("forecast_horizon")
            if type(horizon) is not int or horizon != 5 or objective.pop("forecast_weight") != weight:
                raise ValueError("forecast ablation requires a five-token horizon and consistent SSL settings")
        variant = "forecast" if weight == .25 else "reconstruction"
        # Each objective fits a separate SSL checkpoint.
        c.pop("init_encoder_sha256")
    controls = dict(training=c, evaluation=evaluation,
                    precision=row["evaluation_precision"], selection=row["checkpoint_selection"])
    return variant, json.dumps(controls, sort_keys=True)


def method_report(paths, factor):
    """Compare exactly one arm, one label budget, and identical seed sets."""
    variants = {"forecast": ("reconstruction", "forecast"),
                "pose-readout": ("direct", "anchored_delta"), **SPECTRAL_PAIRS}
    if factor not in variants:
        raise ValueError(f"unsupported method ablation: {factor}")
    baseline, method = variants[factor]
    grouped = {baseline: [], method: []}
    controls = {}
    arms = set()
    for path in paths:
        row = json.loads(Path(path).read_text(encoding="utf8"))
        variant, signature = _variant_and_controls(row, factor)
        c = row["training_contract"]
        key = (c["label_fraction"], row["experiment"], c["seed"])
        controls[variant, key] = signature
        grouped[variant].append(row)
        arms.add((row["experiment"], c["label_fraction"]))
    if len(arms) != 1 or not all(grouped.values()):
        raise ValueError("supply both variants, one experiment arm and one label fraction")

    left, _ = check_runs(grouped[baseline])
    right, _ = check_runs(grouped[method])
    if left.keys() != right.keys():
        raise ValueError("both method variants require identical paired seed sets")
    arm, fraction = next(iter(arms))
    lines = [f"# {factor} 配对消融", "",
             f"组别 {arm}，姿态标签比例 {fraction:g}。收益取 {baseline} MAE 减 {method} MAE，单位为度。",
             "", f"|seed|{baseline} MAE|{method} MAE|收益|", "|---:|---:|---:|---:|"]
    if factor in SPECTRAL_PAIRS:
        lines[4:] = [f"|seed|{baseline} MAE（用户等权）|{method} MAE（用户等权）|用户等权收益|有效元素加权收益|",
                     "|---:|---:|---:|---:|---:|"]
    pairs = []
    gains = []
    for key in sorted(left):
        a, b = left[key], right[key]
        if controls[baseline, key] != controls[method, key]:
            raise ValueError(f"method controls differ at seed {key[2]}: check training and test coverage")
        if a["checkpoint_sha256"] == b["checkpoint_sha256"]:
            raise ValueError("two method variants reference the same evaluated checkpoint")
        if factor != "pose-readout" and a["training_contract"]["init_encoder_sha256"] == b["training_contract"]["init_encoder_sha256"]:
            raise ValueError("different SSL objectives reference the same pretrained checkpoint")
        gain = a["mae_deg"] - b["mae_deg"]
        pairs.append((a, b))
        if factor in SPECTRAL_PAIRS:
            ma, mb = [mean(v['mae_deg'] for k, v in r['groups'].items() if k.startswith('subject_id:'))
                      for r in (a, b)]
            gains.append(ma - mb)
            lines.append(f"|{key[2]}|{ma:.4f}|{mb:.4f}|{ma - mb:.4f}|{gain:.4f}|")
        else:
            gains.append(gain)
            lines.append(f"|{key[2]}|{a['mae_deg']:.4f}|{b['mae_deg']:.4f}|{gain:.4f}|")
    lines.extend(["", f"{len(pairs)} 个配对 seed 的平均收益 {mean(gains):.4f}°。",
                  "用户等权区间由用户配对重采样得到，条件为本次训练种子和测试采集片段。", ""])
    lines.extend(subject_lines(pairs))
    return "\n".join(lines) + "\n"

