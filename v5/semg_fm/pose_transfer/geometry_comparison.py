"""Matched-seed comparison of local and distant electrode mixing."""
import json
from copy import deepcopy
from pathlib import Path
from statistics import mean

from compare_pose_transfer import check_runs, evaluation_signature, subject_lines


def _controls(row):
    # Each topology trains its own SSL weights. Compare how those weights were
    # trained, including the source records, instead of comparing file paths.
    contract = deepcopy(row["training_contract"])
    contract.pop("init_encoder", None)
    contract.pop("init_encoder_sha256", None)
    contract["model"].pop("ring_stride", None)
    if "pretrain_contract" in contract:
        contract["pretrain_contract"]["model"].pop("ring_stride", None)
    controls = dict(training=contract, evaluation=evaluation_signature(row, strict=True),
                    precision=row["evaluation_precision"], selection=row["checkpoint_selection"])
    # Lightning treats an integer batch cap and a float fraction differently.
    return json.dumps(controls, sort_keys=True)


def geometry_report(paths):
    """Compare one arm and one budget. Positive gain means lower local MAE."""
    by_stride = {1: [], 7: []}
    arm_budgets = set()
    for path in paths:
        row = json.loads(Path(path).read_text(encoding="utf8"))
        contract = row["training_contract"]
        if contract.get("protocol_version") != 2:
            raise ValueError("geometry comparison requires protocol version 2")
        model = contract["model"]
        stride = model.get("ring_stride", 1)
        if model.get("ring_mixing") is not True or type(stride) is not int or stride not in by_stride:
            raise ValueError("geometry comparison requires local and distant ring mixing")
        by_stride[stride].append(row)
        arm_budgets.add((row["experiment"], contract["label_fraction"]))
    if len(arm_budgets) != 1:
        raise ValueError("supply one experiment arm and label budget per geometry comparison")
    if not all(by_stride.values()):
        raise ValueError("both local and distant runs are required")

    local, _ = check_runs(by_stride[1])
    distant, _ = check_runs(by_stride[7])
    if local.keys() != distant.keys():
        raise ValueError("local and distant runs must have identical seed sets")

    arm, fraction = next(iter(arm_budgets))
    lines = ["# 电极近邻与远邻的配对比较", "",
             f"实验组 {arm}，标签比例 {fraction:g}。收益为远邻 MAE 减近邻 MAE，单位为度。",
             "", "|seed|近邻 MAE|远邻 MAE|近邻收益|", "|---:|---:|---:|---:|"]
    pairs = []
    gains = []
    for key in sorted(local):
        near, far = local[key], distant[key]
        if _controls(near) != _controls(far):
            raise ValueError(f"geometry controls differ for seed {key[2]}: check training contracts and evaluation coverage")
        pairs.append((far, near))
        gain = far["mae_deg"] - near["mae_deg"]
        gains.append(gain)
        lines.append(f"|{key[2]}|{near['mae_deg']:.4f}|{far['mae_deg']:.4f}|{gain:.4f}|")
    lines.extend(["", f"跨 {len(pairs)} 个配对 seed 的平均收益 {mean(gains):.4f}°。",
                  "用户等权收益先对每位用户的配对 seed 取平均，再对用户取平均。"
                  "95% CI 来自 2,000 次按用户重采样，条件为本次 seed 与采集片段。", ""])
    lines.extend(subject_lines(pairs))
    return "\n".join(lines) + "\n"
