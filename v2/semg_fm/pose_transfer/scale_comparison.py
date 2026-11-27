"""Paired emg2pose evaluation across nested external SSL session pools."""
import json
import math
import re
from collections import defaultdict
from copy import deepcopy
from decimal import Decimal
from pathlib import Path
from statistics import mean

from compare_pose_transfer import check_runs, evaluation_signature, metric_stats, positive_count, subject_lines


def _digest(value, name):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"scale comparison requires {name}")


def _subset(row):
    arm = row["experiment"]
    contract = row["training_contract"]
    if arm not in {"C", "D"} or contract.get("protocol_version") != 2:
        raise ValueError("scale comparison requires a version-2 C or D run")
    pre = contract.get("pretrain_contract", {})
    subset = pre.get("ssl_subset", {})
    if subset.get("policy") != "nested_external_sessions_v1" or subset.get("normalization") != "prepared_train_pool":
        raise ValueError("a verified nested external SSL subset is required")
    fraction = subset.get("external_fraction")
    if type(fraction) not in (float, int) or not 0 < fraction <= 1:
        raise ValueError("invalid external fraction")
    if type(subset.get("subset_seed")) is not int or subset["subset_seed"] < 0:
        raise ValueError("invalid subset seed")
    _digest(row["data_coverage"]["test"].get("window_index_sha256"), "test window fingerprint")
    _digest(pre.get("train_records_sha256"), "pretraining record fingerprint")
    _digest(contract.get("init_encoder_sha256"), "SSL initialization digest")
    _digest(row.get("checkpoint_sha256"), "evaluated checkpoint digest")
    sources = subset["sources"]
    expected = {"typing", "discrete_gesture", "handwriting", "wrist_angle"}
    if arm == "D":
        expected.add("pose")
    if {k.rsplit("/", 1)[-1] for k in sources} != expected or len(sources) != len(expected):
        raise ValueError("missing or duplicate SSL sources in scale comparison")
    windows = {}
    for name, src in sources.items():
        total = positive_count(src.get("eligible_sessions"), "eligible_sessions")
        selected = positive_count(src.get("selected_sessions"), "selected_sessions")
        available = positive_count(src.get("eligible_windows"), "eligible_windows")
        windows[name] = positive_count(src.get("selected_windows"), "selected_windows")
        covered = positive_count(src.get("covered_samples"), "covered_samples")
        _digest(src.get("ranked_sessions_sha256"), "session ordering digest")
        _digest(src.get("selected_sessions_sha256"), "selected session digest")
        eligible_subjects = positive_count(src.get("eligible_subjects"), "eligible_subjects")
        selected_subjects = positive_count(src.get("selected_subjects"), "selected_subjects")
        eligible_samples = positive_count(src.get("eligible_covered_samples"), "eligible_covered_samples")
        if (selected_subjects > min(selected, eligible_subjects) or eligible_subjects > total
                or covered > eligible_samples):
            raise ValueError(f"invalid subject or sample coverage for {name}")
        target = total if name.rsplit("/", 1)[-1] == "pose" else math.ceil(total * Decimal(str(fraction)))
        if selected != target or not selected <= windows[name] <= available:
            raise ValueError(f"invalid selected session or window counts for {name}")
        if selected == total and (windows[name] != available or covered != eligible_samples
                                  or selected_subjects != eligible_subjects
                                  or src["selected_sessions_sha256"] != src["ranked_sessions_sha256"]):
            raise ValueError(f"complete session selection must cover all eligible windows for {name}")
        if covered > windows[name] * round(pre["window_ms"] * 2):
            raise ValueError(f"covered samples exceed all window presentations for {name}")
    if pre.get("source_window_counts") != windows or pre.get("train_window_count") != sum(windows.values()):
        raise ValueError("scale counts differ from the training window index")
    if pre.get("ssl_sampling", "fixed_steps") == "fixed_steps" and pre.get("source_alpha") != 0:
        raise ValueError("fixed-step scale curves require source_alpha=0 for equal source probabilities")
    return subset


def _paired_controls(row):
    contract = deepcopy(row["training_contract"])
    # Every scale fits its own SSL weights. Keep all fine-tuning settings,
    # including the labeled training set and the downstream decoder.
    contract.pop("init_encoder", None)
    contract.pop("init_encoder_sha256", None)
    contract.setdefault("pose_readout", "direct")
    pre = contract["pretrain_contract"]
    subset = pre.pop("ssl_subset")
    del pre["source_window_counts"], pre["train_window_count"], pre["train_records_sha256"]
    if pre.get("ssl_sampling", "fixed_steps") == "full_pass":
        for key in ("actual_steps", "steps", "microbatches_per_epoch", "updates_per_epoch"):
            pre.pop(key, None)
    population = {k: [v["eligible_sessions"], v["eligible_windows"], v["eligible_subjects"],
                      v["eligible_covered_samples"], v["ranked_sessions_sha256"]]
                  for k, v in subset["sources"].items()}
    return json.dumps(dict(training=contract, normalization=subset["normalization"],
                           subset_seed=subset["subset_seed"], population=population,
                           evaluation=evaluation_signature(row, strict=True),
                           selection=row["checkpoint_selection"], precision=row["evaluation_precision"]),
                      sort_keys=True)


def _check_growth(smaller, larger):
    gained = 0
    for name, before in smaller.items():
        after = larger[name]
        added = after["selected_sessions"] - before["selected_sessions"]
        if added < 0:
            raise ValueError("nested source pool shrank")
        if added == 0:
            if before != after:
                raise ValueError(f"same session prefix changed coverage or identity for {name}")
        elif (after["selected_windows"] <= before["selected_windows"] or
              after["covered_samples"] <= before["covered_samples"] or
              after["selected_subjects"] < before["selected_subjects"] or
              after["selected_sessions_sha256"] == before["selected_sessions_sha256"]):
            raise ValueError(f"enlarged session prefix lacks matching coverage growth for {name}")
        gained += added
    if not gained:
        raise ValueError("scale points must contain distinct external session pools")


def scale_report(paths):
    """Report one prespecified scaling curve, conditional on its subset ordering."""
    by_fraction = defaultdict(list)
    for path in paths:
        row = json.loads(Path(path).read_text(encoding="utf8"))
        subset = _subset(row)
        by_fraction[subset["external_fraction"]].append(row)
    if len(by_fraction) < 2:
        raise ValueError("supply at least two distinct external fractions")
    levels = sorted(by_fraction)
    baseline = None
    controls = {}
    checkpoint_digests = defaultdict(set)
    encoder_digests = defaultdict(set)
    source_sets = {}
    paired = {}
    for f in levels:
        runs, _ = check_runs(by_fraction[f])
        if baseline is None:
            baseline = runs
        if runs.keys() != baseline.keys():
            raise ValueError("scale points require the same arm, label fraction and paired seeds")
        if len({(label, arm) for label, arm, seed in runs}) != 1:
            raise ValueError("report one arm and label fraction at a time")
        paired[f] = [runs[k] for k in sorted(runs)]
        for key, row in runs.items():
            control = _paired_controls(row)
            if controls.setdefault(key, control) != control:
                raise ValueError("scale controls differ across points for a paired seed")
            pre = row["training_contract"]["pretrain_contract"]
            ckpt = row["checkpoint_sha256"]
            encoder = row["training_contract"]["init_encoder_sha256"]
            if ckpt in checkpoint_digests[key] or encoder in encoder_digests[key]:
                raise ValueError("distinct scale points reference identical model weights")
            checkpoint_digests[key].add(ckpt)
            encoder_digests[key].add(encoder)
            identity = (pre["ssl_subset"], pre["train_records_sha256"], pre["actual_steps"])
            if source_sets.setdefault(f, identity) != identity:
                raise ValueError("scale point must use the same SSL pool and budget across model seeds")
    label, arm, _ = next(iter(baseline))
    policy = paired[levels[0]][0]["training_contract"]["pretrain_contract"].get("ssl_sampling", "fixed_steps")
    seeds = sorted(key[2] for key in baseline)
    lines = ["# 外部预训练数据规模与 emg2pose 误差", "",
             f"实验组 {arm}，姿态标签比例 {label:g}，配对训练种子 {seeds}。",
             "覆盖小时为全部入选训练腕的窗口并集时长，同一记录的重叠采样点只计一次。"
             "D 的总量包含固定的 pose 池。各源窗口数衡量可用池大小。", "",
             "|外部会话比例|外部会话数|全部可用窗口|全部覆盖小时|SSL 更新|测试 MAE（度）|测试 RMSE（度）|",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    for f in levels:
        subset, _, steps = source_sets[f]
        sources = subset["sources"]
        sessions = sum(v["selected_sessions"] for k, v in sources.items() if k.rsplit("/", 1)[-1] != "pose")
        windows = sum(v["selected_windows"] for v in sources.values())
        hours = sum(v["covered_samples"] for v in sources.values()) / (2000 * 3600)
        lines.append(f"|{f:g}|{sessions:,}|{windows:,}|{hours:.3f}|{steps:,}|"
                     f"{metric_stats(paired[f], 'mae_deg')}|{metric_stats(paired[f], 'rmse_deg')}|")
    lines += ["", "每个来源的实际覆盖如下。", "",
              "|外部会话比例|来源|选中 / 合格会话|选中 / 合格用户|选中 / 合格窗口|覆盖小时|",
              "|---:|---|---:|---:|---:|---:|"]
    for f in levels:
        for k, v in sorted(source_sets[f][0]["sources"].items()):
            lines.append(f"|{f:g}|{k}|{v['selected_sessions']} / {v['eligible_sessions']}|"
                         f"{v['selected_subjects']} / {v['eligible_subjects']}|"
                         f"{v['selected_windows']:,} / {v['eligible_windows']:,}|{v['covered_samples']/7200000:.3f}|")
    lines.extend(["", "固定整轮数的曲线同时增加独立训练数据和训练计算。" if policy == "full_pass" else
                  "固定更新数的曲线使用相同来源概率和批量。可用窗口数在有放回抽样下表示候选池容量。",
                  "收益为较小池 MAE 减较大池 MAE，正值表示更多数据对应较低误差。"])
    contrasts = list(zip(levels, levels[1:]))
    for smaller, larger in contrasts:
        if source_sets[smaller][1] == source_sets[larger][1]:
            raise ValueError("distinct scale points must have different selected SSL records")
        _check_growth(source_sets[smaller][0]["sources"], source_sets[larger][0]["sources"])
    if len(levels) > 2:
        contrasts.append((levels[0], levels[-1]))
    for smaller, larger in contrasts:
        pairs = list(zip(paired[smaller], paired[larger]))
        gains = [a["mae_deg"] - b["mae_deg"] for a, b in pairs]
        lines.append(f"- {smaller:g} → {larger:g}，平均收益 {mean(gains):.4f}°，"
                     f"按上述种子顺序为 {[round(g, 4) for g in gains]}°。")
        lines.extend(subject_lines(pairs))
    lines.append("用户等权区间按用户配对重采样，以本次种子、窗口及会话子集顺序为条件。")
    return "\n".join(lines) + "\n"
