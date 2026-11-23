"""Compare controlled pose-transfer experiments using paired seeds and subjects.

The primary micro MAE weights valid joint-angle elements equally. The subject
analysis first averages a user's paired MAE gains across common seeds, then
weights users equally. Its percentile interval resamples users as clusters,
conditional on these seeds and the included clips. Never resample EMG windows.
"""
import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np


COMPARISONS = (("B", "A"), ("C", "A"), ("D", "A"), ("D", "B"), ("D", "C"), ("D", "E"))
SSL_SOURCES = {"B": "pose", "C": "external", "D": "all"}


def global_batch(contract):
    trainer = contract["trainer"]
    devices = contract.get("world_size", trainer["devices"])
    if not isinstance(devices, int) or devices < 1:
        raise ValueError("use a resolved world size or explicit trainer.devices for comparison")
    return contract["batch_size"] * devices * trainer["accumulate_grad_batches"]


def signature(contract, fields):
    return {key: contract.get(key) for key in fields}


def optimization(contract):
    # A source is sampled per microbatch. Accumulation changes the number of
    # source draws per update and the optimizer steps between validations.
    trainer = contract["trainer"]
    return dict(optimizer=contract["optimizer"], global_batch=global_batch(contract),
                accumulation=trainer["accumulate_grad_batches"],
                limit_train_batches=trainer.get("limit_train_batches"),
                **signature(trainer, ("precision", "gradient_clip_val", "gradient_clip_algorithm")))


def positive_count(value, field):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{field} must be a positive integer")
    return value


def validate_pretraining(row, strict):
    contract = row["training_contract"]
    arm = row["experiment"]
    pre = contract.get("pretrain_contract")
    if pre is None:
        if strict and arm in SSL_SOURCES:
            raise ValueError("missing pretrain_contract in a pretrained experiment")
        return None
    if arm not in SSL_SOURCES:
        raise ValueError("scratch control contains a pretrain_contract")
    if pre.get("seed") != contract["seed"]:
        raise ValueError("SSL and fine-tuning seed differ")
    if pre["experiment"]["name"] != arm or pre["experiment"]["sources"] != SSL_SOURCES[arm]:
        raise ValueError("pretraining experiment/source pool mismatch")
    if pre.get("artifact_sha256") != contract.get("artifact_sha256") or pre["model"] != contract["model"]:
        raise ValueError("pretraining artifact/model inconsistent with fine-tuning")
    if strict or "actual_steps" in pre:
        if positive_count(pre.get("actual_steps"), "SSL actual_steps") != pre["steps"]:
            raise ValueError("SSL actual_steps differ from the planned training budget")
    return dict(**signature(pre, ("steps", "actual_steps", "window_ms", "stride_ms",
                                  "objective", "source_alpha", "batches_per_epoch")),
                training=optimization(pre))


def evaluation_signature(row, strict):
    groups = row.get("groups", {})
    counts = {k: positive_count(v["valid_angle_count"], "group coverage") for k, v in groups.items()}
    for group in groups.values():
        if not math.isfinite(group["mae_deg"]):
            raise ValueError("invalid group MAE")
    if strict:
        total = positive_count(row.get("valid_angle_count"), "angle coverage")
        for prefix in ("subject_id:", "generalization_subject:"):
            if sum(n for k, n in counts.items() if k.startswith(prefix)) != total:
                raise ValueError(f"{prefix} coverage differs from total valid angles")
        positive_count(row["data_coverage"]["test"]["windows"], "test windows")
    return dict(artifact=row["artifact_sha256"], protocol=row["protocol"],
                full_coverage=row["data_coverage"]["test"], angle_count=row.get("valid_angle_count"),
                group_counts=counts, eval_window_ms=row["evaluation_window_ms"])


def check_runs(rows):
    versions = {r["training_contract"].get("protocol_version", 1) for r in rows}
    if len(versions) != 1 or not versions <= {1, 2}:
        raise ValueError("incompatible protocol versions; compare each version separately")
    strict = versions == {2}
    runs, paired_data = {}, {}
    ssl_signatures, shared = set(), set()
    budgets = defaultdict(set)
    for row in rows:
        c = row["training_contract"]
        arm = row["experiment"]
        if arm not in "ABCDE" or len(arm) != 1 or arm != c["experiment"]["name"]:
            raise ValueError("invalid or mismatched experiment name")
        if row.get("full_test_loader") is not True:
            raise ValueError("partial test runs cannot enter the research comparison")
        if not all(math.isfinite(row[k]) and row[k] >= 0 for k in ("mae_deg", "rmse_deg")):
            raise ValueError("nonfinite or negative evaluation metric")
        pre = validate_pretraining(row, strict)
        if pre is not None:
            ssl_signatures.add(json.dumps(pre, sort_keys=True))
        train = signature(c, ("model", "hidden_dim", "output_dim", "window_ms", "stride_ms",
                              "eval_window_ms", "batches_per_epoch"))
        train["recurrent_precision"] = c.get("recurrent_precision", "legacy_autocast")
        train["optimization"] = optimization(c)
        train["validation"] = signature(c["trainer"], ("limit_val_batches", "check_val_every_n_epoch", "val_check_interval"))
        comparison = dict(training=train, evaluation=evaluation_signature(row, strict),
                          selection=row.get("checkpoint_selection"),
                          evaluation_precision=row.get("evaluation_precision"))
        if strict:
            if not isinstance(row.get("evaluation_precision"), str) or not row["evaluation_precision"]:
                raise ValueError("evaluation_precision must identify the precision used at test time")
            if positive_count(row.get("completed_fit_steps"), "completed_fit_steps") != c["steps"]:
                raise ValueError("completed_fit_steps differs from the planned fine-tuning budget")
            if row.get("checkpoint_selection") == "best_val_mae_deg":
                cap = c["trainer"].get("limit_val_batches")
                # Lightning treats 1 as one batch and 1.0 as all batches.
                if cap is not None and not (type(cap) is float and cap == 1.0):
                    raise ValueError("best_val_mae_deg comparisons require full validation coverage")
            if c["artifact_sha256"] != row["artifact_sha256"]:
                raise ValueError("training and evaluation artifacts differ")
            if c["eval_window_ms"] != row["evaluation_window_ms"]:
                raise ValueError("evaluation and validation window lengths differ")
            if positive_count(row.get("checkpoint_step"), "checkpoint_step") > c["steps"]:
                raise ValueError("checkpoint_step exceeds fine-tuning budget")
            if row.get("checkpoint_selection") not in {"best_val_mae_deg", "final_step"}:
                raise ValueError("unknown checkpoint_selection in version 2 comparison")
            if row["checkpoint_selection"] == "final_step" and row["checkpoint_step"] != c["steps"]:
                raise ValueError("final_step checkpoint_step differs from configured steps")
            pair = c["label_fraction"], c["seed"]
            train_data = c["train_records_sha256"], positive_count(c["train_window_count"], "train windows")
            if not train_data[0] or train_data != paired_data.setdefault(pair, train_data):
                raise ValueError("different train records or window count at the same label budget and seed")
        shared.add(json.dumps(comparison, sort_keys=True))
        key = c["label_fraction"], arm, c["seed"]
        if key in runs:
            raise ValueError(f"duplicate run for budget/experiment/seed: {key}")
        runs[key] = row
        if arm != "E":
            budgets[c["label_fraction"]].add(c["steps"])
    if len(shared) > 1:
        raise ValueError("incompatible model, training/evaluation protocol or precision, checkpoint selection or test coverage")
    if len(ssl_signatures) > 1:
        raise ValueError("pretraining budgets, optimizer or objectives differ between B/C/D")
    if any(len(steps) > 1 for steps in budgets.values()):
        raise ValueError("A/B/C/D fine-tuning steps differ")
    return runs, strict


def subject_interval(values):
    """Deterministic percentile cluster bootstrap, conditional on observed seeds."""
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2:
        return "NA"
    rng = np.random.default_rng(20261123)
    means = []
    for _ in range(20):
        draws = rng.integers(len(values), size=(100, len(values)))
        means.extend(values[draws].mean(axis=1))
    low, high = np.quantile(means, [.025, .975])
    return f"[{low:.4f}, {high:.4f}]"


def subject_lines(pairs):
    # Each row's group names and counts have already been checked. Preserve
    # colons inside released subject IDs by splitting the prefix at most twice.
    populations = defaultdict(lambda: defaultdict(list))
    for baseline, method in pairs:
        for group, stats in baseline.get("groups", {}).items():
            if group.startswith("subject_id:"):
                population, subject = "全部", group.split(":", 1)[1]
            elif group.startswith("generalization_subject:"):
                _, population, subject = group.split(":", 2)
            else:
                continue
            gain = stats["mae_deg"] - method["groups"][group]["mae_deg"]
            populations[population][subject].append(gain)
    lines = []
    for population, users in sorted(populations.items()):
        gains = [statistics.mean(users[user]) for user in sorted(users)]
        lines.append(f"  - {population}（{len(gains)} 位用户），用户等权收益 {statistics.mean(gains):.4f}°，"
                     f"95% CI {subject_interval(gains)}。")
    return lines


def metric_stats(rows, key):
    values = [r[key] for r in rows]
    sd = f"{statistics.stdev(values):.4f}" if len(values) > 1 else "NA"
    return f"{statistics.mean(values):.4f} ± {sd}"


def summarize(paths):
    rows = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    if not rows:
        raise ValueError("no evaluation.json files found")
    runs, strict = check_runs(rows)
    lines = ["# emg2pose 迁移实验汇总", "",
             "每个 seed 的 MAE 和 RMSE 按有效角度元素加权。表内报告跨 seed 的均值 ± 样本标准差（度）。",
             "配对收益为对照 MAE 减方法 MAE，正值表示误差下降。",
             "用户等权结果先对每位用户的共同 seed 求平均收益，再对用户取平均。"
             "95% CI 使用固定随机种子、2,000 次用户配对重采样的百分位区间，条件为本次 seed 和采集片段。"
             "各泛化子组独立计算。仅一位用户时区间展示为 NA。"]
    if not strict:
        lines += ["", "**历史结果**使用旧版数据契约。报告仅供描述性核查，旧文件可能缺少 SSL 实际步数、训练记录摘要及按泛化类型分组的用户明细。"]
    for fraction in sorted({k[0] for k in runs}):
        lines += ["", f"## 标签比例 {fraction:g}", "",
                  "|实验|种子|MAE|RMSE|评估 checkpoint 步数（按 seed）|", "|---|---|---:|---:|---|"]
        arms = {}
        for arm in "ABCDE":
            seeds = sorted(s for f,e,s in runs if f == fraction and e == arm)
            if not seeds:
                continue
            arms[arm] = set(seeds)
            records = [runs[(fraction, arm, seed)] for seed in seeds]
            ckpt = [r.get("checkpoint_step", "?") for r in records]
            lines.append(f"|{arm}|{seeds}|{metric_stats(records, 'mae_deg')}|{metric_stats(records, 'rmse_deg')}|{ckpt}|")
        lines.append("")
        for method, baseline in COMPARISONS:
            if method not in arms or baseline not in arms:
                continue
            seeds = sorted(arms[method] & arms[baseline])
            omitted = sorted(arms[method] ^ arms[baseline])
            if omitted:
                lines.append(f"- {method} 相对 {baseline} 缺少配对的 seed 为 {omitted}，以下差值仅使用共同 seed。")
            if not seeds:
                continue
            pairs = [(runs[fraction, baseline, s], runs[fraction, method, s]) for s in seeds]
            delta = [b["mae_deg"] - m["mae_deg"] for b, m in pairs]
            lines.append(f"- {method} 相对 {baseline}，平均收益 {statistics.mean(delta):.4f}°。"
                         f"配对 seed {seeds}，逐 seed 收益 {[round(x, 4) for x in delta]}°。")
            lines.extend(subject_lines(pairs))
            if len(seeds) < 3:
                lines.append("  - 共同 seed 少于三个，跨训练重复的证据有限。")
            if strict and baseline == "E":
                matched = all(b["training_contract"]["steps"] == (m["training_contract"]["steps"] +
                              m["training_contract"]["pretrain_contract"]["actual_steps"]) for b, m in pairs)
                lines.append("  - E 与 D 的总更新步数" + ("相同" if matched else "不同") + "。GPU 小时应单独核对。")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="evaluation.json files or run directories (recursive)")
    parser.add_argument("--output", default="pose_transfer_comparison.md")
    args = parser.parse_args()
    paths = set()
    for value in args.inputs:
        path = Path(value)
        if not path.exists():
            parser.error(f"input does not exist: {path}")
        paths.update([path.resolve()] if path.is_file() else (p.resolve() for p in path.rglob("evaluation.json")))
    Path(args.output).write_text(summarize(sorted(paths)), encoding="utf-8")
    print(f"Wrote {args.output} from {len(paths)} evaluations")


if __name__ == "__main__":
    main()
