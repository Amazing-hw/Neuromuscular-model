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

from semg_fm.pose_transfer.rotation import normalize_roll_probability
from semg_fm.pose_transfer.validation_selection import CHECKPOINT_METRICS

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
    policy = pre.get("ssl_sampling", "fixed_steps")
    common = dict(ssl_sampling=policy, training=optimization(pre),
                  roll_probability=normalize_roll_probability(pre.get("roll_probability", 0.)),
                  **signature(pre, ("window_ms", "stride_ms", "objective")))
    if policy == "fixed_steps":
        return dict(common, **signature(pre, ("steps", "actual_steps", "source_alpha", "batches_per_epoch")))
    if policy != "full_pass":
        raise ValueError("unknown SSL sampling policy")
    epochs = positive_count(pre.get("ssl_epochs"), "ssl_epochs")
    counts = pre.get("source_window_counts", {})
    expected = {"pose", "typing", "wrist_angle", "discrete_gesture", "handwriting"}
    tasks = {name.rsplit("/", 1)[-1] for name in counts}
    external = pre.get("external_tasks", sorted(expected - {"pose"}))
    if (not isinstance(external, list) or not external or not set(external) <= expected - {"pose"}
            or len(set(external)) != len(external)):
        raise ValueError("invalid SSL external_tasks")
    required = {"B": {"pose"}, "C": set(external), "D": set(external) | {"pose"}}[arm]
    if tasks != required or len(counts) != len(required):
        raise ValueError("full-pass SSL source coverage is incomplete")
    windows = sum(positive_count(n, "source windows") for n in counts.values())
    if windows != pre.get("train_window_count"):
        raise ValueError("full-pass source counts differ from the train window count")
    updates = math.ceil(windows / global_batch(pre))
    if pre.get("verified_epochs") != epochs or pre.get("updates_per_epoch") != updates or pre["steps"] != epochs * updates:
        raise ValueError("full-pass epoch coverage or derived update count differs from plan")
    return dict(common, ssl_epochs=epochs, rng_policy=pre.get("rng_policy"))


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


def check_runs(rows, supervised_budget="matched"):
    if supervised_budget not in ("matched", "validation_selected"):
        raise ValueError("unknown supervised budget policy")
    versions = {r["training_contract"].get("protocol_version", 1) for r in rows}
    if len(versions) != 1 or not versions <= {1, 2}:
        raise ValueError("incompatible protocol versions; compare each version separately")
    strict = versions == {2}
    runs, paired_data = {}, {}
    ssl_signatures, shared = set(), set()
    budgets = defaultdict(set)
    source_exposure = {}
    external_budgets = set()
    external_pools = set()
    external_sessions = {}
    frozen_settings = {}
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
            if arm in ('C', 'D'):
                full_pre = c["pretrain_contract"]
                if full_pre.get("ssl_sampling") == "full_pass":
                    external_pools.add(tuple(sorted(src for src in full_pre["source_window_counts"]
                                                    if src.rsplit("/", 1)[-1] != "pose")))
                subset = full_pre.get("ssl_subset", {})
                external_budgets.add((subset.get("external_fraction", 1.), subset.get("subset_seed", 0)))
                for source, coverage in subset.get("sources", {}).items():
                    if source.rsplit("/", 1)[-1] != "pose":
                        cohort = (coverage["ranked_sessions_sha256"], coverage["selected_sessions_sha256"])
                        if external_sessions.setdefault(source, cohort) != cohort:
                            raise ValueError("external source session identities differ across paired experiments")
            ssl_signatures.add(json.dumps(pre, sort_keys=True))
            if pre["ssl_sampling"] == "full_pass":
                for source, count in c["pretrain_contract"]["source_window_counts"].items():
                    task = source.rsplit("/", 1)[-1]
                    if source_exposure.setdefault(task, (source, count)) != (source, count):
                        raise ValueError("different source exposure across full-pass experiments")
        train = signature(c, ("model", "hidden_dim", "output_dim", "window_ms", "stride_ms",
                              "eval_window_ms", "batches_per_epoch"))
        train["label_policy"] = c.get("label_policy", "sessions")
        train["label_seed"] = c.get("label_seed")
        train["pose_readout"] = c.get("pose_readout", "direct")
        train["roll_probability"] = normalize_roll_probability(c.get("roll_probability", 0.))
        train["pose_loss"] = c.get("pose_loss", {"delta_weight": 0., "delta_horizons": [1, 5]})
        train["recurrent_precision"] = c.get("recurrent_precision", "legacy_autocast")
        train["optimization"] = optimization(c)
        if supervised_budget == "validation_selected":
            if not strict or row.get("checkpoint_selection") not in CHECKPOINT_METRICS.values():
                raise ValueError("validation-selected comparisons require best_val_mae_deg or best_val_subject_macro_mae_deg checkpoints")
            group = (arm, c["label_fraction"])
            rate = c["optimizer"].get("learning_rate")
            digest = row.get("selection_sha256")
            if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
                raise ValueError("validation-selected report requires a positive supervised learning rate")
            if digest is not None and (not isinstance(digest, str) or len(digest) != 64 or
                                       any(char not in "0123456789abcdef" for char in digest)):
                raise ValueError("invalid validation selection_sha256")
            setting = (c["steps"], rate, digest)
            if frozen_settings.setdefault(group, setting) != setting:
                raise ValueError("frozen supervised settings or selection digest differs across seeds in an arm")
            # Only the validation-selected supervised LR and ceiling can differ.
            train["optimization"]["optimizer"] = {k: v for k, v in c["optimizer"].items() if k != "learning_rate"}
        train["validation"] = signature(c["trainer"], ("limit_val_batches", "check_val_every_n_epoch", "val_check_interval"))
        comparison = dict(training=train, evaluation=evaluation_signature(row, strict),
                          selection=row.get("checkpoint_selection"),
                          evaluation_precision=row.get("evaluation_precision"))
        if strict:
            if not isinstance(row.get("evaluation_precision"), str) or not row["evaluation_precision"]:
                raise ValueError("evaluation_precision must identify the precision used at test time")
            if positive_count(row.get("completed_fit_steps"), "completed_fit_steps") != c["steps"]:
                raise ValueError("completed_fit_steps differs from the planned fine-tuning budget")
            if row.get("checkpoint_selection") in CHECKPOINT_METRICS.values():
                monitor = c.get("validation_monitor", "val/mae_deg")
                if CHECKPOINT_METRICS.get(monitor) != row["checkpoint_selection"]:
                    raise ValueError("checkpoint selection disagrees with the training validation monitor")
                cap = c["trainer"].get("limit_val_batches")
                # Lightning treats 1 as one batch and 1.0 as all batches.
                if cap is not None and not (type(cap) is float and cap == 1.0):
                    raise ValueError("best validation checkpoints require full validation coverage")
            if c["artifact_sha256"] != row["artifact_sha256"]:
                raise ValueError("training and evaluation artifacts differ")
            if c["eval_window_ms"] != row["evaluation_window_ms"]:
                raise ValueError("evaluation and validation window lengths differ")
            if positive_count(row.get("checkpoint_step"), "checkpoint_step") > c["steps"]:
                raise ValueError("checkpoint_step exceeds fine-tuning budget")
            if row.get("checkpoint_selection") not in {*CHECKPOINT_METRICS.values(), "final_step"}:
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
        raise ValueError("incompatible model, training/evaluation protocol (including pose roll_probability) "
                         "or precision, checkpoint selection or test coverage")
    if len(external_budgets) > 1:
        raise ValueError("external SSL session budgets differ; use --scale-curve for a dose comparison")
    if len(external_pools) > 1:
        raise ValueError("external_tasks differ across C/D")
    if len(ssl_signatures) > 1:
        raise ValueError("pretraining budgets, optimizer, roll_probability or objectives differ between B/C/D")
    if supervised_budget == "matched" and any(len(steps) > 1 for steps in budgets.values()):
        raise ValueError("A/B/C/D fine-tuning steps differ")
    if source_exposure or supervised_budget == "validation_selected":
        for fraction in {f for f, _, _ in runs}:
            paired = {arm: {s for f, a, s in runs if f == fraction and a == arm}
                      for arm in {a for f, a, _ in runs if f == fraction}}
            if len({frozenset(seeds) for seeds in paired.values()}) > 1:
                raise ValueError("each arm must have the same paired seeds in the full-pass or validation-selected study")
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
    return _mean_sd(values)


def _mean_sd(values):
    sd = f"{statistics.stdev(values):.4f}" if len(values) > 1 else "NA"
    return f"{statistics.mean(values):.4f} ± {sd}"


def _user_macro_rows(arm, records):
    """Pool within subject first. Keep the official test conditions separate."""
    values = defaultdict(list)
    for row in records:
        scores = defaultdict(list)
        for key, group in row.get("groups", {}).items():
            if key.startswith("generalization_subject:"):
                scores[key.split(":", 2)[1]].append(group["mae_deg"])
            elif key.startswith("subject_id:"):
                scores["全部"].append(group["mae_deg"])
        for population, per_user in scores.items():
            values[population].append((len(per_user), statistics.mean(per_user)))
    return [f"|{arm}|{population}|{seeds[0][0]}|{_mean_sd([score for _, score in seeds])}|"
            for population, seeds in sorted(values.items())]


def summarize(paths, supervised_budget="matched"):
    rows = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    if not rows:
        raise ValueError("no evaluation.json files found")
    runs, strict = check_runs(rows, supervised_budget)
    lines = ["# emg2pose 迁移实验汇总", "",
             "每个 seed 的 MAE 和 RMSE 按有效角度元素加权。表内报告跨 seed 的均值 ± 样本标准差（度）。",
             "配对收益为对照 MAE 减方法 MAE，正值表示误差下降。",
             "用户等权结果先对每位用户的共同 seed 求平均收益，再对用户取平均。"
             "95% CI 使用固定随机种子、2,000 次用户配对重采样的百分位区间，条件为本次 seed 和采集片段。"
             "各泛化子组独立计算。仅一位用户时区间展示为 NA。"]
    policies = {r["training_contract"]["pretrain_contract"].get("ssl_sampling", "fixed_steps")
                for r in rows if r["training_contract"].get("pretrain_contract")}
    if policies == {"full_pass"}:
        tasks = next((p["external_tasks"] for r in rows
                      for p in [r["training_contract"].get("pretrain_contract") or {}]
                      if p.get("external_tasks")), None)
        pool = "、".join(tasks) if tasks else "打字、离散手势、手写和腕角"
        lines += ["", f"全量协议按各组完整 SSL 轮数配对。外部任务包括{pool}。"
                  "B 与 D 每轮使用相同数量的 pose 窗，D 也遍历所选外部训练窗。",
                  "D 对 A 衡量混合预训练流程带来的下游收益。D 对 B 包含增加语料及相应训练计算的联合影响。"]
    subsets = {(p["external_fraction"], p["subset_seed"]) for row in rows
               if row["experiment"] in ("C", "D")
               for p in [row["training_contract"].get("pretrain_contract", {}).get("ssl_subset")] if p}
    for fraction, seed in sorted(subsets):
        lines.append(f"外部数据按原始采集会话选入的目标比例为 {fraction:g}，会话排序种子为 {seed}。")
    if supervised_budget == "validation_selected":
        lines += ["", "各组在同一标签比例下的全部 seed 使用相同监督步数上限和学习率。"]
        for (fraction, arm), digest in sorted({(r["training_contract"]["label_fraction"], r["experiment"]):
                                                r.get("selection_sha256") for r in rows}.items()):
            evidence = f"验证选择文件 SHA-256 为 `{digest}`" if digest else "缺少选参文件摘要，无法核实验前冻结"
            lines.append(f"- {arm}，标签比例 {fraction:g}，{evidence}。")
    if not strict:
        lines += ["", "**历史结果**使用旧版数据契约。报告仅供描述性核查，旧文件可能缺少 SSL 实际步数、训练记录摘要及按泛化类型分组的用户明细。"]
    for fraction in sorted({k[0] for k in runs}):
        lines += ["", f"## 标签比例 {fraction:g}", "",
                  "|实验|种子|MAE|RMSE|SSL 实际更新数|监督步数上限|监督学习率|评估 checkpoint 步数|", "|---|---|---:|---:|---|---|---|---|"]
        arms = {}
        for arm in "ABCDE":
            seeds = sorted(s for f,e,s in runs if f == fraction and e == arm)
            if not seeds:
                continue
            arms[arm] = set(seeds)
            records = [runs[(fraction, arm, seed)] for seed in seeds]
            ckpt = [r.get("checkpoint_step", "?") for r in records]
            configs = [r["training_contract"] for r in records]
            ssl_steps = [c.get("pretrain_contract", {}).get("actual_steps", 0 if arm in "AE" else "?") for c in configs]
            lines.append(f"|{arm}|{seeds}|{metric_stats(records, 'mae_deg')}|{metric_stats(records, 'rmse_deg')}|"
                         f"{ssl_steps}|{[c['steps'] for c in configs]}|{[c['optimizer'].get('learning_rate') for c in configs]}|{ckpt}|")
        lines.append("")
        if strict:
            lines.extend(["各测试条件按用户等权，每列指标先在每个种子内求值，再跨种子汇总。", "",
                          "|实验|测试条件|用户数|用户等权 MAE（跨种子均值 ± SD，度）|",
                          "|---|---|---:|---:|"])
            for arm, arm_seeds in arms.items():
                lines.extend(_user_macro_rows(arm, [runs[fraction, arm, s] for s in sorted(arm_seeds)]))
            lines.append("")
        for arm in arms:
            pre = runs[fraction, arm, min(arms[arm])]["training_contract"].get("pretrain_contract", {})
            if pre.get("ssl_sampling") == "full_pass":
                counts = ", ".join(f"{k}={n:,}" for k, n in sorted(pre["source_window_counts"].items()))
                lines.append(f"- {arm} 完成 {pre['verified_epochs']} 轮；每轮各来源的窗口数为 {counts}。")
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
    parser.add_argument("inputs", nargs="+", help="evaluation.json files or directories; --rank-methods takes supervised fit_summary.json files or run directories")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervised-budget", choices=["matched", "validation-selected"], default="matched")
    mode.add_argument("--rank-methods", action="store_true", help="rank algorithm recipes on completed validation fits")
    mode.add_argument("--rank-spectrum", action="store_true", help="rank the three full-pool C spectral targets by user-macro validation MAE")
    mode.add_argument("--scale-curve", action="store_true", help="paired effects of nested external data sizes")
    mode.add_argument("--method-ablation", choices=["forecast", "pose-readout", "patch-vs-wide100",
                      "wide100-vs-band100", "patch-vs-band100"], help="paired single-factor method comparison")
    mode.add_argument("--geometry-ablation", action="store_true", help="paired local versus distant ring at equal capacity")
    parser.add_argument("--output", default="pose_transfer_comparison.md")
    args = parser.parse_args()
    paths = set()
    for value in args.inputs:
        path = Path(value)
        if not path.exists():
            parser.error(f"input does not exist: {path}")
        if args.rank_methods or args.rank_spectrum:
            if path.is_file() and path.name != "fit_summary.json":
                parser.error("method ranking needs supervised fit_summary.json files")
            matches = [path] if path.is_file() else (p for p in path.rglob("fit_summary.json") if p.parent.name != "ssl")
        else:
            matches = [path] if path.is_file() else path.rglob("evaluation.json")
        paths.update(p.resolve() for p in matches)
    if args.rank_spectrum:
        from semg_fm.pose_transfer.validation_methods import rank_methods_with_winner
        report, _ = rank_methods_with_winner(sorted(paths), spectrum=True)
    elif args.rank_methods:
        from semg_fm.pose_transfer.validation_methods import rank_methods
        report = rank_methods(sorted(paths))
    elif args.scale_curve:
        from semg_fm.pose_transfer.scale_comparison import scale_report
        report = scale_report(sorted(paths))
    elif args.method_ablation:
        from semg_fm.pose_transfer.method_comparison import method_report
        report = method_report(sorted(paths), args.method_ablation)
    elif args.geometry_ablation:
        from semg_fm.pose_transfer.geometry_comparison import geometry_report
        report = geometry_report(sorted(paths))
    else:
        report = summarize(sorted(paths), args.supervised_budget.replace("-", "_"))
    Path(args.output).write_text(report, encoding="utf-8")
    print(f"Wrote {args.output} from {len(paths)} files")


if __name__ == "__main__":
    main()
