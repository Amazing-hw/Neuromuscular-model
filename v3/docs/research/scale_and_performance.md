# 服务器实验顺序

本文保留历史分阶段启动器的预测目标、姿态读出及数据规模命令，默认用元素加权验证 MAE。当前端到端流程在 C 上选择频谱目标并采用用户等权验证，执行说明见[README](../../README.md)与[研究方案](../RESEARCH.md)。

当前下游为 emg2pose。这些命令安排了四组迁移比较、一条外源规模曲线和两项提升姿态性能的候选。每段 Bash 代码都需在仓库根目录执行。代码中带 `--stage pretrain` 或 `--stage finetune` 的命令会在执行它的服务器上训练。本轮交付只做了软件验证。[实验判据](08_meta_pose_transfer.md) · [官方数据划分与 prepared 索引](../../POSE_TRANSFER.md)

## 路径与种子

以下示例用三张卡，先设置环境变量。换卡时保持一张曲线内部的全局批量、训练精度及优化设置相同。为新实验使用独立输出根。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=4,5,6
ROOT=/data/emg/canonical
WORK=/work/pose_study_work
OUT="$WORK/results/scale-and-pose"
BASE=(--data-root "$ROOT" --manifest "$WORK/splits.release.v3.csv"
      --prepared "$WORK/pose_transfer_release.v4.json" --output "$OUT"
      --devices 3 --batch-per-gpu 16 --accumulate 4 --seeds 0 1 2)
FULL=(--protocol full-pass --ssl-epochs 3)
STUDY="$OUT/full-pass-3ep"
study() { python run_pose_study.py "${BASE[@]}" "$@"; }

# 仅预览。正式实验若增加种子，应在运行前统一写入 BASE。
study "${FULL[@]}" --arms A B C D
```

## 一、同一套默认模型完成四组比较

预训练阶段会跳过 A。用同一种子的 SSL 权重分别微调 100% 和 10% 标签。若已用本版本及相同协议完成 100% 的训练，可只补微调和评估缺少的标签比例或实验组；启动器要求每次新运行使用空目录。

```bash
study "${FULL[@]}" --arms A B C D --stage pretrain
for labels in 1 0.1; do
  study "${FULL[@]}" --arms A B C D --label-fraction "$labels" --stage finetune
done
```

在查看本轮测试结果之前，保存预先规定的比较、种子和完整验证选型记录。需要充分调优的 A/B/C/D 时，按监督选型指南固定同一候选网格，把指南中的 `--arms` 显式设为 `A B C D`。比较程序的输入只传这四组各个 seed 冻结后的评估文件。以下是统一监督配方下的测试与汇总。[监督配置冻结命令](../validation_selection.md)

```bash
for labels in 1 0.1; do
  study "${FULL[@]}" --arms A B C D --label-fraction "$labels" --stage evaluate
  python compare_pose_transfer.py "$STUDY"/{A,B,C,D}/seed-*/test-"$labels"/evaluation.json \
    --output "$STUDY/paired-labels-$labels.md"
done
```

## 二、四源外部预训练规模曲线

优先跑 C 的 10%、30%、100%，姿态标签固定 100%。C 的 100% 已包含在上一节，可以复用该组结果。子集种子 0 决定采集会话的排序，`--seeds` 控制各训练重复。比较时保留相同架构、监督配方和完整的配对种子；按每个规模分别寻找最优学习率会把监督调参收益带进规模曲线。下面的测试阶段可等所有预定配置冻结后统一执行。

```bash
for f in 0.1 0.3; do
  for stage in pretrain finetune evaluate; do
    study "${FULL[@]}" --arms C --external-fraction "$f" --subset-seed 0 --stage "$stage"
  done
done
curve() {
  local root="$1"
  python compare_pose_transfer.py --scale-curve \
    "$root"/external-0.1-seed-0/C/seed-*/test-1/evaluation.json \
    "$root"/external-0.3-seed-0/C/seed-*/test-1/evaluation.json \
    "$root"/C/seed-*/test-1/evaluation.json --output "$root/scale-C.md"
}
curve "$STUDY"
```

用相同更新数做一条补充曲线时，将来源抽样指数设为 0，每个来源在不同规模下都有相同的抽样概率。固定步数 C 的 100% 也需要该协议下独立训练。该曲线不复用固定轮数曲线的模型。

```bash
FIXED=(--protocol fixed-steps --ssl-steps 40000 --source-alpha 0)
for f in 0.1 0.3 1; do
  for stage in pretrain finetune evaluate; do
    study "${FIXED[@]}" --arms C --external-fraction "$f" --subset-seed 0 --stage "$stage"
  done
done
curve "$OUT/alpha-0"
```

汇总显示真实训练池、每个规模的更新数、跨种子误差以及由小到大的配对差值。窗口按有放回固定步数抽样时，报告中的窗口数指可用池规模。只比较 D 内部规模时，将上述全部 `--arms C`、路径中的 `/C/` 和报告名同步换为 D，保留完整的 emg2pose 训练池。各规模须至少有一个外部来源的实际选中会话集合发生变化。

## 三、使用验证集选择算法

筛选时先复用上一节的基准 D，分别试一项新 SSL 目标和一项新下游读出。每个候选使用相同 pose 训练集和监督设置，先只跑到验证。以下命令的三个候选目录分别对应原模型、仅加预测目标、仅换姿态读出。方法选择与上一节的默认四组证据是两个问题；执行时可先做验证筛选，再统一启动事先约定的正式测试。

```bash
study "${FULL[@]}" --arms D --ssl-objective forecast --stage pretrain
study "${FULL[@]}" --arms D --ssl-objective forecast --stage finetune

# 复用已有 D 的 SSL，无需再次 pretrain。
study "${FULL[@]}" --arms D --pose-readout anchored-delta --stage finetune
python compare_pose_transfer.py --rank-methods \
  "$STUDY"/D/seed-*/pose-1/fit_summary.json \
  "$STUDY"/ssl-forecast/D/seed-*/pose-1/fit_summary.json \
  "$STUDY"/pose-anchored-delta/D/seed-*/pose-1/fit_summary.json \
  --output "$STUDY/validation-methods.md"
```

若需试组合，使用 `--ssl-objective forecast --pose-readout anchored-delta` 微调，该组合读取已完成的 forecast SSL。根据预先记录的验证规则选出正式方案，然后在**相同读出**下为 A、B、C、D 进行匹配比较。forecast 只有自监督组具备训练目标；若在同一个启动器命令中设置 forecast，A 的随机监督模型会写到该命令对应的独立输出目录。相同 scratch 读出与配置已经完成时可引用现有 A 的评估，汇总时明确列出路径。

若“预测目标有用”也是预先提出的方法主张，可在相同读出和数据下进行一次配对测试。以下示例使用 direct 读出及第一节已有的 D 结果。

```bash
study "${FULL[@]}" --arms D --ssl-objective forecast --stage evaluate
python compare_pose_transfer.py --method-ablation forecast \
  "$STUDY"/D/seed-*/test-1/evaluation.json \
  "$STUDY"/ssl-forecast/D/seed-*/test-1/evaluation.json \
  --output "$STUDY/ablation-forecast.md"
```

若要检验新读出，冻结候选后运行 `--pose-readout anchored-delta --stage evaluate`，并以 `--method-ablation pose-readout` 比较相同 SSL 初始化的 `D/seed-*/test-1` 和 `pose-anchored-delta/D/seed-*/test-1`。报告单列验证排名、正式配对误差、推理参数量和每窗延迟。规模对照只在同一种最终架构内解释。
