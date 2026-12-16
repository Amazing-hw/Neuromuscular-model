# 单输入目标选型与监督调参（可选）

这份文档适用于 `configs/pipeline.yaml` 中的单输入选型流程。v4 默认输入对照将目标和监督配方预先锁定，见[主实验说明](../README.md)。可选的目标选型流程分两次冻结。先在 C 上以相同完整外部语料和 pose 监督配方比较 patch、wide100、band100。每个 seed 的检查点以完整验证集的 `val/subject_macro_mae_deg` 选取，先汇总同一用户跨 rank 的有效角度，再对用户等权。取各 seed 的算术平均做方法排名，见 `reports/validation-spectrum.md`。随后在同一标签比例对 A/B/C/D 预先指定相同的监督候选和种子，各组独立按同一验证指标选步数上限与 AdamW 学习率。测试前的完整冻结记录是 `reports/frozen_recipe.json`。日志中的 `val/mae_deg` 对所有有效角度元素加权，适合与旧运行比较。[研究方案](RESEARCH.md)

以下 Linux Bash 命令沿用[运行指南](../POSE_TRANSFER.md)中定义的 `ARGS`、`FULL` 和 `STUDY`。所有候选共用预处理索引、窗口、标签比例、网络和批量设置。

```bash
STUDY_ARGS=("${ARGS[@]}" "${FULL[@]}" --arms A B C D --label-fraction 1
            --validation-monitor val/subject_macro_mae_deg)

# 首次运行时先执行一次 pretrain；各候选共用相应的 SSL 权重。
python run_pose_study.py "${STUDY_ARGS[@]}" --stage pretrain
python run_pose_study.py "${STUDY_ARGS[@]}" --stage finetune --pose-steps 20000 --pose-lr 0.0003
python run_pose_study.py "${STUDY_ARGS[@]}" --stage finetune --pose-steps 40000 --pose-lr 0.0001
python run_pose_study.py "${STUDY_ARGS[@]}" --stage select --candidates 20000:0.0003 40000:0.0001
python run_pose_study.py "${STUDY_ARGS[@]}" --stage evaluate --use-selection
python compare_pose_transfer.py "$STUDY"/validation-subject-macro/{A,B,C,D}/seed-*/test-1-*-selected/evaluation.json \
  --supervised-budget validation-selected --output "$STUDY/validation-selected.md"
```

`select` 仅读取每个候选的 `fit_summary.json` 与 `protocol.json` 作为成绩与条件的依据。每个候选必须覆盖指定的全部种子、完成声明的更新数，并提供完整验证集上的有限 MAE。对同一 seed，候选之间的训练及验证数据、初始化和优化器其余设定必须一致。验证均值相同时依次选择更少的步数、更小的学习率。

单独运行 `run_pose_study.py` 缺省沿用历史元素加权指标。上例显式指定用户等权监视器，并以 patch 为示例。单阶段 Hydra 对应参数为 `validation_monitor=val/subject_macro_mae_deg`。每个实验组的 `selection-<标签比例>.json` 冻结候选列表、逐 seed 验证成绩、均值、权重文件名、SHA-256 和获选配置。变更网格、种子或训练产物后应使用独立研究目录。`evaluate --use-selection` 会在测试前复核冻结记录。
