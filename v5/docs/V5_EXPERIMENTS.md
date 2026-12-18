# v5 实验安排、代码开关与判断依据

在 [README](../README.md) 中完成环境准备，以下命令沿用 `PY`、`CFG`、`N`、`EMG_WORK` 变量，均在 v5 目录执行。主张限定为同类 16 通道腕带对 emg2pose 的迁移，跨设备与其他下游留待独立验证。

## 1　先确定能被证据支持的结论

| 问题 | 主对照 | 固定项 | 结论边界 |
|---|---|---|---|
| 完全没有姿态预训练数据，能否迁移到姿态回归 | A−C | 相同波形、标注、监督预算与 G | C 仍然需要 emg2pose 监督训练 |
| 同域之上加入其他任务有何增益 | B−D | 相同 F、G 和姿态训练窗的遍历轮数 | 包含增加数据和训练计算的共同收益 |
| 所有语料带来多大改善 | A−D | 相同波形、G、模型与监督配方 | 再与频谱 A 比较完整方案 |
| 加入姿态训练肌电是否划算 | C−D | 相同外部窗、F 和 G | 同时报告多用的 GPU 小时与更新数 |
| 运动预测是否增强表征 | F0G0−F1G0、F0G1−F1G1 | 相同来源和下游监督方式 | 关注 C、D 的绝对角和新用户误差 |
| 增量监督是否额外改善精度 | F0G0−F0G1、F1G0−F1G1 | 使用完全相同的预训练权重 | A 的 G 增益用于识别纯监督收益 |

所有差值均为前者误差减后者误差。正值代表改善。元素加权 MAE 是预测精度读数，用户等权 MAE 防止长录制支配结果。官方验证以新用户为主，测试中训练用户的新动作占有较大权重，需分开汇报 stage、user、user_stage，后两组不可按独立用户重复相加。用户区间以本次种子与片段为条件。对三种子结果应同时查看逐种子方向和效应量，避免根据 0.01° 级差距判定稳定胜负。

## 2　循序开展实验

1. 先运行 `--preset baseline --validation-only` 和 `--preset baseline-long --validation-only`。用 `--check-data` 对照原服务器的 prepared SHA256、测试窗指纹、样本数和有效批量。检查原验证选重指标、初姿设置、手侧与训练预算。两份权重代表不同验证选择，正式配对测试统一使用用户等权最优。
2. 复用 v4 的 F0，使用 `--preset v4-delta --reuse-ssl "$V4" --validation-only`。验证低标签学习率、监督移位与角增量损失。为避免多因素混杂，分别固定 G、移位和训练时间表。这个预设默认打开监督移位，单独做 R0 时请使用下节的 YAML。
3. 正式主线用默认 waveform + spectral A。新方案对照相同初始化、G 和标注子集时，若预训练组改善而随机初始化组也同样改善，需要报告两者差异。验证结果与选择规则冻结之后再执行测试。
4. 研究数据规模时，保留完整遍历并报告实际窗口数、更新数和成本。若目标是单独归因于计算或来源多样性，后续增加等更新或等量语料的辅助对照。
5. 跨版本看过正式测试结果后，新选择属于探索性分析。若要给出确认性结论，应预先确定配方并另用独立用户或新采集会话复核。

## 3　独立的训练内开发划分

```bash
"$PY" make_dev_split.py --config "$CFG" --unit stage --fraction 0.2 --seed 0 --output "$EMG_WORK/dev-stage.json"
"$PY" make_dev_split.py --config "$CFG" --unit session --fraction 0.2 --seed 0 --output "$EMG_WORK/dev-session.json"
"$PY" run_pipeline.py --config "$CFG" --devices "$N" --dev-index "$EMG_WORK/dev-stage.json" --check-data
"$PY" run_pipeline.py --config "$CFG" --devices "$N" --dev-index "$EMG_WORK/dev-stage.json" --validation-only
```

- `stage` 在官方训练池中全局留出整类动作，`session` 在每位用户内部留出完整采集会话。可替换最后两行的开发索引路径。默认写入主输出下 `development/<索引名>`，也可显式传 `--output`。
- 构建时剔除同步对侧腕及同录制记录，只有其余训练记录仍有完整窗的用户进入开发验证。B 与 D 不可预训练这些验证记录。姿态 RMS 按剩下的训练记录重算，外部来源训练池未变，继承原有尺度。不会读取官方验证和测试信号。
- 开发索引仅供 `--check-data` 和 `--validation-only`。不能加载基于原始全训练池的 SSL 权重，否则可能污染开发验证。正式模型须回到官方索引。开发验证不包含官方测试记录，不能将它的分数写成官方测试结果。
- 这个已见用户保证针对全量监督池。低标注会话采样后，检查 `label_budgets` 下的 `validation_users_without_labels`。要使每位合格用户都有标注，采用 `per_user`。同一会话的动作划分无法代替跨佩戴评估。

## 4　低标注与微调

以下片段修改现有对应节点，保留其余配置。不要在同一文件中重复定义 `study` 或 `training`。

```yaml
study:
  label_fractions: [0.1]
  low_label_schedule:
    steps: 4000
    learning_rate: 0.0003
    encoder_lr_scale: 0.3333333333333333
    warmup_steps: 200
    validation_interval: 125
training:
  data:
    label_policy: per_user
    label_seed: 0
```

`sessions` 按原始采集会话排序并截取，`per_user` 按每名用户可用的监督窗覆盖时长选择最接近预算的非空整段录制前缀，双腕同进同出。每侧腕单独计时，窗重叠部分只计一次。该时长未扣除无效 IK 样本。极低档可能略超目标，请同时报告 `actual_fraction`、`selected_subjects` 和 `selected_windows`。报告中保留训练记录 SHA256，可复核同一预算下的配对。

- `label_seed` 固定标注子集。每次固定一个整数，配合 `seeds: [0, 1, 2]`，分别用 0、1、2 三个标注种子和三个输出目录复核。模型种子与标签种子可以解耦。`label_seed: null` 恢复与模型种子同步，`study.subset_seed` 管理的是外部 SSL 子集。
- 以 0.0003 为解码头峰值学习率，`encoder_lr_scale` 取 1、1/3、0.1、0 时，分别对应原学习率、0.0001、0.00003 和冻结探针。冻结编码器禁用其 dropout，仅训练解码器。用 A 的随机冻结编码器作为相同容量的参照。全标签实验在 `training.optimizer.encoder_lr_scale` 设置，SSL 不受此倍率影响。
- `validation_interval` 以优化器更新计数，必须整除监督总步数。每个档位的验证间隔按梯度累积折算。在单独试验中先保留 20k 与 1k 预热，仅提高验证频率，再更改预热、总步数与倍率。缩短总步数会改变余弦退火曲线。
- 低标注多档曲线可设 `label_fractions: [1.0, 0.5, 0.25, 0.1, 0.05, 0.01]`。小于 1.0 的各档共享低标注时间表。若研究纯标注量效应，请将所有档位设成相同时间表或为每档提供同等的验证调优机会。

## 5　增强、来源和规模

| 名称 | `study.ssl_roll_probability` | `study.pose_roll_probability` | 可复用权重 |
|---|---:|---:|---|
| R0 | 0 | 0 | 未移位的 SSL |
| R1 | 0 | 0.5 | 与 R0 相同 |
| R2 | 0.5 | 0.5 | 需要开启 SSL 移位的权重 |

每种处理单独输出。R0/R1 复用 v4 时直接设置 `motion_study: delta`、上表两项与 `--reuse-ssl "$V4"`，不使用会覆盖移位概率的预设。R2 与 R1 的差异才反映预训练增强。评估阶段保持原位。

`training.data.external_tasks` 可选 `null`、`[typing]` 或 `[discrete_gesture, handwriting, wrist_angle]`。对应外部四源、仅打字和去打字三源。B 始终只用姿态肌电，C 和 D 同时改变外部来源。每次用独立的输出名。以 `--check-data` 披露各来源样本量。自然比例完整遍历下，单源和多源的窗口数可能不同。

```bash
"$PY" run_pipeline.py --config "$CFG" --devices "$N" --preset scale --plan
"$PY" run_pipeline.py --config "$CFG" --devices "$N" --preset scale --check-data
"$PY" run_pipeline.py --config "$CFG" --devices "$N" --preset scale --validation-only
```

`scale` 使用所有外部来源、全量姿态监督和原重建目标 F0G0，保留模板的移位选项。A/B/C/D 全量对照之外，为 C 增加每个外部来源内嵌套的 10%、30% 会话档。每档使用相同轮数，模型初始化和数据来源保持可追溯，原预处理尺度来自完整训练池。输出目录追加 `-scale`。正式测试后查看 `waveform-scale-C-full-pass.md`。该预设与来源筛选分开运行。

## 6　如何看待误差诊断

- **偏差与动态误差**　先在每个有效窗口、每个关节内求预测残差均值，再汇总其绝对值。另对残差去除该均值后求 MAE。二者不可直接相加。这一去偏过程使用真值，仅用于定位问题，不会进入推理和正式评分。
- **初始误差**　分别检查前 0.5 秒和后续时间。如果前段偏高，可考虑更长因果历史或对静止状态的监督，不能在正式回归中注入真实初姿。
- **动作分层**　以相邻输出时刻真值角度变化的关节平均绝对速度分层，静止 ≤5°/秒，快速 ≥50°/秒。要求区间内 IK 都有效，统计末端绝对角误差。阈值仅作诊断，不是官方评分标准。缺少有效样本时记为 NA。
- **训练稳定性**　查看 `validation_curve.jsonl` 的泛化条件、左右腕、最优步数。若冻结探针和低学习率微调优于统一学习率，再考虑逐层解冻。角增量改善而绝对角不变时，结论只限于动态变化拟合。
