# GNI 窗口与官方时段

服务器报告使用 `/signal/sample_time_s = sample_index / 2000` 生成等长窗口，使用 `/signal/time_s` 加原始起点映射官方时段。报告所对应的 prepared v3 JSON 是还原历史 A/B/D 实验中三个 seed 覆盖范围的依据。这里的 prepare 生成 v4，加入了原始包时间边界校验。服务器报告未给出逐包断点表，重新 prepare 后的窗口数、源采样概率以及归一化尺度需要重新统计。

## 准备数据

常规入口是 `pose_transfer.py action=prepare`。建议为新索引选用独立文件名，保留既有实验的索引和哈希。

```bash
python pose_transfer.py action=prepare data.root="$ROOT" \
  data.manifest="$WORK/splits.release.v3.csv" \
  data.prepared="$WORK/pose_transfer_release.v4.json" data.gni_clock=auto
```

| `data.gni_clock` | 适用记录与行为 |
| --- | --- |
| `auto`（默认） | pose、typing 及逐样本递增的 GNI 使用原时钟。含重复时间戳的 GNI 需要经过校验的 `/signal/sample_time_s` 以及与样本数相符的原始包节律。 |
| `derive_nominal` | 对已经确认使用包时间戳、但旧转换器只保存了 `/signal/time_s` 的 GNI，把索引按声明采样率解释为名义样本时刻。若文件已有名义时钟，仍校验它。只需在上述命令中替换开关，H5 以只读方式打开。 |
| `raw` | 使用旧预处理的严格边界，包括逐个切开重复时间戳。适用于已确认是偶发重复读数的逐样本时钟。此选项作用于整个 manifest，在分包源上可能只留下短于窗口的段。 |

按任务和实际原时钟选择策略。文件无需统一补写名义时钟。对于已确认为分包的旧文件，`derive_nominal` 可同时处理同一 manifest 内时间戳逐样本递增的记录。若既有带偶发重复读数的文件，又有采用包时钟的文件，应先核实各自的原始时间字段和转换精度。

## 时间定义与核验

- 逐样本时钟在回退、重复或相邻间隔超过 `max_gap_samples / rate` 时切开。检查分包的入口仅用于 GNI 三个任务。
- 分包路径将连续相等的原始时间戳视作一个包。名义时钟若存在，须为浮点一维数组，与 EMG 等长，所有值有限、严格递增，并与相同下标的 `sample_index / rate` 相符。校验容许浮点舍入。
- 分包路径采用包首时间戳约定。前包含 `n` 个样本时，预期到下一包经历 `n / rate` 秒。若时间回退、或测得间隔与预期相差超过 `max_gap_samples - 1` 个样本周期，就从新包开始另一个连续段。默认 1.5 对应 ±0.5 个样本周期。至少一个多样本包必须有可验证的后继时间戳。遇到比已验证最大包更长的停滞段时，prepare 报错并给出文件路径。
- 官方区间为原时钟的 `[start, end)`。每个连续段使用 `/signal/time_s + source_time_origin_s` 查找两个边界，所以同一包的样本按该包的原始时间戳整体纳入或排除。裁剪后的训练记录仅使用区间内数据估计尺度。
- prepared 中 `records[].window_clock` 为 `time_s`、`sample_time_s` 或 `derived_sample_index`。`quality[task/split].gaps` 为裁剪前检测到的断点数。可比较训练段、每源完整窗口数和最终 `sampling_probabilities`，以核对与冻结索引之间的差异。

包时间戳不能定位包内缺样；均匀样本索引也无法恢复真实采样时刻。若源使用包尾戳、可变传输延迟或低精度 Unix 时钟导致的大范围相等值，应回到原始包计数器、高精度时间戳或转换记录核验。若这些信息缺失，跨包连续性只能在上述可观测条件下判断。
