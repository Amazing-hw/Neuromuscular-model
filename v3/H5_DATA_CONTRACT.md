# 单腕 H5 数据契约

每个转换文件保存一段单腕记录。文件位置为 `<数据根>/<dataset_id>/<task_id>/<subject>/<session>_<side>.h5`。数据根中的 `manifest.csv` 每行指向一份 H5。五个脚本及其调用方式见[项目首页](README.md)。

## 清单和来源信息

| 清单列 | 含义 |
|---|---|
| `path` | H5 相对数据根的路径，迁移服务器时保留层级 |
| `dataset_id`、`task_id`、`subject_id`、`session_id`、`side`、`pair_id` | 来源、任务、参与者、记录及腕侧身份。打字记录的左右腕共享 `pair_id` |
| `official_split` | 转换时登记的划分，未提供映射时为 `unknown` |
| `sample_count`、`duration_s`、`sample_rate_hz` | 样本数、首末采样的时钟跨度、名义采样率 2,000 Hz。丢帧会影响跨度 |
| `source_file`、`source_sha256` | 源文件名或相对输入根的路径，以及原始文件的 SHA256 |

H5 根属性保存 `schema_version`、上述身份字段、`official_split`、`sample_rate_hz`、`source_file` 和 `preprocessing_json`。正式划分清单另有 `release_split`、`release_intervals`、`release_reference_sha256`，原始 H5 属性用于核对转换记录。[官方划分与校验](docs/official_release_splits.md)

## 文件内容

| H5 路径 | 内容 |
|---|---|
| `/signal/emg` | `float32 [T,16]`，保留原通道顺序、极性和幅值 |
| `/signal/time_s` | `float64 [T]`，单位秒，以本记录首样本为零点 |
| `/labels/source_json` | 标签的来源摘要 |
| `/meta/source_json` | 原始元数据，包含源时钟起点 `source_time_origin_s` |
| `/meta/quality` | `sample_count`、`duration_s`、`nan_count`、16 个通道各自的 `channel_rms` |

任务数据集均位于 `/labels` 下。事件及提示的时间使用记录相对秒。

| `task_id` | 标签 |
|---|---|
| `pose` | `joint_angles`（时间对齐的关节角，正式姿态模型为 20 维弧度），可选 `no_ik_failure` |
| `typing` | `keystrokes(key, press_s, release_s)` 与 `prompts(text, start_s, end_s)` |
| `discrete_gesture` | `events(name, time_s)` |
| `handwriting` | `prompts(text, start_s, end_s)` |
| `wrist_angle` | `targets/` 下与 EMG 等长的连续数组，官方 `wrist_angles` 为 `[T,2]` |

## 训练前校验

用官方参考文件生成划分清单，再执行下列命令。这里使用 Bash，文件名与[姿态迁移指南](POSE_TRANSFER.md)一致。

```bash
ROOT=/data/emg/canonical
python pose_transfer.py action=prepare "data.root=$ROOT" \
  "data.manifest=$ROOT/splits.release.v3.csv" "data.prepared=$ROOT/pose_transfer_release.v4.json"
```

`prepare` 核对记录身份、信号形状、采样率和样本数，扫描逐样本时钟并在重复、倒退或过大间隔处分段。带包时间戳的 GNI 可用样本下标切窗，同时按原始包时间定位官方时段和断点。[分包时钟说明](docs/packet_clock.md) 正式划分还校验源文件身份，将窗口限制在允许的时段内。来源 RMS 从最终训练池估算。只有 pose 关节角和有效性标记参与下游监督。
