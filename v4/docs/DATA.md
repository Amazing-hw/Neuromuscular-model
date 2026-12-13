# 五来源腕部 sEMG 数据接入

下游任务是 emg2pose 的 20 关节角回归。四个外部来源贡献无标签 EMG，五源混合组另加入 emg2pose 训练划分的 EMG。所有对照使用同一份官方划分清单和 prepared JSON。做过五源 H5 转换时，可以直接从下文的入口二或三开始。[运行入口](../README.md) · [配置模板](../configs/v4.yaml)

## 原始发布和划分文件

先从三个官方项目取得并解压各自 HDF5。每种任务给一个独立输入目录，保留发布层级及文件名。递归识别扩展名 `.h5` 和 `.hdf5`。打字的两腕在同一个原始文件，转换后会成为两条单腕记录。[emg2pose 数据及元数据](https://github.com/facebookresearch/emg2pose#data) · [emg2qwerty 数据](https://github.com/facebookresearch/emg2qwerty) · [GNI 三种任务及下载器](https://github.com/facebookresearch/generic-neuromotor-interface)

| YAML 原始数据键 | 划分依据 | 转换后的监督信息 |
|---|---|---|
| `raw.pose` | `references.pose_metadata` 为官方 CSV，按 `filename,split` 匹配单腕文件 | `/labels/joint_angles`，通常是 `[T,20]` 弧度；可选 `no_ik_failure` |
| `raw.typing` | `references.typing_config` 为 generic 协议 YAML，按训练、验证、测试的 session 列表匹配 | `/labels/keystrokes`、`/labels/prompts` |
| `raw.discrete_gesture` | `references.gni_dir/discrete_gestures_corpus.csv` | `/labels/events` 的事件名及时间 |
| `raw.handwriting` | `references.gni_dir/handwriting_corpus.csv` | `/labels/prompts` 的文本与时段 |
| `raw.wrist_angle` | `references.gni_dir/wrist_corpus.csv` | `/labels/targets/` 下的逐样本轨迹，如 `wrist_angles [T,2]` |

以下命令在服务器 Bash 中下载划分文件。已有 emg2pose 官方 CSV 可直接填入配置。GNI 需要将三份 corpus CSV 放在同一目录。键盘 YAML 固定到明确的发布提交，生成清单时为五份参考各自记录 SHA256。[emg2pose 官方下载说明](https://github.com/facebookresearch/emg2pose#optional-download-just-the-metadata-csv-5-mib) · [键盘 generic 文件](https://raw.githubusercontent.com/facebookresearch/emg2qwerty/3200d91eeb952cbed1f278e47d0cc56928334fd1/config/user/generic.yaml) · [GNI 下载路径定义](https://raw.githubusercontent.com/facebookresearch/generic-neuromotor-interface/b6bf250e2be5a67b23488104335373cdb87a15c9/generic_neuromotor_interface/scripts/download_data.py)

```bash
REF=/data/emg/refs
mkdir -p "$REF"
curl -fL -o "$REF/metadata.csv" https://fb-ctrl-oss.s3.amazonaws.com/emg2pose/emg2pose_metadata.csv
curl -fL -o "$REF/generic.yaml" https://raw.githubusercontent.com/facebookresearch/emg2qwerty/3200d91eeb952cbed1f278e47d0cc56928334fd1/config/user/generic.yaml
for task in discrete_gestures handwriting wrist; do
  curl -fL -o "$REF/${task}_corpus.csv" "https://fb-ctrl-oss.s3.amazonaws.com/neuromotor-data/data/${task}/${task}_corpus.csv"
done
```

## 三种流水线输入

先复制 `configs/v4.yaml` 为 `/data/emg/study.yaml`，用下面对应段落替换 `output` 和整个 `data` 映射，保留模板里的 `study` 和 `training`。相对路径从 YAML 所在目录解析。使用原数据配置时可直接沿用 `previous_server.yaml` 中的路径。下列命令在 v4 项目根目录执行。

```bash
python run_pipeline.py --config /data/emg/study.yaml --plan
python run_pipeline.py --config /data/emg/study.yaml
```

第一条仅展示计划。第二条会准备数据并开始配置中的全部训练、验证和测试工作。本地只核对流程时使用第一条。

### 一、从五个原始目录开始

```yaml
output: work/study
data:
  root: canonical
  raw:
    pose: raw/emg2pose
    typing: raw/emg2qwerty
    discrete_gesture: raw/discrete_gestures
    handwriting: raw/handwriting
    wrist_angle: raw/wrist
  references:
    pose_metadata: refs/metadata.csv
    typing_config: refs/generic.yaml
    gni_dir: refs
  gni_clock: derive_nominal
  allow_subset: false
```

五个原始目录与 canonical 输出目录需两两独立，互不嵌套。流水线调用五个原转换器，按原文件原子提交 canonical H5 和转换回执，两腕打字记录一起提交。中断后同一配置会复用完整记录，并校验重新提供的原始文件 SHA256。完成后写 `canonical/manifest.csv`，再生成 `work/study/inputs/splits.release.csv`、`split-audit.json` 和 `prepared.json`。需要支持硬链接和同文件系统重命名的磁盘。

### 二、从已有 canonical H5 和转换清单开始

```yaml
output: work/study
data:
  root: canonical
  references:
    pose_metadata: refs/metadata.csv
    typing_config: refs/generic.yaml
    gni_dir: refs
  gni_clock: derive_nominal
  allow_subset: false
```

`root/manifest.csv` 是转换器输出，每行 `path` 相对于 `root`。此入口读取已有 H5，重建并核对官方划分。若此前已用五个脚本转换，直接选这里。

### 三、从已有官方清单和冻结索引开始

上次服务器已产生 v3 索引，可直接使用[原数据配置](../configs/previous_server.yaml)和[服务器只读预检命令](../README.md)。v3 的分段和训练 RMS 取自原索引，复用时保持其统计口径。下面的 YAML 针对前两种方式新生成的 v4。

```yaml
output: work/followup
data:
  root: canonical
  manifest: work/study/inputs/splits.release.csv
  prepared: work/study/inputs/prepared.json
  gni_clock: derive_nominal
```

只提供官方清单时省略 `prepared`，新的索引会写入当前 `output/inputs/`。显式指定的索引必须已存在，且绑定同一官方清单的字节哈希、对侧腕排除规则及一致的 GNI 时钟策略。例中时钟对应入口一、二生成的 v4 索引；若冻结 v4 当初选了 `auto` 或 `raw`，照原值填写。历史 v3 索引用 `auto` 接入。复用时会检查 H5 头及样本数。迁移时复制整棵 canonical 相对路径树和原字节的清单、索引。修改了原始波形、划分或时钟规则时，应使用新输出位置重建并保存新的实验标识。已有同名产物内容冲突会报错。

## 五个可独立运行的转换器

需要手工分批准备数据时，在项目根目录按顺序执行以下 Bash 命令。输出根指向同一目录，这样五个脚本会把每条记录登记到同一 `manifest.csv`。各脚本可用 `--help` 查看参数。整套转换只需执行一次，然后用入口二对接。独立转换和入口一写入的物理子目录不同，读取都依赖清单中的相对路径。

```bash
RAW=/data/emg/raw
CAN=/data/emg/canonical
python semg_h5/convert_emg2pose.py --input-root "$RAW/emg2pose" --output-root "$CAN"
python semg_h5/convert_emg2qwerty.py --input-root "$RAW/emg2qwerty" --output-root "$CAN"
python semg_h5/convert_gni_discrete_gestures.py --input-root "$RAW/discrete_gestures" --output-root "$CAN"
python semg_h5/convert_gni_handwriting.py --input-root "$RAW/handwriting" --output-root "$CAN"
python semg_h5/convert_gni_wrist.py --input-root "$RAW/wrist" --output-root "$CAN"
```

## H5、时钟与身份边界

- **单腕输入。** `/signal/emg` 是 `float32 [T,16]`，名义 2,000 Hz。转换保留发布的幅值单位、极性及通道顺序。16 通道环形拓扑允许共享编码器，但不同来源的电极起点、戴法和左右腕方向可能不同。转换保留 `side`，GNI 缺少具体腕侧时以 `dominant` 记录。不要把该值直接映射成右腕。新索引为每个来源估算一个训练区间 RMS 作为输入缩放，保留通道间幅值比例。
- **时间与质量。** `/signal/time_s` 为 `float64 [T]` 相对秒，`/meta/source_json` 保存 `source_time_origin_s`。标签事件按记录相对秒保存，GNI 官方可用区间按源时钟 `[start,end)` 映射，再和连续采样段取交集。窗口止于段内。每条记录另有 `/meta/quality/{sample_count,duration_s,nan_count,channel_rms}`；训练时长依据可用样本数除以 2,000，遇丢帧时会与首尾时钟跨度不同。
- **GNI 包时间戳。** 若多个样本共享包首时间且已确认使用分包时钟，设置 `derive_nominal`。这兼容转换器只保存 `time_s` 的 H5，会核对前一包长度和下一包时间差，再按样本下标构造均匀窗口。存在 `signal/sample_time_s` 时也会验证该时钟。逐样本递增记录沿用原时钟。`auto` 遇到重复 GNI 戳时要求已有名义时钟。`raw` 在逐样本重复、倒退和过长间隔处切断。校验报无法证实包节律时，应检查源时钟字段和精度；均匀索引不能恢复未知的包内丢样。
- **标签和质量掩码。** 自监督训练读取 EMG，监督训练只从 emg2pose 读取角度。下游角度与输入按时间对齐。优先使用显式 `no_ik_failure`；缺失时屏蔽全零姿态哨兵，并排除非有限值。索引统计每个划分的 `pose_valid_frames` 和可用时长。
- **腕角发布中的包到达抖动。** 重建 v4 时，显式 `derive_nominal` 会识别以 8/16 样本为主、到达间隔明显抖动的长腕角记录。程序用较长区间核对名义采样率，按行号切窗，并隔开时钟回退、大跳变和持续偏移附近的可疑片段。重建时若 `auto` 识别出这种抖动，会在计算 RMS 前提示显式选择 `derive_nominal`。这些阈值是本项目的数据质量规则。观察到的到达时间无法逐一判定包内缺样；`records[].window_clock` 标为 `derived_wrist_packet_index` 时，应同时查看可用小时数和窗口数。官方读取器也是先按时间定位允许区间，再按样本下标取窗。已有 v3 继续复用原分段；若要替换有问题的 v4，可从原官方 CSV 出发，省略 `prepared`，在新输出目录重建，无需重转 H5。[官方取窗实现](https://github.com/facebookresearch/generic-neuromotor-interface/blob/b6bf250e2be5a67b23488104335373cdb87a15c9/generic_neuromotor_interface/data.py) · [官方采样率](https://github.com/facebookresearch/generic-neuromotor-interface/blob/b6bf250e2be5a67b23488104335373cdb87a15c9/generic_neuromotor_interface/constants.py)
- **记录身份。** Manifest 记录 `dataset_id,task_id,subject_id,session_id,side,pair_id,source_file,source_sha256`。打字两腕共享原文件哈希和 `pair_id`，按 official generic 会话同划分；协议之外的打字记录标为 `excluded_release`。GNI 依据 corpus 限定时段。Pose 维持官方验证、测试集，排除与验证或测试共享同一记录身份的训练腕。跨训练/验证/测试的相同源文件哈希会触发错误。跨库参与者缺少统一 ID，现有检查只能保证可核实的文件、会话及对侧腕边界；报告中应单列此限制。
- **覆盖核对。** 默认 `allow_subset: false` 校验官方覆盖。如果仅持有已确认的子集，显式设 `true` 并保存 `split-audit.json` 的缺失清单；五种任务均需有训练记录，pose 还需有验证和测试记录。首轮生成索引后检查 `quality` 的可用小时数、时间断点与有效姿态，再用同一索引运行各组对照。

