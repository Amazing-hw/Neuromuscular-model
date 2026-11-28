# 从官方发布文件生成训练划分

将五个独立转换器生成的 `manifest.csv` 与发布文件逐条匹配，得到供姿态迁移使用的划分清单。划分先于取窗，GNI 的一条源记录可包含多个允许时段。

| 来源 | 参考文件 | 匹配依据 |
|---|---|---|
| emg2pose | 数据附带的 `metadata.csv` | 单腕源文件的 `filename` 及其 `split` |
| emg2qwerty | `config/user/generic.yaml` | `dataset.train/val/test[].session`，左右腕继承同一会话的划分 |
| GNI discrete gestures | `discrete_gestures_corpus.csv` | `dataset` 及源记录时钟的 `[start,end)` |
| GNI handwriting | `handwriting_corpus.csv` | 同上 |
| GNI wrist | `wrist_corpus.csv` | 同上 |

## 取得参考文件

pose 元数据随发布取得。在服务器上执行以下 Bash 命令下载其余四份参考文件。键盘 generic 配置固定至下方链接对应的提交。[pose 发布](https://github.com/facebookresearch/emg2pose) · [键盘 generic 配置](https://github.com/facebookresearch/emg2qwerty/blob/3200d91eeb952cbed1f278e47d0cc56928334fd1/config/user/generic.yaml) · [GNI 官方下载器](https://github.com/facebookresearch/generic-neuromotor-interface/blob/b6bf250e2be5a67b23488104335373cdb87a15c9/generic_neuromotor_interface/scripts/download_data.py)

```bash
REF=/data/emg/split_refs
mkdir -p "$REF"
curl -fL -o "$REF/generic.yaml" https://raw.githubusercontent.com/facebookresearch/emg2qwerty/3200d91eeb952cbed1f278e47d0cc56928334fd1/config/user/generic.yaml
for task in discrete_gestures handwriting wrist; do
  curl -fL -o "$REF/${task}_corpus.csv" "https://fb-ctrl-oss.s3.amazonaws.com/neuromotor-data/data/${task}/${task}_corpus.csv"
done
```

## 生成和核对

在项目根目录执行，将路径换为实际挂载点。为输出清单选用独立文件名，以便保留转换清单中的来源信息。

```bash
ROOT=/data/emg/canonical
REF=/data/emg/split_refs
python -m semg_fm.pose_transfer.official_splits \
  --manifest "$ROOT/manifest.csv" --pose-metadata /data/emg/raw/emg2pose_data/metadata.csv \
  --typing-config "$REF/generic.yaml" --gni-dir "$REF" \
  --output "$ROOT/splits.release.v3.csv" --report "$ROOT/split_discrepancies.json"
```

报告列出每份参考文件的 SHA256、匹配或缺失的源记录、划分变化、未匹配记录以及各组单腕记录计数。键盘 generic 协议外的会话标为 `excluded_release`。默认检查完整发布和左右腕配对。若已核实本次只使用可用子集，可以显式加 `--allow-subset` 并报告遗漏范围。此选项仅放宽官方记录缺失及键盘单腕缺项，身份冲突、未知 pose/GNI 文件或跨划分源哈希重合仍会报错。

输出清单保留转换时的 `official_split`，另附 `release_split`、`release_intervals`、`release_reference_sha256`。核对报告后生成索引。

```bash
python pose_transfer.py action=prepare "data.root=$ROOT" \
  "data.manifest=$ROOT/splits.release.v3.csv" "data.prepared=$ROOT/pose_transfer_release.v4.json"
```

`prepare` 根据源时钟起点将 GNI 官方时段映射到 H5，按各时段与连续采样段的交集取窗。只在最终训练池计算 RMS。索引记录 `split_policy`、对侧腕排除策略、时钟断点、区间内可用时长，以及 pose 的有效标签覆盖。各实验组共用这份索引。[运行指南](../POSE_TRANSFER.md)

服务器迁移时保留 H5 相对路径，清单和 prepared JSON 按原字节复制并重新指定数据根。若输入清单含旧机器的绝对路径，生成正式划分时可传入原根，例如 `--previous-root D:/Fmodel/emg_data_canonical`。恢复已有 checkpoint 时使用原 prepared JSON，训练权重记录了该文件的哈希。

## 已核对的归档清单

以下是 2026-11-23 对一份含 28,609 行的 canonical 清单进行身份匹配的结果。它提供核对实例。服务器上实际拥有的文件和可用时长以本次报告为准。

| 来源 | 匹配 / 官方源记录数 | 修正划分的单腕行数 | 匹配结果 |
|---|---:|---:|---|
| pose | 25,253 / 25,253 | 0 | 官方 train/val/test 为 17,136 / 1,950 / 6,167，准备训练池时再排除对侧腕 |
| typing | 1,045 / 1,045 | 918 | 新 train/val/test 为 1,674 / 384 / 32 个单腕文件，另有 180 个单腕文件在 generic 协议外 |
| discrete_gesture | 100 / 100 | 37 | 80 / 10 / 10 个源记录 |
| handwriting | 804 / 807 | 0 | 618 / 132 / 54 个源记录，缺少验证集 user_033 的 dataset_002、004、005 |
| wrist_angle | 182 / 182 | 65 | 142 / 20 / 20 个源记录 |
