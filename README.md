# Meta 腕部 sEMG 转换与手部姿态迁移

在相同微调预算下，将其他四类腕部活动加入自监督预训练，能否降低 emg2pose 的手部关节角误差？本项目用配对实验回答这个问题。五个转换器把三项 Meta 发布中的五类语料写入统一的单腕 H5。共享编码器只用训练划分的 EMG 预训练，监督微调和测试使用 emg2pose 的 20 维关节角。

## 将原始数据转换成 H5

在项目根目录安装转换依赖。计划训练时直接安装 `requirements-train.txt`，其中已包含转换依赖。数据可放在任意磁盘，语料及官方入口见[数据清单](meta_semg_16ch_datasets.md)。

```bash
python -m pip install -r requirements.txt
```

以下每行可独立执行。将各个 `RAW_*` 替换为**仅含对应语料原始 H5** 的目录，将 `CANONICAL_META` 替换为同一个输出根目录。脚本会递归扫描输入中的 `.h5` 和 `.hdf5`，输出根应与输入分开，不能放在输入目录内。以下命令从项目根目录运行。在其他工作目录运行时，给出该转换脚本和数据目录的完整路径。每个脚本也可单独复制到其他机器运行。

```bash
python semg_h5/convert_emg2pose.py --input-root "RAW_EMG2POSE" --output-root "CANONICAL_META"
python semg_h5/convert_emg2qwerty.py --input-root "RAW_EMG2QWERTY" --output-root "CANONICAL_META"
python semg_h5/convert_gni_discrete_gestures.py --input-root "RAW_GNI_DISCRETE" --output-root "CANONICAL_META"
python semg_h5/convert_gni_handwriting.py --input-root "RAW_GNI_HANDWRITING" --output-root "CANONICAL_META"
python semg_h5/convert_gni_wrist.py --input-root "RAW_GNI_WRIST" --output-root "CANONICAL_META"
```

五次转换共同生成 `CANONICAL_META/manifest.csv`。转换保留原始通道顺序和幅值，时间戳改以每段首个样本为零点。emg2qwerty 每个会话写成左右腕两份文件，共用一个 `pair_id` 和划分。默认拒绝覆盖已有记录，明确要重建时才使用 `--overwrite`。[H5 字段与标签](H5_DATA_CONTRACT.md)

如已有文件级划分表，可给转换命令加 `--splits-csv SPLITS.csv`。表中需有 `split` 列和 `path`、`source_file`、`file` 三列之一，文件可用相对输入根的路径或裸文件名。加 `--split train` 会只转换匹配的训练文件。完整迁移研究需保留验证和测试文件，再用官方清单生成正式划分。

## 准备并运行姿态实验

已有 canonical H5 和清单可从第 1 步直接开始。服务器上的完整 Bash 命令、GPU 配置、检查点恢复和结果解释见[姿态迁移运行指南](POSE_TRANSFER.md)。

1. 安装 `requirements-train.txt`，用官方 pose 元数据、键盘 generic 配置和三份 GNI corpus CSV 生成划分清单。核对报告中的缺失记录和划分变化。[官方划分步骤](docs/official_release_splits.md)
2. 用 `pose_transfer.py action=prepare` 生成索引。所有对照共用一份索引、数据根和划分清单。
3. 用 `run_pose_study.py` 预览默认 A/B/D 组，然后依次执行 `--stage pretrain`、`--stage finetune` 和 `--stage evaluate`。A 从随机权重开始，B 仅用 pose 做预训练，D 用全部五类语料做预训练。[实验设计与判据](docs/research/08_meta_pose_transfer.md)
4. 用 `compare_pose_transfer.py` 比较各组配对种子的关节角误差。若需指尖和手部 landmark 距离，在评估阶段导出预测，再运行 `evaluate_pose_landmarks.py`。[空间误差评估](docs/POSE_LANDMARKS.md)

```bash
python -m pip install -r requirements-train.txt
python run_pose_study.py --help
python -B -m pytest -q
```
