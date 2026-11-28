# 五类 Meta 腕部 sEMG 语料

三个公开项目提供五类 2 kHz、单腕 16 通道的 sEMG。下表列出发布资料中的规模，便于估算转换空间和数据构成。实验中实际可用的训练时长由官方划分、连续区间和窗口长度决定。

| 项目与任务 | 发布规模 | 记录与标签 | 本研究中的用途 |
|---|---|---|---|
| emg2pose | 193 人，751 个会话，25,253 个单腕 H5，370.3 单腕小时 | 左右腕按文件保存，EMG 与手部关节角逐样本对齐 | 单域或混合自监督预训练，以及全部姿态微调和评测 |
| emg2qwerty | 108 人，1,135 个会话，346 双腕小时 | 同一时钟下的左右腕 EMG、按键和输入提示 | 左右腕拆成两个预训练样本，以 `pair_id` 保持同一划分 |
| GNI discrete gestures | 100 人，100 段，约 64.0 小时 | 优势手腕，离散手势事件由提示对齐得到 | 混合预训练 |
| GNI handwriting | 100 人，807 段，约 140.7 小时 | 优势手腕，包含书写提示及起止时间 | 混合预训练 |
| GNI wrist | 100 人，182 段，约 77.2 小时 | 优势手腕，对齐的屈伸、尺桡偏腕角 | 混合预训练 |

emg2pose 的发布时长已按单腕计数。emg2qwerty 的 346 小时每小时含两只腕，换算为约 692 单腕小时。依此口径，五类数据合计约 1,344.2 单腕小时。GNI 的论文与仓库给出的时长略有差异，此处沿用仓库统计。各项目没有可核实的跨库参与者身份映射。

## 官方获取入口

- emg2pose 的项目说明列出完整数据、mini 子集和元数据。正式划分使用发布的 `metadata.csv`。[emg2pose 仓库](https://github.com/facebookresearch/emg2pose) · [元数据 CSV](https://fb-ctrl-oss.s3.amazonaws.com/emg2pose/emg2pose_metadata.csv)
- emg2qwerty 的键盘会话数据和 generic 配置来自同一发布。[emg2qwerty 仓库](https://github.com/facebookresearch/emg2qwerty) · [generic 划分配置](https://github.com/facebookresearch/emg2qwerty/blob/3200d91eeb952cbed1f278e47d0cc56928334fd1/config/user/generic.yaml)
- GNI 的官方数据下载器按 `discrete_gestures`、`handwriting`、`wrist` 三个任务分别下载，并提供相应的 corpus CSV。[GNI 仓库](https://github.com/facebookresearch/generic-neuromotor-interface) · [发布论文](https://www.nature.com/articles/s41586-025-09255-w)

按各发布随附的使用条款取得数据，并记录所用数据与官方参考文件的版本。本项目的五个转换脚本分别读取各自的原始目录。[转换命令](README.md) · [划分参考文件说明](docs/official_release_splits.md)

## 跨语料使用

相同采样率和通道数允许共用编码器。腕侧、原始通道方向、幅值标度及标签时间精度随发布而异。转换保留原始数值关系，并记录来源和时钟。姿态研究按来源使用训练集 RMS 缩放，保留各通道之间的幅值比例。预训练只读取训练划分的 EMG，各自的任务标签保存在 H5 中供溯源。[H5 契约](H5_DATA_CONTRACT.md) · [姿态迁移研究方案](docs/research/08_meta_pose_transfer.md)
